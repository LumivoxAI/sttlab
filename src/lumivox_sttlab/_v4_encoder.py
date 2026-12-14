"""Single-utterance FP32 Zapformer, adapted from GigaAM encoder.py at 323ca698.

Copyright (c) 2026 Giga (LICENSE-GigaAM). Includes work adapted upstream
from Xiaomi Corp., Daniel Povey / Zengwei Yao under Apache-2.0 (LICENSE).
Only the pinned v4 RNN-T dimensions, SiLU and native SDPA are used here.
"""

from __future__ import annotations

from dataclasses import field, dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn


@dataclass
class _LayerCache:
    query: Tensor | None = None
    value: Tensor | None = None
    mean: Tensor | None = None
    convolution: Tensor | None = None


@dataclass
class EncoderStreamState:
    chunk_size: int  # 40 ms frames
    pending: Tensor | None = None
    frontend: list[Tensor] = field(default_factory=list)
    layers: list[_LayerCache] = field(default_factory=list)

    def take_ready(self, features: Tensor, final: bool) -> tuple[Tensor, int]:
        if self.pending is not None:
            features = torch.cat((self.pending, features), dim=2)
        size = 4 * self.chunk_size
        count = features.shape[2]
        if final:
            self.pending = None
            return F.pad(features, (0, -count % size)), count
        count -= count % size
        self.pending = features[:, :, count:].clone() if count < features.shape[2] else None
        return features[:, :, :count], count


class _ConvNeXt(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.depthwise_conv = nn.Conv2d(64, 64, 3, groups=64)
        self.pointwise_conv1 = nn.Conv2d(64, 192, 1)
        self.pointwise_conv2 = nn.Conv2d(192, 64, 1)


class _Frontend(nn.Module):
    """Four causal convolutions. Each stream retains only the required left edges."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3)
        self.conv2 = nn.Conv2d(16, 32, 3, stride=2)
        self.conv3 = nn.Conv2d(32, 64, 3, stride=2)
        self.convnext = _ConvNeXt()
        self.out = nn.Linear(64 * 15, 768)

    def forward(self, features: Tensor, count: int, state: EncoderStreamState | None) -> Tensor:
        caches: list[Tensor] = []

        def extend(x: Tensor, width: int) -> Tensor:
            if state is not None and state.frontend:
                x = torch.cat((state.frontend[len(caches)], x), dim=2)
            else:
                x = F.pad(x, (0, 0, width, 0))
            if state is not None:
                caches.append(x[:, :, count : count + width].clone())
            return x

        x = features.transpose(1, 2).unsqueeze(1)
        for index, conv in enumerate((self.conv1, self.conv2, self.conv3)):
            if index == 0:
                x = F.pad(extend(x, 2), (1, 1, 0, 0))
            else:
                x = extend(x, 1)
                if state is None:
                    x = F.pad(x, (0, 0, 0, 1))
                count = (count + 1) // 2
            x = F.silu(conv(x))
            x[:, :, count:] = 0
        block = self.convnext
        y = block.depthwise_conv(F.pad(extend(x, 2), (1, 1, 0, 0)))
        x = x + block.pointwise_conv2(F.silu(block.pointwise_conv1(y)))
        if state is not None:
            state.frontend = caches
        result: Tensor = self.out(x.transpose(1, 2).flatten(2))
        result[:, count:] = 0
        return result


class _Norm(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(dim))

    def forward(self, x: Tensor) -> Tensor:
        return x * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + 1e-6) * self.weight


class _Rotary(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.cos = nn.Parameter(torch.empty(1, 1, 10000, 16))
        self.sin = nn.Parameter(torch.empty(1, 1, 10000, 16))

    def forward(self, x: Tensor) -> Tensor:
        cos, sin = self.cos[:, :, : x.shape[2]], self.sin[:, :, : x.shape[2]]
        a, b = x.reshape(*x.shape[:-1], 16, 2).unbind(-1)
        return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)


@dataclass
class _Context:
    valid: Tensor
    allowed: Tensor
    past: int
    limit: int
    chunk: int


def _context(x: Tensor, count: int, stride: int, state: EncoderStreamState | None, offset: int) -> _Context:
    # Every non-final packet starts on a chunk boundary. Positions can be
    # relative to the retained history, including in the half-rate stack.
    positions = torch.arange(x.shape[1], device=x.device) * stride
    valid = positions < count
    if state is None:
        return _Context(valid, valid[None, None, :], 0, 0, 0)
    limit = 32 // stride
    previous = state.layers[offset].query
    past = 0 if previous is None else previous.shape[1]
    keys = torch.arange(-past, x.shape[1], device=x.device) * stride
    query = positions[:, None]
    allowed = (keys // state.chunk_size == query // state.chunk_size) | ((keys >= query - 32) & (keys <= query))
    return _Context(valid, (allowed & (keys < count))[None], past, limit, state.chunk_size // stride)


def _history(past: Tensor | None, x: Tensor) -> Tensor:
    return x if past is None else torch.cat((past, x), dim=1)


class _Attention(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.in_norm = _Norm(dim)
        self.qk_in_proj = nn.Linear(dim, 2 * heads * 32)
        self.vg_in_proj = nn.Linear(dim, 3 * heads * 32)
        self.out_proj = nn.Linear(heads * 32, dim)

    def forward(self, query: Tensor, value: Tensor, rope: _Rotary, ctx: _Context, cache: _LayerCache | None) -> Tensor:
        if cache is not None:
            query = _history(cache.query, query)
            value = _history(cache.value, value)
            cache.query = query[:, -ctx.limit :].clone()
            cache.value = value[:, -ctx.limit :].clone()
        q, k = (
            rope(z.unflatten(-1, (self.heads, 32)).transpose(1, 2))
            for z in self.qk_in_proj(self.in_norm(query)).chunk(2, -1)
        )
        v, gate_in, gate_out = self.vg_in_proj(value).chunk(3, -1)
        v = (v * gate_in.sigmoid()).unflatten(-1, (self.heads, 32)).transpose(1, 2)
        out = F.scaled_dot_product_attention(q[:, :, ctx.past :], k, v, attn_mask=ctx.allowed[:, None])
        result: Tensor = self.out_proj(out.transpose(1, 2).flatten(2) * gate_out[:, ctx.past :].sigmoid())
        return result


class _Convolution(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.in_proj = nn.Linear(dim, 2 * dim)
        self.depthwise_conv = nn.Conv1d(dim, dim, 5, groups=dim, padding=2)
        self.weighted_mean = nn.ParameterDict({"weights": nn.Parameter(torch.empty(dim))})
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, x: Tensor, ctx: _Context, cache: _LayerCache | None) -> Tensor:
        x, gate = self.in_proj(x).chunk(2, -1)
        x = x * ctx.valid[:, None]
        history = x if cache is None else _history(cache.mean, x)
        mean = (ctx.allowed.float() @ history) / ctx.allowed.sum(-1, keepdim=True).clamp_min(1)
        mean = mean * self.weighted_mean["weights"]
        y = x.transpose(1, 2)
        conv = self.depthwise_conv
        if cache is None:
            y = conv(y)
        else:
            cache.mean = history[:, -ctx.limit :].clone()
            joined = F.pad(y, (2, 0)) if cache.convolution is None else torch.cat((cache.convolution, y), -1)
            cache.convolution = joined[..., -2:].clone()
            # Past spans chunks; future taps stop at each chunk's right edge.
            padded = F.pad(y, (0, 2))
            y = F.conv1d(joined, conv.weight[..., :3], conv.bias, groups=y.shape[1])
            phase = torch.arange(y.shape[-1], device=y.device) % ctx.chunk
            for j in (1, 2):
                y = y + padded[..., j : j + y.shape[-1]] * conv.weight[:, :, 2 + j] * (phase + j < ctx.chunk)
        result: Tensor = self.out_proj(F.silu((y.transpose(1, 2) + mean) * gate.sigmoid()))
        return result


class _FeedForward(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.in_proj = nn.Linear(dim, dim * 4)
        self.out_proj = nn.Linear(dim * 4, dim)

    def forward(self, x: Tensor) -> Tensor:
        result: Tensor = self.out_proj(F.silu(self.in_proj(x)))
        return result


class _Layer(nn.Module):
    def __init__(self, dim: int, heads: int, convolution: bool) -> None:
        super().__init__()
        self.feed_forward1 = _FeedForward(dim)
        self.feed_forward2 = _FeedForward(dim) if convolution else None
        self.self_attn = _Attention(dim, heads)
        self.conv_module = _Convolution(dim) if convolution else None
        self.norm = _Norm(dim)

    def forward(self, x: Tensor, rope: _Rotary, ctx: _Context, cache: _LayerCache | None) -> Tensor:
        original = x
        x = x + self.feed_forward1(x)
        x = x + self.self_attn(original, x, rope, ctx, cache)
        if self.conv_module is not None:
            x = x + self.conv_module(x, ctx, cache)
        if self.feed_forward2 is not None:
            x = x + self.feed_forward2(x)
        result: Tensor = self.norm(original + 0.25 * (x - original))
        return result


class _RotaryBank(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.tables = nn.ModuleDict({"ed32_S10000_b10000": _Rotary()})


class _Stack(nn.Module):
    def __init__(self, stride: int, dim: int, heads: int, layers: int, rope_bank: _RotaryBank) -> None:
        super().__init__()
        self.stride = stride
        self.proj = nn.Linear(stride * 768, dim, bias=False)
        self.layers = nn.ModuleList(_Layer(dim, heads, stride == 1) for _ in range(layers))
        self.residual_scales = nn.Parameter(torch.empty(layers + 1))
        self.input_scale = nn.Parameter(torch.empty(1))
        self.rope_bank = rope_bank

    def forward(self, x: Tensor, ctx: _Context, caches: list[_LayerCache] | None) -> Tensor:
        original = x
        weight = self.proj.weight * (x.shape[-1] ** -0.5 / 0.3)
        x = F.linear(x, weight)
        bypass = self.residual_scales[0] * x
        x = self.input_scale * x
        rope = self.rope_bank.tables["ed32_S10000_b10000"]
        for i, layer in enumerate(self.layers):
            x = layer(x, rope, ctx, None if caches is None else caches[i])
            bypass = bypass + self.residual_scales[i + 1] * x
        return original + F.linear(bypass, weight.t())


class _Backbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.rope_bank = bank = _RotaryBank()
        self.stacks = (_Stack(1, 768, 12, 4, bank), _Stack(2, 1024, 16, 11, bank), _Stack(1, 768, 12, 4, bank))
        self.encoders = nn.ModuleList(self.stacks)
        self.out_norm = nn.ParameterDict({name: nn.Parameter(torch.empty(())) for name in ("scale", "eps")})


class ZapformerEncoder(nn.Module):
    """The three trained stacks share rotary tables, never audio or decoder state."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder_embed = _Frontend()
        self.encoder = _Backbone()

    def create_stream_state(self, chunk: int) -> EncoderStreamState:
        return EncoderStreamState(chunk, layers=[_LayerCache() for stack in self.encoder.stacks for _ in stack.layers])

    def forward(self, features: Tensor, state: EncoderStreamState | None = None, final: bool = False) -> Tensor:
        count = features.shape[-1]
        if state is not None:
            features, count = state.take_ready(features, final)
            if not count:
                return features.new_empty(1, 768, 0)
        x = self.encoder_embed(features, count, state)
        count = (count + 3) // 4
        if x.shape[1] % 2:
            x = F.pad(x, (0, 0, 0, 1))
        offset = 0
        contexts: dict[int, _Context] = {}
        for stack in self.encoder.stacks:
            stride = stack.stride
            if stride > 1:
                x[:, count:] = 0
                x = x.reshape(1, -1, stride * 768)
            if stride not in contexts:
                contexts[stride] = _context(x, count, stride, state, offset)
            caches = None if state is None else state.layers[offset : offset + len(stack.layers)]
            x = stack(x, contexts[stride], caches).reshape(1, -1, 768)
            offset += len(stack.layers)
        x = x[:, :count]
        norm = self.encoder.out_norm
        square = (x * x).mean(dim=-1, keepdim=True) + norm["eps"] * norm["eps"]
        result: Tensor = (x * (norm["scale"] / square.sqrt())).transpose(1, 2)
        return result
