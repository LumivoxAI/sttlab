"""Per-run dynamic encoder bindings for GigaAM v4 (see LICENSE-GigaAM)."""

from __future__ import annotations

import numpy as np
import onnxruntime as ort


class CachedGraph:
    """Share immutable zero inputs; each invocation returns replacement cache tensors."""

    def __init__(self, session: ort.InferenceSession, device: str, *, cache_start: int) -> None:
        self.session = session
        self.device = device
        self.inputs = session.get_inputs()[cache_start:]
        self.outputs = [node.name for node in session.get_outputs()]
        zeros: dict[tuple[int, ...], ort.OrtValue] = {}
        self.initial: list[ort.OrtValue] = []
        for node in self.inputs:
            shape = tuple(node.shape)
            if shape not in zeros:
                zeros[shape] = ort.OrtValue.ortvalue_from_numpy(np.zeros(shape, np.float32), device)
            self.initial.append(zeros[shape])

    def run(self, binding: ort.IOBinding, caches: list[ort.OrtValue]) -> list[ort.OrtValue]:
        for node, cache in zip(self.inputs, caches, strict=True):
            binding.bind_ortvalue_input(node.name, cache)
        for name in self.outputs:
            # Keep frontend activations and all recurrent tensors on the encoder device.
            binding.bind_output(name, "cpu" if name in ("encoded", "encoded_lengths") else self.device)
        self.session.run_with_iobinding(binding)
        result: list[ort.OrtValue] = binding.get_outputs()
        return result


class EncoderStreamState:
    def __init__(self, frontend: CachedGraph, step: CachedGraph, context: int) -> None:
        self.frontend = frontend
        self.step = step
        self.front = frontend.initial
        self.caches = step.initial
        self.context = np.array([context], np.int64)
        self.position = self.valid = ort.OrtValue.ortvalue_from_numpy(np.zeros(1, np.int64))

    def encode(self, features: np.ndarray) -> np.ndarray:
        count = features.shape[-1]
        padding = -count % (4 * int(self.context[0]))
        if padding:
            features = np.pad(features, ((0, 0), (0, 0), (0, padding)))
        front = self.frontend.session.io_binding()
        front.bind_cpu_input("features", np.ascontiguousarray(features))
        front.bind_cpu_input("feature_lengths", np.array([count], np.int64))
        pre, length, *self.front = self.frontend.run(front, self.front)
        step = self.step.session.io_binding()
        step.bind_ortvalue_input("features", pre)
        step.bind_ortvalue_input("feature_lengths", length)
        step.bind_cpu_input("context_frames", self.context)
        step.bind_ortvalue_input("position", self.position)
        step.bind_ortvalue_input("cache_valid", self.valid)
        encoded, size, self.position, self.valid, *self.caches = self.step.run(step, self.caches)
        return encoded.numpy()[:, :, : int(size.numpy()[0])]
