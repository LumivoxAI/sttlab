"""Provision the pinned dynamic FP32 bundle in an isolated export environment."""

import sys
import hashlib
from pathlib import Path

root = Path(sys.argv[1]).resolve(strict=True)
for name, digest in {
    "v4_rnnt.ckpt": "3b44d3f09af3619e5a36efa86debc2807158e077457d41f683b9155ca7bd5f19",
    "v4_rnnt_raw_tokenizer.model": "dcbe2598d1b374065091832970593a06065d498a43fbb1787de73e180d0556bc",
    "v4_rnnt_e2e_tokenizer.model": "f547bcb38e071694ef1ddb25d9d40c86b4ab88cd0b16ab9fd52f27dd52c48e39",
}.items():
    with (root / name).open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != digest:
            raise ValueError(f"wrong SHA-256: {name}")


def export() -> None:
    import torch
    import gigaam
    from gigaam.streaming import GigaAMStreaming

    torch.set_num_threads(4)
    directory = root / "onnx"
    directory.mkdir()
    model = gigaam.load_model("v4_rnnt", download_root=str(root), device="cpu", fp16_encoder=False)
    GigaAMStreaming(model, 160).to_onnx(str(directory), dynamic_context=True)


export()
