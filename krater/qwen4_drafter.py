"""Merge the Qwen4 DFlash 2 drafter Krater uses: a weighted average of three public fine-tunes of the same drafter.

    python krater/qwen4_drafter.py OUT_DIR DIR:WEIGHT DIR:WEIGHT ...

Every DIR holds config.json and model.safetensors (BF16). The first DIR gives the layout, config.json and LICENSE of the
result. The average is formed in float64 and rounded to BF16, ties to even, so the result is the same bytes on every PC.
models.py calls merge() with the three drafters and weights of the benchmarks.
"""
import json
import shutil
import struct
import sys
from pathlib import Path

import numpy as np


class Tensors:
    def __init__(self, folder: Path):
        self.path = folder / "model.safetensors"
        with open(self.path, "rb") as f:
            size = struct.unpack("<Q", f.read(8))[0]
            self.header = json.loads(f.read(size))
        self.start = 8 + size
        self.header.pop("__metadata__", None)

    def read(self, name: str) -> np.ndarray:
        """The tensor's values, flat, as float32."""
        t = self.header[name]
        if t["dtype"] != "BF16":
            raise ValueError(f"{self.path}: {name} is {t['dtype']}, expected BF16")
        a, b = t["data_offsets"]
        raw = np.fromfile(self.path, "<u2", (b - a) // 2, offset=self.start + a)
        return (raw.astype("<u4") << 16).view("<f4")


def to_bf16(x: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(x, "<f4").view("<u4")
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype("<u2")


def merge(out: Path, parts: list[tuple[Path, float]]) -> Path:
    if abs(sum(w for _, w in parts) - 1.0) > 1e-9:
        raise ValueError("the weights must add up to 1")
    files = [(Tensors(folder), weight) for folder, weight in parts]
    first = files[0][0]
    for other, _ in files[1:]:
        shapes = {k: v["shape"] for k, v in other.header.items()}
        if shapes != {k: v["shape"] for k, v in first.header.items()}:
            raise ValueError(f"{other.path} has other tensors than {first.path}")
    out.mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "LICENSE"):
        if (parts[0][0] / name).exists():
            shutil.copyfile(parts[0][0] / name, out / name)
    target = out / "model.safetensors"
    with open(first.path, "rb") as src, open(target, "wb") as dst:
        dst.write(src.read(first.start))
        for name in sorted(first.header, key=lambda k: first.header[k]["data_offsets"][0]):
            total = sum(weight * f.read(name).astype("f8") for f, weight in files)
            dst.seek(first.start + first.header[name]["data_offsets"][0])
            to_bf16(total).tofile(dst)
    return target


if __name__ == "__main__":
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    pairs = [a.rsplit(":", 1) for a in sys.argv[2:]]
    print(merge(Path(sys.argv[1]), [(Path(d), float(w)) for d, w in pairs]))
