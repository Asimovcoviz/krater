"""Build the Mistral 5 Nano drafter file Krater uses: PACK.basalt.mtp, from the pack and an EAGLE-3 fine-tune of its MTP block.

    python krater/mistral_drafter.py PACK.basalt OUT.mtp WEIGHTS.safetensors [BLEND]

The pack's own MTP block and the fine-tune (andginja/Mistral-5-Nano-95B-A7B-EAGLE3-3Tap) are blended, old + BLEND * (new - old),
0.5 by default, and written in the pack's tensor formats, together with the fine-tune's extra "fuse" matrix. The engine reads
the file when it lies beside the pack as PACK.basalt.mtp; without it the pack's own MTP block drafts, which is slower.
File: 8 bytes of header length, a JSON header {name: [offset, bytes]}, then the data, everything aligned to 4096 bytes.
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
for folder in ("tools", "tools/convert"):
    sys.path.insert(0, str(REPO / folder))
import checkpoint  # noqa: E402
import checkpoint_qwen35  # noqa: E402
from model_file import ModelFile  # noqa: E402

LAYER = "mtp_layers.0."
ATT = LAYER + "attention."
NAMES = {   # the pack's tensor (without "mtp.") -> the fine-tune's (without ".weight")
    "enorm": "mtp_norm_e", "hnorm": "mtp_norm_h", "norm": "mtp_norm", "eh_proj": "mtp_linear",
    "attn_norm": LAYER + "attention_norm", "attn_qkv": (ATT + "wq", ATT + "wk", ATT + "wv"), "attn_out": ATT + "wo",
    "ffn_norm": LAYER + "ffn_norm", "moe_norm": LAYER + "shortcut_moe_pre_norm", "moe_router": LAYER + "gate",
    "moe_lat_down": LAYER + "routed_expert_down_proj", "moe_lat_norm": LAYER + "routed_expert_norm",
    "moe_lat_up": LAYER + "routed_expert_up_proj",
    "shexp_up": LAYER + "shared_experts.w1", "shexp_down": LAYER + "shared_experts.w2",
}


def from_bf16(raw: bytes) -> np.ndarray:
    return (np.frombuffer(raw, "<u2").astype(np.uint32) << 16).view("<f4")


def to_bf16(x: np.ndarray) -> bytes:
    u = np.ascontiguousarray(x, "<f4").view("<u4")
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype("<u2").tobytes()


def pack_values(tensor: dict, raw: bytes) -> np.ndarray:
    shape = list(reversed(tensor["shape"]))
    if tensor["type"] == "F32":
        return np.frombuffer(raw, "<f4").reshape(shape)
    if tensor["type"] == "BF16":
        return from_bf16(raw).reshape(shape)
    rows, cols = shape   # MXFP8: blocks of 128 values, four E8M0 scales then 128 E4M3 codes
    blocks = np.frombuffer(raw, np.uint8).reshape(rows, cols // 128, 132)
    scales = np.ldexp(1.0, blocks[:, :, :4].astype(int) - 127)
    values = checkpoint_qwen35.E4M3[blocks[:, :, 4:]].reshape(rows, cols // 128, 4, 32)
    return (values * scales[..., None]).reshape(rows, cols).astype("f4")


def build(pack: Path, out: Path, weights: Path, blend: float = 0.5) -> Path:
    mf = ModelFile(str(pack))
    tensors = json.loads(mf.read("meta"))["tensors"]
    section = mf.section("gguf")
    base = section[0] if isinstance(section, (tuple, list)) else section["offset"] if isinstance(section, dict) else section.offset
    data = weights.read_bytes()
    size = struct.unpack("<Q", data[:8])[0]
    header = json.loads(data[8:8 + size])

    def tuned(name: str) -> np.ndarray:
        t = header[name + ".weight"]
        if t["dtype"] != "BF16":
            raise ValueError(f"{name} is {t['dtype']}, expected BF16")
        a, b = t["data_offsets"]
        return from_bf16(data[8 + size + a:8 + size + b]).reshape(t["shape"])

    index, chunks, at = {}, [], 0

    def add(name: str, raw: bytes) -> None:
        nonlocal at
        padding = -len(raw) % 4096
        index[name] = [at, len(raw)]
        chunks.extend((raw, bytes(padding)))
        at += len(raw) + padding

    with open(pack, "rb") as f:
        for name, source in NAMES.items():
            t = tensors["mtp." + name]
            f.seek(base + t["offset"])
            old = pack_values(t, f.read(t["bytes"]))
            new = np.concatenate([tuned(s) for s in source]) if isinstance(source, tuple) else tuned(source)
            if old.shape != new.shape:
                raise ValueError(f"{name}: shape {new.shape}, the pack has {old.shape}")
            cosine = float((old * new).sum() / np.sqrt((old * old).sum() * (new * new).sum()))
            if cosine < 0.98:   # a fine-tune stays close to its base: anything else is a wrong file or a wrong mapping
                raise ValueError(f"{name}: the fine-tune does not belong to this pack (cosine {cosine:.3f})")
            x = (old + blend * (new - old)).astype("<f4")
            raw = x.tobytes() if t["type"] == "F32" else to_bf16(x) if t["type"] == "BF16" else checkpoint.mxfp8_matrix(x)
            if len(raw) != t["bytes"]:
                raise ValueError(f"{name}: {len(raw)} bytes, the pack has {t['bytes']}")
            add("mtp." + name, raw)
    add("mtp.fuse", checkpoint.mxfp8_matrix((blend * tuned("mtp_fc_3tap")).astype("<f4")))
    head = json.dumps(index).encode()
    head += b" " * (-(8 + len(head)) % 4096)
    with open(out, "wb") as f:
        f.write(struct.pack("<Q", len(head)) + head)
        for chunk in chunks:
            f.write(chunk)
    return out


if __name__ == "__main__":
    if len(sys.argv) not in (4, 5):
        sys.exit(__doc__)
    print(build(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), float(sys.argv[4]) if len(sys.argv) == 5 else 0.5))
