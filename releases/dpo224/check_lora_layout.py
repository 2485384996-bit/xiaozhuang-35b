"""Compare the released DPO224 adapters. Requires Python 3.10+ and NumPy.

This compares the representation of the low-rank factors, not model outputs.
No network, base model, GPU, inference or filesystem writes are needed.
"""
import struct, json, argparse, math, re, hashlib
from pathlib import Path
from collections import Counter
import numpy as np

def check(ok, msg):
    if not ok:
        raise ValueError(msg)

def identity(file, size, digest):
    check(file.stat().st_size == size, "Unexpected file size")
    h = hashlib.sha256()
    with file.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    check(h.hexdigest() == digest, "Not the released file")

def header(f):
    def num(fmt):
        return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]
    def string():
        n = num("Q")
        check(n <= 4096, "bad string")
        return f.read(n).decode()
    check(f.read(4) == b"GGUF" and num("I") == 3, "expected GGUF v3")
    nt, nk = num("Q"), num("Q")
    check((nt, nk) == (260, 6), "expected DPO224 adapter")
    meta = {}
    for _ in range(nk):
        name, kind = string(), num("I")
        check(kind in (4, 5, 6, 8), "metadata")
        meta[name] = string() if kind == 8 else num({4: "I", 5: "i", 6: "f"}[kind])
    for name, value in {"general.architecture":"qwen35moe", "general.type":"adapter",
                        "adapter.type":"lora", "adapter.lora.alpha":128.0}.items():
        check(meta.get(name) == value, name)
    entries = {}
    for _ in range(nt):
        name = string()
        check(name not in entries and num("I") == 2, name)
        w, h, t, off = num("Q"), num("Q"), num("I"), num("Q")
        check(64 in [w, h] and w*h <= 64*8192 and t == 1, name)
        entries[name] = ((h, w), off)
    return (f.tell() + 31) // 32 * 32, entries

def gguf_name(key):
    parts = re.fullmatch(r"base_model\.model\.model\.layers\.(\d+)\.(.+)\.lora_([AB])\.weight", key)
    check(parts is not None, "Unexpected PEFT key")
    layer, module, side = parts.groups()
    stem = {"linear_attn.in_proj_qkv":"attn_qkv", "linear_attn.in_proj_z":"attn_gate",
            "linear_attn.out_proj":"ssm_out", "self_attn.q_proj":"attn_q",
            "self_attn.k_proj":"attn_k", "self_attn.v_proj":"attn_v", "self_attn.o_proj":"attn_output"}[module]
    return f"blk.{layer}.{stem}.weight.lora_{side.lower()}"

def value_heads(name, rounded):
    # On each linear-attention layer, pack the 32 heads as even IDs, then odd.
    # Only the V slice of QKV changes. The output projection consumes this order.
    if name.endswith(".attn_qkv.weight.lora_b"):
        view = rounded[4096:, :]
    elif name.endswith(".attn_gate.weight.lora_b"):
        view = rounded
    elif name.endswith(".ssm_out.weight.lora_a"):
        view = rounded.T
    else:
        return False
    check(view.shape == (4096, 64), "unexpected value projection")
    view[:] = view.reshape(16, 2, 128, 64).transpose(1, 0, 2, 3).reshape(4096, 64).copy()
    return True

def compare(peft, gguf):
    identity(peft, 228101568, "d57891916043d7d811677c4216d742b8b7193e2efabe5794ae60f7072fa5b954")
    identity(gguf, 114050752, "1e70faf5ab884671038d5e0e2042f58dc6a988cae62f5ecacd24b1d9d660efbd")
    counts = Counter()
    max_abs, squared_error, squared_norm = 0.0, 0.0, 0.0
    with peft.open("rb") as a, gguf.open("rb") as b:
        length = struct.unpack("<Q", a.read(8))[0]
        check(length == 36280, "Unexpected header")
        rows = json.loads(a.read(length))
        rows.pop("__metadata__", None)
        start, entries = header(b)
        check(len(rows) == len(entries) == 260 and set(map(gguf_name, rows)) == set(entries), "tensor set")
        for key, row in rows.items():
            name = gguf_name(key)
            shape, offset = entries[name]
            check(row["dtype"] == "F32" and tuple(row["shape"]) == shape, name)
            x, y = row["data_offsets"]
            check(y-x == math.prod(shape) * 4, name)
            a.seek(8 + length + x)
            b.seek(start + offset)
            peft_view = np.frombuffer(a.read(y-x), dtype="<f4").reshape(shape)
            gguf_view = np.frombuffer(b.read((y-x)//2), dtype="<f2").reshape(shape)
            check(np.isfinite(peft_view).all() and np.isfinite(gguf_view).all(), "nonfinite value")
            rounded = peft_view.astype("<f2")
            delta = rounded.astype(np.float64) - peft_view
            max_abs = max(max_abs, float(np.max(np.abs(delta))))
            squared_error += float(np.sum(delta ** 2))
            squared_norm += float(np.sum(peft_view.astype(np.float64) ** 2))
            kind = "heads_reordered" if value_heads(name, rounded) else "direct"
            check(rounded.tobytes() == gguf_view.tobytes(), "FP16 data mismatch: " + name)
            counts[kind] += 1
            counts["elements"] += peft_view.size
    check(counts == {"direct":170, "heads_reordered":90, "elements":57016320}, "factor counts")
    result = dict(counts, factors=260, mismatches=0, max_abs_rounding_error=max_abs,
                  rounding_rmse=math.sqrt(squared_error / counts["elements"]),
                  relative_l2_error=math.sqrt(squared_error / squared_norm))
    print(json.dumps(result, indent=2))
    return result

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("peft", type=Path)
    p.add_argument("gguf", type=Path)
    args = p.parse_args()
    compare(args.peft, args.gguf)
