#!/usr/bin/env python3
"""
Remote GGUF v3 Header & Tensor Map Inspector via HTTP Range requests.
Reads ONLY the first few megabytes of a multi-GB GGUF file on Hugging Face
to dump exact architecture KV metadata, tensor shapes, ggml_types, and byte offsets.
"""
import io
import json
import struct
import sys
import urllib.request

GGML_TYPES = {
    0: ("F32", 4, 1),
    1: ("F16", 2, 1),
    2: ("Q4_0", 18, 32),
    3: ("Q4_1", 20, 32),
    6: ("Q5_0", 22, 32),
    7: ("Q5_1", 24, 32),
    8: ("Q8_0", 34, 32),
    9: ("Q8_1", 36, 32),
    10: ("Q2_K", 84, 256),
    11: ("Q3_K", 110, 256),
    12: ("Q4_K", 144, 256),
    13: ("Q5_K", 176, 256),
    14: ("Q6_K", 210, 256),
    15: ("Q8_K", 292, 256),
    16: ("IQ2_XXS", 66, 256),
    17: ("IQ2_XS", 74, 256),
    18: ("IQ3_XXS", 98, 256),
    19: ("IQ1_S", 50, 256),
    20: ("IQ4_NL", 18, 32),
    21: ("IQ3_S", 110, 256),
    22: ("IQ2_S", 82, 256),
    23: ("IQ4_XS", 136, 256),
    24: ("I8", 1, 1),
    25: ("I16", 2, 1),
    26: ("I32", 4, 1),
    27: ("I64", 8, 1),
    28: ("F64", 8, 1),
    29: ("IQ1_M", 56, 256),
    30: ("BF16", 2, 1),
    34: ("TQ1_0", 54, 256),
    35: ("TQ2_0", 66, 256),
}


def fetch_range(url: str, max_bytes: int = 8 * 1024 * 1024) -> bytes:
    req = urllib.request.Request(
        url,
        headers={
            "Range": f"bytes=0-{max_bytes - 1}",
            "User-Agent": "qwen4-gguf-inspector/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read()


class BufReader:
    def __init__(self, data: bytes):
        self.buf = io.BytesIO(data)

    def read_exact(self, n: int) -> bytes:
        b = self.buf.read(n)
        if len(b) != n:
            raise EOFError(f"Buffer truncated while reading {n} bytes at pos {self.buf.tell()}")
        return b

    def u32(self) -> int:
        return struct.unpack("<I", self.read_exact(4))[0]

    def i32(self) -> int:
        return struct.unpack("<i", self.read_exact(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.read_exact(8))[0]

    def i64(self) -> int:
        return struct.unpack("<q", self.read_exact(8))[0]

    def f32(self) -> float:
        return struct.unpack("<f", self.read_exact(4))[0]

    def f64(self) -> float:
        return struct.unpack("<d", self.read_exact(8))[0]

    def u8(self) -> int:
        return struct.unpack("<B", self.read_exact(1))[0]

    def i8(self) -> int:
        return struct.unpack("<b", self.read_exact(1))[0]

    def u16(self) -> int:
        return struct.unpack("<H", self.read_exact(2))[0]

    def i16(self) -> int:
        return struct.unpack("<h", self.read_exact(2))[0]

    def string(self) -> str:
        n = self.u64()
        return self.read_exact(n).decode("utf-8", errors="replace")

    def val(self, vtype: int, skip_large_arrays: bool = True):
        if vtype == 0:
            return self.u8()
        if vtype == 1:
            return self.i8()
        if vtype == 2:
            return self.u16()
        if vtype == 3:
            return self.i16()
        if vtype == 4:
            return self.u32()
        if vtype == 5:
            return self.i32()
        if vtype == 6:
            return self.f32()
        if vtype == 7:
            return bool(self.u8())
        if vtype == 8:
            return self.string()
        if vtype == 9:
            atype = self.u32()
            alen = self.u64()
            if skip_large_arrays and alen > 64:
                for _ in range(alen):
                    self.val(atype, skip_large_arrays)
                return f"<array type={atype} len={alen}>"
            return [self.val(atype, skip_large_arrays) for _ in range(alen)]
        if vtype == 10:
            return self.u64()
        if vtype == 11:
            return self.i64()
        if vtype == 12:
            return self.f64()
        raise ValueError(f"Unknown GGUF value type: {vtype}")


def parse_gguf_header(url: str, range_mb: int = 16):
    raw = fetch_range(url, range_mb * 1024 * 1024)
    r = BufReader(raw)
    magic = r.read_exact(4)
    if magic != b"GGUF":
        raise ValueError(f"Not a GGUF file: magic={magic!r}")
    version = r.u32()
    n_tensors = r.u64()
    n_kv = r.u64()
    kv = {}
    for _ in range(n_kv):
        k = r.string()
        vt = r.u32()
        kv[k] = r.val(vt)
    tensors = []
    for _ in range(n_tensors):
        name = r.string()
        n_dims = r.u32()
        dims = [r.u64() for _ in range(n_dims)]
        ttype = r.u32()
        offset = r.u64()
        tname, block_bytes, block_elems = GGML_TYPES.get(ttype, (f"TYPE_{ttype}", 0, 1))
        n_elems = 1
        for d in dims:
            n_elems *= d
        n_bytes = (n_elems // block_elems) * block_bytes if block_bytes else 0
        tensors.append({
            "name": name,
            "dims": dims,
            "type_id": ttype,
            "type": tname,
            "n_elems": n_elems,
            "bytes": n_bytes,
            "offset": offset,
        })
    header_end = r.buf.tell()
    alignment = kv.get("general.alignment", 32)
    data_start = ((header_end + alignment - 1) // alignment) * alignment
    return {
        "version": version,
        "n_tensors": n_tensors,
        "n_kv": n_kv,
        "header_bytes": header_end,
        "data_start": data_start,
        "kv": kv,
        "tensors": tensors,
    }


def summarize(label: str, url: str, range_mb: int = 16):
    print(f"================ {label} ================")
    info = parse_gguf_header(url, range_mb=range_mb)
    print(f"GGUF v{info['version']} | tensors={info['n_tensors']} | kv={info['n_kv']} | data_start={info['data_start']} bytes")
    print("Key Metadata:")
    for k, v in sorted(info["kv"].items()):
        if not k.startswith("tokenizer.ggml.") or k in ("tokenizer.ggml.model", "tokenizer.ggml.pre"):
            print(f"  {k}: {v}")
    by_type = {}
    routed_bytes = 0
    core_bytes = 0
    emb_bytes = 0
    mtp_bytes = 0
    for t in info["tensors"]:
        by_type[t["type"]] = by_type.get(t["type"], 0) + t["bytes"]
        nm = t["name"]
        if "ffn_gate_exps" in nm or "ffn_up_exps" in nm or "ffn_down_exps" in nm or "experts" in nm:
            if nm.startswith("mtp") or "blk.40." in nm:
                mtp_bytes += t["bytes"]
            else:
                routed_bytes += t["bytes"]
        elif nm == "token_embd.weight":
            emb_bytes += t["bytes"]
        elif nm.startswith("mtp") or "blk.40." in nm:
            mtp_bytes += t["bytes"]
        else:
            core_bytes += t["bytes"]
    print("Bytes by ggml_type:")
    for tp, b in sorted(by_type.items(), key=lambda x: -x[1]):
        print(f"  {tp:10s}: {b / (1024**3):7.3f} GiB ({b:,} B)")
    print(
        f"Category split: token_embd={emb_bytes/(1024**3):.3f} GiB | "
        f"core_non_routed={core_bytes/(1024**3):.3f} GiB | "
        f"routed_experts={routed_bytes/(1024**3):.3f} GiB | "
        f"mtp={mtp_bytes/(1024**3):.3f} GiB"
    )
    print("Sample Tensors (first 30 & last 15):")
    sample = info["tensors"][:30] + (info["tensors"][-15:] if len(info["tensors"]) > 30 else [])
    for t in sample:
        per_exp = ""
        if len(t["dims"]) == 3 and t["dims"][2] == 256:
            per_exp = f"  [per-expert = {t['bytes']//256/1024:.1f} KiB]"
        print(f"  {t['name']:48s} dims={str(t['dims']):22s} {t['type']:8s} {t['bytes']/(1024**2):8.2f} MiB{per_exp}")
    return info


if __name__ == "__main__":
    targets = [
        (
            "GSQ-RCO-IQ3_XXS (Backbone + Experts)",
            "https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
            16,
        ),
        (
            "Strata PLE-Q4 (Layer-2 20.5B N-gram)",
            "https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata/resolve/main/Qwen4-35B-A3B-PLE-Q4.gguf",
            4,
        ),
        (
            "Unsloth UD-IQ3_XXS File 2 (PLE N-gram check)",
            "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf",
            4,
        ),
        (
            "DFlash2 Draft (Q4_K_M, 225MB)",
            "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf",
            12,
        ),
        (
            "Updated Official MTP (Q4_K)",
            "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf",
            12,
        ),
    ]
    out_summary = {}
    for label, url, mb in targets:
        info = summarize(label, url, mb)
        out_summary[label] = {
            "n_tensors": info["n_tensors"],
            "data_start": info["data_start"],
            "kv": info["kv"],
            "tensors": info["tensors"],
        }
    with open("specs/gguf_remote_headers.json", "w") as f:
        json.dump(out_summary, f, indent=2)
    print("\nSaved full GGUF tensor maps to specs/gguf_remote_headers.json")
