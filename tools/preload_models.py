#!/usr/bin/env python3
"""
Direct-to-disk multi-connection HTTP Range downloader for Qwen4-35B-A3B preload.
- Zero duplicate cache in ~/.cache/huggingface/hub (saves >25 GiB SSD space).
- Resumable across restarts via .part + .state.json sidecar files.
- Optional SHA-256 verification on completion.
"""
import hashlib
import json
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path

CHUNK_READ = 2 * 1024 * 1024  # 2 MiB socket buffer per worker
NUM_WORKERS = 8

FAST_ASSETS = [
    {
        "name": "Qwen4 Tiktoken Model",
        "url": "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main/tiktoken.model",
        "dest": "models/tokenizer/tiktoken.model",
        "sha256": None,
        "workers": 1,
    },
    {
        "name": "Qwen4 Encoding Script",
        "url": "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main/encoding_qwen4.py",
        "dest": "models/tokenizer/encoding_qwen4.py",
        "sha256": None,
        "workers": 1,
    },
    {
        "name": "Qwen4 Tokenization Script",
        "url": "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main/tokenization_qwen4.py",
        "dest": "models/tokenizer/tokenization_qwen4.py",
        "sha256": None,
        "workers": 1,
    },
    {
        "name": "Tokenizer Config",
        "url": "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main/tokenizer_config.json",
        "dest": "models/tokenizer/tokenizer_config.json",
        "sha256": None,
        "workers": 1,
    },
    {
        "name": "Compat Tokenizer JSON (Rust tokenizers)",
        "url": "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main/tokenizer-compat/tokenizer.json",
        "dest": "models/tokenizer/tokenizer.json",
        "sha256": None,
        "workers": 1,
    },
    {
        "name": "Compat Chat Template Jinja",
        "url": "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main/tokenizer-compat/chat_template.jinja",
        "dest": "models/tokenizer/chat_template.jinja",
        "sha256": None,
        "workers": 1,
    },
    {
        "name": "DFlash2 Parallel Dense Drafter (Q4_K_M, ~220 MiB)",
        "url": "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf",
        "dest": "models/dflash-Qwen4-35B-A3B-Q4_K_M.gguf",
        "sha256": None,
        "workers": 8,
    },
]

HEAVY_ASSETS = [
    {
        "name": "GSQ-RCO-IQ3_XXS Backbone + 10,240 Experts + Updated Dec-7 MTP (Shard 1/2, 14.47 GiB)",
        "url": "https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
        "dest": "models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
        "sha256": "6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033",
        "workers": 8,
    },
    {
        "name": "Layer-2 20.5B PLE N-gram Table (IQ4_NL Shard 2/2, 10.73 GiB)",
        "url": "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf",
        "dest": "models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf",
        "sha256": None,
        "workers": 8,
    },
]

ASSETS = FAST_ASSETS + HEAVY_ASSETS


def resolve_url_and_size(url: str):
    req = urllib.request.Request(
        url,
        headers={"Range": "bytes=0-0", "User-Agent": "qwen4-preloader/1.0"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        final_url = resp.geturl()
        cr = resp.headers.get("Content-Range", "")
        if "/" in cr:
            total = int(cr.split("/")[-1])
            accept_ranges = True
        else:
            data = resp.read()
            cl = resp.headers.get("Content-Length")
            total = int(cl) if cl else len(data)
            accept_ranges = False
    return final_url, total, accept_ranges


def verify_sha256(path: Path, expected: str) -> bool:
    print(f"  [sha256] Verifying {path.name} ...", flush=True)
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    got = h.hexdigest()
    ok = got.lower() == expected.lower()
    print(f"  [sha256] {'OK' if ok else 'MISMATCH'} ({got})", flush=True)
    return ok


def download_asset(asset: dict):
    dest = Path(asset["dest"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    state_file = dest.with_suffix(dest.suffix + ".state.json")

    print(f"\n>>> Starting: {asset['name']} -> {dest}", flush=True)
    final_url, total_size, accept_ranges = resolve_url_and_size(asset["url"])
    print(f"    Size: {total_size / (1024**3):.3f} GiB ({total_size:,} bytes)", flush=True)

    if dest.exists() and dest.stat().st_size == total_size:
        print(f"    Already downloaded ({dest}). Skipping.", flush=True)
        return

    n_workers = asset["workers"] if accept_ranges and total_size > 16 * 1024 * 1024 else 1

    if n_workers == 1:
        req = urllib.request.Request(final_url, headers={"User-Agent": "qwen4-preloader/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp, open(part, "wb") as out:
            while True:
                buf = resp.read(CHUNK_READ)
                if not buf:
                    break
                out.write(buf)
        part.replace(dest)
        print(f"    Completed {dest.name}!", flush=True)
        return

    # Load or initialize segment progress for clean resume
    seg_size = (total_size + n_workers - 1) // n_workers
    segments = []
    for i in range(n_workers):
        start = i * seg_size
        end = min(total_size, (i + 1) * seg_size) - 1
        if start <= end:
            segments.append({"start": start, "pos": start, "end": end})

    if part.exists() and state_file.exists():
        try:
            saved = json.loads(state_file.read_text())
            if saved.get("total_size") == total_size and len(saved.get("segments", [])) == len(segments):
                segments = saved["segments"]
                resumed_bytes = sum(s["pos"] - s["start"] for s in segments)
                print(f"    Resuming from {resumed_bytes / (1024**3):.3f} GiB...", flush=True)
        except Exception:
            pass
    else:
        with open(part, "wb") as f:
            f.truncate(total_size)

    fd = os.open(part, os.O_RDWR)
    lock = threading.Lock()
    errors = []
    stop_event = threading.Event()

    def save_state():
        tmp_st = state_file.with_suffix(".tmp")
        tmp_st.write_text(json.dumps({"total_size": total_size, "segments": segments}))
        tmp_st.replace(state_file)

    def worker(seg_idx: int):
        seg = segments[seg_idx]
        retries = 0
        while seg["pos"] <= seg["end"] and not stop_event.is_set():
            try:
                req = urllib.request.Request(
                    final_url,
                    headers={
                        "Range": f"bytes={seg['pos']}-{seg['end']}",
                        "User-Agent": "qwen4-preloader/1.0",
                    },
                )
                with urllib.request.urlopen(req, timeout=45) as resp:
                    while seg["pos"] <= seg["end"] and not stop_event.is_set():
                        need = min(CHUNK_READ, seg["end"] - seg["pos"] + 1)
                        chunk = resp.read(need)
                        if not chunk:
                            break
                        written = os.pwrite(fd, chunk, seg["pos"])
                        with lock:
                            seg["pos"] += written
                retries = 0
            except Exception as e:
                retries += 1
                if retries > 8:
                    with lock:
                        errors.append(f"Worker {seg_idx} failed: {e}")
                    stop_event.set()
                    return
                time.sleep(min(2.0 * retries, 10.0))

    t0 = time.time()
    with lock:
        initial_done = sum(s["pos"] - s["start"] for s in segments)
    last_bytes = initial_done
    last_t = t0

    threads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(len(segments))]
    for t in threads:
        t.start()

    try:
        while any(t.is_alive() for t in threads):
            time.sleep(5.0)
            now = time.time()
            with lock:
                done = sum(s["pos"] - s["start"] for s in segments)
                save_state()
            dt = max(now - last_t, 1e-3)
            inst_mbps = (done - last_bytes) / (1024 * 1024) / dt
            avg_mbps = max((done - initial_done) / (1024 * 1024) / max(now - t0, 1e-3), 1e-3)
            rem_s = (total_size - done) / (avg_mbps * 1024 * 1024)
            pct = 100.0 * done / total_size
            print(
                f"    [{dest.name[:34]:34s}] {done/(1024**3):6.2f}/{total_size/(1024**3):6.2f} GiB "
                f"({pct:5.1f}%) | {inst_mbps:6.1f} MiB/s | ETA {int(rem_s//60):02d}m{int(rem_s%60):02d}s",
                flush=True,
            )
            last_bytes = done
            last_t = now
    finally:
        for t in threads:
            t.join()
        os.fsync(fd)
        os.close(fd)

    if errors:
        raise RuntimeError("; ".join(errors))

    part.replace(dest)
    if state_file.exists():
        state_file.unlink()

    if asset.get("sha256"):
        if not verify_sha256(dest, asset["sha256"]):
            raise RuntimeError(f"SHA-256 verification failed for {dest}")

    elapsed = time.time() - t0
    print(
        f"    Completed {dest.name} in {elapsed:.1f}s "
        f"({(total_size - initial_done)/(1024*1024)/max(elapsed,0.1):.1f} MiB/s avg)!",
        flush=True,
    )


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    selected = FAST_ASSETS if stage == "fast" else (HEAVY_ASSETS if stage == "heavy" else ASSETS)
    t_all = time.time()
    print(f"=== Qwen4-35B-A3B Direct Zero-Duplicate Preloader (stage={stage}) ===", flush=True)
    for asset in selected:
        download_asset(asset)
    if stage in ("heavy", "all"):
        ple_link = Path("models/Qwen4-35B-A3B-PLE-IQ4_NL.gguf")
        if not ple_link.exists():
            ple_link.symlink_to("Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf")
    print(f"\nSTAGE '{stage}' READY in {time.time() - t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
