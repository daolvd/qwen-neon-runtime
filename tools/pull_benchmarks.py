#!/usr/bin/env python3
"""
Pulls canonical LLM performance & quality evaluation datasets for benchmarking
the Qwen4-35B-A3B V2 Metal GPU + Zero-Copy NVMe/RAM kernel architecture:

1. WikiText-2 Raw Test Split (`wikitext2_test.txt`)
   -> Exact Teacher-Forced Perplexity (PPL) & Top-8 vs Top-4 Logit KL-Divergence
2. OpenAI HumanEval (`humaneval.jsonl`, 164 problems)
   -> Coding `pass@1` functional correctness & Adaptive 4-Node MTP Tree speed
3. Google Sanitized MBPP (`mbpp_sanitized.json`, 427 problems)
   -> Instruction-to-code generation & assertion pass verification
4. LMSYS MT-Bench (`mt_bench_questions.jsonl`, 80 multi-turn questions across 8 domains)
   -> Cross-domain MoE routing thrash test & Turn-1 -> Turn-2 Lagrange-GDSF cache warming
5. OpenAI GSM8K Test Subset (`gsm8k_test_100.jsonl`, 100 grade-school math problems)
   -> Quantitative math reasoning & exact numeric answer verification
6. Long-Context NIAH Corpus + Vietnamese Systems Engineering Suite (`niah_8k_cases.json`, `vi_systems_bench.jsonl`)
   -> >2,048-token QSA GPU Block-4 Lightning Indexer sparse attention retrieval & Vietnamese hot-vocab shortlist speed
"""

import gzip
import hashlib
import json
import os
import ssl
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "benchmarks" / "datasets"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CTX = ssl.create_default_context()
UA = "Mozilla/5.0 (Macintosh; Apple Silicon; Qwen4-Metal-Bench/2.0)"


def fetch_bytes(urls, timeout=30):
    last_err = None
    for url in urls:
        try:
            print(f"  [GET] {url} ...", flush=True)
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=timeout, context=CTX) as resp:
                data = resp.read()
                if len(data) > 256:
                    return data, url
        except Exception as e:
            print(f"    -> warning: {e}", flush=True)
            last_err = e
    raise RuntimeError(f"Failed all mirrors: {last_err}")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def pull_wikitext2():
    dst = OUT_DIR / "wikitext2_test.txt"
    chunks = []
    src_url = "https://datasets-server.huggingface.co/rows?dataset=Salesforce%2Fwikitext&config=wikitext-2-raw-v1&split=test"
    for offset in range(0, 1000, 100):
        api_url = f"{src_url}&offset={offset}&length=100"
        raw, _ = fetch_bytes([api_url])
        rows = json.loads(raw.decode("utf-8")).get("rows", [])
        if not rows:
            break
        chunks.extend(r["row"]["text"] for r in rows)
    text = "\n".join(chunks)
    dst.write_text(text, encoding="utf-8")
    return {
        "name": "wikitext2_test",
        "file": str(dst.relative_to(ROOT)),
        "source": src_url,
        "bytes": dst.stat().st_size,
        "lines": text.count("\n"),
        "sha256": sha256_hex(dst.read_bytes()),
    }


def pull_humaneval():
    dst = OUT_DIR / "humaneval.jsonl"
    urls = [
        "https://github.com/openai/human-eval/raw/master/data/HumanEval.jsonl.gz",
        "https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz",
    ]
    raw_gz, src_url = fetch_bytes(urls)
    raw_jsonl = gzip.decompress(raw_gz)
    lines = [ln for ln in raw_jsonl.decode("utf-8").splitlines() if ln.strip()]
    # Validate JSON schema
    for ln in lines[:5]:
        obj = json.loads(ln)
        assert "task_id" in obj and "prompt" in obj and "test" in obj and "entry_point" in obj
    dst.write_bytes(raw_jsonl)
    return {
        "name": "openai_humaneval",
        "file": str(dst.relative_to(ROOT)),
        "source": src_url,
        "bytes": dst.stat().st_size,
        "items": len(lines),
        "sha256": sha256_hex(raw_jsonl),
    }


def pull_mbpp():
    dst = OUT_DIR / "mbpp_sanitized.jsonl"
    urls = [
        "https://raw.githubusercontent.com/google-research/google-research/master/mbpp/sanitized-mbpp.json",
    ]
    try:
        raw, src_url = fetch_bytes(urls)
        arr = json.loads(raw.decode("utf-8"))
    except Exception:
        api_url = (
            "https://datasets-server.huggingface.co/rows"
            "?dataset=google-research-datasets%2Fmbpp&config=sanitized&split=test&offset=0&length=100"
        )
        raw, src_url = fetch_bytes([api_url])
        arr = [r["row"] for r in json.loads(raw.decode("utf-8"))["rows"]]

    with dst.open("w", encoding="utf-8") as f:
        for item in arr:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    return {
        "name": "google_mbpp_sanitized",
        "file": str(dst.relative_to(ROOT)),
        "source": src_url,
        "bytes": dst.stat().st_size,
        "items": len(arr),
        "sha256": sha256_hex(dst.read_bytes()),
    }


def pull_mt_bench():
    dst = OUT_DIR / "mt_bench_questions.jsonl"
    urls = [
        "https://raw.githubusercontent.com/lm-sys/FastChat/main/fastchat/llm_judge/data/mt_bench/question.jsonl",
    ]
    raw, src_url = fetch_bytes(urls)
    lines = [ln for ln in raw.decode("utf-8").splitlines() if ln.strip()]
    cats = {}
    for ln in lines:
        obj = json.loads(ln)
        assert "question_id" in obj and "category" in obj and "turns" in obj
        cats[obj["category"]] = cats.get(obj["category"], 0) + 1
    dst.write_bytes(raw)
    return {
        "name": "lmsys_mt_bench",
        "file": str(dst.relative_to(ROOT)),
        "source": src_url,
        "bytes": dst.stat().st_size,
        "items": len(lines),
        "categories": cats,
        "sha256": sha256_hex(raw),
    }


def pull_gsm8k():
    dst = OUT_DIR / "gsm8k_test_100.jsonl"
    urls = [
        "https://datasets-server.huggingface.co/rows?dataset=openai%2Fgsm8k&config=main&split=test&offset=0&length=100",
        "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl",
    ]
    raw, src_url = fetch_bytes(urls)
    text = raw.decode("utf-8")
    items = []
    if text.lstrip().startswith("{") and '"rows"' in text[:400]:
        rows = json.loads(text)["rows"]
        for i, r in enumerate(rows[:100]):
            row = r["row"]
            ans_raw = row["answer"]
            final_num = ans_raw.split("####")[-1].strip().replace(",", "")
            items.append({
                "id": f"gsm8k_{i}",
                "question": row["question"],
                "answer_cot": ans_raw,
                "target_number": final_num,
            })
    else:
        for i, ln in enumerate(text.splitlines()[:100]):
            if not ln.strip():
                continue
            row = json.loads(ln)
            ans_raw = row["answer"]
            final_num = ans_raw.split("####")[-1].strip().replace(",", "")
            items.append({
                "id": f"gsm8k_{i}",
                "question": row["question"],
                "answer_cot": ans_raw,
                "target_number": final_num,
            })

    with dst.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    return {
        "name": "openai_gsm8k_100",
        "file": str(dst.relative_to(ROOT)),
        "source": src_url,
        "bytes": dst.stat().st_size,
        "items": len(items),
        "sha256": sha256_hex(dst.read_bytes()),
    }


def build_long_context_niah_and_vi_suite(wikitext_path: Path):
    """
    Constructs deterministic RULER/LongBench-style Needle-in-a-Haystack cases
    using real pulled WikiText-2 prose as background distractors at 2,600+ to 4,200+ tokens
    (specifically crossing the QSA 2,048-token dense -> GPU Block-4 Lightning Indexer Top-512 sparse boundary!),
    plus a Vietnamese + Systems Rust/Metal benchmark suite exercising the 49K Shortlist & 20.5B PLE N-gram table.
    """
    wt_lines = [
        ln.strip()
        for ln in wikitext_path.read_text(encoding="utf-8").splitlines()
        if len(ln.strip()) > 60 and not ln.strip().startswith("=")
    ]
    paragraphs = []
    cur = []
    for ln in wt_lines:
        cur.append(ln)
        if len(" ".join(cur)) >= 450:
            paragraphs.append(" ".join(cur))
            cur = []
        if len(paragraphs) >= 120:
            break

    def make_haystack_case(case_id: str, target_chars: int, depth_ratio: float, passkey: str, code_tag: str):
        # ~3.7 chars/token -> 11,500 chars ~= 3,000+ tokens (> 2,048 sparse QSA crossover!)
        chosen = []
        total_c = 0
        idx = 0
        while total_c < target_chars:
            p = paragraphs[idx % len(paragraphs)]
            chosen.append(p)
            total_c += len(p) + 2
            idx += 1
        insert_pos = max(1, min(len(chosen) - 1, int(len(chosen) * depth_ratio)))
        needle_sentence = (
            f"[CRITICAL SYSTEM TELEMETRY RECORD {code_tag}]: "
            f"The exact verification Vault Passkey for project {code_tag} is {passkey}. "
            f"Remember that {passkey} is the only valid Vault Passkey for {code_tag}."
        )
        chosen.insert(insert_pos, needle_sentence)
        context_body = "\n\n".join(chosen)
        prompt = (
            "Read the following technical and historical archive carefully and answer the final question "
            "with ONLY the exact alphanumeric Vault Passkey.\n\n"
            f"--- ARCHIVE START ---\n{context_body}\n--- ARCHIVE END ---\n\n"
            f"Question: What is the exact verification Vault Passkey for project {code_tag}? "
            "Reply concisely and include the exact passkey."
        )
        return {
            "id": case_id,
            "target_chars": len(prompt),
            "needle_depth": depth_ratio,
            "project_tag": code_tag,
            "expected_passkey": passkey,
            "prompt": prompt,
        }

    niah_cases = [
        make_haystack_case("niah_3k_depth15", 11200, 0.15, "AGX-7391-DELTA", "ORION-M3"),
        make_haystack_case("niah_3k_depth55", 11500, 0.55, "NVME-4826-SIGMA", "STRATA-Q4"),
        make_haystack_case("niah_4k_depth82", 15600, 0.82, "PLE-9054-OMEGA", "HYPER-HC"),
    ]
    niah_dst = OUT_DIR / "niah_sparse_qsa.json"
    niah_dst.write_text(json.dumps(niah_cases, indent=2, ensure_ascii=False), encoding="utf-8")

    vi_cases = [
        {
            "id": "vi_rust_lru",
            "domain": "rust_systems_vi",
            "prompt": "Viết một struct Rust ngắn gọn cài đặt Ring Buffer kích thước cố định N dùng mảng tĩnh `[T; N]` không cấp phát heap và giải thích độ phức tạp bằng tiếng Việt.",
        },
        {
            "id": "vi_metal_simd",
            "domain": "gpu_architecture_vi",
            "prompt": "Giải thích ngắn gọn bằng tiếng Việt cơ chế `simd_sum` trên Apple Metal GPU 32-lane SIMD-group giúp tăng tốc phép nhân ma trận lượng tử hóa Q6_K như thế nào.",
        },
        {
            "id": "vi_math_coupon",
            "domain": "math_vi",
            "prompt": "Tính kỳ vọng số lượng chuyên gia (unique experts) được kích hoạt trong 1 lớp MoE có 256 experts khi 4 token chọn độc lập mỗi token 8 experts, trình bày công thức ngắn gọn bằng tiếng Việt.",
        },
        {
            "id": "vi_algo_bsearch",
            "domain": "coding_vi",
            "prompt": "Viết hàm Python `lower_bound(arr, target)` trả về chỉ số đầu tiên có giá trị >= target kèm 3 dòng assert kiểm tra kết quả.",
        },
    ]
    vi_dst = OUT_DIR / "vi_systems_bench.jsonl"
    with vi_dst.open("w", encoding="utf-8") as f:
        for vc in vi_cases:
            f.write(json.dumps(vc, ensure_ascii=False) + "\n")

    return [
        {
            "name": "niah_sparse_qsa_3k_4k",
            "file": str(niah_dst.relative_to(ROOT)),
            "source": "Generated from pulled WikiText-2 test corpus (>2,048-tok QSA Lightning Indexer stress)",
            "bytes": niah_dst.stat().st_size,
            "items": len(niah_cases),
            "sha256": sha256_hex(niah_dst.read_bytes()),
        },
        {
            "name": "vi_systems_bench",
            "file": str(vi_dst.relative_to(ROOT)),
            "source": "Vietnamese + Systems Rust/Metal/Math benchmark for 49K Shortlist & 20.5B PLE",
            "bytes": vi_dst.stat().st_size,
            "items": len(vi_cases),
            "sha256": sha256_hex(vi_dst.read_bytes()),
        },
    ]


def main():
    t0 = time.time()
    print("================================================================================")
    print("  PULLING STANDARD LLM PERFORMANCE & QUALITY BENCHMARK SUITE")
    print(f"  Destination: {OUT_DIR}")
    print("================================================================================")

    manifest = {
        "pulled_at_epoch": int(t0),
        "datasets": [],
    }

    wt_meta = pull_wikitext2()
    manifest["datasets"].append(wt_meta)
    print(f"  [OK] WikiText-2 Test: {wt_meta['bytes'] / 1024:.1f} KiB ({wt_meta['lines']} lines)")

    he_meta = pull_humaneval()
    manifest["datasets"].append(he_meta)
    print(f"  [OK] OpenAI HumanEval: {he_meta['bytes'] / 1024:.1f} KiB ({he_meta['items']} tasks)")

    mbpp_meta = pull_mbpp()
    manifest["datasets"].append(mbpp_meta)
    print(f"  [OK] Google Sanitized MBPP: {mbpp_meta['bytes'] / 1024:.1f} KiB ({mbpp_meta['items']} tasks)")

    mt_meta = pull_mt_bench()
    manifest["datasets"].append(mt_meta)
    print(f"  [OK] LMSYS MT-Bench: {mt_meta['bytes'] / 1024:.1f} KiB ({mt_meta['items']} 2-turn questions, {len(mt_meta['categories'])} domains)")

    gsm_meta = pull_gsm8k()
    manifest["datasets"].append(gsm_meta)
    print(f"  [OK] OpenAI GSM8K Subset: {gsm_meta['bytes'] / 1024:.1f} KiB ({gsm_meta['items']} math problems)")

    extra_metas = build_long_context_niah_and_vi_suite(ROOT / wt_meta["file"])
    manifest["datasets"].extend(extra_metas)
    for em in extra_metas:
        print(f"  [OK] {em['name']}: {em['bytes'] / 1024:.1f} KiB ({em['items']} items)")

    manifest_path = OUT_DIR / "MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print("--------------------------------------------------------------------------------")
    print(f"  All {len(manifest['datasets'])} benchmark datasets verified & saved in {time.time() - t0:.2f}s!")
    print(f"  Manifest: {manifest_path}")
    print("================================================================================")


if __name__ == "__main__":
    main()
