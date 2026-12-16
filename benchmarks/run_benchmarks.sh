#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [[ ! -f "benchmarks/datasets/MANIFEST.json" ]]; then
  echo "[1/3] Pulling standard benchmark datasets into benchmarks/datasets/ ..."
  python3 tools/pull_benchmarks.py
fi

echo "[2/3] Building release binary (Rust + Metal 3.1 kernels) ..."
cargo build --release

FILTER="${1:-all}"
shift || true

echo "[3/3] Running post-kernel-architecture benchmark suite (filter=${FILTER}) ..."
./target/release/qwen4-neon bench-suite "$FILTER" "$@"
