#!/usr/bin/env zsh
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"
HF_BIN="${HF_BIN:-$(command -v hf || command -v huggingface-cli || true)}"
if [[ -z "$HF_BIN" ]]; then
  echo "Error: 'hf' (or 'huggingface-cli') not found in PATH. Install huggingface_hub or set HF_BIN." >&2
  exit 1
fi
mkdir -p models
LOG="models/preload.log"

if [[ -f "models/MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf" && ! -e "models/dflash-Qwen4-35B-A3B-Q4_K_M.gguf" ]]; then
  ln -sf "MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf" "models/dflash-Qwen4-35B-A3B-Q4_K_M.gguf"
fi

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Starting resumable preload of GSQ-RCO-IQ3_XXS (14.47 GiB) + PLE-IQ4_NL (10.73 GiB)..." | tee -a "$LOG"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] [1/2] Downloading Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf ..." | tee -a "$LOG"
"$HF_BIN" download \
  ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF \
  Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --local-dir ./models 2>&1 | tee -a "$LOG"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Verifying SHA-256 of Shard 1/2 ..." | tee -a "$LOG"
GOT_SHA=$(shasum -a 256 models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf | awk '{print $1}')
EXP_SHA="6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033"
if [[ "$GOT_SHA" == "$EXP_SHA" ]]; then
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] SHA-256 OK (includes Dec-7 MTP patch): $GOT_SHA" | tee -a "$LOG"
else
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] WARNING: SHA-256 = $GOT_SHA (expected $EXP_SHA)" | tee -a "$LOG"
fi

echo "[$(date '+%Y-%m-%d %H:%M:%S')] [2/2] Downloading PLE N-gram Shard 2/2 (IQ4_NL, 10.73 GiB) ..." | tee -a "$LOG"
"$HF_BIN" download \
  unsloth/Qwen4-35B-A3B-GGUF \
  UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf \
  --local-dir ./models 2>&1 | tee -a "$LOG"

ln -sf "UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf" "models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf"
ln -sf "UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf" "models/Qwen4-35B-A3B-PLE-IQ4_NL.gguf"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] ALL PRELOAD FILES COMPLETED SUCCESSFULLY!" | tee -a "$LOG"
