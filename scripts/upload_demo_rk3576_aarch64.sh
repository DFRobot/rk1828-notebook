#!/bin/bash
# Upload only demo_rk3576_aarch64.tar.gz to DFRobot HF model repos.
# Models / samples already on HF are left untouched.
#
# Prerequisites:
#   pip install -U "huggingface_hub[cli]"
#   huggingface-cli login   # token with write access to DFRobot
#
# Usage:
#   bash scripts/upload_demo_rk3576_aarch64.sh
#   bash scripts/upload_demo_rk3576_aarch64.sh raft_stereo   # one slot
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

python3 -c 'import huggingface_hub' 2>/dev/null || {
  echo "huggingface_hub missing. Install: pip install -U 'huggingface_hub'" >&2
  exit 1
}

declare -A MAP=(
  [raft_stereo]=raft-stereo-rknn3-rk1828
  [depth_anything_v3]=depth-anything-v3-rknn3-rk1828
  [chinese_clip]=chinese-clip-rknn3-rk1828
  [qwen3_vl_2b]=qwen3-vl-2b-rknn3-rk1828
  [qwen3_vl_4b]=qwen3-vl-4b-rknn3-rk1828
  [qwen3_asr]=qwen3-asr-rknn3-rk1828
  [whisper_base]=whisper-base-rknn3-rk1828
  [paraformer]=paraformer-rknn3-rk1828
  [sensevoice]=sensevoice-small-rknn3-rk1828
  [forced_aligner]=qwen3-forced-aligner-rknn3-rk1828
  [vits_tts]=vits-tts-rknn3-rk1828
  [qwen3_embedding]=qwen3-embedding-0.6b-rknn3-rk1828
  [qwen3_reranker]=qwen3-reranker-0.6b-rknn3-rk1828
)

SLOTS=("$@")
if [[ ${#SLOTS[@]} -eq 0 ]]; then
  SLOTS=("${!MAP[@]}")
fi

FAIL=0
for slot in "${SLOTS[@]}"; do
  repo="${MAP[$slot]:-}"
  if [[ -z "$repo" ]]; then
    echo "unknown slot: $slot" >&2
    FAIL=$((FAIL + 1))
    continue
  fi
  f="demos/$slot/demo_rk3576_aarch64.tar.gz"
  if [[ ! -f "$f" ]]; then
    echo "missing $f" >&2
    FAIL=$((FAIL + 1))
    continue
  fi
  echo "==== $slot -> DFRobot/$repo :: demo_rk3576_aarch64.tar.gz ($(du -h "$f" | cut -f1)) ===="
  # Do not create_repo: org members often cannot create under DFRobot.
  # The model repos already exist; upload the file only.
  python3 - "$repo" "$f" <<'PY'
import sys
from huggingface_hub import HfApi
repo, path = sys.argv[1], sys.argv[2]
url = HfApi().upload_file(
    path_or_fileobj=path,
    path_in_repo="demo_rk3576_aarch64.tar.gz",
    repo_id=f"DFRobot/{repo}",
    repo_type="model",
    commit_message="Add RK3576 aarch64 demo package",
)
print(url)
PY
done

echo "done (fail_count=$FAIL)"
exit "$FAIL"
