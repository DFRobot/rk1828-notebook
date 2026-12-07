#!/bin/bash
# Cross-build rknn3-model-zoo demos for RK3576 host (aarch64) and pack
# demo_rk3576_aarch64.tar.gz for notebooks 06-17.
#
# Prerequisites:
#   - RKNN3_MODEL_ZOO: path to airockchip/rknn3-model-zoo (V1.2.0+)
#   - GCC_COMPILER: aarch64 cross prefix (…/aarch64-none-linux-gnu)
#
# Usage:
#   export RKNN3_MODEL_ZOO=/path/to/rknn3-model-zoo
#   export GCC_COMPILER=/path/to/aarch64-none-linux-gnu
#   bash scripts/build_pack_demo_aarch64.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ZOO="${RKNN3_MODEL_ZOO:-$ROOT/../rknn3-model-zoo}"
GCC_COMPILER="${GCC_COMPILER:-/home/rockchip/ACM3576_SDK/prebuilts/gcc/linux-x86/aarch64/gcc-arm-10.3-2021.07-x86_64-aarch64-none-linux-gnu/bin/aarch64-none-linux-gnu}"
export GCC_COMPILER

if [[ ! -x "$ZOO/build-linux.sh" ]]; then
  echo "RKNN3_MODEL_ZOO invalid: $ZOO (need build-linux.sh)" >&2
  exit 1
fi
if [[ ! -x "${GCC_COMPILER}-gcc" ]]; then
  echo "cross gcc missing: ${GCC_COMPILER}-gcc" >&2
  exit 1
fi

# zoo example name -> notebook demos/ subdir
declare -A MAP=(
  [RAFT-Stereo]=raft_stereo
  [depth_anything_v3]=depth_anything_v3
  [QAClip]=chinese_clip
  [Qwen3_VL]=qwen3_vl_2b
  [Qwen3_ASR]=qwen3_asr
  [whisper]=whisper_base
  [paraformer]=paraformer
  [sensevoice_small]=sensevoice
  [Qwen3_ForcedAligner]=forced_aligner
  [vits]=vits_tts
  [Qwen3_Embedding]=qwen3_embedding
  [Qwen3_Reranker]=qwen3_reranker
)

cd "$ZOO"
FAIL=0
for demo in "${!MAP[@]}"; do
  echo "======== BUILD $demo ========"
  if [[ ! -d "examples/$demo/cpp" ]]; then
    echo "SKIP $demo (no cpp/)" >&2
    FAIL=$((FAIL + 1))
    continue
  fi
  if ! ./build-linux.sh -t rk3576 -a aarch64 -d "$demo"; then
    # sensevoice may fail install on missing embedding_matrix.txt; binary often OK
    echo "WARN: build-linux returned non-zero for $demo (continue if install has binary)" >&2
  fi
done

INSTALL="$ZOO/install/rk3576_linux_aarch64"
# install folder name is rknn_<DemoName>_demo
for demo in "${!MAP[@]}"; do
  slot="${MAP[$demo]}"
  # find matching install dir
  src=""
  for cand in "$INSTALL/rknn_${demo}_demo" "$INSTALL/rknn_${demo}_small_demo"; do
    [[ -d "$cand" ]] && src=$cand && break
  done
  # RAFT-Stereo keeps hyphen in folder name
  [[ -z "$src" && -d "$INSTALL/rknn_${demo}_demo" ]] && src="$INSTALL/rknn_${demo}_demo"
  if [[ -z "$src" ]]; then
    # fuzzy: rknn_*${demo}*
    src=$(find "$INSTALL" -maxdepth 1 -type d -iname "*${demo}*" | head -1 || true)
  fi
  if [[ -z "$src" || ! -d "$src" ]]; then
    echo "FAIL pack: no install for $demo" >&2
    FAIL=$((FAIL + 1))
    continue
  fi
  # sensevoice: ensure libs present if install aborted early
  if [[ ! -d "$src/lib" ]]; then
    mkdir -p "$src/lib"
    cp -a "$ZOO"/3rdparty/rknpu3/Linux/aarch64/librknn3_api*.so "$src/lib/" || true
    cp -a "$ZOO"/3rdparty/librga/Linux/aarch64/librga.so "$src/lib/" 2>/dev/null || true
  fi
  dest="$ROOT/demos/$slot"
  mkdir -p "$dest"
  echo "==== pack $(basename "$src") -> demos/$slot/demo_rk3576_aarch64.tar.gz ===="
  (cd "$src" && tar -czf "$dest/demo_rk3576_aarch64.tar.gz" \
      --exclude='*.rknn' --exclude='*.weight' --exclude='*.rkllm' .)
  ls -lh "$dest/demo_rk3576_aarch64.tar.gz"
done

# Qwen3-VL 4B uses the same host binary package
if [[ -f "$ROOT/demos/qwen3_vl_2b/demo_rk3576_aarch64.tar.gz" ]]; then
  mkdir -p "$ROOT/demos/qwen3_vl_4b"
  cp -a "$ROOT/demos/qwen3_vl_2b/demo_rk3576_aarch64.tar.gz" \
        "$ROOT/demos/qwen3_vl_4b/demo_rk3576_aarch64.tar.gz"
fi

echo "==== packs ===="
ls -lh "$ROOT"/demos/*/demo_rk3576_aarch64.tar.gz 2>/dev/null || true
echo "done (fail_count=$FAIL)"
exit 0
