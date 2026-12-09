#!/usr/bin/env bash
# Fetches llama.cpp at the pinned commit, applies the phaseGuard patch, links
# the repo's phaseguard/ library into tools/, and builds llama-server.
#
#   ./build_llama.sh                 # CUDA build (default)
#   LLAMA_CMAKE_ARGS="-DGGML_CUDA=OFF" ./build_llama.sh   # CPU-only build
#   ./build_llama.sh vanilla         # unpatched build at the same commit
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${HERE}/../../config.env"

MODE="${1:-patched}"
CMAKE_ARGS="${LLAMA_CMAKE_ARGS:--DGGML_CUDA=ON}"

if [[ "$MODE" == "vanilla" ]]; then
  SRC="$(dirname "$(dirname "$(dirname "$VANILLA_SERVER")")")"
else
  SRC="$LLAMA_CPP_DIR"
fi

if [[ ! -d "$SRC/.git" ]]; then
  echo "Cloning llama.cpp into $SRC ..."
  mkdir -p "$(dirname "$SRC")"
  git clone https://github.com/ggml-org/llama.cpp.git "$SRC"
fi

git -C "$SRC" fetch --quiet origin "$LLAMA_CPP_COMMIT" || true
git -C "$SRC" checkout --quiet "$LLAMA_CPP_COMMIT"

if [[ "$MODE" != "vanilla" ]]; then
  PATCH="${HERE}/phaseguard-server.patch"
  if git -C "$SRC" apply --reverse --check "$PATCH" 2>/dev/null; then
    echo "Patch already applied."
  else
    git -C "$SRC" apply "$PATCH"
    echo "Applied $(basename "$PATCH")."
  fi
  # server-context.cpp includes ../phaseGuard/include/gpuPhaseTypes.h
  ln -sfn "${FYP_ROOT}/phaseguard" "$SRC/tools/phaseGuard"
fi

cmake -S "$SRC" -B "$SRC/build" -DCMAKE_BUILD_TYPE=Release $CMAKE_ARGS
cmake --build "$SRC/build" --target llama-server -j"$(nproc)"

echo "Built: $SRC/build/bin/llama-server"
git -C "$SRC" rev-parse HEAD
