#!/usr/bin/env bash
# Builds the LD_PRELOAD interceptor (libgpuphase_preload.so) against the
# repo's single phaseguard library.
set -euo pipefail

PRELOAD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${PRELOAD_DIR}/../../config.env"

PG="${FYP_ROOT}/phaseguard"
BUILD="${PRELOAD_DIR}/build"

rm -rf "$BUILD"
mkdir -p "$BUILD/obj"

echo "Building libphaseguard.a ..."
for src in "$PG"/src/phaseLib/*.cpp "$PG"/src/policy/*.cpp; do
  g++ -fPIC -c -O2 -std=c++17 -I "$PG/include" "$src" -o "$BUILD/obj/$(basename "${src%.cpp}").o"
done
ar rcs "$BUILD/libphaseguard.a" "$BUILD"/obj/*.o

echo "Building libgpuphase_preload.so ..."
g++ -fPIC -shared -O2 -std=c++17 \
    -I "$PG/include" \
    -I "${CUDA_HOME}/include" \
    "${PRELOAD_DIR}/syncInterceptor.cpp" \
    -L "$BUILD" -lphaseguard \
    -ldl -lpthread -lrt \
    -o "$BUILD/libgpuphase_preload.so"

echo "Done: $BUILD/libgpuphase_preload.so"
