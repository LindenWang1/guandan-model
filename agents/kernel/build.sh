#!/bin/sh
# Rebuilds rollout.wasm from rollout.c (clang 18).
cd "$(dirname "$0")" && clang --target=wasm32 -O3 -msimd128 -mbulk-memory -ffp-contract=off -fno-fast-math -nostdlib \
  -Wl,--no-entry -Wl,--strip-all -o "${1:-rollout.wasm}" rollout.c
