#!/bin/sh
# Rebuilds rollout.wasm from rollout.c (clang 18 with its WebAssembly linker)
# and records the source it was built from, which tests/rollout.test.mjs checks.
set -e
cd "$(dirname "$0")"
clang --target=wasm32 -O3 -msimd128 -mbulk-memory -ffp-contract=off -fno-fast-math -nostdlib \
  -Wl,--no-entry -Wl,--strip-all -o rollout.wasm.new rollout.c
mv rollout.wasm.new rollout.wasm
sha256sum rollout.c rollout.wasm > rollout.sha256
