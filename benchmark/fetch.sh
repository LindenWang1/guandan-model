#!/bin/sh
# Downloads the three outside projects the benchmark runs, at pinned commits,
# into a cache directory (default .cache/benchmark, which git ignores).
# Neither is copied into this repository.
#
#   sh benchmark/fetch.sh [CACHE_DIR]
#
#   OpenGuanDan   https://github.com/GameAI-NJUPT/OpenGuanDan
#                 the open Guandan simulator (Python table, Java move
#                 generator). The repository has no license file.
#   guandan_mcc   https://github.com/AltmanD/guandan_mcc (Apache-2.0)
#                 DanZero's code, whose rl-frame/wintest/ai1 to ai9 are the
#                 rule-based bots of the competition DanZero was tested on.
#   Danzero_plus  https://github.com/submit-paper/Danzero_plus
#                 DanZero+'s code, which includes DanZero's trained network
#                 (wintest/danzero/q_network.ckpt) and its evaluation
#                 client. The repository has no license file.
set -eu

CACHE=${1:-.cache/benchmark}
mkdir -p "$CACHE"

fetch() {
  name=$1 url=$2 commit=$3
  dir=$CACHE/$name
  if [ -d "$dir/.git" ] && [ "$(git -C "$dir" rev-parse HEAD)" = "$commit" ]; then
    echo "$name: already at $commit"
    return
  fi
  rm -rf "$dir"
  git init -q "$dir"
  git -C "$dir" fetch -q --depth 1 "$url" "$commit"
  git -C "$dir" -c advice.detachedHead=false checkout -q FETCH_HEAD
  got=$(git -C "$dir" rev-parse HEAD)
  if [ "$got" != "$commit" ]; then
    echo "$name: expected commit $commit, got $got" >&2
    exit 1
  fi
  echo "$name: fetched $commit"
}

fetch OpenGuanDan https://github.com/GameAI-NJUPT/OpenGuanDan c3e89f908469a7b8589d4f934373742cec4d8899
fetch guandan_mcc https://github.com/AltmanD/guandan_mcc e816ca3af431678903d051365d7c19a6dd4ebdb8
fetch Danzero_plus https://github.com/submit-paper/Danzero_plus e2b900b01096e0743de945f9963df35cd544f36d
