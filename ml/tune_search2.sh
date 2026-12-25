#!/usr/bin/env bash
# The endgame search dealt by the hand-guessing model: which settings to keep.
# Every variant plays Expert on the same 400 tuning deals at random levels, so
# the variants pair deal by deal (ml/tune_search2.py). Finished files are kept.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=results/tuning/search2
mkdir -p "$OUT"
L=sampler=learned,belief=models/match/belief.json
play() {
  [ -f "$OUT/$1.json" ] || node agents/tournament.mjs "$2" expert --deals 400 --first 795001 --levels random \
    --workers "${JOBS:-3}" --out "$OUT/$1.json"
}
play old search
play learned-gate-12 "search:$L"
play learned-12 "search:$L,z=1,margin=0"
play learned-20 "search:$L,z=1,margin=0,maxCards=20"
play facts-20 "search:sampler=facts,z=1,margin=0,maxCards=20"
play shuffle-20 "search:z=1,margin=0,maxCards=20"
play learned-27 "search:$L,z=1,margin=0,maxCards=27"
