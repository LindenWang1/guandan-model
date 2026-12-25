#!/usr/bin/env bash
# Step 5's two comparisons, on half its deals, with the tribute fact given to the samplers
# (ml/tribute-fact-preregistration.md). Finished files are kept.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=results/match/tribute-fact
mkdir -p "$OUT"
NET=models/match/ppo2.json
SEARCH="netsearch:weights=$NET,belief=models/match/belief.json,budget=600,candidates=2,z=1,tributeTop=1"
play() {
  [ -f "$OUT/$1.json" ] || node agents/matcheval.mjs "$2" "neural2:$NET" --first 760000 --matches 150 \
    --jobs "${JOBS:-4}" --out "$OUT/$1.json"
}
play search-vs-ppo2 "$SEARCH"
play search-uniform-vs-ppo2 "$SEARCH,sampler=uniform"
