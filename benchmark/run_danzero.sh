#!/bin/sh
# Follow-up to step 6: DanZero's published network on OpenGuanDan
# (benchmark/danzero.json). Plays DanZero against each of the 9 competition
# bots, then the step 4 network and the step 5 search against DanZero,
# 1,000 matches per pairing, on the step 6 seeds.
#
#   sh benchmark/fetch.sh            # once: OpenGuanDan, the bots and DanZero
#   sh benchmark/run_danzero.sh      # JOBS=4 by default
#
# Each pairing is its own run and file in results/benchmark/danzero/, and a
# file that already exists is kept, so the script carries on after a stop.
# Every match is fixed by its seeds, so a rerun gives the same results.
set -e
cd "$(dirname "$0")/.."
JOBS="${JOBS:-4}"
OUT=results/benchmark/danzero
mkdir -p "$OUT"
run() {
  name=$1 only=$2
  file="$OUT/$name.json"
  if [ -f "$file" ]; then
    echo "kept $file"
    return
  fi
  echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) start $name"
  # Written under another name first, so a stopped run leaves no file.
  node benchmark/run.mjs --config benchmark/danzero.json --only "$only" \
    --jobs "$JOBS" --out "$OUT/unfinished-$name.json"
  mv "$OUT/unfinished-$name.json" "$file"
  mv "$OUT/unfinished-$name.md" "$OUT/$name.md"
  echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) done $name"
}
for i in 1 2 3 4 5 6 7 8 9; do
  run "danzero-ai$i" "bot:danzero vs bot:ai$i"
done
run network-danzero "neural2:models/match/ppo2.json vs bot:danzero"
run search-danzero "netsearch:weights=models/match/ppo2.json,belief=models/match/belief.json,sampler=learned,budget=600,candidates=2,z=1 vs bot:danzero"
