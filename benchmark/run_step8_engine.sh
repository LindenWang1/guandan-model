#!/bin/sh
# Step 8 in-engine secondaries (benchmark/step8-preregistration.md): final and iteration 2,000 vs Expert on step 4's
# test deals (720,000 to 720,299, both sides), and the final network head to head with ppo2.json.
set -e
cd "$(dirname "$0")/.."
O=results/match/step8
for p in "ppo-10x expert" "ppo-10x-i2000 expert" "ppo-10x ppo2"; do
  set -- $p
  f=$O/$1-vs-$2.json
  [ -f "$f" ] && { echo "kept $f"; continue; }
  b=$2; [ "$b" = ppo2 ] && b=neural2:models/match/ppo2.json
  echo "$(date -u +%FT%TZ) start $1 vs $2"
  node agents/matcheval.mjs neural2:models/match/$1.json $b --matches 300 --first 720000 \
    --ruleset official --max-hands 80 --out "$O/unfinished-$1-vs-$2.json"
  mv "$O/unfinished-$1-vs-$2.json" "$f"
  echo "$(date -u +%FT%TZ) done $1 vs $2"
done
