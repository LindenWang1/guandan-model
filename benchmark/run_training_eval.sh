#!/bin/sh
# Step 6 of the analysis round: scores the two training runs' final networks
# (benchmark/training-eval.json), one pairing at a time into
# results/benchmark/training/, carrying on after a stop.
set -e
cd "$(dirname "$0")/.."
JOBS="${JOBS:-4}"
OUT=results/benchmark/training
mkdir -p "$OUT"
run() {
  name=$1 only=$2
  file="$OUT/$name.json"
  if [ -f "$file" ]; then echo "kept $file"; return; fi
  echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) start $name"
  node benchmark/run.mjs --config benchmark/training-eval.json --only "$only" \
    --jobs "$JOBS" --resume --out "$OUT/unfinished-$name.json"
  mv "$OUT/unfinished-$name.json" "$file"
  mv "$OUT/unfinished-$name.md" "$OUT/$name.md"
  echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) done $name"
}
for opp in danzero ai3 ai7 ai2; do
  run "pool-$opp" "ppo-dz.json vs bot:$opp"
  run "control-$opp" "ppo-dz-control.json vs bot:$opp"
done
