#!/bin/sh
# Step 8 of the analysis round: scores the long run's three networks and the replicates
# (benchmark/step8-eval.json), one pairing at a time into results/benchmark/step8/, carrying on after a stop.
# With "replicates", only ppo12.json and ppo13.json against DanZero, which can run alongside the training.
set -e
cd "$(dirname "$0")/.."
JOBS="${JOBS:-4}"
OUT=results/benchmark/step8
mkdir -p "$OUT"
run() {
  name=$1 only=$2
  file="$OUT/$name.json"
  if [ -f "$file" ]; then echo "kept $file"; return; fi
  echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) start $name"
  node benchmark/run.mjs --config benchmark/step8-eval.json --only "$only" \
    --jobs "$JOBS" --resume --out "$OUT/unfinished-$name.json"
  mv "$OUT/unfinished-$name.json" "$file"
  mv "$OUT/unfinished-$name.md" "$OUT/$name.md"
  echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) done $name"
}
if [ "$1" = replicates ]; then
  for net in ppo12 ppo13; do run "$net-danzero" "$net.json vs bot:danzero"; done
  exit 0
fi
# The three scored networks, fixed before the run: its final network and iterations 14,030 and 2,000.
RUN=runs/ppo-10x
if [ ! -d "$RUN" ] && [ -f models/match/ppo-10x.json ]; then
  # Without the training run (it is not committed): the committed copies, checked against the recorded sums.
  sha256sum -c "$OUT/networks.sha256"
else
[ "$(tail -1 "$RUN/train_log.csv" | cut -d, -f1)" = 28070 ] || { echo "the run has not reached iteration 28,070"; exit 1; }
cmp "$RUN/latest.json" "$RUN/checkpoints/iter_28070.json"
for pair in "iter_28070 ppo-10x" "iter_14030 ppo-10x-i14030" "iter_02000 ppo-10x-i2000"; do
  set -- $pair
  [ -f "models/match/$2.json" ] || cp "$RUN/checkpoints/$1.json" "models/match/$2.json"
  cmp "$RUN/checkpoints/$1.json" "models/match/$2.json"
done
sha256sum models/match/ppo-10x.json models/match/ppo-10x-i14030.json models/match/ppo-10x-i2000.json > "$OUT/networks.sha256"
fi
for net in ppo-10x ppo-10x-i14030 ppo-10x-i2000; do
  for opp in ai3 ai7 danzero ai2; do run "$net-$opp" "$net.json vs bot:$opp"; done
done
