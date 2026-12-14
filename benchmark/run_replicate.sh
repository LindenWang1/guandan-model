#!/bin/sh
# Follow-up to step 4: the networks of two more training runs of the step 4
# recipe against each of the 9 competition bots (benchmark/replicate.json),
# 1,000 matches per bot on the step 6 seeds, then the table against the step 4
# network's step 6 run (ml/replicate_table.py).
#
#   sh benchmark/fetch.sh            # once: OpenGuanDan and the bots
#   sh benchmark/run_replicate.sh    # JOBS=4 by default
#
# Each network and bot is its own run and file in results/benchmark/replicate/,
# and a file that already exists is kept, so the script carries on after a
# stop. Every match is fixed by its seeds, so a rerun gives the same results.
set -e
cd "$(dirname "$0")/.."
JOBS="${JOBS:-4}"
OUT=results/benchmark/replicate
mkdir -p "$OUT"
for run in ppo12 ppo13; do
  for i in 1 2 3 4 5 6 7 8 9; do
    name="$run-ai$i"
    file="$OUT/$name.json"
    if [ -f "$file" ]; then
      echo "kept $file"
      continue
    fi
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) start $name"
    # Written under another name first, so a stopped run leaves no file.
    node benchmark/run.mjs --config benchmark/replicate.json --only "neural2:models/replicate/$run.json vs bot:ai$i" \
      --jobs "$JOBS" --out "$OUT/unfinished-$name.json"
    mv "$OUT/unfinished-$name.json" "$file"
    mv "$OUT/unfinished-$name.md" "$OUT/$name.md"
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) done $name"
  done
done
python3 ml/replicate_table.py
