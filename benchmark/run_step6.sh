#!/bin/sh
# Step 6: the fair test. Plays the step 5 search and the step 4 network alone
# against each of the 9 competition bots on OpenGuanDan, 1,000 matches per
# bot each (benchmark/step6-search.json, benchmark/step6-network.json), then
# writes the results table (ml/step6_table.py).
#
#   sh benchmark/fetch.sh            # once: OpenGuanDan and the bots
#   sh benchmark/run_step6.sh        # JOBS=4 by default
#
# Each agent and bot is its own run and file in results/benchmark/step6/, and
# a file that already exists is kept, so the script can be started again
# after a stop and carries on with the runs left. Every match is fixed by its
# seeds, so a rerun gives the same results. About 31 hours on 4 cores: about
# 5 for the network alone and 26 for search.
set -e
cd "$(dirname "$0")/.."
JOBS="${JOBS:-4}"
OUT=results/benchmark/step6
mkdir -p "$OUT"
for agent in network search; do
  for i in 1 2 3 4 5 6 7 8 9; do
    file="$OUT/$agent-ai$i.json"
    if [ -f "$file" ]; then
      echo "kept $file"
      continue
    fi
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) start $agent ai$i"
    # Written under another name first, so a stopped run leaves no file.
    node benchmark/run.mjs --config "benchmark/step6-$agent.json" --only "bot:ai$i" \
      --jobs "$JOBS" --out "$OUT/unfinished-$agent-ai$i.json"
    mv "$OUT/unfinished-$agent-ai$i.json" "$file"
    mv "$OUT/unfinished-$agent-ai$i.md" "$OUT/$agent-ai$i.md"
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) done $agent ai$i"
  done
done
python3 ml/step6_table.py --dir "$OUT" --out results/benchmark/step6
