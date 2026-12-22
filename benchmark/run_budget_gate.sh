#!/bin/sh
# Follow-up to the search budget test (benchmark/budget-gate.json): budget
# 1,200 with budget 600's first-deal rule, against ai2, on the step 6 seeds.
#
#   sh benchmark/run_budget_gate.sh   # JOBS=4 by default
#
# Writes results/benchmark/budget/search1200gate-ai2.json; --resume keeps
# every finished match after a stop.
set -e
cd "$(dirname "$0")/.."
JOBS="${JOBS:-4}"
OUT=results/benchmark/budget
file="$OUT/search1200gate-ai2.json"
if [ -f "$file" ]; then
  echo "kept $file"
  exit 0
fi
node benchmark/run.mjs --config benchmark/budget-gate.json --jobs "$JOBS" --resume --out "$OUT/unfinished-search1200gate-ai2.json"
mv "$OUT/unfinished-search1200gate-ai2.json" "$file"
mv "$OUT/unfinished-search1200gate-ai2.md" "$OUT/search1200gate-ai2.md"
