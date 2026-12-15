#!/bin/sh
# Follow-up to step 6: the step 5 search with 2 and 4 times its budget
# (1,200 and 2,400 simulated moves per choice) against ai2 and ai3, 1,000
# matches each on the step 6 seeds (benchmark/budget.json), then the table
# against budget 600 and the network alone (ml/budget_table.py).
#
#   sh benchmark/fetch.sh            # once: OpenGuanDan and the bots
#   sh benchmark/run_budget.sh       # JOBS=4 by default
#
# Each budget and bot is its own run and file in results/benchmark/budget/,
# and a file that already exists is kept, so the script can be started again
# after a stop; a run that was stopped part way resumes from the matches it
# saved (run.mjs --resume). Every match is fixed by its seeds. Run it alone
# on the machine: the time per searched choice is part of the result.
set -e
cd "$(dirname "$0")/.."
JOBS="${JOBS:-4}"
OUT=results/benchmark/budget
mkdir -p "$OUT"
for budget in 1200 2400; do
  for bot in ai2 ai3; do
    file="$OUT/search$budget-$bot.json"
    if [ -f "$file" ]; then
      echo "kept $file"
      continue
    fi
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) start budget $budget $bot"
    node benchmark/run.mjs --config benchmark/budget.json --only "budget=$budget,candidates=2,z=1 vs bot:$bot" \
      --jobs "$JOBS" --resume --out "$OUT/unfinished-search$budget-$bot.json"
    mv "$OUT/unfinished-search$budget-$bot.json" "$file"
    mv "$OUT/unfinished-search$budget-$bot.md" "$OUT/search$budget-$bot.md"
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) done budget $budget $bot"
  done
done
python3 ml/budget_table.py
