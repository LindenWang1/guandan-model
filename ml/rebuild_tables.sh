#!/bin/sh
# Rebuilds the benchmark tables since step 6 from the committed match files, in a few
# minutes. The files must come out unchanged: git diff -- results shows
# nothing (the GitHub workflow checks that).
set -e
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python3}"
pids=
for script in step6_table replicate_table danzero_table budget_table scorecard claims practice_table; do
  "$PYTHON" "ml/$script.py" > /dev/null & pids="$pids $!"
done
"$PYTHON" ml/step8_analysis.py --out results/benchmark/step8-summary.json > /dev/null & pids="$pids $!"
"$PYTHON" ml/followup_check.py & pids="$pids $!"
for p in $pids; do wait "$p"; done
