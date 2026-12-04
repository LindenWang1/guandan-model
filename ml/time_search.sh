#!/usr/bin/env bash
# How long each search setting takes, measured apart from the tuning games:
# one worker on an otherwise idle machine, the first 10 tuning deals
# (300001-300010), each setting against Expert at level 2.
#   bash ml/time_search.sh            (from the repository root, nothing else running)
# Writes one JSON file per setting to results/tuning/timing/; settings already
# timed are skipped. ml/analysis_eval.py turns them into the time column of
# results/tuning_table.md.
set -euo pipefail
cd "$(dirname "$0")/.."

OUT=results/tuning/timing
mkdir -p "$OUT"

time_one() { # time_one <name> <search options>
  local f="$OUT/$1.json"
  [[ -f $f ]] && { echo "have $f"; return; }
  node agents/tournament.mjs "search:$2" expert --deals 10 --first 300001 \
    --levels 2 --workers 1 --out "$f"
}

# The same settings as ml/tune_search.sh.
time_one t0 rollout=hard,worlds=16,candidates=6,margin=0.15,z=0,maxCards=27
time_one t1 rollout=expert,worlds=16,candidates=4,margin=0.15,z=2,maxCards=12
time_one t2 rollout=expert,worlds=16,candidates=4,margin=0.15,z=2,maxCards=27
time_one t3 rollout=expert,worlds=32,candidates=6,margin=0.15,z=2,maxCards=12
time_one t4 rollout=expert,worlds=16,candidates=4,margin=0.15,z=2,maxCards=18
time_one t5 rollout=expert,worlds=16,candidates=4,margin=0.15,z=2,maxCards=12,keepPartner=1
