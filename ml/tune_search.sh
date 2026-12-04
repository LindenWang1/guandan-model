#!/usr/bin/env bash
# Every search setting tried, on the tuning deals only (300001 and up), each
# against Expert at level 2. The final-evaluation deals are never used here.
#   bash ml/tune_search.sh            (from the repository root)
# Writes one JSON file per setting to results/tuning/; settings already run
# are skipped. ml/analysis_eval.py lists them all in results/tuning_table.md.
set -euo pipefail
cd "$(dirname "$0")/.."

OUT=results/tuning
DEALS=${DEALS:-100}
WORKERS=${WORKERS:-4}
mkdir -p "$OUT"

run() { # run <name> <search options>
  local f="$OUT/$1.json"
  [[ -f $f ]] && { echo "have $f"; return; }
  node agents/tournament.mjs "search:$2" expert --deals "$DEALS" --first 300001 \
    --levels 2 --workers "$WORKERS" --out "$f"
}

# t0: the first design. It searches every move, Hard finishes each simulated
# hand, and any move that beats Expert's pick by 0.15 levels on 16 sampled
# deals is taken.
run t0 rollout=hard,worlds=16,candidates=6,margin=0.15,z=0,maxCards=27
# t1 to t3: Expert finishes each simulated hand, and a switch must also clear
# z standard errors of the paired difference. maxCards=12 searches only once
# the searcher holds 12 cards or fewer; maxCards=27 searches every move.
run t1 rollout=expert,worlds=16,candidates=4,margin=0.15,z=2,maxCards=12
run t2 rollout=expert,worlds=16,candidates=4,margin=0.15,z=2,maxCards=27
run t3 rollout=expert,worlds=32,candidates=6,margin=0.15,z=2,maxCards=12
# t4 (Phase 2, PHASE2.md idea 4): search from 18 cards, between t1 and t2.
run t4 rollout=expert,worlds=16,candidates=4,margin=0.15,z=2,maxCards=18
# t5 (Phase 2, PHASE2.md idea 8): t1, but never take over from a winning partner.
run t5 rollout=expert,worlds=16,candidates=4,margin=0.15,z=2,maxCards=12,keepPartner=1

# Second look (PHASE2.md): t1 and t4 on 300 more tuning deals, 300101-300400.
mkdir -p "$OUT/more"
more() { # more <name> <search options>
  local f="$OUT/more/$1.json"
  [[ -f $f ]] && { echo "have $f"; return; }
  node agents/tournament.mjs "search:$2" expert --deals 300 --first 300101 \
    --levels 2 --workers "$WORKERS" --out "$f"
}
more t1 rollout=expert,worlds=16,candidates=4,margin=0.15,z=2,maxCards=12
more t4 rollout=expert,worlds=16,candidates=4,margin=0.15,z=2,maxCards=18
