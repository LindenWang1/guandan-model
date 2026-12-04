#!/usr/bin/env bash
# The Phase 2 confirmation exactly as planned in PHASE2.md: the chosen versions,
# measured once on deals none of the choices used.
#   bash ml/run_phase2_confirm.sh            (from the repository root)
# Writes one JSON file per matchup to results/phase2/confirm/;
# ml/analysis_phase2.py turns them into results/phase2/confirm_table.md.
set -euo pipefail
cd "$(dirname "$0")/.."

# Chosen on deals 600201-600400 (results/phase2/choice/, REPORT.md Section 6.6):
# iteration 100 of the gentle retraining run (idea 9, learning rate 5e-5), played
# with the near-finish take-over rule it was trained with, k = 3.
NET2="neural-finish:3:models/selfplay-phase2.json"
NET1="neural:models/selfplay.json" # the Phase 1 network as evaluated in Phase 1
# Search stays at tuning setting t1: neither t4 nor t5 cleared the rule in PHASE2.md.
SEARCH="search:rollout=expert,worlds=16,candidates=4,margin=0.15,z=2,maxCards=12"
OUT=results/phase2/confirm
DEALS=500
FIRST=30001
WORKERS=${WORKERS:-4}
mkdir -p "$OUT"

declare -A SPEC=([Self-play-2]="$NET2" [Self-play]="$NET1" [Search]="$SEARCH"
                 [Expert]=expert [Hard]=hard [Medium]=normal)

run() { # run <A> <B>
  local f="$OUT/${1}_vs_${2}_level-2.json"
  [[ -f $f ]] && { echo "have $f"; return; }
  node agents/tournament.mjs "${SPEC[$1]}" "${SPEC[$2]}" --deals $DEALS --first $FIRST \
    --levels 2 --workers "$WORKERS" --out "$f"
}

run Self-play-2 Hard
run Self-play Hard      # paired with the line above, deal by deal
run Self-play-2 Medium
run Self-play-2 Expert
run Search Expert
