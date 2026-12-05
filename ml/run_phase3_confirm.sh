#!/usr/bin/env bash
# The Phase 3 confirmation exactly as planned in PHASE3.md: the chosen version,
# the Phase 2 version and the Phase 1 network, measured once on deals none of
# the choices used.
#   bash ml/run_phase3_confirm.sh            (from the repository root)
# Writes one JSON file per matchup to results/phase3/confirm/;
# ml/analysis_phase3.py report turns them into results/phase3/tables.md.
set -euo pipefail
cd "$(dirname "$0")/.."

# Chosen in two stages on deals 600201-601000 (results/phase3/tables.md,
# REPORT.md Section 6.7): iteration 300 of the self-play-only run at learning
# rate 5e-5 (v3a), played with the always-pass rule it was trained with.
NET3="neural-pass:models/selfplay-phase3.json"
NET2="neural-finish:3:models/selfplay-phase2.json" # as confirmed in Phase 2
NET1="neural:models/selfplay.json"                 # as evaluated in Phase 1
SEARCH="search:rollout=expert,worlds=16,candidates=4,margin=0.15,z=2,maxCards=12"
OUT=results/phase3/confirm
DEALS=500
FIRST=40001
WORKERS=${WORKERS:-4}
mkdir -p "$OUT"

declare -A SPEC=([Self-play-3]="$NET3" [Self-play-2]="$NET2" [Self-play]="$NET1"
                 [Search]="$SEARCH" [Expert]=expert [Hard]=hard [Medium]=normal)

run() { # run <A> <B>
  local f="$OUT/${1}_vs_${2}_level-2.json"
  [[ -f $f ]] && { echo "have $f"; return; }
  node agents/tournament.mjs "${SPEC[$1]}" "${SPEC[$2]}" --deals $DEALS --first $FIRST \
    --levels 2 --workers "$WORKERS" --out "$f"
}

# Every matchup below plays the same 500 deals, so differences between the
# three self-play versions are paired deal by deal.
for opp in Hard Medium Expert; do
  run Self-play-3 "$opp"
  run Self-play-2 "$opp"
done
run Self-play Hard
run Search Self-play-3
