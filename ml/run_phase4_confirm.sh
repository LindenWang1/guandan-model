#!/usr/bin/env bash
# The Phase 4 confirmation exactly as planned in PHASE4.md, measured once on
# deals none of the choices used.
#   bash ml/run_phase4_confirm.sh            (from the repository root)
# Writes one JSON file per matchup to results/phase4/confirm/, and the kept
# version's predictions against Hard to results/phase4/calibration.csv.gz;
# ml/analysis_phase4.py report turns them into results/phase4/tables.md.
set -euo pipefail
cd "$(dirname "$0")/.."

# Kept on deals 620001-622000 (results/phase4/choice.json): A1, the average of
# the weights of every v3a checkpoint from iteration 50 on, with the always-pass
# rule it was trained with.
NET4="neural-pass:models/selfplay-phase4.json"
NET3="neural-pass:models/selfplay-phase3.json"     # as confirmed in Phase 3
NET2="neural-finish:3:models/selfplay-phase2.json" # as confirmed in Phase 2
SEARCH="search:rollout=expert,worlds=16,candidates=4,margin=0.15,z=2,maxCards=12"
OUT=results/phase4/confirm
FIRST=50001
WORKERS=${WORKERS:-4}
mkdir -p "$OUT"

declare -A SPEC=([Self-play-4]="$NET4" [Self-play-3]="$NET3" [Self-play-2]="$NET2"
                 [Search]="$SEARCH" [Expert]=expert [Hard]=hard [Medium]=normal)

run() { # run <A> <B> <deals> [extra tournament options]
  local f="$OUT/${1}_vs_${2}_level-2.json"
  [[ -f $f ]] && { echo "have $f"; return; }
  node agents/tournament.mjs "${SPEC[$1]}" "${SPEC[$2]}" --deals "$3" --first $FIRST \
    --levels 2 --workers "$WORKERS" --out "$f" "${@:4}"
}

# Every self-play matchup plays the same 5,000 deals, so the three versions
# are compared deal by deal.
run Self-play-4 Hard 5000 --trace results/phase4/calibration.csv
[[ -f results/phase4/calibration.csv ]] && gzip -nf results/phase4/calibration.csv
for opp in Medium Expert; do run Self-play-4 "$opp" 5000; done
for net in Self-play-3 Self-play-2; do
  for opp in Hard Medium Expert; do run "$net" "$opp" 5000; done
done
run Self-play-4 Self-play-2 5000
run Search Self-play-4 500   # search is slow: the first 500 deals only
