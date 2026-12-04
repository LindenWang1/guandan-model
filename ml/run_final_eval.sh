#!/usr/bin/env bash
# The final evaluation exactly as pre-registered in PREREGISTRATION.md.
#   bash ml/run_final_eval.sh            (from the repository root)
# Writes one JSON file per matchup to results/final/.
set -euo pipefail
cd "$(dirname "$0")/.."

SEARCH="search:rollout=expert,worlds=16,candidates=4,margin=0.15,z=2,maxCards=12" # tuning setting t1 (REPORT.md, Section 6.3)
NET="neural:models/selfplay.json" # checkpoint chosen on learning-curve deals
OUT=results/final
DEALS=500
WORKERS=${WORKERS:-4}
mkdir -p "$OUT"

declare -A SPEC=([Search]="$SEARCH" [Self-play]="$NET" [Expert]=expert [Hard]=hard [Medium]=normal [Beginner]=easy)

run() { # run <A> <B> <levels> <first deal>
  local a=$1 b=$2 lv=$3 first=$4
  local f="$OUT/${a}_vs_${b}_level-${lv}.json"
  [[ -f $f ]] && { echo "have $f"; return; }
  node agents/tournament.mjs "${SPEC[$a]}" "${SPEC[$b]}" --deals $DEALS --first "$first" \
    --levels "$lv" --workers "$WORKERS" --out "$f"
}

# Pre-registered tests (level 2, deals 10001-10500)
run Search Expert 2 10001        # H1
run Self-play Hard 2 10001       # H2a
run Self-play Expert 2 10001     # H2b
run Search Self-play 2 10001     # H3
# The ladder: every other agent against Expert on the same deals
run Hard Expert 2 10001
run Medium Expert 2 10001
run Beginner Expert 2 10001
# Secondary matchups
run Self-play Medium 2 10001
run Self-play Beginner 2 10001
run Search Hard 2 10001
# Robustness: the four test matchups at a random level 2..A (deals 20001-20500)
run Search Expert random 20001
run Self-play Hard random 20001
run Self-play Expert random 20001
run Search Self-play random 20001
