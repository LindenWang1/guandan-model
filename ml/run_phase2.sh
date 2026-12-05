#!/usr/bin/env bash
# Every Phase 2 run before the confirmation, as described in PHASE2.md and
# REPORT.md Section 6.6. Results already present are skipped.
#   bash ml/run_phase2.sh            (from the repository root; about 12 hours)
# The confirmation itself is ml/run_phase2_confirm.sh; the search settings t4,
# t5 and the second look are in ml/tune_search.sh, their timing in
# ml/time_search.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
NET=models/selfplay.json
T=results/phase2/takeover
mkdir -p "$T" results/phase2/choice

game() { # game <out.json> <agent A> <agent B> <first deal> <deals>
  [[ -f $1 ]] && { echo "have $1"; return; }
  node agents/tournament.mjs "$2" "$3" --deals "$5" --first "$4" --levels 2 --workers 4 --out "$1"
}

# Ideas 1, 2 and 6: take-over rules on the Phase 1 network, tuned on 600001-600200.
for opp in hard expert; do
  for t in 0 0.1 0.2 0.3 0.5 0.75 1 Infinity; do
    game "$T/takeover-${t}_vs_$opp.json" "neural-coop:$t:$NET" $opp 600001 200
  done
  for k in 0 1 2 3 4 5; do
    game "$T/finish-${k}_vs_$opp.json" "neural-finish:$k:$NET" $opp 600001 200
    game "$T/finishnb-${k}_vs_$opp.json" "neural-finishnb:$k:$NET" $opp 600001 200
  done
done

# Idea 5: when taking over pays, measured with Expert rollouts on 700001-700200.
[[ -f results/phase2/takeover_positions.csv ]] ||
  node agents/takeover.mjs --first 700001 --deals 200 --worlds 32 --out results/phase2/takeover_positions.csv
python3 ml/analysis_takeover.py --positions results/phase2/takeover_positions.csv --out .

# Idea 7: Expert that never goes out with a bomb over a winning partner.
game results/phase2/expert-nobombout_vs_expert.json expert-nobombout expert 610001 2000

# Ideas 3 and 9: continue training the Phase 1 network with each rule.
common=(--actors 2 --steps 400 --eps-start 0.05 --eps-decay-iters 100 --mix 0.3 --init "$NET")
train() { # train <run> <args...>
  local run=$1; shift
  [[ -f $run/config.json ]] || python3 ml/train_dmc.py --run "$run" "${common[@]}" "$@"
}
train runs/selfplay-v2b --hours 3 --takeover inf           # always pass to the partner
train runs/selfplay-v2c --hours 3 --takeover-plays 3       # near-finish rule, k = 3
train runs/selfplay-v2d --hours 2 --takeover-plays 3 --lr 5e-5 # idea 9: gentler
train runs/selfplay-v2e --hours 2 --takeover inf --lr 5e-5     # idea 10: always pass, gentler

# The choice: every 50th checkpoint and the last, 600201-600400 against Hard
# (idea 10's run is scored the same way but does not join the choice).
choose() { # choose <run> <agent kind> <name in results/phase2/choice>
  local csv=results/phase2/choice/$3.csv
  [[ -f $csv ]] && { echo "have $csv"; return; }
  python3 ml/eval_checkpoints.py --run "$1" --every 50 --deals 200 --first 600201 \
    --opponents hard --agent "$2" --out-name phase2_choice.csv
  cp "$1/phase2_choice.csv" "$csv"
}
choose runs/selfplay-v2b neural-pass v2b_always-pass
choose runs/selfplay-v2c neural-finish:3 v2c_finish-3
choose runs/selfplay-v2d neural-finish:3 v2d_finish-3_gentle
choose runs/selfplay-v2e neural-pass v2e_always-pass_gentle # explanatory, not in the choice
python3 ml/analysis_phase2.py --results results --out .
# The best version against Hard was iteration 100 of runs/selfplay-v2d:
#   cp runs/selfplay-v2d/checkpoints/iter_00100.json models/selfplay-phase2.json
