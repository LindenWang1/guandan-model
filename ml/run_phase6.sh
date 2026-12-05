#!/usr/bin/env bash
# Every Phase 6 run, as planned in PHASE6.md. Results already present are
# skipped. Needs the Phase 4 runs (v3a, v4a) and models/selfplay-phase4.json
# (ml/run_phase4.sh), and the Phase 5 runs v5a and v5c (ml/run_phase5.sh).
#   bash ml/run_phase6.sh            (from the repository root; about 7 hours)
set -euo pipefail
cd "$(dirname "$0")/.."
P6=results/phase6
OUT=$P6/confirm
FIRST=55001
WORKERS=${WORKERS:-4}
mkdir -p "$OUT"

# 1. A3, the average of every v4a checkpoint from iteration 50 on, against the
# Phase 4 version on new deals 55001-60000, every self-play matchup on the
# same 5,000 deals so the two versions are compared deal by deal.
[[ -f models/selfplay-phase6.json ]] ||
  python3 ml/average_weights.py runs/selfplay-v4a --from 50 --out models/selfplay-phase6.json

declare -A SPEC=([Self-play-6]="neural-pass:models/selfplay-phase6.json"
                 [Self-play-4]="neural-pass:models/selfplay-phase4.json"
                 [Search]="search:rollout=expert,worlds=16,candidates=4,margin=0.15,z=2,maxCards=12"
                 [Expert]=expert [Hard]=hard [Medium]=normal)

run() { # run <A> <B> <deals>
  local f="$OUT/${1}_vs_${2}_level-2.json"
  [[ -f $f ]] && { echo "have $f"; return; }
  node agents/tournament.mjs "${SPEC[$1]}" "${SPEC[$2]}" --deals "$3" --first $FIRST \
    --levels 2 --workers "$WORKERS" --out "$f"
}

for net in Self-play-6 Self-play-4; do
  for opp in Hard Medium Expert; do run "$net" "$opp" 5000; done
done
run Self-play-6 Self-play-4 5000
run Search Self-play-6 500   # search is slow: the first 500 deals only
python3 ml/analysis_phase6.py report --out .

# 2. and 3. Four more runs, each exactly as v4a except the learning rate and
# the seed, two side by side with nothing else running (each trains for a
# fixed three hours), then scored exactly as v4a: every 50th checkpoint and
# the last, deals 600201-600400 against Hard, always pass.
lr_pair() { # lr_pair <run> <learning rate> <seed> <run> <learning rate> <seed>
  local common=(--hours 3 --actors 2 --steps 400 --eps-start 0.05 --eps-decay-iters 100 --mix 0
                --init models/selfplay.json --takeover inf)
  local pids=()
  [[ -f runs/selfplay-$1/config.json ]] || { python3 ml/train_dmc.py --run "runs/selfplay-$1" "${common[@]}" --lr "$2" --seed "$3" & pids+=($!); }
  [[ -f runs/selfplay-$4/config.json ]] || { python3 ml/train_dmc.py --run "runs/selfplay-$4" "${common[@]}" --lr "$5" --seed "$6" & pids+=($!); }
  for pid in "${pids[@]}"; do wait "$pid"; done
  for run in "$1" "$4"; do
    python3 ml/eval_checkpoints.py --run "runs/selfplay-$run" --every 50 --deals 200 --first 600201 \
      --opponents hard --agent neural-pass --out-name phase2_choice.csv
  done
  python3 ml/analysis_phase6.py collect --runs runs
  python3 ml/analysis_phase6.py report --out .
}
lr_pair v6a 1e-5 1 v6b 1e-5 2
lr_pair v6c 5e-6 0 v6d 5e-6 1
