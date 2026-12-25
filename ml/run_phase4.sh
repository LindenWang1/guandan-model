#!/usr/bin/env bash
# Every Phase 4 run before the confirmation, as planned in PHASE4.md. Results
# already present are skipped. Needs the Phase 2 and Phase 3 runs.
#   bash ml/run_phase4.sh            (from the repository root; about 3 hours)
# The confirmation itself is ml/run_phase4_confirm.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
P4=results/phase4
mkdir -p "$P4/choice" runs/averages

# 1. Weight averaging: A1 averages every v3a checkpoint from iteration 50 on;
# A2 adds every v2e checkpoint from iteration 50 on.
python3 ml/average_weights.py runs/selfplay-v3a --from 50 --out runs/averages/A1.json
python3 ml/average_weights.py runs/selfplay-v3a runs/selfplay-v2e --from 50 --out runs/averages/A2.json
for x in "A1 runs/averages/A1.json" "A2 runs/averages/A2.json" "Phase3 models/selfplay-phase3.json"; do
  set -- $x
  [[ -f $P4/choice/$1.json ]] || node agents/tournament.mjs "neural-pass:$2" hard \
    --deals 2000 --first 620001 --levels 2 --workers 4 --out "$P4/choice/$1.json"
done
python3 ml/analysis_phase4.py choice --out .   # writes results/phase4/choice.json
# The kept version is A1. The committed network is never overwritten: in a fresh
# copy (REPRODUCE.md) there is none, and the new one takes its place.
[[ -f models/selfplay-phase4.json ]] || cp runs/averages/A1.json models/selfplay-phase4.json

# 2. Step size: two more self-play-only runs, exactly as v3a and v3b otherwise.
common=(--hours 3 --actors 2 --steps 400 --eps-start 0.05 --eps-decay-iters 100 --mix 0
        --init models/selfplay.json --takeover inf)
[[ -f runs/selfplay-v4a/config.json ]] || python3 ml/train_dmc.py --run runs/selfplay-v4a "${common[@]}" --lr 1e-5 &
[[ -f runs/selfplay-v4b/config.json ]] || python3 ml/train_dmc.py --run runs/selfplay-v4b "${common[@]}" --lr 1e-4 &
wait
for run in v4a v4b; do
  python3 ml/eval_checkpoints.py --run runs/selfplay-$run --every 50 --deals 200 --first 600201 \
    --opponents hard --agent neural-pass --out-name phase2_choice.csv
done
python3 ml/analysis_phase4.py collect --runs runs
