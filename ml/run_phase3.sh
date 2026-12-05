#!/usr/bin/env bash
# Every Phase 3 run before the confirmation, as planned in PHASE3.md. Results
# already present are skipped. Needs the Phase 2 runs (ml/run_phase2.sh).
#   bash ml/run_phase3.sh            (from the repository root; about 3 hours)
# The confirmation itself is ml/run_phase3_confirm.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
NET=models/selfplay.json
P3=results/phase3
mkdir -p "$P3/choice" "$P3/stage2"

# The two new corners of the two by two: always pass to the partner, all
# hands in self-play (--mix 0), at each learning rate. Everything else as in
# Phase 2. Both runs train side by side.
common=(--hours 3 --actors 2 --steps 400 --eps-start 0.05 --eps-decay-iters 100 --mix 0
        --init "$NET" --takeover inf)
[[ -f runs/selfplay-v3a/config.json ]] || python3 ml/train_dmc.py --run runs/selfplay-v3a "${common[@]}" --lr 5e-5 &
[[ -f runs/selfplay-v3b/config.json ]] || python3 ml/train_dmc.py --run runs/selfplay-v3b "${common[@]}" --lr 3e-4 &
wait

# Every 50th checkpoint and the last, 600201-600400 against Hard, always pass.
for run in v3a v3b; do
  csv=$P3/choice/${run}.csv
  [[ -f $csv ]] && { echo "have $csv"; continue; }
  python3 ml/eval_checkpoints.py --run runs/selfplay-$run --every 50 --deals 200 --first 600201 \
    --opponents hard --agent neural-pass --out-name phase2_choice.csv
  cp runs/selfplay-$run/phase2_choice.csv "$csv"
done

# Every scored checkpoint's per-deal results, then the first stage of the choice.
python3 ml/analysis_phase3.py collect --runs runs
python3 ml/analysis_phase3.py shortlist --runs runs

# Second stage: the five on 600 more deals against Hard.
mapfile -t SHORT < <(python3 -c '
import json
for s in json.load(open("results/phase3/shortlist.json")):
    print(s["run"] + "_" + str(s["iteration"]), s["agent"])')
for line in "${SHORT[@]}"; do
  read -r name spec <<<"$line"
  f=$P3/stage2/$name.json
  [[ -f $f ]] && { echo "have $f"; continue; }
  node agents/tournament.mjs "$spec" hard --deals 600 --first 600401 --levels 2 --workers 4 --out "$f"
done

python3 ml/analysis_phase3.py report --out .
