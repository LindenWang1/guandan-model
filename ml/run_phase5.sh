#!/usr/bin/env bash
# Every Phase 5 run, as planned in PHASE5.md. Results already present are
# skipped. Needs results/phase3/checkpoint_deals.csv (ml/run_phase3.sh) for
# the seed-0 runs and models/selfplay-phase4.json (ml/run_phase4.sh).
#   bash ml/run_phase5.sh            (from the repository root; about 8 hours)
set -euo pipefail
cd "$(dirname "$0")/.."
P5=results/phase5
mkdir -p "$P5/search"

# 1. More seeds: v3a and v3b again with seed <s>, side by side, with nothing
# else running (each run trains for a fixed three hours), then scored exactly
# as v3a and v3b: every 50th checkpoint and the last, deals 600201-600400
# against Hard, always pass.
seed_pair() { # seed_pair <seed> <run at 5e-5> <run at 3e-4>
  local common=(--hours 3 --actors 2 --steps 400 --eps-start 0.05 --eps-decay-iters 100 --mix 0
                --init models/selfplay.json --takeover inf --seed "$1")
  local pids=()
  [[ -f runs/selfplay-$2/config.json ]] || { python3 ml/train_dmc.py --run "runs/selfplay-$2" "${common[@]}" --lr 5e-5 & pids+=($!); }
  [[ -f runs/selfplay-$3/config.json ]] || { python3 ml/train_dmc.py --run "runs/selfplay-$3" "${common[@]}" --lr 3e-4 & pids+=($!); }
  for pid in "${pids[@]}"; do wait "$pid"; done
  for run in "$2" "$3"; do
    python3 ml/eval_checkpoints.py --run "runs/selfplay-$run" --every 50 --deals 200 --first 600201 \
      --opponents hard --agent neural-pass --out-name phase2_choice.csv
  done
}
seed_pair 1 v5a v5b

# 2. Network-guided search: t1 and the two variants against Expert on new
# deals 60001-61000, one after another so their times are comparable.
T1="search:rollout=expert,worlds=16,candidates=4,margin=0.15,z=2,maxCards=12"
NET=models/selfplay-phase4.json
for x in "t1 $T1" "S1 $T1,net=$NET,netCandidates=2" "S2 $T1,net=$NET,netRollout=1"; do
  set -- $x
  f=$P5/search/$1_vs_Expert.json
  [[ -f $f ]] && { echo "have $f"; continue; }
  node agents/tournament.mjs "$2" expert --deals 1000 --first 60001 --levels 2 --workers 4 --out "$f"
done

# 3. Play style: every agent's choice at each of Expert's positions in deals
# 200001-200300, with each deal's counts for the bootstrap; four parts of 75
# deals run side by side and are then joined.
AGENTS=(expert hard "$T1" neural:models/selfplay.json neural-pass:models/selfplay.json
        neural-finish:3:models/selfplay-phase2.json neural-pass:models/selfplay-phase3.json
        "neural-pass:$NET")
if [[ ! -f $P5/behavior.json ]]; then
  pids=()
  for k in 0 1 2 3; do
    node agents/behavior.mjs "${AGENTS[@]}" --deals 75 --first $((200001 + 75 * k)) --by-deal 1 \
      --out "$P5/behavior_part$k.json" >/dev/null &
    pids+=($!)
  done
  for pid in "${pids[@]}"; do wait "$pid"; done   # stops here if any part failed
  python3 ml/analysis_phase5.py merge --out .
fi

# Everything so far, then a third seed after everything else.
python3 ml/analysis_phase5.py collect --runs runs
python3 ml/analysis_phase5.py report --out .
seed_pair 2 v5c v5d
python3 ml/analysis_phase5.py collect --runs runs
python3 ml/analysis_phase5.py report --out .
