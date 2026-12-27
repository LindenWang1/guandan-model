#!/usr/bin/env bash
# Step 5: hand guessing and search on top of the step 4 network, as described
# in ml/SEARCH.md. Results already present are skipped.
#   bash ml/run_step5.sh            (from the repository root)
# The training positions take about 1 core-hour, the hand-guessing model about
# 7 minutes on 4 cores (needs PyTorch, ml/requirements.txt), and the three
# evaluations about 16 core-hours. JOBS sets how many processes each
# evaluation uses (default 4).
set -euo pipefail
cd "$(dirname "$0")/.."
JOBS=${JOBS:-4}
DATA=${DATA:-runs/belief}
NET=models/match/ppo2.json
mkdir -p "$DATA" results/match

# 1. Training, check and test positions: ppo2 against itself, Expert or Hard
# (half of the matches against a built-in AI), a quarter of all choices kept.
gen() { # gen <out> <first> <matches>
  [[ -f $1 ]] && { echo "have $1"; return; }
  node agents/beliefgen.mjs --weights "$NET" --first "$2" --matches "$3" \
    --rate 0.25 --mix 0.5 --out "$1"
}
pids=()
for w in 0 1 2 3; do
  gen "$DATA/train$w.bin" $((2050000000 + 100000 * w)) 1700 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done # one at a time, so that a failure stops the script
gen "$DATA/val.bin" 2051000000 400
gen "$DATA/test.bin" 2052000000 400

# 2. The hand-guessing model, kept at its best check-data epoch, and scored on
# the test positions. models/match/belief.json was chosen from three trainings
# (see ml/SEARCH.md); this is the chosen one. The last line scores the shipped
# model on the same test positions.
[[ -f $DATA/belief.json ]] ||
  python3 ml/train_belief.py --train "$DATA/train?.bin" --val "$DATA/val.bin" \
    --test "$DATA/test.bin" --out "$DATA/belief.json" --hidden 512,512 --epochs 12 --seed 0
python3 ml/train_belief.py --score models/match/belief.json --test "$DATA/test.bin"

# 3. Search against the network alone (learned and uniform hand guessing) on
# deal sequences 760,000 to 760,299, and against Expert on 720,000 to 720,299,
# the deals of results/match/ppo2-vs-expert.json. Each sequence is played
# twice with the teams swapped.
SEARCH="weights=$NET,budget=600,candidates=2,z=1"
evaluate() { # evaluate <out> <a> <b> <first>
  [[ -f $1 ]] && { echo "have $1"; return; }
  node agents/matcheval.mjs "$2" "$3" --first "$4" --matches 300 --jobs "$JOBS" --out "$1"
}
evaluate results/match/search-vs-ppo2.json \
  "netsearch:$SEARCH,belief=models/match/belief.json,sampler=learned" "neural2:$NET" 760000
evaluate results/match/search-uniform-vs-ppo2.json \
  "netsearch:$SEARCH,sampler=uniform" "neural2:$NET" 760000
evaluate results/match/search-vs-expert.json \
  "netsearch:$SEARCH,belief=models/match/belief.json,sampler=learned" expert 720000

python3 ml/compare.py matches results/match/search-vs-ppo2.json results/match/search-uniform-vs-ppo2.json
python3 ml/compare.py matches results/match/search-vs-expert.json results/match/ppo2-vs-expert.json
