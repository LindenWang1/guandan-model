#!/usr/bin/env bash
# Makes a copy of this repository without its game results, so that the run
# scripts play everything again and never touch the committed files.
#   bash ml/fresh_copy.sh FOLDER [--no-models]
# The committed results go to FOLDER/results-committed for comparison. With
# --no-models the trained networks move there too, for training from scratch.
set -euo pipefail
cd "$(dirname "$0")/.."
TO=${1:?folder for the copy}
[[ ! -e $TO ]] || { echo "$TO already exists" >&2; exit 1; }
git clone -q . "$TO"
[[ -d .cache ]] && ln -s "$(pwd)/.cache" "$TO/.cache"
cd "$TO"
mv results results-committed
mkdir results
# Files that a listed script compares with but does not make again.
for f in benchmark/step4.json benchmark/step8/networks.sha256 match/ppo2-vs-expert.json; do
  mkdir -p "results/$(dirname "$f")" && cp "results-committed/$f" "results/$f"
done
# The Phase 1 training curve, which analysis_eval.py plots, comes from training.
cp results-committed/learning_curve.csv results-committed/train_log.csv results/
if [[ ${2:-} == --no-models ]]; then mv models models-committed && mkdir models; fi
echo "Ready in $TO. Compare with: diff -rq results results-committed"
