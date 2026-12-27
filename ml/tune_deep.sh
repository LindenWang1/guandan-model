#!/bin/bash
# How the tuned Expert and deep search were made (ml/DEEP.md), about 2 hours on
# 4 cores. Keeps what is there, so remove a folder of runs/deep to redo it.
# The published numbers do not come out exactly: rounds 1 and 2 ran on earlier
# code, with fewer terms, and each round was stopped by hand.
set -e
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python3}" R=runs/deep
mkdir -p $R
node agents/tune_expert.mjs --out $R/evolution-1 --generations 39 --minutes 60
node agents/tune_expert.mjs --out $R/evolution-2 --from $R/evolution-1/weights.json --generations 56 --pop 32 --sigma 0.5 --every 25 --minutes 60
node agents/tune_expert.mjs --out $R/evolution-3 --from $R/evolution-2/weights.json --generations 53 --pop 32 --sigma 0.5 --every 25 --seed 3 --minutes 60

# The hand-guessing model, on games of the tuned Expert.
A=deep:weights=models/deep/weights.json,worlds=0
gen() { [ -f "$R/$1.bin" ] || node agents/beliefgen.mjs --agent $A --first $2 --matches $3 --mix 0.3 --out "$R/$1.bin"; }
pids=
for w in 0 1 2 3; do gen train$w $((2060000000 + 100000 * w)) 2500 & pids="$pids $!"; done
for p in $pids; do wait "$p"; done # one at a time, so that a failure stops the script
gen val 2061000000 400
gen test 2062000000 400
[ -f $R/belief.json ] || "$PYTHON" ml/train_belief.py --train "$R/train*.bin" --val $R/val.bin --test $R/test.bin --out $R/belief.json --hidden 768,512 --epochs 10 --threads 3

# Practice hands against DanZero, for one version (see results/tuning/deep/practice.md).
node agents/duel.mjs "deep:weights=models/deep/weights.json,belief=models/deep/belief.json" danzero --first 796001 --deals 400 --out $R/practice.jsonl
