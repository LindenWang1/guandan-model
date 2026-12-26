#!/bin/bash
# How the small network over the tuned Expert and its hand-guessing model were
# made (ml/DEEP.md), about 4 hours on 4 cores. Keeps what is there, so a
# stopped run carries on. The published network does not come out exactly
# (results/tuning/deep/refiner): its first two rounds had a smaller network (41
# and 30 inputs, 32 hidden numbers), whose numbers became part of the full
# one's before the third by a step that is not kept here, and its first round
# trained for 5 epochs. The hand-guessing model learns from games of the
# published network, not of the one trained here.
set -e
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python3}" R=runs/refiner W=models/deep/weights.json
mkdir -p $R
for r in 1 2 3 4 5; do
  p=$((r - 1)) from="" start="" prev=""
  [ $r -gt 1 ] && from="--net $R/n$p.json" start="--start $R/n$p.json"
  [ $r -gt 3 ] && prev=$R/t$p
  if [ ! -f $R/t$r/done ]; then
    node agents/harvest.mjs --out $R/t$r --weights $W $from --hands 160000 --seed $((10 + r))
    node agents/harvest.mjs --out $R/v$r --weights $W $from --hands 12000 --seed $((910 + r))
    touch $R/t$r/done
  fi
  [ -f $R/n$r.json ] || { "$PYTHON" ml/train_refiner.py --train $R/t$r $prev --val $R/v$r $start --out $R/tmp.json \
    --epochs 4 --batch 4096 --lr 1.5e-3 --seed $r && mv $R/tmp.json $R/n$r.json; }
  node agents/netarena.mjs $R/n$r.json $([ $r -gt 1 ] && echo $R/n$p.json || echo none)
  node agents/netarena.mjs $R/n$r.json none
done

# The hand-guessing model, on games of the network.
A=deep:weights=$W,net=models/deep/refiner.json,worlds=0
gen() { [ -f "$R/$1.bin" ] || node agents/beliefgen.mjs --agent $A --first $2 --matches $3 --mix 0.2 --out "$R/$1.bin"; }
for w in 0 1 2 3 4 5; do gen train$w $((2070000000 + 100000 * w)) 2500; done
gen val 2071000000 400
gen test 2072000000 400
[ -f $R/belief.json ] || "$PYTHON" ml/train_belief.py --train "$R/train*.bin" --val $R/val.bin --test $R/test.bin --out $R/belief.json --hidden 1024,512 --epochs 8
