#!/usr/bin/env bash
# How much the tribute card handed back is worth. The benchmark let Expert hand
# back the weakest card, as the web game's practice mode does; the web game's
# online bots plan it (expert-planned). Finished files are kept.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=results/match/returns
mkdir -p "$OUT"
play() { [ -f "$OUT/$1.json" ] || node agents/matcheval.mjs "$2" "$3" --matches "$4" --first "$5" --jobs "${JOBS:-2}" --out "$OUT/$1.json"; }
play expert-planned-vs-expert expert-planned expert 500 740000          # fresh deals
play ppo2-vs-expert-planned neural2:models/match/ppo2.json expert-planned 300 720000      # step 4's test deals
play ppo-10x-vs-expert-planned neural2:models/match/ppo-10x.json expert-planned 300 720000
