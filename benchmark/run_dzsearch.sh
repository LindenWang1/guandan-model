#!/bin/sh
# Search on top of DanZero's published network (benchmark/dzsearch.json):
# the control (no search) and the search against DanZero, then the search
# against ai2, on the step 6 seeds.
#
#   sh benchmark/fetch.sh            # once: OpenGuanDan, the bots and DanZero
#   python3 ml/export_danzero.py     # once: DanZero's weights as JSON, in the cache
#   sh benchmark/run_dzsearch.sh     # JOBS=4 by default
#
# Each pairing is its own run and file in results/benchmark/dzsearch/, and a
# file that already exists is kept, so the script carries on after a stop;
# within a pairing, --resume keeps every finished match. Every match is fixed
# by its seeds, so a rerun gives the same results.
set -e
cd "$(dirname "$0")/.."
JOBS="${JOBS:-4}"
OUT=results/benchmark/dzsearch
mkdir -p "$OUT"
run() {
  name=$1 only=$2
  file="$OUT/$name.json"
  if [ -f "$file" ]; then
    echo "kept $file"
    return
  fi
  echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) start $name"
  node benchmark/run.mjs --config benchmark/dzsearch.json --only "$only" \
    --jobs "$JOBS" --resume --out "$OUT/unfinished-$name.json"
  mv "$OUT/unfinished-$name.json" "$file"
  mv "$OUT/unfinished-$name.md" "$OUT/$name.md"
  echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) done $name"
}
run control-danzero "candidates=1,pass=0,maxCards=20 vs bot:danzero"
run dzsearch-danzero "candidates=2,pass=1,maxCards=20 vs bot:danzero"
run dzsearch-ai2 "candidates=2,pass=1,maxCards=20 vs bot:ai2"
