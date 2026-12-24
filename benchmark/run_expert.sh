#!/bin/sh
# Follow-up to step 6: the web game's Expert AI and the endgame search over
# Expert at full size on OpenGuanDan (benchmark/expert.json), 1,000 matches
# per pairing on the step 6 seeds. Expert plays DanZero and the nine
# competition bots; the endgame search plays DanZero, ai2, ai3 and ai7.
#
#   sh benchmark/fetch.sh            # once: OpenGuanDan, the bots and DanZero
#   sh benchmark/run_expert.sh       # JOBS=4 by default
#
# Each pairing is its own run and file in results/benchmark/expert/, and a
# file that already exists is kept, so the script carries on after a stop;
# within a pairing, --resume keeps every finished match. Every match is fixed
# by its seeds, so a rerun gives the same results.
set -e
cd "$(dirname "$0")/.."
JOBS="${JOBS:-4}"
OUT=results/benchmark/expert
mkdir -p "$OUT"
run() {
  name=$1 only=$2
  file="$OUT/$name.json"
  if [ -f "$file" ]; then
    echo "kept $file"
    return
  fi
  echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) start $name"
  # Written under another name first, so a stopped run leaves no file.
  node benchmark/run.mjs --config benchmark/expert.json --only "$only" \
    --jobs "$JOBS" --resume --out "$OUT/unfinished-$name.json"
  mv "$OUT/unfinished-$name.json" "$file"
  mv "$OUT/unfinished-$name.md" "$OUT/$name.md"
  echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) done $name"
}
run expert-danzero "expert vs bot:danzero"
run search-danzero "search vs bot:danzero"
run expert-ai2 "expert vs bot:ai2"
run search-ai2 "search vs bot:ai2"
for i in 1 3 4 5 6 7 8 9; do
  run "expert-ai$i" "expert vs bot:ai$i"
done
run search-ai3 "search vs bot:ai3"
run search-ai7 "search vs bot:ai7"
