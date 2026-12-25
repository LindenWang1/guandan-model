#!/bin/sh
# Plays every pairing of a config on OpenGuanDan, one run and file each.
#
#   sh benchmark/fetch.sh                                    # once
#   sh benchmark/run_arms.sh benchmark/search2.json results/benchmark/search2
#
# Each pairing in the config needs a "name", which names its file. A file that
# already exists is kept, and --resume keeps every finished match of a pairing,
# so the script carries on after a stop. Every match is fixed by its seeds.
set -e
cd "$(dirname "$0")/.."
if [ $# -ne 2 ] || [ ! -f "$1" ]; then
  echo "usage: sh benchmark/run_arms.sh CONFIG.json RESULTS_FOLDER" >&2
  exit 1
fi
CONFIG=$1 OUT=$2
JOBS="${JOBS:-4}"
mkdir -p "$OUT"
node -e '
  const c = JSON.parse(require("fs").readFileSync(process.argv[1]));
  for (const p of c.pairings) console.log(`${p.name}|${p.agent} vs ${p.opponent}`);
' "$CONFIG" | while IFS="|" read -r name only; do
  file="$OUT/$name.json"
  if [ -f "$file" ]; then
    echo "kept $file"
    continue
  fi
  echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) start $name"
  node benchmark/run.mjs --config "$CONFIG" --only "$only" --jobs "$JOBS" --resume --out "$OUT/unfinished-$name.json" </dev/null
  mv "$OUT/unfinished-$name.json" "$file"
  mv "$OUT/unfinished-$name.md" "$OUT/$name.md"
  echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) done $name"
done
