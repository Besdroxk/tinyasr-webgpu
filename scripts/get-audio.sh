#!/bin/bash
# Test audio: the first MB (default 30) of FLEURS' test recordings, into .cache/audio/<set>. FLEURS: Google, CC BY 4.0.
# bash scripts/get-audio.sh [MB] [set...]
set -eo pipefail
cd "$(dirname "$0")/.."
MB=${1:-30}; shift || true
[ $# = 0 ] && set -- uk_ua en_us ru_ru bn_in fr_fr
get() {
  local d=.cache/audio/$1 u=https://huggingface.co/datasets/google/fleurs/resolve/main/data/$1
  mkdir -p "$d"; curl -fsSL "$u/test.tsv" -o "$d/test.tsv"
  # the archive is cut off, so tar and gzip complain at its end; an incomplete last recording is skipped by the tests
  curl -fsSL -r 0-$((MB * 1048576 - 1)) "$u/audio/test.tar.gz" | gzip -dc 2>/dev/null | tar -x -C "$d" --strip-components=1 2>/dev/null || true
  echo "$1: $(ls "$d" | grep -c wav) recordings"
}
for s in "$@"; do get "$s" & done; wait
