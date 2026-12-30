#!/bin/bash
# Model files for tests and self-hosting: bash scripts/get-models.sh <folder> [name...]  (default: en-ru-uk bn fr-de)
# and what every model needs: silero_vad.onnx.gz, tinypar.tpar.gz, tinylid.bin.gz
set -eo pipefail
cd "$(dirname "$0")/.."
BASE=$(grep -o "https://huggingface.co[^']*" src/models.ts | head -1); OUT=${1:-models}; shift || true
[ $# = 0 ] && set -- en-ru-uk bn fr-de
mkdir -p "$OUT"
for f in silero_vad.onnx tinypar.tpar tinylid.bin "${@/%/.tzf}"; do [ -s "$OUT/$f.gz" ] || curl -fL --progress-bar "$BASE$f.gz" -o "$OUT/$f.gz"; done
