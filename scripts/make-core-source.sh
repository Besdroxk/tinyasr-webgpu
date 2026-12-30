#!/bin/bash
# Makes native/tinyasr from TinyASR's sources: bash scripts/make-core-source.sh <checkout of dkaraush/tinyasr at the commit in NOTICE>
set -eo pipefail
UP="$(cd "$1" && pwd)"; cd "$(dirname "$0")/.."
rm -rf native/tinyasr/src; cp -r "$UP/src" "$UP/Cargo.toml" "$UP/LICENSE" native/tinyasr/
cp native/{dot,ext,history}.rs native/tinyasr/src/
python scripts/patch-core.py native/tinyasr
