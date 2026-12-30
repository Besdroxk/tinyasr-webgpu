#!/bin/bash
# Builds the WebGPU backend's core (native/) to wasm/. Needs Rust with the wasm32-unknown-unknown target and rust-src.
# build-core.sh debug: also the test builds with the CPU encoder's dbg_* exports, into .cache/ (relaxed SIMD: the
# original quantizes long attention products to int8 without it, not with it).
set -eo pipefail
SELF="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
cd "$(dirname "$0")/../native/core"
# no local paths in the published binary
W() { cygpath -w "$1" 2>/dev/null || echo "$1"; }
export CARGO_ENCODED_RUSTFLAGS=$(printf '%s\x1f' -C "target-feature=+simd128$RELAXED" "--remap-path-prefix=$(W "$(cd ../.. && pwd)")=." "--remap-path-prefix=$(W "$(rustc --print sysroot)")=rust" "--remap-path-prefix=$(W "${CARGO_HOME:-$HOME/.cargo}")=cargo")
CARGO_ENCODED_RUSTFLAGS=${CARGO_ENCODED_RUSTFLAGS%?}
if [ "$1" = debug ] && [ -z "$RELAXED" ]; then RELAXED=,+relaxed-simd bash "$SELF" debug-relaxed & fi
# Git Bash on Windows: its own `link` hides Microsoft's linker, which std's build scripts need
if command -v cygpath >/dev/null; then L=$(which -a link | grep -v '^\(/usr\)\?/bin/' | head -1); [ -z "$L" ] || export CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER="$(cygpath -w "$L")"; fi
OUT=../../.cache; mkdir -p ../../wasm
b() { CARGO_TARGET_DIR=$OUT/$1 cargo build --release --target wasm32-unknown-unknown $2 && cp $OUT/$1/wasm32-unknown-unknown/release/tinyasr_core.wasm "$3"; }
if [ "$1" = debug ]; then b target-debug "--features debug" $OUT/core-debug.wasm & fi
if [ "$1" = debug-relaxed ]; then b target-relaxed "--features debug" $OUT/core-debug-relaxed.wasm; exit; fi
b target "" ../../wasm/tinyasr-core.wasm &
# with threads (atomics, shared memory imported from the page): std is rebuilt with them, which stable Rust only does
# with RUSTC_BOOTSTRAP. Needs the component rust-src.
MT=(-C target-feature=+atomics,+bulk-memory,+mutable-globals)
for a in --shared-memory --import-memory --initial-memory=33554432 --max-memory=1073741824 --export=__wasm_init_tls --export=__tls_size --export=__tls_align --export=__stack_pointer; do MT+=(-C "link-arg=$a"); done
(export RUSTC_BOOTSTRAP=1 CARGO_ENCODED_RUSTFLAGS="$CARGO_ENCODED_RUSTFLAGS$(printf '\x1f%s' "${MT[@]}")"; b target-mt "-Z build-std=std,panic_abort" ../../wasm/tinyasr-core-mt.wasm)
wait
