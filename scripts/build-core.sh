#!/bin/bash
# Builds the core (native/) to wasm/: with and without threads, with and without relaxed SIMD (the CPU encoder is faster
# with it). Needs Rust with the wasm32-unknown-unknown target and rust-src.
# build-core.sh debug: also the test builds with the CPU encoder's dbg_* exports, into .cache/ (the original quantizes
# long attention products to int8 without relaxed SIMD, not with it).
set -eo pipefail
cd "$(dirname "$0")/../native/core"
# no local paths in the published binary
W() { cygpath -w "$1" 2>/dev/null || echo "$1"; }
PATHS=("--remap-path-prefix=$(W "$(cd ../.. && pwd)")=." "--remap-path-prefix=$(W "$(rustc --print sysroot)")=rust" "--remap-path-prefix=$(W "${CARGO_HOME:-$HOME/.cargo}")=cargo")
# Git Bash on Windows: its own `link` hides Microsoft's linker, which std's build scripts need
if command -v cygpath >/dev/null; then L=$(which -a link | grep -v '^\(/usr\)\?/bin/' | head -1); [ -z "$L" ] || export CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER="$(cygpath -w "$L")"; fi
CACHE=../../.cache; mkdir -p ../../wasm
# b <target directory> <features> <output> <cargo arguments> [compiler flags ...]
b() {
  local dir=$CACHE/$1 out=$3 args=$4 flags; flags=$(printf '%s\x1f' -C "target-feature=+simd128$2" "${PATHS[@]}" "${@:5}")
  CARGO_ENCODED_RUSTFLAGS=${flags%?} CARGO_TARGET_DIR=$dir cargo build --release --target wasm32-unknown-unknown $args && cp "$dir/wasm32-unknown-unknown/release/tinyasr_core.wasm" "$out"
}
# with threads (atomics, shared memory imported from the page): std is rebuilt with them, which stable Rust only does
# with RUSTC_BOOTSTRAP. Needs the component rust-src.
MT=(-C target-feature=+atomics,+bulk-memory,+mutable-globals)
for a in --shared-memory --import-memory --initial-memory=33554432 --max-memory=1073741824 --export=__wasm_init_tls --export=__tls_size --export=__tls_align --export=__stack_pointer; do MT+=(-C "link-arg=$a"); done
R=,+relaxed-simd; pids=()
b target "" ../../wasm/tinyasr-core.wasm "" & pids+=($!)
b target-relaxed $R ../../wasm/tinyasr-core-relaxed.wasm "" & pids+=($!)
RUSTC_BOOTSTRAP=1 b target-mt "" ../../wasm/tinyasr-core-mt.wasm "-Z build-std=std,panic_abort" "${MT[@]}" & pids+=($!)
RUSTC_BOOTSTRAP=1 b target-mt-relaxed $R ../../wasm/tinyasr-core-mt-relaxed.wasm "-Z build-std=std,panic_abort" "${MT[@]}" & pids+=($!)
if [ "$1" = debug ]; then
  b target-debug "" $CACHE/core-debug.wasm "--features debug" & pids+=($!)
  b target-debug-relaxed $R $CACHE/core-debug-relaxed.wasm "--features debug" & pids+=($!)
fi
for p in "${pids[@]}"; do wait "$p"; done
