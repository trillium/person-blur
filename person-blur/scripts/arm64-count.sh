#!/bin/bash
# Counts the arm64 instructions of one frame on an x86_64 Linux box, under qemu's user-mode
# emulation (README, "arm64 under emulation"). Run scripts/arm64-emulation-setup.sh once first.
#
#   scripts/arm64-count.sh [--tests] [--variants FILE]
#
# Builds person-blur-bench for aarch64, then plays the clip twice at once under qemu-aarch64 with
# the counter plugin: FRAMES timed frames and 2 x FRAMES, each after WARMUP warm-up frames. The
# thread that calls the library is counted in both, and the difference over FRAMES is the count
# of one timed frame, with decoding, model loading and the warm-up cancelled out. Prints
#   METRIC arm64_instructions_m_per_frame=<millions>
# With --tests it first runs `cargo test --release` for aarch64 under the same emulation: the
# GPU/CPU parity tests and the unit tests that compare person-blur's ops with tract's to the bit,
# so a change that matches tract on x86 but not on arm64 fails here.
#
# The emulated CPU is QEMU_CPU (default neoverse-n1): NEON, fp16 and dot product, no SVE, like an
# M1. Two things on an M1 it cannot copy: tract's f32 matrix multiplies there run on Apple's AMX
# unit (macOS only), and the GPU there is Metal, not lavapipe.
set -euo pipefail
cd "$(dirname "$0")/.."
# ARM64_ROOT counts another checkout of person-blur (the bench's copy of the last kept code), with
# this script's emulation and options.
[ -z "${ARM64_ROOT:-}" ] || cd "$ARM64_ROOT"

DIR=${ARM64_EMU_DIR:-$HOME/.cache/person-blur-arm64}
QEMU=$DIR/qemu-aarch64
PLUGIN=$DIR/libqemu-insn-per-thread.so
QEMU_CPU=${QEMU_CPU:-neoverse-n1}
FRAMES=${FRAMES:-12}
WARMUP=${WARMUP:-3}
CLIP=${CLIP:-assets/speaker-720p30.mp4}
VARIANTS=tuning/candidate.toml
TESTS=
while [ $# -gt 0 ]; do
  case $1 in
    --tests) TESTS=1 ;;
    --variants) VARIANTS=$2; shift ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
  shift
done
[ -x "$QEMU" ] && [ -f "$PLUGIN" ] || { echo "run scripts/arm64-emulation-setup.sh first" >&2; exit 1; }

TARGET=aarch64-unknown-linux-gnu
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUNNER="$QEMU -cpu $QEMU_CPU"
# The arm64 loader and libraries come from multiarch packages under /.
export QEMU_LD_PREFIX=/
# Without it the first run compiles the shaders and later ones read Mesa's cache: different counts.
export MESA_SHADER_CACHE_DISABLE=true

if [ -n "$TESTS" ]; then
  tests_log=$(mktemp)
  if ! cargo test --release --target $TARGET -q >"$tests_log" 2>&1; then
    tail -n 30 "$tests_log" >&2
    rm -f "$tests_log"
    echo "arm64 tests failed" >&2
    exit 1
  fi
  rm -f "$tests_log"
fi

cargo build --release --target $TARGET --bin person-blur-bench -q
BENCH=target/$TARGET/release/person-blur-bench

out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
play() { # play FRAMES NAME
  "$QEMU" -cpu "$QEMU_CPU" -plugin "$PLUGIN,out=$out/$2.jsonl" "$BENCH" --clip "$CLIP" \
    --variants "$VARIANTS" --out "$out/$2" --frames "$1" --warmup "$WARMUP" --repeat 1 \
    --idle-seconds 0 --snapshots "" --no-quality >"$out/$2.log" 2>&1 \
    || { tail -n 20 "$out/$2.log" >&2; return 1; }
}
play "$FRAMES" short & short=$!
play $((2 * FRAMES)) long & long=$!
wait $short && wait $long || { echo "arm64 bench failed" >&2; exit 1; }

# The library's thread is the program's first: vcpu 0, seq 0.
main_count() { jq -s '[.[] | select(.vcpu == 0 and .seq == 0) | .insns] | first // empty' "$out/$1.jsonl"; }
a=$(main_count short) b=$(main_count long)
[ -n "$a" ] && [ -n "$b" ] || { echo "the counter wrote no count for the main thread" >&2; exit 1; }
echo "METRIC arm64_instructions_m_per_frame=$(awk -v a="$a" -v b="$b" -v n="$FRAMES" 'BEGIN { printf "%.3f", (b - a) / n / 1e6 }')"
