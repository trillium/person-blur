#!/bin/bash
# Template for .auto/measure.sh (pi-autoresearch). Copy it as it is:
#   mkdir -p .auto && cp tuning/measure.sh tuning/checks.sh tuning/prompt.md .auto/
# Plays the 600-frame 720p30 clip to the single variant in tuning/candidate.toml, REPEAT times,
# and prints the median of each reading, and the lowest instruction count, as METRIC lines. The candidate config lives in a
# tracked file because pi-autoresearch keeps .auto/ out of git.
# On macOS, instructions and cycles come from the bench's own rusage_info_v6 reading over the
# timed frames only, so decoding is not in them. Do not pass --power-sampler here: its reader
# thread would add instructions to every candidate alike but make the readings less steady.
# Linux gives most virtual machines no instruction counter, so there instructions_m_per_frame
# comes from a second, short run under valgrind's callgrind (the bench's --count-instructions):
# COUNT_FRAMES timed frames after COUNT_WARMUP, repeating to within a hundredth of a percent, 35
# seconds to 4.5 minutes on 4 cores. Without a GPU it also prints
# software_gpu_instructions_m_per_frame, the software renderer's own count, and the first run marks
# its readings with software_gpu=1. COUNT_ONLY=1 leaves that first run out on Linux, for a build of
# which only the count is wanted; on macOS both come from the one run.
set -euo pipefail
cd "$(dirname "$0")/.."

REPEAT=${REPEAT:-3}
VARIANTS=${VARIANTS:-tuning/candidate.toml}
BENCH=${BENCH:-target/release/person-blur-bench}
CLIP=${CLIP:-assets/speaker-720p30.mp4}
# Frames whose output is compared with the reference run's: spread over the clip.
SNAPSHOTS=${SNAPSHOTS:-30,150,300,450,570}

[ -f "$CLIP" ] || { echo "missing $CLIP" >&2; exit 1; }
log=$(mktemp)
trap 'rm -f "$log"; rm -rf "${out:-}"' EXIT
out=$(mktemp -d)

printf 'TIMING start build\n'
cargo build --release --bin person-blur-bench -q
printf 'TIMING end build\n'
os=$(uname -s)
if [ "$os" != Linux ] || [ -z "${COUNT_ONLY:-}" ]; then
  printf 'TIMING start benchmark\n'
  if ! "$BENCH" --clip "$CLIP" --variants "$VARIANTS" --out "$out" --repeat "$REPEAT" \
      --idle-seconds 2 --snapshots "$SNAPSHOTS" --metrics 2>"$log"; then
    tail -n 20 "$log" >&2
    exit 1
  fi
  printf 'TIMING end benchmark\n'
fi
if [ "$os" = Linux ]; then
  printf 'TIMING start count\n'
  if ! "$BENCH" --clip "$CLIP" --variants "$VARIANTS" --out "$out/count" --frames "${COUNT_FRAMES:-12}" \
      --warmup "${COUNT_WARMUP:-3}" --count-instructions --metrics 2>"$log"; then
    tail -n 20 "$log" >&2
    exit 1
  fi
  printf 'TIMING end count\n'
fi
