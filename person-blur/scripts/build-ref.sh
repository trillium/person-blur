#!/bin/bash
# Builds person-blur-bench from a commit in a folder of its own, so that it can run beside another
# build of it: scripts/autoresearch-bench.sh counts a change against the last kept code this way,
# and scripts/bench-ab.mjs times one commit against another.
#
#   scripts/build-ref.sh <commit> <folder>      the binary is <folder>/target/release/person-blur-bench
#
# With HARNESS set to a person-blur folder, the commit is measured by that folder's harness rather
# than its own, so two commits are measured the same way and one from before an option of the bench
# still has it. Where the commit's library does not fit that harness, it keeps its own.
#
# The folder keeps its target/, so a later build of another commit there compiles only person-blur.
set -euo pipefail
cd "$(dirname "$0")/.."
ref=$1
mkdir -p "$2"
dir=$(cd "$2" && pwd)
MEASURES=(src/bin/person-blur-bench.rs src/quality.rs src/usage.rs)

find "$dir" -mindepth 1 -maxdepth 1 ! -name target -exec rm -rf {} +
# -m gives each file the time of now: git archive's own is the commit's, and cargo would take an
# older commit's files for the ones it already built.
take() { git archive "$ref" "$@" | tar -xm -C "$dir"; }
build() { (cd "$dir" && CARGO_TARGET_DIR="$dir/target" cargo build --release --locked --bin person-blur-bench -q); }
take
if [ -n "${HARNESS:-}" ]; then
  for file in "${MEASURES[@]}"; do cat "$HARNESS/$file" >"$dir/$file"; done
  build 2>/dev/null && exit 0
  echo "$ref does not build with the harness of $HARNESS: it is measured by its own" >&2
  take "${MEASURES[@]}"
fi
build
