#!/bin/bash
# Template for .auto/checks.sh (pi-autoresearch): keeps a code change from altering the output.
#   .auto/checks.sh --record   once, on the untouched branch, before the loop starts
#   .auto/checks.sh            after each experiment
# Runs the tests (GPU and CPU agree within 2 levels), clippy, and renders two stills of the
# clip on the CPU backend with the library defaults, which must match the stills recorded
# before the loop within 2 levels at most and 0.1 on average. tuning/candidate.toml does not
# affect this check, so it passes for a settings change too; quality is read by measure.sh.
set -euo pipefail
cd "$(dirname "$0")/.."

root=$PWD
stills="$root/.auto/reference-stills"
clip=assets/speaker-720p30.mp4
model=assets/selfie_segmentation_landscape.onnx
frames=(90 390)

cargo build --release --example still_reference -q
ref=target/release/examples/still_reference
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

render() { # render <dir>: the CPU backend's result for each still, into <dir>
  mkdir -p "$1"
  for n in "${frames[@]}"; do
    ffmpeg -v error -y -i "$clip" -vf "select=eq(n\,$n)" -frames:v 1 "$work/in$n.ppm"
    "$ref" render "$work/in$n.ppm" "$1/still$n.ppm" --frames 20 --model "$model"
  done
}

if [ "${1:-}" = "--record" ]; then
  rm -rf "$stills"
  render "$stills"
  echo "recorded ${#frames[@]} reference stills in $stills"
  exit 0
fi

[ -d "$stills" ] || { echo "no reference stills: run .auto/checks.sh --record on the untouched branch first" >&2; exit 1; }

cargo test --release -q 2>&1 | tail -n 15
[ "${PIPESTATUS[0]}" -eq 0 ] || exit 1
cargo clippy --release --all-targets -q -- -D warnings

render "$work/now"
for n in "${frames[@]}"; do
  echo "still $n: $("$ref" compare "$work/now/still$n.ppm" "$stills/still$n.ppm" --max 2 --mean 0.1)"
done
