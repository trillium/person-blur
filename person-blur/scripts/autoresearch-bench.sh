#!/bin/bash
# The benchmark pi-autoresearch runs after every experiment (it is .auto/measure.sh's body).
# Release build, the GPU/CPU parity tests, then person-blur-bench on the 720p30 clip with
# at least 3 repeats. Prints the metric and quality_loss and exits 0, or exits 1 and prints
# neither when the quality floor is broken, which the loop records as a crash and reverts.
# The session lists quality_loss as a second objective only so that pi-autoresearch applies
# its keep margin (.pi/extensions/autoresearch-session/session.ts).
#
# Floor: the parity tests pass, and mask flicker (mask_flicker_pct) does not rise above
# FLICKER_MAX. 4.97 was the same in 10 of 10 unchanged runs, so 5.02 leaves room only for
# rounding. Output differing from a mask-256, every-frame reference is also a failure.
#
# Run from anywhere. When the Infinitary load line is present and no hold is inherited it re-runs
# itself inside `infinitary-load-axi run --processors 20`, so other heavy runs wait and the reading
# is clean. Inside a hold (INFINITARY_LOAD_HOLD set, as in a night run) it runs directly, because a
# nested run from a detached spawn (pi-autoresearch's) is refused; that night's own hold must
# declare at least 20 processors and 4096 MiB.
set -euo pipefail
cd "$(dirname "$0")/.."

if [ -z "${INFINITARY_LOAD_HOLD:-}" ] && command -v infinitary-load-axi >/dev/null 2>&1; then
  exec infinitary-load-axi run --processors 20 --memory-mib 4096 -- "$0" "$@"
fi

REPEAT=${REPEAT:-3}
[ "$REPEAT" -ge 3 ] || { echo "REPEAT must be at least 3, got $REPEAT" >&2; exit 2; }
FLICKER_MAX=${FLICKER_MAX:-5.02}
QUALITY_MAX=${QUALITY_MAX:-0.011}

cargo build --release --bin person-blur-bench -q
if ! cargo test --release -q >"${TMPDIR:-/tmp}/autoresearch-tests.$$" 2>&1; then
  tail -n 30 "${TMPDIR:-/tmp}/autoresearch-tests.$$" >&2
  rm -f "${TMPDIR:-/tmp}/autoresearch-tests.$$"
  echo "floor broken: tests failed (GPU/CPU parity must hold)" >&2
  exit 1
fi
rm -f "${TMPDIR:-/tmp}/autoresearch-tests.$$"

readings=$(REPEAT=$REPEAT tuning/measure.sh | grep '^METRIC ')
reading() { printf '%s\n' "$readings" | sed -n "s/^METRIC $1=//p"; }

flicker=$(reading mask_flicker_pct)
quality=$(reading quality_loss)
metric=$(reading instructions_m_per_frame)
[ -n "$flicker" ] && [ -n "$quality" ] && [ -n "$metric" ] || { echo "bench printed no readings" >&2; exit 1; }

if awk -v v="$flicker" -v m="$FLICKER_MAX" 'BEGIN { exit !(v > m) }'; then
  echo "floor broken: mask_flicker_pct $flicker above $FLICKER_MAX" >&2
  exit 1
fi
if awk -v v="$quality" -v m="$QUALITY_MAX" 'BEGIN { exit !(v > m) }'; then
  echo "floor broken: quality_loss $quality above $QUALITY_MAX" >&2
  exit 1
fi

echo "METRIC instructions_m_per_frame=$metric"
echo "METRIC quality_loss=$quality"
