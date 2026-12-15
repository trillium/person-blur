#!/bin/bash
# The benchmark pi-autoresearch runs after every experiment (it is .auto/measure.sh's body).
# Release build, the GPU/CPU parity tests, then person-blur-bench on the 720p30 clip with
# at least 3 repeats. Prints the metric and quality_loss and exits 0, or exits 1 and prints
# neither when the quality floor is broken, which the loop records as a crash and reverts.
# Beside them it prints what the bench run cost, which the loop records without deciding on:
# cpu_ms_per_frame (the bench's own CPU time per timed frame), peak_rss_mb (the most resident memory
# the bench run held, polled by the guard) and wall_s (the bench run's wall-clock seconds).
# On a machine without a GPU, where the shaders run on Mesa's software renderer, it also passes on
# software_gpu=1 and software_gpu_instructions_m_per_frame, so the loop's log marks those readings
# as this CPU's work rather than a GPU's speed.
# The session lists quality_loss as a second objective only so that pi-autoresearch applies
# its keep margin (.pi/extensions/autoresearch-session/session.ts).
#
# Floor: the parity tests pass, and mask flicker (mask_flicker_pct) does not rise above
# FLICKER_MAX. 4.97 was the same in 10 of 10 unchanged runs, so 5.02 leaves room only for
# rounding. Output differing from a mask-256, every-frame reference is also a failure.
#
# The result does not depend on how busy the machine is (README, "Measuring on a busy machine"):
# - The metric is an instruction count, and nothing here waits for, or fails on, processor load.
# - A reading that would be kept is confirmed in turn with the last kept code (HEAD, built in
#   .auto/kept): change, kept code, change. The worse count of the change is compared with the kept
#   code's count from the same minutes as well as with the log's, which may be from another day.
# - Guards (scripts/resource-guard.sh) stop a build, test or bench that loops, hangs or grows past
#   MAX_RSS_MIB, by the work it did and never by the clock.
# - Exit 75 means not measured: the machine had too little free memory to start. It says nothing
#   about the change, so it is neither logged nor reverted.
# cpu_ms_per_frame, peak_rss_mb and wall_s are the worse of the change's two readings. They move with
# the load, which is why they decide nothing.
#
# Run from anywhere. When the Infinitary load line is present and no hold is inherited it re-runs
# itself inside `infinitary-load-axi run`, declaring the processors it uses (JOBS), so that it takes
# its turn among other heavy runs. Inside a hold (INFINITARY_LOAD_HOLD set, as in a night run) it
# runs directly, because a nested run from a detached spawn (pi-autoresearch's) is refused; that
# night's own hold must declare at least JOBS processors and 4096 MiB.
set -euo pipefail
cd "$(dirname "$0")/.."

JOBS=${JOBS:-8}
export CARGO_BUILD_JOBS=$JOBS
if [ -z "${INFINITARY_LOAD_HOLD:-}" ] && command -v infinitary-load-axi >/dev/null 2>&1; then
  exec infinitary-load-axi run --processors "$JOBS" --memory-mib 4096 -- "$0" "$@"
fi

REPEAT=${REPEAT:-3}
[ "$REPEAT" -ge 3 ] || { echo "REPEAT must be at least 3, got $REPEAT" >&2; exit 2; }
FLICKER_MAX=${FLICKER_MAX:-5.02}
QUALITY_MAX=${QUALITY_MAX:-0.011}
# mem_steady_growth_mb reads the footprint on macOS, which falls after warm-up: -18.8 to -8.0 MiB
# in ten runs of the unchanged code, so only a rise is growth. On Linux it reads resident memory,
# 2.1 to 3.6 MiB on the unchanged code: a one-time 3.5 MiB of shared memory appears in the first
# 100 timed frames. Its floor there sits the same 8 MiB above the highest unchanged reading.
if [ "$(uname -s)" = Linux ]; then
  MEM_STEADY_MAX_MB=${MEM_STEADY_MAX_MB:-12}
else
  MEM_STEADY_MAX_MB=${MEM_STEADY_MAX_MB:-0}
fi
# The session's keep margin (autoresearch.md): best kept / new must reach 1.005.
KEEP_RATIO=${KEEP_RATIO:-1.005}
LOG=${AUTORESEARCH_LOG:-.auto/log.jsonl}
KEPT_DIR=.auto/kept

# On a Linux box with no GPU, install the software Vulkan driver, ffmpeg and valgrind when missing.
scripts/linux-setup.sh

source scripts/resource-guard.sh
wait_for_memory || exit "$NOT_MEASURED"

tests_log="${TMPDIR:-/tmp}/autoresearch-tests.$$"
bench_log="${TMPDIR:-/tmp}/autoresearch-bench.$$"
trap 'rm -f "$tests_log" "$bench_log"' EXIT
guarded_run build cargo build --release --bin person-blur-bench -q
if ! guarded_run tests cargo test --release -q >"$tests_log" 2>&1; then
  tail -n 30 "$tests_log" >&2
  echo "floor broken: tests failed (GPU/CPU parity must hold)" >&2
  exit 1
fi

# One reading: sets metric, flicker, quality, mem_steady, cpu, peak_rss and wall, or exits 1 when
# the floor is broken. guarded_run runs outside a subshell so that its measurements reach here.
take_reading() {
  local readings
  guarded_run bench tuning/measure.sh >"$bench_log" && readings=$(grep '^METRIC ' "$bench_log") \
    || { echo "bench failed or printed no readings" >&2; exit 1; }
  reading() { printf '%s\n' "$readings" | sed -n "s/^METRIC $1=//p"; }
  flicker=$(reading mask_flicker_pct)
  quality=$(reading quality_loss)
  metric=$(reading instructions_m_per_frame)
  mem_steady=$(reading mem_steady_growth_mb)
  cpu=$(reading cpu_ms_per_frame)
  software_gpu=$(reading software_gpu)
  software_gpu_instructions=$(reading software_gpu_instructions_m_per_frame)
  peak_rss=$GUARD_PEAK_RSS_MIB
  wall=$GUARD_WALL_S
  [ -n "$flicker" ] && [ -n "$quality" ] && [ -n "$metric" ] || { echo "bench printed no readings" >&2; exit 1; }

  if awk -v v="$flicker" -v m="$FLICKER_MAX" 'BEGIN { exit !(v > m) }'; then
    echo "floor broken: mask_flicker_pct $flicker above $FLICKER_MAX" >&2
    exit 1
  fi
  if awk -v v="$quality" -v m="$QUALITY_MAX" 'BEGIN { exit !(v > m) }'; then
    echo "floor broken: quality_loss $quality above $QUALITY_MAX" >&2
    exit 1
  fi
  if [ -n "$mem_steady" ] && awk -v v="$mem_steady" -v m="$MEM_STEADY_MAX_MB" 'BEGIN { exit !(v > m) }'; then
    echo "floor broken: mem_steady_growth_mb $mem_steady above $MEM_STEADY_MAX_MB" >&2
    exit 1
  fi
}

# What the last kept code counts now, on this machine as it is: sets kept.
count_kept() {
  local readings
  guarded_run build scripts/build-ref.sh HEAD "$KEPT_DIR"
  guarded_run bench env BENCH="$KEPT_DIR/target/release/person-blur-bench" COUNT_ONLY=1 tuning/measure.sh >"$bench_log" \
    && readings=$(grep '^METRIC instructions_m_per_frame=' "$bench_log") \
    || { echo "the last kept code failed or printed no count" >&2; exit 1; }
  kept=${readings#*=}
}

# The best kept reading of the log's newest segment, empty before a baseline.
best_kept() {
  [ -f "$LOG" ] || return 0
  jq -Rn '[inputs | fromjson? | select(type == "object" and .status == "keep" and (.metric | type) == "number")]
    | (map(.segment // 0) | max) as $s | map(select((.segment // 0) == $s) | .metric) | min // empty' "$LOG"
}

worse() { awk -v a="$1" -v b="$2" 'BEGIN { print (a > b ? a : b) }'; }

take_reading
best=$(best_kept)
if [ -n "$best" ] && awk -v b="$best" -v v="$metric" -v r="$KEEP_RATIO" 'BEGIN { exit !(b / v >= r) }'; then
  first=$metric first_cpu=$cpu first_peak_rss=$peak_rss first_wall=$wall
  echo "reading $first would be kept (best kept $best): counting the kept code, then the change again" >&2
  count_kept
  take_reading
  metric=$(worse "$first" "$metric")
  echo "the change counts $metric at worst, the kept code $kept beside it" >&2
  # When the kept code itself now reads below the log's best, part of the change's gain is the
  # machine's (a new toolchain, say), not the change's. The loop compares what is printed here with
  # the log, so it gets the gain over the kept code in the log's terms.
  metric=$(awk -v m="$metric" -v k="$kept" -v b="$best" 'BEGIN { if (k < b) printf "%.2f", m * b / k; else print m }')
  [ -z "$cpu" ] || cpu=$(worse "$first_cpu" "$cpu")
  peak_rss=$(worse "$first_peak_rss" "$peak_rss")
  wall=$(worse "$first_wall" "$wall")
fi

echo "METRIC instructions_m_per_frame=$metric"
echo "METRIC quality_loss=$quality"
[ -z "$cpu" ] || echo "METRIC cpu_ms_per_frame=$cpu"
echo "METRIC peak_rss_mb=$peak_rss"
echo "METRIC wall_s=$wall"
[ -z "$software_gpu" ] || echo "METRIC software_gpu=$software_gpu"
[ -z "$software_gpu_instructions" ] || echo "METRIC software_gpu_instructions_m_per_frame=$software_gpu_instructions"
