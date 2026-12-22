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
# - Other programs add to a run's count on macOS, by up to 1.0%, and never take any away. So a reading
#   is the lowest of its runs, and one that would be kept, or would be but for that 1.0%, is not
#   decided by itself: it is counted in turn with the last kept code (HEAD, built in .auto/kept) until
#   each has shown its lowest count twice. What is printed is the change's lowest count in the log's
#   terms: the log's best reading times the change's share of the kept code's lowest count, so load
#   that raises both, or a machine that has changed since the log's reading, cancels out.
# - Guards (scripts/resource-guard.sh) stop a build, test or bench that loops, hangs or grows past
#   MAX_RSS_MIB, by the work it did and never by the clock.
# - Exit 75 means not measured: the machine had too little free memory to start, or the counts did not
#   repeat in COUNT_ROUNDS rounds. It says nothing about the change, so it is neither logged nor
#   reverted.
# cpu_ms_per_frame, peak_rss_mb and wall_s move with the load, which is why they decide nothing.
#
# arm64 filter (README, "arm64 under emulation"): where scripts/arm64-emulation-setup.sh has been run
# (or ARM64_FILTER=1), the bench also prints arm64_instructions_m_per_frame, the change's count under
# qemu's arm64 emulation, beside the x86 one. A change that would be kept on x86 but raises the arm64
# count of the last kept code by more than ARM64_MARGIN_PCT exits 1, like a broken floor, so the loop
# does not keep it. The count is a filter and never the score: the Studio's comparison confirms a
# kept change before it merges. ARM64_FILTER=0 turns it off.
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
# The most that other programs add to a run's count, as a factor, and how many counts a side needs
# before its lowest is believed. One build on an M1 Max counted 48.00 to 48.07 idle and 48.13 to 48.42
# beside 20 busy loops and a compile; callgrind's count on Linux does not move with load.
if [ "$(uname -s)" = Linux ]; then
  LOAD_ADDS=${LOAD_ADDS:-1} COUNTS_NEEDED=${COUNTS_NEEDED:-1}
else
  LOAD_ADDS=${LOAD_ADDS:-1.01} COUNTS_NEEDED=${COUNTS_NEEDED:-2}
fi
COUNT_ROUNDS=${COUNT_ROUNDS:-12}
# 20 repeats of one build under emulation spread 0.50% (README), and noise moves a count either way. So
# a rejection needs the lowest of up to three counts of the change to sit above the kept code's lowest
# of two by more than 0.6%, past that spread.
ARM64_MARGIN_PCT=${ARM64_MARGIN_PCT:-0.6}
ARM64_EMU_DIR=${ARM64_EMU_DIR:-$HOME/.cache/person-blur-arm64}
case ${ARM64_FILTER:-auto} in
  0) arm64_filter= ;;
  1) arm64_filter=1 ;;
  *) [ "$(uname -s)-$(uname -m)" = Linux-x86_64 ] && [ -x "$ARM64_EMU_DIR/qemu-aarch64" ] && arm64_filter=1 || arm64_filter= ;;
esac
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

# One count of one build, without the rest of a reading: sets count.
count_once() { # count_once <bench binary>
  guarded_run bench env BENCH="$1" REPEAT=1 COUNT_ONLY=1 tuning/measure.sh >"$bench_log" \
    && count=$(sed -n 's/^METRIC instructions_m_per_frame=//p' "$bench_log") && [ -n "$count" ] \
    || { echo "counting $1 failed or printed no count" >&2; exit 1; }
}

# The last kept code's own build, made once per kept commit.
build_kept() {
  local commit
  commit=$(git rev-parse HEAD)
  [ "$(cat "$KEPT_DIR.commit" 2>/dev/null)" != "$commit" ] || return 0
  guarded_run build scripts/build-ref.sh "$commit" "$KEPT_DIR"
  echo "$commit" >"$KEPT_DIR.commit"
}

lowest() { printf '%s\n' $1 | sort -n | head -n 1; }

# Whether the lowest of these counts is believed: there are enough, and the next one is within 0.1%.
# Beside the busy loops, the two lowest of one build's five counts lay at most 0.06% apart.
repeats() {
  printf '%s\n' $1 | sort -n | awk -v need="$COUNTS_NEEDED" '
    NF { n++ } n == 1 { low = $1 } n == 2 { next_low = $1 }
    END { exit !(n >= need && (n == 1 || next_low <= low * 1.001)) }'
}

# The best kept reading of the log's newest segment, empty before a baseline.
best_kept() {
  [ -f "$LOG" ] || return 0
  jq -Rn '[inputs | fromjson? | select(type == "object" and .status == "keep" and (.metric | type) == "number")]
    | (map(.segment // 0) | max) as $s | map(select((.segment // 0) == $s) | .metric) | min // empty' "$LOG"
}

# The lowest of N arm64 counts of the code in this folder, or of ARM64_ROOT's: sets arm64.
arm64_lowest() {
  local lowest_count n=$1 i
  arm64_once
  lowest_count=$arm64
  for ((i = 1; i < n; i++)); do
    arm64_once
    lowest_count=$(lowest "$lowest_count $arm64")
  done
  arm64=$lowest_count
}

# One arm64 count of the code in this folder, or of ARM64_ROOT's: sets arm64.
# arm64_fail is the exit code of a failed count: 1 for the change's own, NOT_MEASURED for the kept code's,
# which says nothing about the change.
arm64_fail=1
arm64_once() {
  guarded_run arm64 scripts/arm64-count.sh >"$bench_log" 2>&1 \
    && arm64=$(sed -n 's/^METRIC arm64_instructions_m_per_frame=//p' "$bench_log") && [ -n "$arm64" ] \
    || { tail -n 20 "$bench_log" >&2; echo "arm64 count failed (scripts/arm64-emulation-setup.sh run?)" >&2; exit "$arm64_fail"; }
}

take_reading
best=$(best_kept)
if [ -n "$best" ] && awk -v b="$best" -v v="$metric" -v r="$KEEP_RATIO" -v l="$LOAD_ADDS" 'BEGIN { exit !(b / v * l >= r) }'; then
  echo "reading $metric is near or past the margin (best kept $best): counting it in turn with the kept code" >&2
  build_kept
  # The reading itself is left out: it is from before the kept code was built, so maybe from another load.
  changed= kept=
  round=0
  until repeats "$kept" && repeats "$changed"; do
    [ $((round += 1)) -le "$COUNT_ROUNDS" ] || {
      echo "not measured: the counts did not repeat in $COUNT_ROUNDS rounds (kept code:$kept, change:$changed)" >&2
      exit "$NOT_MEASURED"
    }
    count_once "$KEPT_DIR/target/release/person-blur-bench"
    kept="$kept $count"
    count_once target/release/person-blur-bench
    changed="$changed $count"
  done
  echo "kept code:$kept, change:$changed" >&2
  metric=$(awk -v m="$(lowest "$changed")" -v k="$(lowest "$kept")" -v b="$best" 'BEGIN { printf "%.3f", b * m / k }')
fi

arm64=
if [ -n "$arm64_filter" ]; then
  arm64_once
  if [ -n "$best" ] && awk -v b="$best" -v v="$metric" -v r="$KEEP_RATIO" 'BEGIN { exit !(b / v >= r) }'; then
    build_kept
    # The kept code's lowest of two counts is kept for its commit, so later changes are not counted against a new one each time.
    if [ "$(cut -f1 "$KEPT_DIR.arm64" 2>/dev/null)" != "$(cat "$KEPT_DIR.commit")" ]; then
      change_arm64=$arm64
      arm64_fail=$NOT_MEASURED ARM64_ROOT=$(pwd)/$KEPT_DIR arm64_lowest 2
      printf '%s\t%s\n' "$(cat "$KEPT_DIR.commit")" "$arm64" >"$KEPT_DIR.arm64"
      arm64=$change_arm64
    fi
    kept_arm64=$(cut -f2 "$KEPT_DIR.arm64")
    # A first count over the margin is counted again before it rejects anything.
    for recount in 1 2; do
      awk -v c="$arm64" -v k="$kept_arm64" -v m="$ARM64_MARGIN_PCT" 'BEGIN { exit !(c > k * (1 + m / 100)) }' || break
      first=$arm64
      arm64_once
      arm64=$(lowest "$first $arm64")
    done
    echo "arm64 filter: change $arm64, kept code $kept_arm64 (million instructions per frame)" >&2
    if awk -v c="$arm64" -v k="$kept_arm64" -v m="$ARM64_MARGIN_PCT" 'BEGIN { exit !(c > k * (1 + m / 100)) }'; then
      echo "arm64 filter: not kept, the arm64 count rose from $kept_arm64 to $arm64, past the $ARM64_MARGIN_PCT% margin though x86 fell" >&2
      exit 1
    fi
  fi
fi

echo "METRIC instructions_m_per_frame=$metric"
[ -z "$arm64" ] || echo "METRIC arm64_instructions_m_per_frame=$arm64"
echo "METRIC quality_loss=$quality"
[ -z "$cpu" ] || echo "METRIC cpu_ms_per_frame=$cpu"
echo "METRIC peak_rss_mb=$peak_rss"
echo "METRIC wall_s=$wall"
[ -z "$software_gpu" ] || echo "METRIC software_gpu=$software_gpu"
[ -z "$software_gpu_instructions" ] || echo "METRIC software_gpu_instructions_m_per_frame=$software_gpu_instructions"
