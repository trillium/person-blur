#!/bin/bash
# bash scripts/autoresearch-bench.test.sh
# One lucky reading keeps nothing; steady memory growth fails the run. The cloud-box request: beside
# the metric the bench prints CPU time, peak memory and wall-clock time. The load-immunity request
# ("performance without having to deal with whether or not the computer is under load"): a busy
# machine measures like an idle one, and neither the up to 1.0% that load adds to a count nor a number
# from another day decides a change. Runs the real bench script in a scratch repository with scripts/
# and tuning/, with a cargo stand-in that succeeds and a measure.sh that replays readings from a file,
# one set per call: the build and the clip are not what these test.
set -uo pipefail
src=$(cd "$(dirname "$0")/.." && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/scripts" "$work/tuning" "$work/bin" "$work/.auto"
cp "$src/scripts/"{autoresearch-bench,build-ref,resource-guard,linux-setup}.sh "$work/scripts/"
printf '#!/bin/bash\necho "$PWD $*" >> "%s/built"\n' "$work" > "$work/bin/cargo"
cat > "$work/tuning/measure.sh" <<'M'
#!/bin/bash
# Prints the next line of $READINGS: "metric flicker quality mem_steady cpu_ms [software_gpu_instructions]".
dir=$(dirname "$0")/..
n=$(cat "$dir/calls" 2>/dev/null || echo 0)
echo $((n + 1)) > "$dir/calls"
case ${BENCH:-} in "" | target/*) echo change ;; .auto/kept/*) echo kept ;; *) echo "$BENCH" ;; esac >> "$dir/order"
read -r metric flicker quality mem cpu sw < <(sed -n "$((n + 1))p" "$dir/readings")
printf 'METRIC instructions_m_per_frame=%s\nMETRIC mask_flicker_pct=%s\nMETRIC quality_loss=%s\nMETRIC mem_steady_growth_mb=%s\nMETRIC cpu_ms_per_frame=%s\n' "$metric" "$flicker" "$quality" "$mem" "$cpu"
# As the bench prints them on a machine whose GPU is a software renderer.
[ -z "$sw" ] || printf 'METRIC software_gpu=1\nMETRIC software_gpu_instructions_m_per_frame=%s\n' "$sw"
M
# Stands in for scripts/arm64-count.sh, which needs an x86_64 box with qemu: prints the next of
# $ARM64_READINGS's counts, in the order the bench asks (the change's, then the kept code's).
cat > "$work/scripts/arm64-count.sh" <<'M'
#!/bin/bash
dir=$(dirname "$0")/..
n=$(cat "$dir/arm64calls" 2>/dev/null || echo 0)
echo $((n + 1)) > "$dir/arm64calls"
[ -n "${ARM64_ROOT:-}" ] && echo kept >> "$dir/arm64order" || echo change >> "$dir/arm64order"
echo "METRIC arm64_instructions_m_per_frame=$(sed -n "$((n + 1))p" "$dir/arm64readings")"
M
chmod +x "$work/bin/cargo" "$work/tuning/measure.sh" "$work/scripts/"*.sh
(cd "$work" && git init -q && git add scripts && git -c user.name=t -c user.email=t@example.com commit -q -m start)

fail=0
run() { # run <readings...>: prints the bench's stdout, stderr after it
  rm -f "$work/calls" "$work/order"
  printf '%s\n' "$@" > "$work/readings"
  (cd "$work" && env -u INFINITARY_LOAD_HOLD PATH="$work/bin:$PATH" ARM64_FILTER="${ARM64_FILTER:-0}" INFINITARY_LOAD_HOLD=1 AUTORESEARCH_SKIP_LINUX_SETUP=1 MIN_FREE_MEM_MIB="${FREE:-1}" MEMORY_WAIT_S=0 GUARD_POLL_S=0.2 scripts/autoresearch-bench.sh 2>&1)
  echo "exit=$?"
  echo "order=$(paste -sd, "$work/order" 2>/dev/null)"
}
expect() { # expect <name> <pattern> <output>
  if printf '%s' "$3" | grep -q -- "$2"; then echo "ok   $1"; else echo "FAIL $1: wanted /$2/ in:"; printf '%s\n' "$3"; fail=1; fi
}
expect_not() {
  if printf '%s' "$3" | grep -q -- "$2"; then echo "FAIL $1: found /$2/ in:"; printf '%s\n' "$3"; fail=1; else echo "ok   $1"; fi
}

# The counts below are real: one build (the kept code) and one with 6.6% fewer instructions, each run
# again and again on an M1 Max, idle and beside 20 busy loops and a compile. Idle they count 48.00 to
# 48.07 and 44.85 to 44.89.
log() { echo "{\"run\":1,\"status\":\"keep\",\"metric\":$1,\"segment\":0}" > "$work/.auto/log.jsonl"; }
floor="4.97 0.010 -16"
# The system this runs on has the bench's own settings for it; the other system's are given.
on_macos() { if [ "$(uname -s)" = Darwin ]; then run "$@"; else LOAD_ADDS=1.01 COUNTS_NEEDED=2 run "$@"; fi; }
on_linux() { if [ "$(uname -s)" = Linux ]; then run "$@"; else LOAD_ADDS=1 COUNTS_NEEDED=1 run "$@"; fi; }

log 48.004
out=$(on_macos "44.891 $floor 7.9" "48.016 $floor" "44.893 $floor" "48.004 $floor" "44.863 $floor")
expect "a keepable reading is counted in turn with the kept code" "^order=change,kept,change,kept,change$" "$out"
expect "and reported as its share of it" "^METRIC instructions_m_per_frame=44.863$" "$out"
expect "it prints the bench's CPU time per frame" "^METRIC cpu_ms_per_frame=7.9$" "$out"
expect "the bench run's peak memory" "^METRIC peak_rss_mb=[0-9][0-9]*$" "$out"
expect "and its wall-clock time" "^METRIC wall_s=[0-9][0-9]*\.[0-9]$" "$out"

# The kept code is built once, and again when another change has been kept.
commit() { git -C "$work" -c user.name=t -c user.email=t@example.com commit -q --allow-empty -m kept; }
kept_builds() { echo "kept builds: $(grep -c "/.auto/kept build" "$work/built")"; }
on_macos "44.891 $floor" "48.016 $floor" "44.893 $floor" "48.004 $floor" "44.863 $floor" > /dev/null
expect "the kept code's build is used again" "^kept builds: 1$" "$(kept_builds)"
commit
on_macos "44.891 $floor" "48.016 $floor" "44.893 $floor" "48.004 $floor" "44.863 $floor" > /dev/null
expect "but not once another commit is the kept code" "^kept builds: 2$" "$(kept_builds)"

# Counts follow until each side has shown its lowest twice; 48.004 * 44.966 / 48.131 = 44.847.
out=$(on_macos "45.331 $floor" "48.416 $floor" "45.331 $floor" "48.392 $floor" "44.984 $floor" "48.131 $floor" "44.966 $floor" "48.151 $floor" "44.988 $floor")
expect "under load the same change reads as it does idle" "^METRIC instructions_m_per_frame=44.847$" "$out"

# The kept code's counts under load less 0.7%: past the 0.5% margin, though the first reading is above
# the log's best. 48.004 * 47.824 / 48.161 = 47.668, which is 0.7% below 48.004.
out=$(on_macos "48.077 $floor" "48.173 $floor" "47.834 $floor" "48.161 $floor" "47.824 $floor")
expect "load cannot hide a gain" "^METRIC instructions_m_per_frame=47.668$" "$out"

# The same code against a best reading that was taken under load, 0.86% above its idle count.
log 48.416
out=$(on_macos "48.004 $floor" "48.016 $floor" "48.022 $floor" "48.004 $floor" "48.008 $floor")
expect "or make one up" "^METRIC instructions_m_per_frame=48.420$" "$out"

log 48.004
out=$(COUNT_ROUNDS=2 on_macos "48.032 $floor" "48.416 $floor" "48.131 $floor" "48.125 $floor" "48.392 $floor")
expect "counts that do not repeat decide nothing" "^exit=75$" "$out"
expect_not "and print no metric" "^METRIC" "$out"

out=$(on_macos "48.9 $floor")
expect "a reading worse by more than load adds is not repeated" "^order=change$" "$out"

# Callgrind's counts, which load does not move: 52.54 and 53.20 are one change undone and done.
log 53.20
out=$(on_linux "52.54 $floor" "53.20 $floor" "52.53 $floor")
expect "on Linux one count of each confirms a keep" "^order=change,kept,change$" "$out"
expect "and the change's own count is reported" "^METRIC instructions_m_per_frame=52.530$" "$out"
out=$(on_linux "53.19 $floor")
expect "on Linux a reading under the margin is final" "^order=change$" "$out"

log 56.0
out=$(run "57.5 4.97 0.010 -16")
expect_not "a hardware GPU's readings carry no software mark" "software_gpu" "$out"

# On a machine without a GPU, readings from its software renderer stay marked in what the loop records.
out=$(run "56.5 4.97 0.010 -16 7.9 1060.80")
expect "a software GPU's readings are marked" "^METRIC software_gpu=1$" "$out"
expect "and its own count passes through" "^METRIC software_gpu_instructions_m_per_frame=1060.80$" "$out"

if [ "$(uname -s)" = Linux ]; then
  # The cloud-box request: the loop runs on a Linux machine without a GPU, where the steady reading
  # is resident memory, 3.4 MiB on the unchanged code, so that reading must not fail the run.
  out=$(run "56.5 4.97 0.010 3.4")
  expect_not "on Linux the unchanged code's resident memory passes" "floor broken" "$out"
  out=$(run "55.5 4.97 0.010 13")
  expect "steady memory growth fails the run" "floor broken: mem_steady_growth_mb 13 above 12" "$out"
else
  out=$(run "55.5 4.97 0.010 3")
  expect "steady memory growth fails the run" "floor broken: mem_steady_growth_mb 3 above 0" "$out"
fi
expect_not "and prints no metric" "^METRIC" "$out"

out=$(run "55.5 5.5 0.010 -16")
expect "flicker above its floor fails the run" "floor broken: mask_flicker_pct" "$out"

rm "$work/.auto/log.jsonl"
out=$(run "55.5 4.97 0.010 -16")
expect "with no kept run there is nothing to beat, so one reading" "^order=change$" "$out"

# A load over half the processors for two minutes used to fail the experiment, which the loop logged as
# a crash and reverted. Linux reads its load from a file that no stand-in can replace here.
if [ "$(uname -s)" = Darwin ]; then
  printf '#!/bin/bash\n[ "$*" = "-n vm.loadavg" ] && echo "{ 400.00 400.00 400.00 }" || exec /usr/sbin/sysctl "$@"\n' > "$work/bin/sysctl"
  chmod +x "$work/bin/sysctl"
  out=$(run "55.5 4.97 0.010 -16")
  expect "a busy machine measures like an idle one" "^METRIC instructions_m_per_frame=55.5$" "$out"
  rm "$work/bin/sysctl"
fi
out=$(FREE=999999999 run "55.5 4.97 0.010 -16")
expect "a machine without memory is not measured" "^exit=75$" "$out"
expect "and the bench does not run" "^order=$" "$out"
expect_not "or print a metric" "^METRIC" "$out"

# The arm64 filter, with arm64 counts in the range the emulation reads: 41.28 for the kept code. Repeats of
# one build spread 0.50% (README), and the margin is 0.6%.
arm64() { # arm64 <count...>: the bench's counts of the change, then the kept code's; X86 holds quoted x86 readings
  rm -f "$work/arm64calls" "$work/arm64order"; [ -n "${KEEP_CACHE:-}" ] || rm -f "$work/.auto/kept.arm64"
  printf '%s\n' "$@" > "$work/arm64readings"
  eval "ARM64_FILTER=1 on_linux $X86" ; echo "arm64 order=$(paste -sd, "$work/arm64order" 2>/dev/null)"
}
log 53.20
X86='"52.54 $floor" "53.20 $floor" "52.53 $floor"'
out=$(arm64 41.60 41.28 41.29 41.61 41.60)
expect "a change that helps only x86 is not kept" "^exit=1$" "$out"
expect "the bench says why" "arm64 filter: not kept, the arm64 count rose from 41.28 to 41.60" "$out"
expect_not "and prints no metric" "^METRIC" "$out"
expect "after counting the change three times and the kept code twice" "^arm64 order=change,kept,kept,change,change$" "$out"
out=$(arm64 41.30 41.28 41.29)
expect "a rise within repeat noise (0.05%) is kept" "^METRIC arm64_instructions_m_per_frame=41.30$" "$out"
out=$(arm64 41.60 41.28 41.29 41.29)
expect "a noisy first count is counted again and the lowest decides" "^METRIC arm64_instructions_m_per_frame=41.29$" "$out"
expect "the x86 count is printed beside it" "^METRIC instructions_m_per_frame=52.530$" "$out"
out=$(arm64 40.90 41.28 41.29)
expect "a change that helps arm64 is kept" "^exit=0$" "$out"
expect "and counted against the kept code" "^arm64 order=change,kept,kept$" "$out"
X86='"53.19 $floor"'
out=$(arm64 99.0 41.28)
expect "a change that misses the x86 margin is not counted against the kept code" "^arm64 order=change$" "$out"
expect "but its arm64 count is still reported" "^METRIC arm64_instructions_m_per_frame=99.0$" "$out"
# The kept code's count is kept for its commit: the second change is counted alone, and counted against a
# new kept code once another commit is kept.
X86='"52.54 $floor" "53.20 $floor" "52.53 $floor"'
out=$(arm64 41.30 41.28 41.29)
out=$(KEEP_CACHE=1 arm64 41.31)
expect "the kept code's count is reused for its commit" "^arm64 order=change$" "$out"
commit
out=$(KEEP_CACHE=1 arm64 41.31 41.28 41.29)
expect "and made again once another commit is kept" "^arm64 order=change,kept,kept$" "$out"
out=$(arm64 41.30)
expect "a kept code that cannot be counted says nothing about the change: not measured" "^exit=75$" "$out"
out=$(ARM64_FILTER=0 on_linux "52.54 $floor" "53.20 $floor" "52.53 $floor")
expect_not "ARM64_FILTER=0 turns it off" "arm64" "$out"
exit $fail
