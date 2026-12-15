#!/bin/bash
# bash scripts/autoresearch-bench.test.sh
# Task DOTF-122: a reading that would be kept is measured a second time and the worse one is
# reported; steady memory growth fails the run. The cloud-box request: beside the metric the bench
# prints CPU time, peak memory and wall-clock time. The load-immunity request ("performance without
# having to deal with whether or not the computer is under load"): a busy machine measures like an
# idle one, and a change is kept on its count beside the kept code's, not on a number from another
# day. Runs the real bench script in a scratch repository with scripts/ and tuning/, with a cargo
# stand-in that succeeds and a measure.sh that replays readings from a file, one set per call: the
# build and the clip are not what these test.
set -uo pipefail
src=$(cd "$(dirname "$0")/.." && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/scripts" "$work/tuning" "$work/bin" "$work/.auto"
cp "$src/scripts/"{autoresearch-bench,build-ref,resource-guard,linux-setup}.sh "$work/scripts/"
printf '#!/bin/bash\nexit 0\n' > "$work/bin/cargo"
cat > "$work/tuning/measure.sh" <<'M'
#!/bin/bash
# Prints the next line of $READINGS: "metric flicker quality mem_steady cpu_ms [software_gpu_instructions]".
dir=$(dirname "$0")/..
n=$(cat "$dir/calls" 2>/dev/null || echo 0)
echo $((n + 1)) > "$dir/calls"
case ${BENCH:-} in "") echo change ;; .auto/kept/*) echo kept ;; *) echo "$BENCH" ;; esac >> "$dir/order"
read -r metric flicker quality mem cpu sw < <(sed -n "$((n + 1))p" "$dir/readings")
printf 'METRIC instructions_m_per_frame=%s\nMETRIC mask_flicker_pct=%s\nMETRIC quality_loss=%s\nMETRIC mem_steady_growth_mb=%s\nMETRIC cpu_ms_per_frame=%s\n' "$metric" "$flicker" "$quality" "$mem" "$cpu"
# As the bench prints them on a machine whose GPU is a software renderer.
[ -z "$sw" ] || printf 'METRIC software_gpu=1\nMETRIC software_gpu_instructions_m_per_frame=%s\n' "$sw"
M
chmod +x "$work/bin/cargo" "$work/tuning/measure.sh" "$work/scripts/"*.sh
(cd "$work" && git init -q && git add scripts && git -c user.name=t -c user.email=t@example.com commit -q -m start)

fail=0
run() { # run <readings...>: prints the bench's stdout, stderr after it
  rm -f "$work/calls" "$work/order"
  printf '%s\n' "$@" > "$work/readings"
  (cd "$work" && env -u INFINITARY_LOAD_HOLD PATH="$work/bin:$PATH" INFINITARY_LOAD_HOLD=1 AUTORESEARCH_SKIP_LINUX_SETUP=1 MIN_FREE_MEM_MIB="${FREE:-1}" MEMORY_WAIT_S=0 GUARD_POLL_S=0.2 scripts/autoresearch-bench.sh 2>&1)
  echo "exit=$?"
  echo "order=$(paste -sd, "$work/order" 2>/dev/null)"
}
expect() { # expect <name> <pattern> <output>
  if printf '%s' "$3" | grep -q -- "$2"; then echo "ok   $1"; else echo "FAIL $1: wanted /$2/ in:"; printf '%s\n' "$3"; fail=1; fi
}
expect_not() {
  if printf '%s' "$3" | grep -q -- "$2"; then echo "FAIL $1: found /$2/ in:"; printf '%s\n' "$3"; fail=1; else echo "ok   $1"; fi
}

log='{"run":1,"status":"keep","metric":56.0,"segment":0}'
echo "$log" > "$work/.auto/log.jsonl"

out=$(run "55.5 4.97 0.010 -16 8.1" "56.0 4.97 0.010 -16 8.0" "55.6 4.97 0.010 -16 7.9")
expect "a keepable reading is confirmed in turn with the kept code" "^order=change,kept,change$" "$out"
expect "the change's worse reading is reported" "^METRIC instructions_m_per_frame=55.6$" "$out"
expect "and its worse CPU time" "^METRIC cpu_ms_per_frame=8.1$" "$out"

out=$(run "55.9 4.97 0.010 -16 7.9")
expect "a reading under the margin is measured once" "^order=change$" "$out"
expect "it prints the bench's CPU time per frame" "^METRIC cpu_ms_per_frame=7.9$" "$out"
expect "the bench run's peak memory" "^METRIC peak_rss_mb=[0-9][0-9]*$" "$out"
expect "and its wall-clock time" "^METRIC wall_s=[0-9][0-9]*\.[0-9]$" "$out"

out=$(run "55.5 4.97 0.010 -16" "56.0 4.97 0.010 -16" "55.95 4.97 0.010 -16")
expect "a reading the second time shows no gain is reported at that" "^METRIC instructions_m_per_frame=55.95$" "$out"

# The log's 56.0 is from before a toolchain update, say: the kept code now counts 55.5 as well, so the
# change gains nothing and must read as the log's best, not 0.9% below it.
out=$(run "55.5 4.97 0.010 -16" "55.5 4.97 0.010 -16" "55.5 4.97 0.010 -16")
expect "a gain the kept code shows too is not the change's" "^METRIC instructions_m_per_frame=56.00$" "$out"
# 1% below the kept code of now: 55.5 * 0.99 = 54.945, which is 1% below the log's 56.0 in its terms.
out=$(run "54.945 4.97 0.010 -16" "55.5 4.97 0.010 -16" "54.945 4.97 0.010 -16")
expect "a gain over the kept code of now is reported in the log's terms" "^METRIC instructions_m_per_frame=55.44$" "$out"

out=$(run "56.5 4.97 0.010 -16")
expect "a worse reading is not repeated" "^order=change$" "$out"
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
  out=$(HEADROOM_WAIT_S=0 run "55.5 4.97 0.010 -16")
  expect "a busy machine measures like an idle one" "^METRIC instructions_m_per_frame=55.5$" "$out"
  rm "$work/bin/sysctl"
fi
out=$(FREE=999999999 run "55.5 4.97 0.010 -16")
expect "a machine without memory is not measured" "^exit=75$" "$out"
expect "and the bench does not run" "^order=$" "$out"
expect_not "or print a metric" "^METRIC" "$out"
exit $fail
