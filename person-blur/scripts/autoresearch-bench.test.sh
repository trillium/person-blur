#!/bin/bash
# bash scripts/autoresearch-bench.test.sh
# Task DOTF-122: a reading that would be kept is measured a second time and the worse one is
# reported; steady memory growth fails the run. The cloud-box request: beside the metric the bench
# prints CPU time, peak memory and wall-clock time. Runs the real bench script in a scratch copy of
# scripts/ and tuning/, with a cargo stand-in that succeeds and a measure.sh that replays readings
# from a file, one set per call: the build and the clip are not what these test.
set -uo pipefail
src=$(cd "$(dirname "$0")/.." && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/scripts" "$work/tuning" "$work/bin" "$work/.auto"
cp "$src/scripts/autoresearch-bench.sh" "$src/scripts/resource-guard.sh" "$src/scripts/linux-setup.sh" "$work/scripts/"
printf '#!/bin/bash\nexit 0\n' > "$work/bin/cargo"
cat > "$work/tuning/measure.sh" <<'M'
#!/bin/bash
# Prints the next line of $READINGS: "metric flicker quality mem_steady cpu_ms [software_gpu_instructions]".
dir=$(dirname "$0")/..
n=$(cat "$dir/calls" 2>/dev/null || echo 0)
echo $((n + 1)) > "$dir/calls"
read -r metric flicker quality mem cpu sw < <(sed -n "$((n + 1))p" "$dir/readings")
printf 'METRIC instructions_m_per_frame=%s\nMETRIC mask_flicker_pct=%s\nMETRIC quality_loss=%s\nMETRIC mem_steady_growth_mb=%s\nMETRIC cpu_ms_per_frame=%s\n' "$metric" "$flicker" "$quality" "$mem" "$cpu"
# As the bench prints them on a machine whose GPU is a software renderer.
[ -z "$sw" ] || printf 'METRIC software_gpu=1\nMETRIC software_gpu_instructions_m_per_frame=%s\n' "$sw"
M
chmod +x "$work/bin/cargo" "$work/tuning/measure.sh" "$work/scripts/"*.sh

fail=0
run() { # run <readings...>: prints the bench's stdout, stderr after it
  rm -f "$work/calls"
  printf '%s\n' "$@" > "$work/readings"
  (cd "$work" && env -u INFINITARY_LOAD_HOLD PATH="$work/bin:$PATH" INFINITARY_LOAD_HOLD=1 AUTORESEARCH_SKIP_LINUX_SETUP=1 MIN_FREE_MEM_MIB=1 MAX_LOAD_PER_CPU=1000 GUARD_POLL_S=0.2 scripts/autoresearch-bench.sh 2>&1)
  echo "calls=$(cat "$work/calls")"
}
expect() { # expect <name> <pattern> <output>
  if printf '%s' "$3" | grep -q -- "$2"; then echo "ok   $1"; else echo "FAIL $1: wanted /$2/ in:"; printf '%s\n' "$3"; fail=1; fi
}
expect_not() {
  if printf '%s' "$3" | grep -q -- "$2"; then echo "FAIL $1: found /$2/ in:"; printf '%s\n' "$3"; fail=1; else echo "ok   $1"; fi
}

log='{"run":1,"status":"keep","metric":56.0,"segment":0}'
echo "$log" > "$work/.auto/log.jsonl"

out=$(run "55.5 4.97 0.010 -16 8.1" "55.9 4.97 0.010 -16 7.9")
expect "a keepable reading is measured twice" "calls=2" "$out"
expect "the worse reading is reported" "instructions_m_per_frame=55.9" "$out"
expect "and the worse CPU time" "^METRIC cpu_ms_per_frame=8.1$" "$out"

out=$(run "55.9 4.97 0.010 -16 7.9")
expect "a reading under the margin is measured once" "calls=1" "$out"
expect "it prints the bench's CPU time per frame" "^METRIC cpu_ms_per_frame=7.9$" "$out"
expect "the bench run's peak memory" "^METRIC peak_rss_mb=[0-9][0-9]*$" "$out"
expect "and its wall-clock time" "^METRIC wall_s=[0-9][0-9]*\.[0-9]$" "$out"

out=$(run "55.5 4.97 0.010 -16" "55.95 4.97 0.010 -16")
expect "a reading the second time shows no gain is reported at that" "instructions_m_per_frame=55.95" "$out"

out=$(run "56.5 4.97 0.010 -16")
expect_not "a worse reading is not repeated" "calls=2" "$out"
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
expect "with no kept run there is nothing to beat, so one reading" "calls=1" "$out"
exit $fail
