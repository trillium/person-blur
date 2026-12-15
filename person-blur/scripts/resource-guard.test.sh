#!/bin/bash
# bash scripts/resource-guard.test.sh
# Task DOTF-122: CPU and memory guarded. A run that hangs or grows without bound is stopped, a
# run that behaves keeps its own status.
# The cloud-box request: the bench runs on Linux and reports the peak memory and wall-clock time of
# its run. The same checks run on macOS and Linux.
# The load-immunity request ("performance without having to deal with whether or not the computer is
# under load"): how busy the machine is stops nothing, and a machine too full to measure on says so
# with its own status instead of failing the change.
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/resource-guard.sh
fail=0
check() { # check <name> <expected> <actual>
  if [ "$2" != "$3" ]; then echo "FAIL $1: expected $2, got $3"; fail=1; else echo "ok   $1"; fi
}
check_between() { # check_between <name> <low> <high> <actual>
  if awk -v l="$2" -v h="$3" -v v="$4" 'BEGIN { exit !(v != "" && v >= l && v <= h) }'; then echo "ok   $1"; else echo "FAIL $1: expected $2 to $3, got '$4'"; fail=1; fi
}

GUARD_POLL_S=0.2
guarded_run quick bash -c 'exit 3' 2>/dev/null; check "keeps the command's own status" 3 $?
EXPERIMENT_CPU_S=1 guarded_run spin bash -c 'while :; do :; done' 2>/dev/null; check "stops a command that loops without end" 124 $?
EXPERIMENT_STALL_S=2 guarded_run hang bash -c 'sleep 31 & wait' 2>/dev/null; check "stops a command that waits without end" 124 $?
sleep 0.3; check "leaves no child behind" 0 "$(pgrep -f 'sleep 31' | wc -l | tr -d ' ')"
MAX_RSS_MIB=50 guarded_run big perl -e '$x = "a" x (200 * 1048576); sleep 30' 2>/dev/null; check "stops a run over its memory" 125 $?
guarded_run nap sleep 1.5; check_between "measures the wall-clock time" 1.5 2.5 "$GUARD_WALL_S"
# 200 MiB held for a second, then a second at a few MiB: the peak is kept, not the last poll.
guarded_run grow bash -c 'perl -e '"'"'$x = "a" x (200 * 1048576); sleep 1'"'"'; sleep 1'
check_between "measures the peak memory" 200 1024 "$GUARD_PEAK_RSS_MIB"

# A busy machine gives a command a small share of a processor for a long time. This one works a tenth
# of the time, for longer than both limits: over in wall-clock time, under in work.
EXPERIMENT_CPU_S=2 EXPERIMENT_STALL_S=3 guarded_run slowed perl -MTime::HiRes=time,sleep -e '
  my $end = time + 5; while (time < $end) { my $t = time + 0.02; 1 while time < $t; sleep 0.18 }'
check "a slow command on a busy machine runs to its end" 0 $?

# person-blur-26: a command that ended while the guard was reading its processes made the guard exit 1
# with no message, which the loop took for a broken change; a busy machine stretches that gap. Here
# the command ends after the guard saw it running and before it lists the processes.
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
(
  set -euo pipefail
  eval "real$(declare -f _processes)"
  _processes() { touch "$work/looking"; sleep 0.5; real_processes; }
  guarded_run ends bash -c "until [ -e '$work/looking' ]; do sleep 0.05; done"
)
check "a command that ends while the guard looks keeps its status" 0 $?

MIN_FREE_MEM_MIB=999999999 MEMORY_WAIT_S=0 wait_for_memory 2>/dev/null; check "a machine short of memory is not measured" 75 $?
MIN_FREE_MEM_MIB=1 wait_for_memory; check "accepts a machine with room" 0 $?
exit $fail
