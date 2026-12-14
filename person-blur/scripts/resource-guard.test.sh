#!/bin/bash
# bash scripts/resource-guard.test.sh
# Task DOTF-122: CPU and memory guarded. A run that hangs or grows without bound is stopped, a
# run that behaves keeps its own status, and a busy machine is refused.
# The cloud-box request: the bench runs on Linux and reports the peak memory and wall-clock time of
# its run. The same checks run on macOS and Linux.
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
EXPERIMENT_TIMEOUT_S=1 guarded_run slow bash -c 'sleep 30 & wait' 2>/dev/null; check "stops a run over its time" 124 $?
sleep 0.3; check "leaves no child behind" 0 "$(pgrep -f 'sleep 30' | wc -l | tr -d ' ')"
MAX_RSS_MIB=50 guarded_run big perl -e '$x = "a" x (200 * 1048576); sleep 30' 2>/dev/null; check "stops a run over its memory" 125 $?
guarded_run nap sleep 1.5; check_between "measures the wall-clock time" 1.5 2.5 "$GUARD_WALL_S"
# 200 MiB held for a second, then a second at a few MiB: the peak is kept, not the last poll.
guarded_run grow bash -c 'perl -e '"'"'$x = "a" x (200 * 1048576); sleep 1'"'"'; sleep 1'
check_between "measures the peak memory" 200 1024 "$GUARD_PEAK_RSS_MIB"
MIN_FREE_MEM_MIB=999999999 HEADROOM_WAIT_S=0 wait_for_headroom 2>/dev/null; check "refuses a machine short of memory" 1 $?
# An idle Linux machine can read a load of exactly 0.00, which a limit of 0 accepts.
MAX_LOAD_PER_CPU=-1 HEADROOM_WAIT_S=0 wait_for_headroom 2>/dev/null; check "refuses a machine over its load" 1 $?
MIN_FREE_MEM_MIB=1 MAX_LOAD_PER_CPU=1000 wait_for_headroom; check "accepts a machine with room" 0 $?
exit $fail
