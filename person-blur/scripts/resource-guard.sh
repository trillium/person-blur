# Sourced by scripts/autoresearch-bench.sh: keeps one experiment from taking the machine, and
# measures what it ran. Works on macOS and Linux.
#
# Nothing here looks at how busy the processors are or stops a command for taking long: the loop
# decides on instruction counts, which a busy machine does not move, so a load that could refuse or
# fail an experiment would be the one thing left that makes a keep depend on it.

# The status for "not measured": the machine, not the code, kept the experiment from running, so
# the result says nothing about the change (EX_TEMPFAIL in sysexits.h).
NOT_MEASURED=75

# wait_for_memory: before an experiment, wait until the machine has MIN_FREE_MEM_MIB free, for at
# most MEMORY_WAIT_S seconds, then give up with NOT_MEASURED and a reason on stderr. A build on a
# full machine swaps, which hurts whatever else is running.
wait_for_memory() {
  local waited=0 free
  while :; do
    free=$(_free_mib)
    [ "$free" -lt "${MIN_FREE_MEM_MIB:-4096}" ] || return 0
    [ "$waited" -lt "${MEMORY_WAIT_S:-120}" ] || {
      echo "not measured: ${free} MiB of memory free after ${waited}s, the experiment needs ${MIN_FREE_MEM_MIB:-4096}" >&2
      return "$NOT_MEASURED"
    }
    sleep 5
    waited=$((waited + 5))
  done
}

# guarded_run <label> <command...>: runs the command, and kills it and every process it started when
# - one of them has used EXPERIMENT_CPU_S seconds of processor time (a loop that does not end),
# - together they used under 2% of one processor over EXPERIMENT_STALL_S seconds (a wait that does
#   not end; the benchmark, the lightest step, uses about 15% while it plays the clip), or
# - together they hold more than MAX_RSS_MIB of resident memory.
# The first two count the command's own work, so on a busy machine it takes longer and still passes.
# It then returns 124 or 125 with a reason on stderr, and the command's own status otherwise.
# Afterwards GUARD_WALL_S holds the command's wall-clock seconds and GUARD_PEAK_RSS_MIB the most
# resident memory it and its processes held together at one poll, every GUARD_POLL_S, so a peak
# shorter than a poll can go unseen. Call it outside a subshell to read them.
guarded_run() {
  local label=$1 pid rss cpu busiest t0 rc=0 reason mark_cpu=0 mark_at=$SECONDS
  shift
  GUARD_PEAK_RSS_MIB=0
  GUARD_WALL_S=
  t0=$(_now)
  "$@" &
  pid=$!
  while kill -0 "$pid" 2>/dev/null; do
    sleep "${GUARD_POLL_S:-1}"
    read -r rss cpu busiest < <(_tree_usage "$pid")
    [ "$rss" -le "$GUARD_PEAK_RSS_MIB" ] || GUARD_PEAK_RSS_MIB=$rss
    # A child that ends takes its seconds out of the sum, so a fall is progress too.
    if awk -v c="$cpu" -v m="$mark_cpu" -v s="${EXPERIMENT_STALL_S:-300}" 'BEGIN { d = c - m; exit !((d < 0 ? -d : d) >= s * 0.02) }'; then
      mark_cpu=$cpu mark_at=$SECONDS
    fi
    reason=
    if [ "${busiest%.*}" -ge "${EXPERIMENT_CPU_S:-900}" ]; then
      rc=124 reason="one process used over ${EXPERIMENT_CPU_S:-900}s of processor time"
    elif [ $((SECONDS - mark_at)) -ge "${EXPERIMENT_STALL_S:-300}" ]; then
      rc=124 reason="it did next to nothing for ${EXPERIMENT_STALL_S:-300}s"
    elif [ "$rss" -gt "${MAX_RSS_MIB:-4096}" ]; then
      rc=125 reason="${rss} MiB resident, over ${MAX_RSS_MIB:-4096}"
    fi
    if [ -n "$reason" ]; then
      _guard_kill "$pid"
      echo "$label stopped: $reason" >&2
      return "$rc"
    fi
  done
  wait "$pid" || rc=$?
  GUARD_WALL_S=$(awk -v a="$t0" -v b="$(_now)" 'BEGIN { printf "%.1f", b - a }')
  return "$rc"
}

case $(uname -s) in
  Darwin)
    # Free, inactive and speculative pages: what macOS can hand out without swapping.
    _free_mib() {
      vm_stat | awk '/page size of/ { size = $8 } /Pages (free|inactive|speculative):/ { gsub(/\./, "", $NF); pages += $NF } END { printf "%d", pages * size / 1048576 }'
    }
    # Every process: its id, its parent's, resident KiB and processor seconds. ps gives the seconds as
    # minutes:seconds.hundredths, and the minutes run on past 60.
    _processes() { ps -A -o pid=,ppid=,rss=,time= | awk '{ split($4, t, ":"); print $1, $2, $3, t[1] * 60 + t[2] }'; }
    ;;
  Linux)
    # MemAvailable is the kernel's own estimate of what can be handed out without swapping.
    _free_mib() { awk '/^MemAvailable:/ { printf "%d", $2 / 1024 }' /proc/meminfo; }
    # As above, from /proc: ps here gives whole seconds, in which a command that gets a small share of a
    # busy processor looks idle. The fields count from after the name, which may hold spaces. cat goes on
    # past a process that has just ended.
    _processes() {
      cat /proc/[0-9]*/stat 2>/dev/null | awk -v tick="$(getconf CLK_TCK)" -v page="$(getconf PAGESIZE)" '
        { id = $1; sub(/.*\) /, ""); print id, $2, $22 * page / 1024, ($12 + $13) / tick }'
    }
    ;;
  *)
    echo "resource-guard.sh: no readings for $(uname -s); it supports macOS and Linux" >&2
    return 1
    ;;
esac

# Seconds since the epoch, with a fraction. macOS's /bin/bash is 3.2, which has no
# EPOCHREALTIME, and its date has no %N, so there it asks perl.
_now() {
  if [ -n "${EPOCHREALTIME:-}" ]; then
    printf '%s\n' "${EPOCHREALTIME/,/.}"
  else
    perl -MTime::HiRes=time -e 'printf "%.6f\n", time'
  fi
}

# Process ids of $1 and everything below it.
_tree() {
  _processes | awk -v root="$1" '
    { parent[$1] = $2 }
    END { for (p in parent) { q = p; while (q != "" && q != 0) { if (q == root) { print p; break } q = parent[q] } } }'
}

# What $1 and everything below it hold and have used: resident MiB, processor seconds together, and
# the processor seconds of the one that used most. Zeros once it has ended.
_tree_usage() {
  _processes | awk -v root="$1" '
    { parent[$1] = $2; rss[$1] = $3; cpu[$1] = $4 }
    END {
      for (p in parent) {
        q = p
        while (q != "" && q != 0 && q != root) q = parent[q]
        if (q != root) continue
        kb += rss[p]; total += cpu[p]
        if (cpu[p] > most) most = cpu[p]
      }
      printf "%d %.2f %.2f\n", kb / 1024, total, most
    }'
}

_guard_kill() {
  local ids
  ids=$(_tree "$1")
  # shellcheck disable=SC2086
  kill -KILL $ids 2>/dev/null || true
  wait "$1" 2>/dev/null || true
}
