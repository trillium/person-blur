# Sourced by scripts/autoresearch-bench.sh: keeps one experiment from taking the machine.
# Both functions return non-zero with a reason on stderr.

# wait_for_headroom: before an experiment, wait until the machine has MIN_FREE_MEM_MIB free
# (free, inactive and speculative pages) and a one-minute load below MAX_LOAD_PER_CPU of its
# processors, for at most HEADROOM_WAIT_S seconds. A reading taken on a busy machine is noisy
# in cycles and times, and a build on a full one swaps.
wait_for_headroom() {
  local waited=0 free load cpus
  cpus=$(sysctl -n hw.ncpu)
  while :; do
    free=$(vm_stat | awk '/page size of/ { size = $8 } /Pages (free|inactive|speculative):/ { gsub(/\./, "", $NF); pages += $NF } END { printf "%d", pages * size / 1048576 }')
    load=$(sysctl -n vm.loadavg | awk '{ print $2 }')
    if [ "$free" -ge "${MIN_FREE_MEM_MIB:-4096}" ] \
      && awk -v l="$load" -v c="$cpus" -v m="${MAX_LOAD_PER_CPU:-0.5}" 'BEGIN { exit !(l <= c * m) }'; then
      return 0
    fi
    [ "$waited" -lt "${HEADROOM_WAIT_S:-120}" ] || {
      echo "no headroom after ${waited}s: ${free} MiB free (need ${MIN_FREE_MEM_MIB:-4096}), load $load on $cpus processors" >&2
      return 1
    }
    sleep 5
    waited=$((waited + 5))
  done
}

# guarded_run <label> <command...>: runs the command, and kills it and every process it started
# when it runs longer than EXPERIMENT_TIMEOUT_S, or when they together hold more than MAX_RSS_MIB
# of resident memory. The command's own status is returned otherwise.
guarded_run() {
  local label=$1 pid started rss tree
  shift
  "$@" &
  pid=$!
  started=$SECONDS
  while kill -0 "$pid" 2>/dev/null; do
    sleep "${GUARD_POLL_S:-1}"
    if [ $((SECONDS - started)) -ge "${EXPERIMENT_TIMEOUT_S:-600}" ]; then
      _guard_kill "$pid"
      echo "$label stopped: over ${EXPERIMENT_TIMEOUT_S:-600}s" >&2
      return 124
    fi
    rss=$(_tree_rss_mib "$pid")
    if [ "$rss" -gt "${MAX_RSS_MIB:-4096}" ]; then
      _guard_kill "$pid"
      echo "$label stopped: ${rss} MiB resident, over ${MAX_RSS_MIB:-4096}" >&2
      return 125
    fi
  done
  wait "$pid"
}

# Process ids of $1 and everything below it.
_tree() {
  ps -A -o pid=,ppid= | awk -v root="$1" '
    { parent[$1] = $2 }
    END { for (p in parent) { q = p; while (q != "" && q != 0) { if (q == root) { print p; break } q = parent[q] } } }'
}

_tree_rss_mib() {
  local ids
  ids=$(_tree "$1" | paste -sd, -)
  [ -n "$ids" ] || { echo 0; return; }
  ps -o rss= -p "$ids" | awk '{ kb += $1 } END { printf "%d", kb / 1024 }'
}

_guard_kill() {
  local ids
  ids=$(_tree "$1")
  # shellcheck disable=SC2086
  kill -KILL $ids 2>/dev/null || true
  wait "$1" 2>/dev/null || true
}
