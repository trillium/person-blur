#!/bin/bash
# Puts the box on the tailnet for as long as it needs the beads server, and takes it off again.
#
#   autoresearch-box/tailnet.sh up      join, then forward 127.0.0.1:$BEADS_LOCAL_PORT to the beads server
#   autoresearch-box/tailnet.sh down    log out and stop; safe to call when not up
#   autoresearch-box/tailnet.sh status
#
#   TS_AUTHKEY        an auth key that is tagged and ephemeral (reusable, so the deliver step can join
#                     again), or an OAuth client secret ending in ?ephemeral=true&preauthorized=true.
#                     It is written to a 0600 file for `tailscale up --auth-key=file:` and deleted
#                     once up returns, so it is never on a command line.
#   TS_TAG            the tag the node must carry (default tag:autoresearch). An auth key brings its
#                     own tags; an OAuth client secret asks for this one. Either way the box leaves
#                     again when it comes up without it, so an untagged key never gives the box a
#                     user's access.
#   TS_CONTROL_URL    another control server (the tests use a local headscale); default Tailscale's
#   TAILNET_MODE      auto (default): a kernel TUN interface when /dev/net/tun exists and the box has
#                     root, otherwise userspace networking; or tun, or userspace
#   TAILNET_DIR       socket, logs and pids (default $AUTORESEARCH_RUN_DIR/tailnet)
#   BEADS_HOST, BEADS_PORT   the beads server's tailnet address and port (port default 3307)
#   BEADS_LOCAL_PORT  the forward's local port (default 13307)
#
# The node is ephemeral twice over: tailscaled keeps its state in memory (--state=mem:), which
# registers it as ephemeral, and logs out when it exits; `down` logs out first, which removes an
# ephemeral node from the tailnet at once. It runs with --shields-up, so nothing on the tailnet can
# connect to the box, and accepts no routes or DNS. What it may reach is the tag's business in the
# tailnet policy file: see tailnet-policy.hujson.
set -euo pipefail

box=$(cd "$(dirname "$0")" && pwd)
dir=${TAILNET_DIR:-${AUTORESEARCH_RUN_DIR:-${TMPDIR:-/tmp}/autoresearch-box}/tailnet}
sock=$dir/tailscaled.sock
tag=${TS_TAG:-tag:autoresearch}
local_port=${BEADS_LOCAL_PORT:-13307}

# Absolute paths: sudo's secure_path would not find binaries setup.sh put in ~/.local/bin.
tsc=$(command -v tailscale || true)
tsd=$(command -v tailscaled || true)
as_root() { if [ "$(id -u)" = 0 ]; then "$@"; else sudo -n "$@"; fi; }
mode_of() {
  case "${TAILNET_MODE:-auto}" in
    tun | userspace) echo "$TAILNET_MODE" ;;
    auto)
      if [ -c /dev/net/tun ] && { [ "$(id -u)" = 0 ] || sudo -n true 2>/dev/null; }; then echo tun; else echo userspace; fi
      ;;
    *) echo "TAILNET_MODE must be auto, tun or userspace, got $TAILNET_MODE" >&2; return 2 ;;
  esac
}
# tailscale CLI against this box's own tailscaled, never a system one
ts() {
  if [ "$(cat "$dir/mode" 2>/dev/null)" = tun ]; then as_root "$tsc" --socket="$sock" "$@"; else "$tsc" --socket="$sock" "$@"; fi
}
stop_pid() { # stop_pid <file> [root]: stop the process whose pid the file holds
  local file=$1 pid
  [ -f "$file" ] || return 0
  pid=$(cat "$file")
  if [ "${2:-}" = root ]; then as_root kill "$pid" 2>/dev/null || true; else kill "$pid" 2>/dev/null || true; fi
  for _ in $(seq 1 50); do
    if [ "${2:-}" = root ]; then as_root kill -0 "$pid" 2>/dev/null || break; else kill -0 "$pid" 2>/dev/null || break; fi
    sleep 0.2
  done
  rm -f "$file"
}

down() {
  [ -d "$dir" ] || return 0
  rm -f "$dir/authkey"
  stop_pid "$dir/forward.pid"
  if [ -S "$sock" ]; then
    if ts logout --timeout=20s >/dev/null 2>&1 || ts logout >/dev/null 2>&1; then
      echo "tailnet: logged out; the ephemeral node has left the tailnet"
    else
      echo "tailnet: logout failed; tailscaled logs out again as it exits" >&2
    fi
  fi
  if [ "$(cat "$dir/mode" 2>/dev/null)" = tun ]; then stop_pid "$dir/tailscaled.pid" root; else stop_pid "$dir/tailscaled.pid"; fi
  rm -f "$dir/mode"
}

up() {
  [ -n "${TS_AUTHKEY:-}" ] || { echo "tailnet: TS_AUTHKEY is not set" >&2; return 1; }
  [ -n "${BEADS_HOST:-}" ] || { echo "tailnet: BEADS_HOST is not set" >&2; return 1; }
  [[ $tag =~ ^tag:[a-z0-9][a-z0-9-]*$ ]] || { echo "tailnet: TS_TAG must look like tag:name, got $tag" >&2; return 1; }
  [ -n "$tsc" ] && [ -n "$tsd" ] || { echo "tailnet: tailscale and tailscaled are not installed (setup.sh installs them)" >&2; return 1; }
  [ ! -f "$dir/tailscaled.pid" ] || { echo "tailnet: already up (run down first)" >&2; return 1; }
  local mode
  mode=$(mode_of)
  mkdir -p "$dir/state"
  chmod 700 "$dir"
  echo "$mode" >"$dir/mode"

  local daemon=("$tsd" --state=mem: --statedir="$dir/state" --socket="$sock" --port=0)
  if [ "$mode" = tun ]; then
    daemon+=(--tun=ts-autoresearch)
    # The pid file holds tailscaled's own pid. Backgrounding the as_root function makes $! the pid
    # of a subshell, and stopping that subshell leaves sudo and tailscaled running. Each tailscaled
    # left running keeps its share of the TUN device's queues, so a later join finds it busy.
    as_root nohup sh -c 'echo $$ >"$1"; shift; exec "$@"' sh "$dir/tailscaled.pid" "${daemon[@]}" >"$dir/tailscaled.log" 2>&1 &
  else
    daemon+=(--tun=userspace-networking)
    nohup "${daemon[@]}" >"$dir/tailscaled.log" 2>&1 &
    echo $! >"$dir/tailscaled.pid"
  fi
  for _ in $(seq 1 100); do
    ts status >/dev/null 2>&1 && break
    # status exits non-zero while logged out but still answers; a missing socket is the wait
    [ -S "$sock" ] && break
    sleep 0.2
  done
  [ -S "$sock" ] || { tail -n 20 "$dir/tailscaled.log" >&2; down; echo "tailnet: tailscaled did not start" >&2; return 1; }

  ( umask 077 && printf '%s' "$TS_AUTHKEY" >"$dir/authkey" )
  local up_args=(up --auth-key="file:$dir/authkey" --hostname="${TS_HOSTNAME:-autoresearch-$(hostname -s 2>/dev/null || echo box)-$$}"
    --shields-up --accept-dns=false --accept-routes=false --timeout=90s)
  # Tailscale registers a node from an OAuth client secret only when it asks for its tags. An auth
  # key's own tags are the node's, and headscale refuses any tag asked for on top of them.
  case $TS_AUTHKEY in tskey-client-*) up_args+=(--advertise-tags="$tag") ;; esac
  [ -z "${TS_CONTROL_URL:-}" ] || up_args+=(--login-server="$TS_CONTROL_URL")
  if ! ts "${up_args[@]}" >"$dir/up.log" 2>&1; then
    rm -f "$dir/authkey"
    sed 's/tskey-[A-Za-z0-9_-]*/tskey-…/g' "$dir/up.log" >&2
    down
    echo "tailnet: could not join with tag $tag" >&2
    return 1
  fi
  rm -f "$dir/authkey"

  local tags
  tags=$(ts status --json | node -e 'let s="";process.stdin.on("data",d=>s+=d).on("end",()=>{const j=JSON.parse(s);console.log(((j.Self||{}).Tags||[]).join(" "))})')
  if [[ " $tags " != *" $tag "* ]]; then
    down
    echo "tailnet: joined without $tag (tags: ${tags:-none}); refusing to stay on the tailnet as an untagged node" >&2
    return 1
  fi
  echo "tailnet: up in $mode mode as $(ts ip -4 2>/dev/null | head -n 1), tags $tags"

  local nc=()
  [ "$mode" = tun ] || nc=(-- "$tsc" --socket="$sock")
  nohup node "$box/forward.mjs" "127.0.0.1:$local_port" "$BEADS_HOST:${BEADS_PORT:-3307}" "${nc[@]}" >"$dir/forward.log" 2>&1 &
  echo $! >"$dir/forward.pid"
  for _ in $(seq 1 50); do
    grep -q '^forwarding' "$dir/forward.log" 2>/dev/null && break
    kill -0 "$(cat "$dir/forward.pid")" 2>/dev/null || break
    sleep 0.1
  done
  grep -q '^forwarding' "$dir/forward.log" || { cat "$dir/forward.log" >&2; down; return 1; }
  echo "tailnet: beads server at 127.0.0.1:$local_port"
}

status() {
  if [ -S "$sock" ]; then ts status; else echo "tailnet: down"; fi
}

case "${1:-}" in
  up) up ;;
  down) down ;;
  status) status ;;
  *) echo "usage: tailnet.sh up|down|status" >&2; exit 2 ;;
esac
