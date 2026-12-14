#!/bin/bash
# The box's hello world: reports the machine a run is on, before the run does anything else.
#
#   autoresearch-box/hello.sh [report.json]
#
# Prints a plain report and, when given a path, writes the same facts as JSON there. It only reads:
# it installs, joins and changes nothing. Secrets are reported by name only: a value never leaves
# this script, so the report is safe to print in a public CI log.
#
# Sections: machine, GPU, time and resource limits, network, toolchains, credential names, the
# agent's tools, and whether Tailscale could join (kernel TUN or userspace networking).
# Needs bash and coreutils only; every other tool it asks about may be missing.
set -uo pipefail

json_out=${1:-}
sections=()  # "section<TAB>key<TAB>value" rows, in order
add() { sections+=("$1"$'\t'"$2"$'\t'"$3"); }
have() { command -v "$1" >/dev/null 2>&1; }
first_line() { head -n 1 | tr -d '\r'; }
# The first line a tool prints about its version, or "missing". Five seconds at most where
# coreutils' timeout exists, so a hung tool cannot stall the run.
version_of() {
  local tool=$1 out limit=()
  shift
  have "$tool" || { echo missing; return; }
  have timeout && limit=(timeout 5)
  out=$("${limit[@]}" "$tool" "$@" 2>&1 | first_line) || true
  echo "${out:-present}"
}

os=$(uname -s)

# --- machine
if [ -r /etc/os-release ]; then
  add machine os "$(. /etc/os-release && echo "${PRETTY_NAME:-$NAME}")"
elif have sw_vers; then
  add machine os "macOS $(sw_vers -productVersion)"
else
  add machine os "$os"
fi
add machine kernel "$(uname -srm)"
if [ -r /proc/cpuinfo ]; then
  cpu=$(grep -m1 -E '^(model name|Model|Hardware)' /proc/cpuinfo | cut -d: -f2- | sed 's/^ *//')
  [ -n "$cpu" ] || cpu=$(have lscpu && lscpu | sed -n 's/^Model name: *//p' | first_line)
  add machine cpu "${cpu:-unknown} ($(uname -m))"
elif have sysctl; then
  add machine cpu "$(sysctl -n machdep.cpu.brand_string 2>/dev/null || uname -m)"
fi
if have nproc; then cores=$(nproc); else cores=$(sysctl -n hw.ncpu 2>/dev/null || echo unknown); fi
add machine cores "$cores"
if [ -r /proc/meminfo ]; then
  add machine memory_total_mib "$(awk '/^MemTotal:/ { printf "%d", $2 / 1024 }' /proc/meminfo)"
  add machine memory_available_mib "$(awk '/^MemAvailable:/ { printf "%d", $2 / 1024 }' /proc/meminfo)"
elif have sysctl; then
  add machine memory_total_mib "$(( $(sysctl -n hw.memsize) / 1048576 ))"
fi
add machine disk_free_mib "$(df -Pk . | awk 'NR == 2 { printf "%d", $4 / 1024 }') in $(pwd)"
virt=unknown
if have systemd-detect-virt; then virt=$(systemd-detect-virt 2>/dev/null || true); fi
[ -f /.dockerenv ] && virt="container (docker)"
[ -n "${virt}" ] || virt=none
add machine virtualization "$virt"
[ -z "${GITHUB_ACTIONS:-}" ] || add machine runner "GitHub Actions, ${RUNNER_OS:-?} ${RUNNER_ARCH:-?}, ${RUNNER_ENVIRONMENT:-?}"

# --- GPU
gpu=none
if have nvidia-smi && nvidia-smi -L >/dev/null 2>&1; then
  gpu=$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | paste -sd ';' -)
elif have lspci && lspci 2>/dev/null | grep -qiE 'vga|3d|display'; then
  gpu=$(lspci 2>/dev/null | grep -iE 'vga|3d|display' | cut -d: -f3- | sed 's/^ *//' | paste -sd ';' -)
elif [ "$os" = Darwin ]; then
  gpu="Apple GPU (Metal)"
fi
add gpu adapter "$gpu"
if [ -d /dev/dri ]; then add gpu dev_dri "$(ls /dev/dri | paste -sd ' ' -)"; else add gpu dev_dri none; fi
lvp=$(ls /usr/share/vulkan/icd.d/lvp_icd*.json 2>/dev/null | first_line)
add gpu software_vulkan "${lvp:-not installed}"

# --- time and resource limits
if [ -n "${AUTORESEARCH_DEADLINE:-}" ]; then
  add limits box_deadline "$(( (AUTORESEARCH_DEADLINE - $(date +%s)) / 60 )) minutes left"
else
  add limits box_deadline "none set"
fi
[ -z "${GITHUB_ACTIONS:-}" ] || add limits runner_job_limit "GitHub-hosted jobs stop after 6 hours"
add limits cpu_seconds "$(ulimit -t)"
add limits virtual_memory_kib "$(ulimit -v)"
add limits processes "$(ulimit -u)"
add limits open_files "$(ulimit -n)"
cg=/sys/fs/cgroup
if [ -r "$cg/cgroup.controllers" ]; then
  self=$(awk -F: '$1 == "0" { print $3 }' /proc/self/cgroup 2>/dev/null)
  dir="$cg${self}"
  [ -r "$dir/memory.max" ] || dir=$cg
  add limits cgroup_memory_max "$(cat "$dir/memory.max" 2>/dev/null || echo unreadable)"
  add limits cgroup_cpu_max "$(cat "$dir/cpu.max" 2>/dev/null || echo unreadable)"
  add limits cgroup_pids_max "$(cat "$dir/pids.max" 2>/dev/null || echo unreadable)"
else
  add limits cgroup "no cgroup v2 limits visible"
fi
add limits uptime "$(uptime | sed 's/^ *//')"

# --- network
proxies=$(env | cut -d= -f1 | grep -iE '^(https?|all|no)_proxy$' | paste -sd ' ' -)
add network proxy_variables "${proxies:-none}"
probe() { # probe <url>: the HTTP status of one request, or why it failed
  have curl || { echo "curl missing"; return; }
  local code
  code=$(curl -sS -o /dev/null -m 10 -w '%{http_code}' -I "$1" 2>&1) || { echo "failed: $(printf '%s' "$code" | first_line)"; return; }
  echo "HTTP $code"
}
add network github.com "$(probe https://github.com)"
add network api.anthropic.com "$(probe https://api.anthropic.com)"
add network registry.npmjs.org "$(probe https://registry.npmjs.org)"
add network controlplane.tailscale.com "$(probe https://controlplane.tailscale.com)"

# --- toolchains
add toolchains rustc "$(version_of rustc --version)"
add toolchains cargo "$(version_of cargo --version)"
add toolchains node "$(version_of node --version)"
add toolchains python3 "$(version_of python3 --version)"
add toolchains git "$(version_of git --version)"
add toolchains docker "$(version_of docker --version)"
add toolchains ffmpeg "$(version_of ffmpeg -version)"
add toolchains valgrind "$(version_of valgrind --version)"
add toolchains jq "$(version_of jq --version)"
add toolchains mariadb "$(version_of mariadb --version)"
add toolchains gh "$(version_of gh --version)"
add toolchains ollama "$(version_of ollama --version)"

# --- credentials: names only, never values
names=$(env | cut -d= -f1 | grep -E '(_API_KEY|_TOKEN|_SECRET|_AUTHKEY|_AUTH_KEY|PASSWORD|_PWD)$' | grep -vE '^(OLDPWD|PWD)$' | sort | paste -sd ' ' -)
add credentials env_names "${names:-none}"
# A workflow gives each step only the secrets it needs, so the report's own step sees none of them;
# the workflow lists the names it holds for the later steps here instead.
[ -z "${AUTORESEARCH_SECRET_NAMES:-}" ] || add credentials later_steps "$(echo $AUTORESEARCH_SECRET_NAMES)"
if git config --get-regexp '^credential\.' >/dev/null 2>&1 || git config --get-regexp 'extraheader' >/dev/null 2>&1; then
  add credentials git_push "a git credential helper or header is configured"
elif [ -n "${GH_TOKEN:-}${AUTORESEARCH_GH_TOKEN:-}" ]; then
  add credentials git_push "a GitHub token is in the environment"
else
  add credentials git_push "no git credentials found: this box cannot push"
fi

# --- the agent's tools
add agent pi "$(version_of pi --version)"
add agent pi_autoresearch "${AUTORESEARCH_PI_AUTORESEARCH:-npm:pi-autoresearch@2.4.0} (loaded per run)"
add agent planner_model "${AUTORESEARCH_PLANNER_MODEL:-anthropic/claude-opus-5-5}"
add agent worker_model "${AUTORESEARCH_WORKER_MODEL:-anthropic/claude-sonnet-5-5}"
add agent planner_tools "read, grep, find, ls (no edits)"
add agent worker_tools "${AUTORESEARCH_TOOLS:-read, grep, find, ls, edit, write, experiment* and the profile tools}"
add agent tool_allowlist "pi runs with --tools, so the model gets only the tools named above"
add agent claude "$(version_of claude --version)"

# --- Tailscale
add tailscale binary "$(version_of tailscale version)"
if [ -c /dev/net/tun ]; then
  if [ -r /dev/net/tun ] && [ -w /dev/net/tun ]; then tun="present, usable by this user"; else tun="present, not usable by this user"; fi
else
  tun=missing
fi
add tailscale dev_net_tun "$tun"
if [ "$(id -u)" = 0 ]; then priv=root; elif sudo -n true 2>/dev/null; then priv="passwordless sudo"; else priv="no root"; fi
add tailscale privileges "$priv"
# The same choice tailnet.sh makes in its default mode, auto.
if [ -c /dev/net/tun ] && [ "$priv" != "no root" ]; then
  mode="kernel TUN (a TUN device and root)"
else
  mode="userspace networking (no TUN device or no root)"
fi
add tailscale mode "$mode"

# --- print
section=""
for row in "${sections[@]}"; do
  IFS=$'\t' read -r s k v <<<"$row"
  if [ "$s" != "$section" ]; then
    section=$s
    printf '\n== %s\n' "$s"
  fi
  printf '  %-26s %s\n' "$k" "$v"
done

# --- JSON
json_escape() {
  local s=$1
  s=${s//\\/\\\\}
  s=${s//\"/\\\"}
  s=${s//$'\t'/\\t}
  s=${s//$'\n'/\\n}
  s=${s//$'\r'/}
  printf '%s' "$s" | tr -d '\000-\010\013\014\016-\037'
}
if [ -n "$json_out" ]; then
  {
    printf '{"generated_at":"%s"' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    section=""
    for row in "${sections[@]}"; do
      IFS=$'\t' read -r s k v <<<"$row"
      if [ "$s" != "$section" ]; then
        [ -z "$section" ] || printf '}'
        printf ',"%s":{' "$s"
        section=$s
        sep=""
      fi
      printf '%s"%s":"%s"' "$sep" "$(json_escape "$k")" "$(json_escape "$v")"
      sep=","
    done
    printf '}}\n'
  } >"$json_out"
fi
