#!/bin/bash
# bash autoresearch-box/test/tailnet-bead.test.sh        Linux, with network access; tun mode needs sudo
# The brief's tailnet and bead rules, against stand-ins on this machine: a headscale control server
# with the policy in tailnet-policy.hujson, a second tailscaled as the beads server, and a Dolt SQL
# server holding a beads-shaped issues and comments table. It checks that a box
#   - joins with an ephemeral, reusable, tagged key, in userspace networking and with a TUN device,
#   - reads a bead's description byte for byte (non-ASCII, quotes, backslash, tab, CRLF),
#   - adds a comment byte for byte,
#   - can reach the beads server's SQL port and not another port on it,
#   - leaves the tailnet and stops its tailscaled after down, and can join again, as a run's
#     deliver step does,
#   - refuses to stay on the tailnet when its key does not give it the tag.
# headscale and Dolt are downloaded into a scratch folder; tailscale, node and the mariadb client
# come from setup.sh.
set -uo pipefail
box=$(cd "$(dirname "$0")/.." && pwd)
[ "$(uname -s)" = Linux ] || { echo "Linux only"; exit 2; }
HEADSCALE_VERSION=${HEADSCALE_VERSION:-0.29.8}
DOLT_VERSION=${DOLT_VERSION:-2.8.3}
work=$(mktemp -d)
pids=()
cleanup() {
  for box_dir in box-userspace box-tun box-untagged; do TAILNET_DIR=$work/$box_dir bash "$box/tailnet.sh" down >/dev/null 2>&1; done
  for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null; done
  sleep 1
  sudo -n rm -rf "$work" 2>/dev/null || rm -rf "$work"
}
trap cleanup EXIT

fail=0
ok() { echo "ok   $1"; }
no() { echo "FAIL $1"; fail=1; }
check() { if eval "$2"; then ok "$1"; else no "$1"; fi; }
hex() { od -An -v -tx1 | tr -d ' \n' | tr a-f A-F; }
sha() { node -e 'console.log(require("crypto").createHash("sha256").update(require("fs").readFileSync(process.argv[1])).digest("hex"))' "$1"; }
wait_for() { # wait_for <seconds> <command...>
  local t=$1
  shift
  for _ in $(seq 1 $((t * 5))); do "$@" >/dev/null 2>&1 && return 0; sleep 0.2; done
  return 1
}
case "$(uname -m)" in x86_64) arch=amd64 ;; aarch64) arch=arm64 ;; *) echo "no builds for $(uname -m)"; exit 2 ;; esac

# --- downloads
mkdir -p "$work/bin"
curl -fsSL -o "$work/bin/headscale" "https://github.com/juanfont/headscale/releases/download/v$HEADSCALE_VERSION/headscale_${HEADSCALE_VERSION}_linux_$arch"
curl -fsSL -o "$work/headscale-sums.txt" "https://github.com/juanfont/headscale/releases/download/v$HEADSCALE_VERSION/checksums.txt"
(cd "$work/bin" && grep " headscale_${HEADSCALE_VERSION}_linux_$arch\$" ../headscale-sums.txt | sed "s/headscale_${HEADSCALE_VERSION}_linux_$arch/headscale/" | sha256sum -c --quiet -) || { no "headscale download matches its checksum"; exit 1; }
chmod +x "$work/bin/headscale"
curl -fsSL "https://github.com/dolthub/dolt/releases/download/v$DOLT_VERSION/dolt-linux-$arch.tar.gz" | tar -xz -C "$work"
dolt=$work/dolt-linux-$arch/bin/dolt

for port in 3306 3307 8080; do
  if (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null; then no "port $port is free for the stand-ins"; exit 1; fi
done

# --- the beads store: a Dolt SQL server with a bead whose description is the brief
brief=$work/brief-in.md
printf 'Lower parse_ms on the \xc3\xbcnicode path.\tTab, \x27single\x27 and "double" quotes, a back\\slash, $HOME.\r\nA CRLF line, then \xf0\x9f\x8e\xaf.\n\n' >"$brief"
mkdir -p "$work/dolt/beads"
(
  cd "$work/dolt/beads"
  HOME=$work "$dolt" config --global --add user.name test >/dev/null
  HOME=$work "$dolt" config --global --add user.email test@example.invalid >/dev/null
  HOME=$work "$dolt" init >/dev/null
  HOME=$work "$dolt" sql -q "
    CREATE TABLE issues (id VARCHAR(255) PRIMARY KEY, title VARCHAR(500) NOT NULL, description TEXT NOT NULL,
      status VARCHAR(32) NOT NULL DEFAULT 'open', updated_at DATETIME DEFAULT CURRENT_TIMESTAMP);
    CREATE TABLE comments (id CHAR(36) PRIMARY KEY DEFAULT (UUID()), issue_id VARCHAR(255) NOT NULL,
      author VARCHAR(255) NOT NULL, text TEXT NOT NULL, created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
      FOREIGN KEY (issue_id) REFERENCES issues(id));
    INSERT INTO issues (id, title, description) VALUES ('task-test.1', 'Nightly run', CONVERT(UNHEX('$(hex <"$brief")') USING utf8mb4));"
)
(cd "$work/dolt" && HOME=$work exec "$dolt" sql-server --host 127.0.0.1 --port 3307 >"$work/dolt.log" 2>&1) &
pids+=($!)
root=(mariadb -h 127.0.0.1 -P 3307 -u root --skip-ssl --batch --skip-column-names)
wait_for 30 "${root[@]}" -e "SELECT 1" || { cat "$work/dolt.log"; no "the Dolt server starts"; exit 1; }
# The stand-in server's password for the box's user is made at run time, so none sits in the
# repository for a secret scanner to report.
beads_password=$(od -An -N12 -tx1 /dev/urandom | tr -d ' \n')
"${root[@]}" -e "CREATE USER 'box'@'%' IDENTIFIED BY '$beads_password'; GRANT SELECT ON beads.issues TO 'box'@'%'; GRANT INSERT ON beads.comments TO 'box'@'%';"
# Another service on the beads server, which the tailnet policy must keep the box from.
python3 -m http.server 3306 --bind 127.0.0.1 >/dev/null 2>&1 &
pids+=($!)

# --- the control server, with the box's policy (tag owners are headscale users; no test section)
mkdir -p "$work/hs"
node -e '
const fs = require("fs");
const text = fs.readFileSync(process.argv[1], "utf8").replace(/^\s*\/\/.*$/gm, "").replace(/\/\/ .*$/gm, "").replace(/,(\s*[}\]])/g, "$1");
const policy = JSON.parse(text);
policy.tagOwners["tag:autoresearch"] = ["box@"];
delete policy.tests;
fs.writeFileSync(process.argv[2], JSON.stringify(policy, null, 2));
' "$box/tailnet-policy.hujson" "$work/hs/policy.json"
cat >"$work/hs/config.yaml" <<EOF
server_url: http://127.0.0.1:8080
listen_addr: 127.0.0.1:8080
metrics_listen_addr: 127.0.0.1:9090
grpc_listen_addr: 127.0.0.1:50443
noise:
  private_key_path: $work/hs/noise_private.key
prefixes:
  v4: 100.64.0.0/10
  v6: fd7a:115c:a1e0::/48
  allocation: sequential
derp:
  server:
    enabled: false
  urls:
    - https://controlplane.tailscale.com/derpmap/default
  auto_update_enabled: false
node:
  ephemeral:
    inactivity_timeout: 70s
database:
  type: sqlite
  sqlite:
    path: $work/hs/db.sqlite
dns:
  magic_dns: false
  override_local_dns: false
policy:
  mode: file
  path: $work/hs/policy.json
unix_socket: $work/hs/headscale.sock
unix_socket_permission: "0770"
log:
  level: warn
EOF
hs() { "$work/bin/headscale" -c "$work/hs/config.yaml" "$@"; }
# Started directly, not through hs: a function runs in a subshell, and killing that would leave
# headscale holding the port for the next run.
"$work/bin/headscale" -c "$work/hs/config.yaml" serve >"$work/hs/log" 2>&1 &
pids+=($!)
wait_for 30 curl -fsS http://127.0.0.1:8080/health || { cat "$work/hs/log"; no "headscale starts"; exit 1; }
user_id() { hs users create "$1" -o json | node -e 'let s="";process.stdin.on("data",d=>s+=d).on("end",()=>console.log(JSON.parse(s).id))'; }
key() { hs preauthkeys create --expiration 1h -o json "$@" | node -e 'let s="";process.stdin.on("data",d=>s+=d).on("end",()=>console.log(JSON.parse(s).key))'; }
beads_user=$(user_id beads)
box_user=$(user_id box)
other_user=$(user_id other)
nodes() { hs nodes list -o json | node -e 'let s="";process.stdin.on("data",d=>s+=d).on("end",()=>{for(const n of JSON.parse(s)||[])console.log(n.given_name+"\n"+n.name)})'; }

# --- the beads server's node: the first to join, so it takes 100.64.0.1, the policy's address
mkdir -p "$work/beads-ts"
tailscaled --tun=userspace-networking --state=mem: --statedir="$work/beads-ts" --socket="$work/beads-ts/sock" --port=0 >"$work/beads-ts/log" 2>&1 &
pids+=($!)
wait_for 20 test -S "$work/beads-ts/sock"
key "--user" "$beads_user" >"$work/beads-key"
tailscale --socket="$work/beads-ts/sock" up --login-server=http://127.0.0.1:8080 --auth-key="file:$work/beads-key" --hostname=beads-server --timeout=60s \
  || { tail -n 30 "$work/beads-ts/log"; no "the beads server's node joins"; exit 1; }
check "the beads server's node is 100.64.0.1" '[ "$(tailscale --socket="$work/beads-ts/sock" ip -4)" = 100.64.0.1 ]'

box_key=$(key --user "$box_user" --reusable --ephemeral --tags tag:autoresearch)
export BEADS_HOST=100.64.0.1 BEADS_PORT=3307 BEADS_USER=box BEADS_PASSWORD=$beads_password BEADS_DATABASE=beads TS_CONTROL_URL=http://127.0.0.1:8080
modes=(userspace)
if [ -c /dev/net/tun ] && sudo -n true 2>/dev/null; then modes+=(tun); else echo "skip tun mode: no /dev/net/tun or no passwordless sudo"; fi
for mode in "${modes[@]}"; do
  dir=$work/box-$mode
  join() { TS_AUTHKEY=$box_key TAILNET_MODE=$mode TAILNET_DIR=$dir TS_HOSTNAME=autoresearch-$mode bash "$box/tailnet.sh" up 2>&1; }
  up=$(join)
  up_status=$?
  check "$mode: the box joins with the tag" '[ "$up_status" = 0 ] && printf "%s" "$up" | grep -q "up in $mode mode as 100\..*tags tag:autoresearch"'
  if [ "$up_status" != 0 ]; then
    printf '%s\n' "--- tailnet.sh up said:" "$up" "--- its tailscaled log:"
    sudo -n tail -n 30 "$dir/tailscaled.log" 2>/dev/null || tail -n 30 "$dir/tailscaled.log" 2>/dev/null
    echo "--- headscale log:"
    tail -n 20 "$work/hs/log"
  fi
  refuse_key=$(printf '%s' "$up$(cat "$dir"/*.log 2>/dev/null)" | grep -c "${box_key:0:20}")
  check "$mode: the key is in no output or log" '[ "$refuse_key" = 0 ]'
  check "$mode: the key file is gone" '[ ! -e "$dir/authkey" ]'

  out=$work/bead-$mode
  bash "$box/bead.sh" get task-test.1 "$out" >/dev/null
  check "$mode: the brief arrives byte for byte" 'cmp -s "$brief" "$out/brief.md"'
  check "$mode: bead.json records the brief's sha256" '[ "$(node -p "require(\"$out/bead.json\").brief_sha256")" = "$(sha "$brief")" ]'

  printf '## Autoresearch run\n\n| Experiment | `parse_ms` |\n| --- | --- |\n| Baseline | 12.5 |\n\n\xe2\x80\x9cQuoted\xe2\x80\x9d, it\x27s %s mode.\n' "$mode" >"$work/comment-$mode.md"
  bash "$box/bead.sh" comment task-test.1 "$work/comment-$mode.md" >/dev/null
  stored=$("${root[@]}" -e "SELECT HEX(text) FROM beads.comments WHERE issue_id = 'task-test.1' AND author = 'autoresearch-box' AND text LIKE '%$mode mode%'")
  check "$mode: the comment is stored byte for byte" '[ "$stored" = "$(hex <"$work/comment-$mode.md")" ]'

  if [ "$mode" = userspace ]; then
    # tailscale nc closes the connection as soon as its input ends, so the input stays open long
    # enough for the server's greeting to arrive.
    reach() { sleep 3 | timeout 8 tailscale --socket="$dir/tailscaled.sock" nc 100.64.0.1 "$1" 2>/dev/null | head -c 4 | wc -c; }
  else
    reach() { timeout 8 bash -c "exec 3<>/dev/tcp/100.64.0.1/$1 && head -c 4 <&3" 2>/dev/null | wc -c; }
  fi
  check "$mode: the beads server's SQL port answers" '[ "$(reach 3307)" -gt 0 ]'
  check "$mode: another port on the beads server does not" '[ "$(reach 3306)" -eq 0 ]'
  check "$mode: that port's service is up, so its silence is the policy's" 'curl -fsS -o /dev/null http://127.0.0.1:3306/'

  TAILNET_DIR=$dir bash "$box/tailnet.sh" down >/dev/null
  check "$mode: down stops the box's tailscaled" '! pgrep -f "^[^ ]*tailscaled .*--socket=$dir/tailscaled.sock" >/dev/null'
  # A run joins twice: once for the brief and once to comment when it is done.
  again=$(join)
  again_status=$?
  check "$mode: the box joins again after leaving" '[ "$again_status" = 0 ] && printf "%s" "$again" | grep -q "up in $mode mode"'
  [ "$again_status" = 0 ] || printf '%s\n' "--- the second tailnet.sh up said:" "$again"
  TAILNET_DIR=$dir bash "$box/tailnet.sh" down >/dev/null
  check "$mode: the node leaves the tailnet" 'wait_for 120 bash -c "! nodes | grep -qx autoresearch-$mode"'
done

other_key=$(key --user "$other_user" --ephemeral)
TS_AUTHKEY=$other_key TAILNET_MODE=userspace TAILNET_DIR=$work/box-untagged TS_HOSTNAME=autoresearch-untagged bash "$box/tailnet.sh" up >"$work/untagged.out" 2>&1
untagged_status=$?
check "a key that cannot give the tag is refused" '[ "$untagged_status" -ne 0 ] && grep -q "refusing\|could not join" "$work/untagged.out"'
check "the refused box is not left on the tailnet" 'wait_for 120 bash -c "! nodes | grep -qx autoresearch-untagged"'

exit $fail
