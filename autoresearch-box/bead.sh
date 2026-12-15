#!/bin/bash
# Reads a run's brief from one bead, and posts the run's summary back to it as a comment.
#
#   autoresearch-box/bead.sh get <bead-id> <out-dir>      writes brief.md and bead.json
#   autoresearch-box/bead.sh comment <bead-id> <file>     adds the file's text as a comment
#
# The beads store is a Dolt SQL server, which speaks the MySQL protocol, so a stock mariadb
# client reaches it with no beads tooling on the box. During a run, tailnet.sh forwards
# 127.0.0.1:$BEADS_LOCAL_PORT to it.
#
#   BEADS_SQL_HOST, BEADS_SQL_PORT   where to connect (default 127.0.0.1 and $BEADS_LOCAL_PORT or 13307)
#   BEADS_USER, BEADS_PASSWORD       a server user that may SELECT issues and INSERT comments
#   BEADS_DATABASE                   the database holding the issues and comments tables
#   BEADS_AUTHOR                     the comment's author (default autoresearch-box)
#   BEADS_TLS=1                      ask for TLS; off by default because the tailnet already
#                                    encrypts the connection and Dolt serves plain TCP unless set up
#
# The brief is the bead's description, byte for byte: the server returns it as hex and node
# decodes it, so no client character-set or escaping rule can change a byte. bead.json records
# its sha256 so a run can prove which brief it worked from. A comment goes the same way in
# reverse, as UNHEX of the file's bytes. The password goes in a 0600 option file, never on a
# command line.
set -euo pipefail

usage() { echo "usage: bead.sh get <bead-id> <out-dir> | comment <bead-id> <file>" >&2; exit 2; }
[ $# -eq 3 ] || usage
action=$1 id=$2 arg=$3
[[ $id =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || { echo "bead.sh: not a bead id: $id" >&2; exit 2; }
: "${BEADS_USER:?bead.sh: BEADS_USER is not set}" "${BEADS_DATABASE:?bead.sh: BEADS_DATABASE is not set}"
[[ $BEADS_DATABASE =~ ^[A-Za-z0-9_]+$ ]] || { echo "bead.sh: BEADS_DATABASE may hold only letters, digits and _" >&2; exit 2; }

client=$(command -v mariadb || command -v mysql || true)
[ -n "$client" ] || { echo "bead.sh: no mariadb or mysql client (setup.sh installs mariadb-client)" >&2; exit 1; }

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
(
  umask 077
  {
    echo "[client]"
    echo "host=${BEADS_SQL_HOST:-127.0.0.1}"
    echo "port=${BEADS_SQL_PORT:-${BEADS_LOCAL_PORT:-13307}}"
    echo "user=$BEADS_USER"
    [ -z "${BEADS_PASSWORD:-}" ] || printf 'password="%s"\n' "$(printf '%s' "$BEADS_PASSWORD" | sed 's/\\/\\\\/g; s/"/\\"/g')"
    echo "database=$BEADS_DATABASE"
    [ "${BEADS_TLS:-0}" = 1 ] || echo "skip-ssl"
  } >"$work/my.cnf"
)
sql() { "$client" --defaults-extra-file="$work/my.cnf" --batch --skip-column-names --raw --connect-timeout=20 -e "$1"; }
hex_of() { od -An -v -tx1 | tr -d ' \n'; }

case "$action" in
  get)
    mkdir -p "$arg"
    sql "SELECT HEX(title), HEX(COALESCE(description, '')), DATE_FORMAT(updated_at, '%Y-%m-%d %H:%i:%s'), status FROM issues WHERE id = '$id'" >"$work/row"
    [ -s "$work/row" ] || { echo "bead.sh: no bead $id in $BEADS_DATABASE" >&2; exit 1; }
    node - "$work/row" "$arg" "$id" <<'NODE'
const fs = require("node:fs");
const crypto = require("node:crypto");
const [row, out, id] = process.argv.slice(2);
const [titleHex, descriptionHex, updatedAt, status] = fs.readFileSync(row, "utf8").replace(/\n$/, "").split("\t");
const brief = Buffer.from(descriptionHex, "hex");
if (brief.length === 0) {
  console.error(`bead.sh: bead ${id} has no description, so there is no brief to run`);
  process.exit(1);
}
fs.writeFileSync(`${out}/brief.md`, brief);
const bead = {
  id,
  title: Buffer.from(titleHex, "hex").toString("utf8"),
  status,
  updated_at: updatedAt,
  brief_bytes: brief.length,
  brief_sha256: crypto.createHash("sha256").update(brief).digest("hex"),
};
fs.writeFileSync(`${out}/bead.json`, JSON.stringify(bead, null, 2) + "\n");
console.log(`bead ${id}: brief of ${bead.brief_bytes} bytes, sha256 ${bead.brief_sha256}`);
NODE
    ;;
  comment)
    [ -s "$arg" ] || { echo "bead.sh: $arg is empty or missing" >&2; exit 1; }
    text=$(hex_of <"$arg")
    author=$(printf '%s' "${BEADS_AUTHOR:-autoresearch-box}" | hex_of)
    sql "INSERT INTO comments (issue_id, author, text) SELECT id, CONVERT(UNHEX('$author') USING utf8mb4), CONVERT(UNHEX('$text') USING utf8mb4) FROM issues WHERE id = '$id'; SELECT ROW_COUNT()" >"$work/count"
    [ "$(tr -d '[:space:]' <"$work/count")" = 1 ] || { echo "bead.sh: no bead $id to comment on" >&2; exit 1; }
    echo "bead $id: comment added ($(wc -c <"$arg" | tr -d ' ') bytes)"
    ;;
  *) usage ;;
esac
