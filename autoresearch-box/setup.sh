#!/bin/bash
# Installs what the box itself needs on a fresh Ubuntu or Debian machine, x86_64 or arm64:
#
#   autoresearch-box/setup.sh
#
#   apt: git curl jq python3 xz-utils mariadb-client   (the project's own packages come from its profile)
#   node  NODE_VERSION, unless node 22.19 or later is already there (it runs TypeScript tools as is)
#   tailscale and tailscaled, TAILSCALE_VERSION, static binaries
#
# Downloads are checked against the publisher's SHA-256 sums. Everything goes under
# AUTORESEARCH_PREFIX (default ~/.local), whose bin folder the session puts on its PATH; on GitHub
# Actions it joins the PATH of the later steps.
set -euo pipefail

NODE_VERSION=${NODE_VERSION:-24.24.0}
TAILSCALE_VERSION=${TAILSCALE_VERSION:-1.106.5}
prefix=${AUTORESEARCH_PREFIX:-$HOME/.local}
mkdir -p "$prefix/bin"
export PATH=$prefix/bin:$PATH
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

as_root() { if [ "$(id -u)" = 0 ]; then "$@"; else sudo -n "$@"; fi; }
case "$(uname -m)" in
  x86_64) arch=amd64 node_arch=x64 ;;
  aarch64 | arm64) arch=arm64 node_arch=arm64 ;;
  *) echo "setup: no builds for $(uname -m)" >&2; exit 1 ;;
esac

# A cloud session may run without root; it then needs the system packages already, and says which.
if command -v apt-get >/dev/null && { [ "$(id -u)" = 0 ] || sudo -n true 2>/dev/null; }; then
  as_root apt-get update -qq
  as_root env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq git curl jq python3 xz-utils ca-certificates mariadb-client >/dev/null
else
  for tool in git curl python3 xz mariadb; do command -v "$tool" >/dev/null || echo "setup: no root to install $tool; it is missing" >&2; done
fi

node_ok() { command -v node >/dev/null && node -e 'const [a,b]=process.versions.node.split(".").map(Number);process.exit(a>22||(a===22&&b>=19)?0:1)'; }
if ! node_ok; then
  name=node-v$NODE_VERSION-linux-$node_arch.tar.xz
  curl -fsSL -o "$work/$name" "https://nodejs.org/dist/v$NODE_VERSION/$name"
  curl -fsSL -o "$work/SHASUMS256.txt" "https://nodejs.org/dist/v$NODE_VERSION/SHASUMS256.txt"
  (cd "$work" && grep " $name\$" SHASUMS256.txt | sha256sum -c --quiet -)
  tar -xJf "$work/$name" -C "$prefix" --strip-components=1
fi
echo "node $(node --version)"

if [ "$(tailscale version 2>/dev/null | head -n 1)" != "$TAILSCALE_VERSION" ]; then
  name=tailscale_${TAILSCALE_VERSION}_$arch.tgz
  curl -fsSL -o "$work/$name" "https://pkgs.tailscale.com/stable/$name"
  echo "$(curl -fsSL "https://pkgs.tailscale.com/stable/$name.sha256")  $work/$name" | sha256sum -c --quiet -
  tar -xzf "$work/$name" -C "$work"
  install -m 755 "$work/tailscale_${TAILSCALE_VERSION}_$arch/tailscale" "$work/tailscale_${TAILSCALE_VERSION}_$arch/tailscaled" "$prefix/bin/"
fi
echo "tailscale $(tailscale version | head -n 1)"

[ -z "${GITHUB_PATH:-}" ] || echo "$prefix/bin" >>"$GITHUB_PATH"
