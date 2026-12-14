#!/bin/bash
# Installs what the bench needs on a Linux machine with no GPU, so an unattended run does not stop
# to ask: Mesa's software Vulkan driver (lavapipe, package mesa-vulkan-drivers), ffmpeg for the
# clip, and valgrind for the instruction count (README, "Without a GPU"). autoresearch-bench.sh
# runs it before the build. It does nothing on other systems, or when everything is there.
#
# It installs only through apt-get, as root or through sudo without a password (a cloud box);
# otherwise it prints the command to run and exits 1. AUTORESEARCH_SKIP_LINUX_SETUP=1 skips it.
set -euo pipefail
[ "$(uname -s)" = Linux ] || exit 0
[ -z "${AUTORESEARCH_SKIP_LINUX_SETUP:-}" ] || exit 0

missing=()
lavapipe=$(ls /usr/share/vulkan/icd.d/lvp_icd*.json /etc/vulkan/icd.d/lvp_icd*.json 2>/dev/null || true)
[ -n "$lavapipe" ] || missing+=(mesa-vulkan-drivers)
command -v ffmpeg >/dev/null || missing+=(ffmpeg)
command -v valgrind >/dev/null || missing+=(valgrind)
[ ${#missing[@]} -gt 0 ] || exit 0

command_line="apt-get install -y ${missing[*]}"
if ! command -v apt-get >/dev/null; then
  echo "linux-setup: missing ${missing[*]}; install them with this system's package manager" >&2
  exit 1
fi
if [ "$(id -u)" -eq 0 ]; then
  as_root=()
elif command -v sudo >/dev/null && sudo -n true 2>/dev/null; then
  as_root=(sudo -n)
else
  echo "linux-setup: missing ${missing[*]}; run: sudo $command_line" >&2
  exit 1
fi
echo "linux-setup: installing ${missing[*]}" >&2
export DEBIAN_FRONTEND=noninteractive
# A fresh cloud box often has no package lists yet, so the first try finds no candidate.
"${as_root[@]}" apt-get install -y -q "${missing[@]}" >&2 \
  || { "${as_root[@]}" apt-get update -q >&2 && "${as_root[@]}" apt-get install -y -q "${missing[@]}" >&2; }
