#!/bin/bash
# Sets up an x86_64 Ubuntu 24.04 box (a Claude cloud box) to build person-blur for arm64 and run
# it under qemu's user-mode emulation, with an instruction counter (README, "arm64 under
# emulation"). scripts/arm64-count.sh uses what this builds. Safe to run again: each step is
# skipped when its result is there.
#
# What it does, all from Ubuntu's archive and rustup:
# 1. Turns on Ubuntu's source packages and adds arm64 packages from ports.ubuntu.com (multiarch).
# 2. Installs the arm64 cross linker, arm64 libc, Vulkan loader and Mesa (lavapipe, for the GPU
#    backend), ffmpeg, and what building qemu needs; adds the Rust aarch64 target.
# 3. Builds qemu-aarch64 from Ubuntu's own qemu source package with TCG plugins on: Ubuntu's
#    qemu-user package is built without them, and the counter is a plugin.
# 4. Builds the counter plugin, scripts/qemu-insn-per-thread.c.
#
# Everything built goes to $ARM64_EMU_DIR (default ~/.cache/person-blur-arm64). It needs root or
# sudo without a password, as on a cloud box; otherwise it stops and says so.
set -euo pipefail
cd "$(dirname "$0")/.."

DIR=${ARM64_EMU_DIR:-$HOME/.cache/person-blur-arm64}
QEMU=$DIR/qemu-aarch64
PLUGIN=$DIR/libqemu-insn-per-thread.so

[ "$(uname -s)-$(uname -m)" = Linux-x86_64 ] || { echo "arm64-emulation-setup: for x86_64 Linux" >&2; exit 1; }
. /etc/os-release
[ "${ID:-}" = ubuntu ] || { echo "arm64-emulation-setup: written for Ubuntu (found ${ID:-unknown})" >&2; exit 1; }
if [ "$(id -u)" -eq 0 ]; then
  as_root=()
elif command -v sudo >/dev/null && sudo -n true 2>/dev/null; then
  as_root=(sudo -n)
else
  echo "arm64-emulation-setup: needs root or sudo without a password" >&2
  exit 1
fi
export DEBIAN_FRONTEND=noninteractive
mkdir -p "$DIR"

# 1. Sources. Ubuntu's main archive serves amd64 only, so its entries are pinned to amd64 and
#    arm64 comes from ports.ubuntu.com, the official archive for other architectures.
sources=/etc/apt/sources.list.d/ubuntu.sources
ports=/etc/apt/sources.list.d/ubuntu-ports-arm64.sources
changed=
if [ -f "$sources" ] && ! grep -q '^Architectures:' "$sources"; then
  "${as_root[@]}" sed -i 's/^Types: deb$/Types: deb deb-src\nArchitectures: amd64/' "$sources"
  changed=1
fi
if [ ! -f "$ports" ]; then
  printf '%s\n' 'Types: deb' 'URIs: http://ports.ubuntu.com/ubuntu-ports/' \
    "Suites: $VERSION_CODENAME $VERSION_CODENAME-updates $VERSION_CODENAME-security" \
    'Components: main universe' 'Architectures: arm64' \
    'Signed-By: /usr/share/keyrings/ubuntu-archive-keyring.gpg' | "${as_root[@]}" tee "$ports" >/dev/null
  changed=1
fi
if ! dpkg --print-foreign-architectures | grep -qx arm64; then
  "${as_root[@]}" dpkg --add-architecture arm64
  changed=1
fi
[ -z "$changed" ] || "${as_root[@]}" apt-get update -q >&2

# 2. Packages and the Rust target.
packages=(gcc-aarch64-linux-gnu libc6-dev-arm64-cross libc6:arm64 libgcc-s1:arm64 libvulkan1:arm64
  mesa-vulkan-drivers:arm64 ffmpeg ninja-build meson libglib2.0-dev pkg-config flex bison
  python3-venv dpkg-dev)
missing=()
for p in "${packages[@]}"; do
  dpkg -s "$p" >/dev/null 2>&1 || missing+=("$p")
done
if [ ${#missing[@]} -gt 0 ]; then
  echo "arm64-emulation-setup: installing ${missing[*]}" >&2
  "${as_root[@]}" apt-get install -y -q "${missing[@]}" >&2 \
    || { "${as_root[@]}" apt-get update -q >&2 && "${as_root[@]}" apt-get install -y -q "${missing[@]}" >&2; }
fi
rustup target list --installed | grep -qx aarch64-unknown-linux-gnu || rustup target add aarch64-unknown-linux-gnu

# 3. qemu-aarch64 with plugins, from Ubuntu's source package for this release.
if [ ! -x "$QEMU" ]; then
  src=$DIR/qemu-src
  rm -rf "$src" && mkdir -p "$src"
  (cd "$src" && apt-get source -q qemu >&2)
  tree=$(find "$src" -maxdepth 1 -mindepth 1 -type d -name 'qemu-*' | head -n 1)
  [ -n "$tree" ] || { echo "arm64-emulation-setup: apt-get source qemu gave no source tree" >&2; exit 1; }
  # Ubuntu's source drops the firmware images, which a user-mode build does not need.
  (mkdir -p "$tree/build" && cd "$tree/build" \
    && ../configure --target-list=aarch64-linux-user --enable-plugins --disable-system \
      --disable-tools --disable-docs --disable-werror --disable-capstone --disable-install-blobs >&2 \
    && ninja -j"$(nproc)" qemu-aarch64 >&2)
  cp "$tree/build/qemu-aarch64" "$QEMU"
  cp "$tree/include/qemu/qemu-plugin.h" "$DIR/"
fi
"$QEMU" -plugin help >/dev/null 2>&1 || "$QEMU" --help | grep -q -- '-plugin' \
  || { echo "arm64-emulation-setup: $QEMU has no plugin support" >&2; exit 1; }

# 4. The counter plugin.
if [ ! -f "$PLUGIN" ] || [ scripts/qemu-insn-per-thread.c -nt "$PLUGIN" ]; then
  gcc -shared -fPIC -O2 -Wall -I "$DIR" scripts/qemu-insn-per-thread.c -o "$PLUGIN"
fi

echo "arm64-emulation-setup: ready: $QEMU, $PLUGIN" >&2
