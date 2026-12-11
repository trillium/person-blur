#!/bin/sh
# Builds the harness against the libobs.framework of an OBS.app: build.sh OBS.app out-binary
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
obs_app=$1
out=$2
deps="$here/build/deps"
cc -O1 -o "$out" "$here/harness/pb-harness.c" \
  -I "$deps/obs-studio/libobs" -I "$deps/simde" -I "$here/cmake" \
  -F "$obs_app/Contents/Frameworks" -framework libobs \
  -Wl,-rpath,"$obs_app/Contents/Frameworks" -lpthread
