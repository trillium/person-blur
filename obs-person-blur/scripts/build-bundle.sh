#!/bin/sh
# Builds person-blur.plugin: the Rust mask library, the OBS filter, the effect files and the
# model, assembled into one macOS bundle and signed ad hoc (no keychain, no certificate).
# Output: dist/person-blur.plugin. Needs cargo, cmake, git, curl and the Xcode command line tools.
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
root=$(dirname "$here")
build="$here/build"
dist="$here/dist"
mkdir -p "$build/deps" "$dist"

# libobs headers of OBS 32.0: OBS loads plugins built for its own release or an older one.
obs_tag=32.0.0
simde_tag=v0.8.2
[ -d "$build/deps/obs-studio" ] || git clone -q --depth 1 --branch "$obs_tag" \
  https://github.com/obsproject/obs-studio.git "$build/deps/obs-studio"
[ -d "$build/deps/simde" ] || git clone -q --depth 1 --branch "$simde_tag" \
  https://github.com/simd-everywhere/simde.git "$build/deps/simde"

sh "$root/person-blur/scripts/fetch-assets.sh" --model-only "$build/assets"

export MACOSX_DEPLOYMENT_TARGET=12.0
(cd "$root/person-blur" && cargo build --release -p person-blur-capi)

cmake -S "$here" -B "$build/cmake" -DCMAKE_BUILD_TYPE=Release \
  -DOBS_SOURCE_DIR="$build/deps/obs-studio" -DSIMDE_DIR="$build/deps/simde" \
  -DPERSON_BLUR_CAPI_DIR="$root/person-blur/target/release" ${OBS_APP:+-DOBS_APP="$OBS_APP"}
cmake --build "$build/cmake"

rm -rf "$dist/person-blur.plugin"
cp -R "$build/cmake/person-blur.plugin" "$dist/person-blur.plugin"
res="$dist/person-blur.plugin/Contents/Resources"
mkdir -p "$res/models" "$res/licenses"
cp "$build/assets/selfie_segmentation_landscape.onnx" "$res/models/"
cp "$build/assets/APACHE-2.0.txt" "$res/licenses/"

codesign --force --deep --sign - "$dist/person-blur.plugin"
codesign --verify --deep --strict "$dist/person-blur.plugin"
echo "built $dist/person-blur.plugin"
