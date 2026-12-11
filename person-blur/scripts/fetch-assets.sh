#!/bin/sh
# Downloads the public inputs into assets/ (or the folder given as $1) and checks them:
#   - MediaPipe Selfie Segmentation, landscape variant, ONNX export (Apache-2.0)
#   - the Apache-2.0 license text that covers the model
#   - a public-domain NIOSH interview, cut to a 20 second 720p30 clip of the speaker
# None of them is committed. With --model-only the clip, which needs ffmpeg, is skipped.
set -eu
model_only=0
if [ "${1:-}" = "--model-only" ]; then
  model_only=1
  shift
fi
dest="${1:-$(dirname "$0")/../assets}"
mkdir -p "$dest"
cd "$dest"

check() {
  got=$(shasum -a 256 "$1" | cut -d' ' -f1)
  if [ "$got" != "$2" ]; then
    echo "checksum mismatch for $1: got $got, want $2" >&2
    exit 1
  fi
}

model_url="https://huggingface.co/onnx-community/mediapipe_selfie_segmentation_landscape/resolve/main/onnx/model.onnx"
model_sha="7a0adcfdb1715d3b0ff0f61486d8a181c33f4a208343a5abfccbc6540e872d24"
if [ ! -f selfie_segmentation_landscape.onnx ]; then
  curl -fsSL -o selfie_segmentation_landscape.onnx "$model_url"
fi
check selfie_segmentation_landscape.onnx "$model_sha"

# The model card on the hosting page names the license, Apache-2.0, without a notice file.
license_url="https://www.apache.org/licenses/LICENSE-2.0.txt"
license_sha="cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"
if [ ! -f APACHE-2.0.txt ]; then
  curl -fsSL -o APACHE-2.0.txt "$license_url"
fi
check APACHE-2.0.txt "$license_sha"

if [ "$model_only" = 1 ]; then
  echo "model ready in $(pwd)"
  exit 0
fi

source_url="https://upload.wikimedia.org/wikipedia/commons/d/d9/Science_Speaks_-_Talking_to_Women_in_Science_%28Sudha%2C_Medical_Officer%29.webm"
source_sha="4fb447b15e7106f8b440a2fd2b172dc27e18a58e018eeab6dee18c4e86e0e23d"
if [ ! -f speaker-720p30.mp4 ]; then
  if [ ! -f niosh-source.webm ]; then
    curl -fsSL -A "person-blur-fetch/0.1" -o niosh-source.webm "$source_url"
  fi
  check niosh-source.webm "$source_sha"
  # 20 s from 3:20, an uncut shot of the speaker; the 29.97 fps source is retimed to 30.
  ffmpeg -v error -y -ss 200 -i niosh-source.webm -t 20 -an -vf "setpts=N/30/TB" -r 30 \
    -c:v libx264 -preset slow -crf 14 -pix_fmt yuv420p -movflags +faststart speaker-720p30.mp4
  rm niosh-source.webm
fi
echo "assets ready in $(pwd)"
