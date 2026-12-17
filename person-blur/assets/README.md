# Assets

The segmentation model and the test clip live in the repository, so the tests, the demo, the
bench and the plugin build need no download. Both are small enough for plain git (no Git LFS).

| File | Size | License | SHA-256 |
| --- | --- | --- | --- |
| `selfie_segmentation_landscape.onnx` | 462,338 bytes (451 KiB) | Apache-2.0 | `7a0adcfdb1715d3b0ff0f61486d8a181c33f4a208343a5abfccbc6540e872d24` |
| `selfie_segmentation_landscape_256x144.mlpackage/` (3 files) | 353,585 bytes (345 KiB) | Apache-2.0 | `Data/com.apple.CoreML/model.mlmodel` `73bc7c9aea88d10a0448389e7712f645b4ff8dfd5bca1f10fbff50ecd932c45b`, `Data/com.apple.CoreML/weights/weight.bin` `8cb11c056fe90a0fe3398bc9e99272a0b9cbbad6f74885ffa94c4129e8536762`, `Manifest.json` `4d8aa392e232b6545ded1ea5977ecd7e858549c62eea1006dec3be4c5030275b` |
| `APACHE-2.0.txt` | 11,358 bytes | the license text itself | `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30` |
| `speaker-720p30.mp4` | 11,742,200 bytes (11.2 MiB) | Public domain | `e13ed7b6a1bec93b99d34eeb75d2158da2584f7f367d34c986b6abe651ce6878` |

## The model

MediaPipe Selfie Segmentation, landscape variant, by Google LLC (MediaPipe), as the ONNX export
[onnx-community/mediapipe_selfie_segmentation_landscape](https://huggingface.co/onnx-community/mediapipe_selfie_segmentation_landscape)
(`onnx/model.onnx`), unmodified. The model card gives its license as Apache-2.0, which allows
redistribution with a copy of the license; that copy is `APACHE-2.0.txt`, from
<https://www.apache.org/licenses/LICENSE-2.0.txt>. The model card has no NOTICE file. The plugin's
notice is [`obs-person-blur/data/licenses/MODEL-NOTICE.txt`](../../obs-person-blur/data/licenses/MODEL-NOTICE.txt).

### The Core ML conversion

`selfie_segmentation_landscape_256x144.mlpackage` is the same model converted for Core ML by
[`scripts/coreml/convert.py`](../scripts/coreml/convert.py) with coremltools 9.0, at the native
256x144 input. This is a modified form of the model under Apache-2.0 section 4: the network and
its weights are unchanged, but the weights are stored as float16 and the graph is re-expressed
as a Core ML ML Program. Rerunning the script may write a different `Manifest.json` (it holds
generated identifiers) for the same model.

## The clip

A 20-second, 600-frame, 1280 x 720, 30 fps H.264 clip without audio, cut from the National
Institute for Occupational Safety and Health interview
[Science Speaks - Talking to Women in Science (Sudha, Medical Officer)](https://commons.wikimedia.org/wiki/File:Science_Speaks_-_Talking_to_Women_in_Science_(Sudha,_Medical_Officer).webm)
on Wikimedia Commons. As a work of a United States federal agency it is in the public domain;
Commons lists no attribution requirement or restriction.

It was made from the source file (SHA-256
`4fb447b15e7106f8b440a2fd2b172dc27e18a58e018eeab6dee18c4e86e0e23d`) with FFmpeg 8.1 and x264
core 165: 20 s from 3:20, an uncut shot of the speaker, with the 29.97 fps source retimed to 30.

```sh
ffmpeg -ss 200 -i source.webm -t 20 -an -vf "setpts=N/30/TB" -r 30 \
  -c:v libx264 -preset slow -crf 14 -pix_fmt yuv420p -movflags +faststart speaker-720p30.mp4
```

Another FFmpeg or x264 build may encode different bytes from the same command. Readings taken on
one encode are not comparable with another's, so replace this file only on purpose.
