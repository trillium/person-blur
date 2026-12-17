# Third-party notices

Person Blur's own code is MIT licensed (see [LICENSE](LICENSE)). The build and the demos use
these third-party inputs. The model, its license text and the test clip are committed in
[`person-blur/assets/`](person-blur/assets) (sources and checksums in its README); the OBS and
SIMDe headers are cloned by the plugin build.

| Input | License | Where it comes from | How it is used |
| --- | --- | --- | --- |
| MediaPipe Selfie Segmentation, landscape variant (ONNX export) | Apache-2.0 | [onnx-community/mediapipe_selfie_segmentation_landscape](https://huggingface.co/onnx-community/mediapipe_selfie_segmentation_landscape), originally from Google LLC (MediaPipe) | The segmentation model, committed unmodified as `person-blur/assets/selfie_segmentation_landscape.onnx`. The plugin bundle carries it unmodified, with the Apache-2.0 text in `Resources/licenses/`. Notice: [`obs-person-blur/data/licenses/MODEL-NOTICE.txt`](obs-person-blur/data/licenses/MODEL-NOTICE.txt). |
| The same model converted for Core ML | Apache-2.0 | Made in this repository from the ONNX export above by `person-blur/scripts/coreml/convert.py` | `person-blur/assets/selfie_segmentation_landscape_256x144.mlpackage`, used by the crate's optional Core ML runtime on macOS. Modified: weights stored as float16 and the graph re-expressed as a Core ML ML Program; the network itself is unchanged. |
| Apache License 2.0 text | Apache-2.0 | apache.org | Committed beside the model as `person-blur/assets/APACHE-2.0.txt` and copied into the plugin bundle. |
| NIOSH interview video, Wikimedia Commons | Public domain | Wikimedia Commons | The 20-second test clip for the demo and the harness, cut and re-encoded as `person-blur/assets/speaker-720p30.mp4`; the source, its SHA-256 and the command are in `person-blur/assets/README.md`. |
| OBS Studio 32.0 source (libobs headers) | GPL-2.0-or-later | [obsproject/obs-studio](https://github.com/obsproject/obs-studio) | Header declarations only, cloned by `obs-person-blur/scripts/build-bundle.sh` to compile the filter. |
| SIMDe headers | MIT | [simd-everywhere/simde](https://github.com/simd-everywhere/simde) | Header-only dependency of the libobs headers on Arm, cloned by `build-bundle.sh`. |
