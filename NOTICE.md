# Third-party notices

Person Blur's own code is MIT licensed (see [LICENSE](LICENSE)). The build and the demos use
these third-party inputs. None of them is committed to this repository; the scripts fetch them.

| Input | License | Where it comes from | How it is used |
| --- | --- | --- | --- |
| MediaPipe Selfie Segmentation, landscape variant (ONNX export) | Apache-2.0 | [onnx-community/mediapipe_selfie_segmentation_landscape](https://huggingface.co/onnx-community/mediapipe_selfie_segmentation_landscape), originally from Google LLC (MediaPipe) | The segmentation model. `person-blur/scripts/fetch-assets.sh` downloads it and checks its SHA-256. The plugin bundle carries it unmodified, with the Apache-2.0 text in `Resources/licenses/`. Notice: [`obs-person-blur/data/licenses/MODEL-NOTICE.txt`](obs-person-blur/data/licenses/MODEL-NOTICE.txt). |
| Apache License 2.0 text | Apache-2.0 | apache.org | Fetched with the model by `fetch-assets.sh`, checked by SHA-256, and copied into the plugin bundle. |
| NIOSH interview video, Wikimedia Commons | Public domain | Wikimedia Commons | The 20-second test clip for the demo and the harness, cut and re-encoded by `fetch-assets.sh`, which checks the source's SHA-256. |
| OBS Studio 32.0 source (libobs headers) | GPL-2.0-or-later | [obsproject/obs-studio](https://github.com/obsproject/obs-studio) | Header declarations only, cloned by `obs-person-blur/scripts/build-bundle.sh` to compile the filter. |
| SIMDe headers | MIT | [simd-everywhere/simde](https://github.com/simd-everywhere/simde) | Header-only dependency of the libobs headers on Arm, cloned by `build-bundle.sh`. |
