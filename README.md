# Person Blur

Person-aware background blur: the speaker stays sharp and everything else is blurred, at a cost
low enough to run beside other work. The repository has four parts:

- [`person-blur/`](person-blur): a Rust library with a wgpu compute backend and a CPU fallback
  that matches it, a demo, and a measurement harness. Choices, measurements and sources are in
  [`person-blur/REPORT.md`](person-blur/REPORT.md).
- [`person-blur/capi/`](person-blur/capi): a static library and a small C API
  (`person-blur/capi/include/person_blur.h`) over the mask pipeline.
- [`obs-person-blur/`](obs-person-blur): **Person Blur**, a video filter for OBS Studio on Apple
  silicon. It uses the C API for the segmentation model and draws the blur with OBS's renderer.
- [`autoresearch-box/`](autoresearch-box): scripts and a skill that let an AI agent session on a
  fresh cloud machine run one autoresearch session on person-blur or any project with a profile
  file, and open the best change as a pull request.

## Build and install the OBS filter

```sh
obs-person-blur/scripts/build-bundle.sh
```

One script builds the Rust static library, builds the filter with CMake against the libobs
headers of OBS 32.0 and the SIMDe headers they need, assembles
`obs-person-blur/dist/person-blur.plugin` with the model and its Apache-2.0 license text from
`person-blur/assets/`, and signs it ad hoc. No keychain or certificate is used. The headers are
32.0 on purpose: OBS refuses a plugin built for a newer release than it runs, and a 32.0 plugin
loads in every 32.x. Needs cargo, cmake, git and the Xcode command line tools. The OBS and SIMDe
sources it clones are not committed.

Copy `obs-person-blur/dist/person-blur.plugin` to `~/Library/Application Support/obs-studio/plugins/`,
restart OBS, then add the filter **Person Blur** to a video source (Filters, Effect Filters).
Apple silicon only; OBS must use macOS 12 or later.

Settings, the mask timing choice and the OBS checks are described in
[`obs-person-blur/README.md`](obs-person-blur/README.md).

## Build and test the library

```sh
cd person-blur
cargo build --release
cargo test --release                    # unit tests, the model on the test clip, and GPU/CPU parity (needs a GPU)
```

The demo and harness read and write video through `ffmpeg` and `ffprobe`. See
[`person-blur/README.md`](person-blur/README.md) for the demo, the harness and the library API.

## Licenses

The code in this repository is licensed under the MIT License (see [LICENSE](LICENSE)).

The segmentation model is MediaPipe Selfie Segmentation, which is Apache-2.0 licensed. It is
committed unmodified in `person-blur/assets/` beside the license text, with its source and
checksum in [`person-blur/assets/README.md`](person-blur/assets/README.md). Its notice is in
[`obs-person-blur/data/licenses/MODEL-NOTICE.txt`](obs-person-blur/data/licenses/MODEL-NOTICE.txt).
The other third-party inputs are listed in [NOTICE.md](NOTICE.md).
