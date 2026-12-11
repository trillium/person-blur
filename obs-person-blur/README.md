# Person Blur for OBS

An OBS Studio video filter that keeps the speaker sharp and blurs the rest of a webcam
source. It runs the [`person-blur`](../person-blur) crate's mask pipeline (segmentation model,
temporal smoothing, edge softening) through a small C API, and draws the blur and composite
with OBS's own renderer: [`data/effects/`](data/effects) ports the crate's `blur.wgsl`,
`composite.wgsl` and `downscale.wgsl`.

Per frame OBS renders the source into a texture, averages it down to the model's input size
(256x144 for a 16:9 source) on the GPU, and reads back only that small texture, about 150 KB.
The model runs on the CPU. The mask goes back up as a small float texture.

## Build

```sh
obs-person-blur/scripts/build-bundle.sh
```

One script fetches the model (and its Apache-2.0 license text) with
`person-blur/scripts/fetch-assets.sh --model-only`, builds the Rust static library, builds the
filter with CMake against the libobs headers of OBS 32.0 and the SIMDe headers they need,
assembles `dist/person-blur.plugin` and signs it ad hoc. No keychain or certificate is used.
The headers are 32.0 on purpose: OBS refuses a plugin built for a newer release than it runs,
and a 32.0 plugin loads in every 32.x. Needs cargo, cmake, git, curl and the Xcode command
line tools. Nothing it downloads is committed: not the model, not the OBS sources.

## Install

Copy `dist/person-blur.plugin` to `~/Library/Application Support/obs-studio/plugins/`, restart
OBS, then add the filter **Person Blur** to a video source (Filters, Effect Filters). Apple
silicon only; OBS must use macOS 12 or later.

## Settings

Every lever of the crate is a setting, with the crate's default:

| Setting | Default |
| --- | --- |
| Mask size (long side) | 256 |
| Run the model every Nth frame | 1 |
| Mask smoothing (weight of the newest mask) | 0.6 |
| Blur resolution | Half |
| Blur kernel | Gaussian |
| Blur radius | 8 |
| Blur passes | 1 |
| Blur step on the person | 0.25 |
| Soften the person's edge / radius | on / 2 |
| Debug view | Off (Overlay, Mask) |

The crate's `backend` lever has no setting: the blur always runs on OBS's renderer.

**Mask timing** chooses when the model sees a frame. *Same frame* (default) runs it on OBS's
render thread, so the mask belongs to the frame it is drawn on. *Previous frame* runs it on a
worker thread and draws each frame with the newest finished mask, so the model's time leaves
the render thread at the cost of a mask that trails by a frame or more.

## Checks

```sh
obs-person-blur/scripts/check.sh stills /path/to/OBS.app   # plugin vs the crate's CPU backend
obs-person-blur/scripts/check.sh bench  /path/to/OBS.app   # OBS render time, 1080p clip
obs-person-blur/scripts/check.sh live   /path/to/OBS.app   # moving source, settings changed mid-run, source drawn twice, filter removed
```

All three run through `harness/pb-harness.c`, a headless libobs program using the OBS release's own
libobs with the OpenGL renderer. All three need `person-blur/scripts/fetch-assets.sh` run first (the clip and the model).

## Limits

- Only the SDR (sRGB) path is handled; HDR color spaces are not.
- The effects were checked on OBS's OpenGL renderer. OBS 32's Metal renderer is not tested.
- Frame delivery to the model is by CPU readback of a small texture, which waits for the
  frame's GPU work to finish.
- A Mask size change in Same frame timing compiles the model for the new size on the render
  thread, so it can drop a frame for each new size (up to 2 lagged frames and a frame gap near
  100 ms were allowed in the live check). Previous frame timing compiles on the worker thread and
  does not.
