# person-blur

Person-aware background blur in Rust: the speaker stays sharp and everything else is blurred,
at a cost low enough to leave running beside other work. It is a library with a demo and a
measurement harness; the blur runs as wgpu compute shaders or on the CPU with the same maths.

Choices, measurements and sources are in [REPORT.md](./REPORT.md).

## Set up

```sh
scripts/fetch-assets.sh          # model and test clip into assets/, checksums verified
                                 # (--model-only skips the clip and needs no ffmpeg)
cargo build --release
```

`fetch-assets.sh` downloads two public files, neither of which is committed:

- MediaPipe Selfie Segmentation, landscape variant, as an ONNX export (Apache-2.0).
- A public-domain NIOSH interview from Wikimedia Commons, cut to a 20 second 720p30 clip.

The demo and harness read and write video through the `ffmpeg` and `ffprobe` command-line tools.
The harness reads power through [`macmon`](https://github.com/vladkens/macmon) when given
`--power-sampler`; `cargo install macmon --root <dir>` installs it without root.

## Cargo features and the OBS plugin

The wgpu backend, the demo and the harness sit behind the default-on `wgpu-backend` feature.
`--no-default-features` builds the model, mask maths and CPU backend without wgpu. The
`capi` crate builds on that: a static library with the C API in `capi/include/person_blur.h`
(create from config and model path, push a model-size RGBA frame or skip one the model does not run on, change levers in place, read the smoothed and
edge-softened mask pair, destroy), used by the OBS filter in [`../obs-person-blur`](../obs-person-blur).

## Demo

```sh
# The 720p30 clip with the person mask tinted over the blurred result
target/release/person-blur-demo --input assets/speaker-720p30.mp4 --output overlay.mp4 --debug overlay
# Plain blur, the mask alone, or the CPU fallback
target/release/person-blur-demo --input assets/speaker-720p30.mp4 --output blur.mp4
target/release/person-blur-demo --input assets/speaker-720p30.mp4 --output mask.mp4 --debug mask
target/release/person-blur-demo --input assets/speaker-720p30.mp4 --output cpu.mp4 --backend cpu
```

`--config file.toml` loads a config, `--snapshot 90=frame.png` saves a frame, `--frames N` stops early.

## Measurement harness

```sh
target/release/person-blur-bench --clip assets/speaker-720p30.mp4 --variants variants.toml \
    --out results --repeat 3 --snapshots 90,390 --power-sampler "$(command -v macmon)"
```

It decodes the clip into memory, then plays it to each variant at the clip's frame rate, the way
a camera delivers frames, and writes `results/results.md`, `results/results.json` and a still of
each variant at the snapshot frames. Each `[[variant]]` in `variants.toml` changes one lever of
`[base]`.

Per run it records the process's CPU time and the CPU energy macOS bills to it, GPU time from
timestamp queries, frame time percentiles, the mean time of each pipeline stage, and mask
flicker. With `--power-sampler` it also reads system GPU and chip power; those include every
other program on the machine, so the harness idles for `--idle-seconds` (default 5) before each
run and reports the difference. It runs at user-interactive QoS, the class Apple gives to work
that refreshes what the user sees.

## Library

```rust
use person_blur::{Blur, Config, Frame};

let mut blur = Blur::new(Config::default())?;      // loads config.model_path
let out: Frame = blur.process(&frame)?;             // RGBA in, RGBA out
blur.process_resident(&frame)?;                     // GPU: result stays in blur.output_texture()
```

`Blur::with_segmenter` takes any `Segmenter`, for example a fixed mask. On the GPU backend,
`Blur::gpu()` exposes the device and queue so a capture path can create textures on it, and
`Blur::process_texture` takes a frame that is already on the GPU: its callback copies or renders
the frame into the backend's `Rgba8Unorm` frame texture, so the frame never passes through memory.

### Config

Every lever is a config value; a TOML file may set any subset.

```toml
backend = "gpu"            # gpu | cpu
debug = "off"              # off | overlay | mask
model_path = "assets/selfie_segmentation_landscape.onnx"

[segmentation]
long_side = 256            # model input and mask size on the long side: 128, 192, 256, ...
every_n_frames = 1         # run the model every Nth frame, reuse the smoothed mask between
temporal_alpha = 0.6       # weight of the newest mask in the per-frame average; 1 = off

[blur]
scale = "half"             # full | half | quarter resolution, then upsampled
kernel = "gaussian"        # gaussian (sigma = radius / 2) | box
radius = 8                 # taps each side, in blur-resolution pixels, up to 32
passes = 1                 # horizontal + vertical iterations
person_step = 0.25         # sampling step on the person relative to the background

[edge]
softening = true           # multiply the mask by its blurred copy
radius = 2                 # mask blur radius, in mask pixels
```

### Pipeline per frame

1. The frame is written once into a GPU texture: copied from memory by `process`, or on the GPU
   by a capture path through `process_texture`. Only a small downscaled copy for the model comes
   back to the CPU.
2. The model returns a soft mask from 0 (background) to 1 (person) at the model's resolution,
   which the shaders read with bilinear filtering.
3. A separable blur, horizontal then vertical, at one fixed radius, at full, half or quarter
   resolution.
4. Each tap is weighted by `1 - mask` at the tap, and the step shrinks to `person_step` on the
   person, so person colour does not spread into the background.
5. The composite divides the weighted colour sum by the summed weight, then blends with the
   sharp frame using the mask as the weight, so edges neither darken nor halo.
6. The mask is blurred once and multiplied into the blend weight, which holds the sharp frame
   back where the mask reaches out over the background.
7. The mask is averaged over time with the previous one to reduce flicker.

### GPU and CPU agreement

The CPU fallback produces the same frame as the wgpu backend within **2 levels of 255 per
channel, and a mean difference of at most 0.1 level**. `tests/backend_parity.rs` checks this on
four configurations; on an Apple M1 Ultra (Metal) the largest difference is 1 level and the mean
at most 0.07.

## Tests

```sh
cargo test --release                          # unit tests and GPU/CPU parity (needs a GPU)
cargo test --release -- --include-ignored     # also runs the model on the clip (needs assets/)
cargo clippy --all-targets -- -D warnings
```
