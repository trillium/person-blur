# person-blur: choices, measurements and sources

## What was built

- A library crate, `person_blur`, with `Blur::new(config)` and `Blur::process(&mut self, &Frame)`,
  both returning `Result` so a missing model or a machine without a GPU adapter is an error
  rather than a panic.
- Two backends with the same maths: wgpu compute shaders (`src/shaders/*.wgsl`) and a CPU
  fallback threaded with rayon (`src/cpu.rs`). They agree within 2 levels of 255 per channel and a
  mean of 0.1 level (`tests/backend_parity.rs`).
- A debug mode that tints the mask over the blurred frame (`overlay`) or shows the mask alone
  (`mask`).
- `Blur::process_texture` for a frame that is already on the GPU, such as a camera texture: a
  callback copies or renders it into the backend's frame texture, so it never passes through
  memory. `Blur::process` takes frames from memory and uploads each once.
- `person-blur-demo`, which renders a recorded clip, and `person-blur-bench`, the measurement
  harness, which plays the same clip to every variant in `variants.toml`.
- Unit tests for the mask maths, composite renormalisation and edge softening on synthetic
  images (`src/mask.rs`, `src/cpu.rs`), the variant file (`src/config.rs`), the GPU texture input
  (`tests/gpu_input.rs`) and the model on the real clip (`tests/model.rs`).

## Decisions

### Packaging: a library with a standalone demo

Chosen: a Rust library with a command-line demo and harness.
Considered: an OBS plugin, and a virtual camera application.
Why: both alternatives wrap the same `Blur` and add a large platform surface first. An OBS plugin
needs the OBS C API and a C ABI shim; a macOS virtual camera needs a signed CoreMediaIO camera
extension. The library keeps the pipeline testable on recorded clips now, and either wrapper can be
added on top without changing it.

### Segmentation model: MediaPipe Selfie Segmentation, landscape, through tract

Chosen: the MediaPipe Selfie Segmentation landscape model (input 256 x 144, about 0.46 MB as fp32
ONNX), Apache-2.0, in the ONNX export published by onnx-community; loaded with
[tract](https://github.com/sonos/tract), a pure-Rust ONNX runtime (MIT or Apache-2.0).
Considered: MODNet (Apache-2.0, portrait matting, about 25 MB fp32 and much heavier per frame);
PP-HumanSeg from PaddleSeg via the OpenCV model zoo (Apache-2.0, 6 MB, 192 x 192 square input);
running ONNX Runtime through the `ort` crate.
Why: the selfie model is built for 16:9 video calls and is small enough to run on every frame on
one CPU core in 4 to 6 ms (measured below). tract is plain Rust with no prebuilt native library to download,
so the crate builds the same way everywhere.

The export fixes the decoder's three upsampling targets as constants for 256 x 144. To use 192 and
128 on the long side, `SelfieSegmenter` rewrites those three constants when it loads the model,
to the sizes of the encoder levels they rejoin for the requested input; the weights are untouched.
The short side is rounded to a multiple of 16, so the sizes are 256 x 144, 192 x 112 and 128 x 80.

### GPU blur: one compute pass per stage, the mask as a small filtered texture

Chosen: three WGSL compute shaders. `downscale` averages the frame into the model's input size;
`blur` runs the horizontal and vertical passes, writing the weighted colour sum and summed weight
into an `rgba16float` texture at blur resolution; `composite` divides, blends with the sharp frame
and applies the debug view. All dispatches after the mask upload share one compute pass.
The mask and its edge-softened copy travel as one `rg16float` texture at model resolution and are
read with a linear, clamp-to-edge sampler, so the low-resolution mask is upsampled bilinearly
wherever it is read.
Considered: fragment shaders with render passes; keeping the mask maths (temporal smoothing and
the edge blur) on the GPU; a Gaussian pyramid instead of a separable blur.
Why: compute shaders read and write any texture size without render targets and map one-to-one
to the CPU fallback, which makes the parity test simple. The mask maths runs on at most 256 x 144
values on the CPU, where the model output already is, which costs well under a millisecond and
saves a round trip. A separable blur keeps the `1 - mask` weighting exact: the colour sum and the
weight sum are each ordinary convolutions, so splitting the 2-D kernel into two passes is
lossless for them. Shrinking the step on the person makes that only approximate, by design.

### Frame input: one upload, or none

Chosen: `process` uploads a frame from memory once into an `Rgba8Unorm` texture; `process_texture`
lets a capture path fill that texture on the GPU instead. Everything after it stays on the GPU
except the small model input.
Considered: importing platform camera buffers (an IOSurface on macOS) straight into wgpu.
Why: wgpu has no portable way to wrap a platform video buffer, and the demo and harness play a
recorded clip, which arrives in memory anyway. A GPU-to-GPU copy into the frame texture is
portable and skips the 1 ms CPU upload measured below; wrapping the buffer itself needs platform
code, left for the capture path.

### Platform priority: macOS first

Chosen: macOS on Apple silicon (Metal through wgpu) first, then Windows and Linux.
Considered: Windows first.
Why: the development and measurement machine is a Mac. Only parts of the measurement harness are
Mac-specific (the power sampler, per-process energy and the QoS class). wgpu targets Vulkan and
DirectX 12 with the same shaders and the CPU fallback runs anywhere Rust does, but neither was
tried on Windows or Linux.

### Smaller choices

- Blur and composite work on the sRGB-encoded values as stored, not linear light: it saves two
  conversions per tap, and the difference is mostly visible on bright highlights.
- Gaussian sigma is radius / 2, so the outermost tap sits at two sigma.
- Temporal smoothing is an exponential average that runs every frame, including frames that reuse
  an older model output, so a mask refreshed every Nth frame eases into its new shape.
- The composite adds 1/255 of the sharp pixel to the colour sum and 1/255 to the weight before
  dividing, which keeps it finite inside the person where every tap was excluded.

## Measurements

### Results

Mean of three runs per variant; each run is the 600-frame clip played at 30 fps. The baseline row
lists the shared settings; every other row changes one of them.

| Variant | Lever | CPU % | GPU % | GPU ms/frame | Frame p50 ms | Frame p99 ms | CPU W (process) | GPU W (over idle) | Mask flicker % | Quality |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| baseline | GPU, mask 256, every frame, half-res Gaussian r8, 1 pass, softening on | 22.6 | 0.51 | 0.17 | 8.74 | 12.22 | 0.29 | 0.13 | 4.97 | No dark or bright rim at the hair or hands. Fine hair strands past the mask blur with the background. |
| mask-192 | `segmentation.long_side = 192` | 20.4 | 0.51 | 0.17 | 8.10 | 13.58 | 0.17 | 0.13 | 3.10 | Faint partial-mask patches (about 0.2 to 0.3) beside the hair keep small background areas half sharp. |
| mask-128 | `segmentation.long_side = 128` | 17.7 | 0.52 | 0.17 | 6.59 | 11.82 | 0.09 | 0.12 | 2.04 | One mask texel is 10 px at 720p: a wider band beside the hair stays partly sharp and finger edges soften. Steadiest outline. |
| every-2nd | `segmentation.every_n_frames = 2` | 18.0 | 0.51 | 0.17 | 5.63 | 16.74 | 0.16 | 0.11 | 4.71 | Still head and torso as baseline. On the frame between model runs the edge of a fast hand drifts out of the reused mask and is blurred. |
| every-3rd | `segmentation.every_n_frames = 3` | 16.3 | 0.51 | 0.17 | 3.90 | 17.83 | 0.12 | 0.11 | 4.44 | As every-2nd with two frames of drift: fast fingers leave a blurred ghost. |
| blur-full | `blur.scale = full` | 22.7 | 1.28 | 0.43 | 9.17 | 12.76 | 0.29 | 0.28 | 4.97 | The same radius covers half the distance, so leaves stay recognisable. 2.5 times the GPU time. |
| blur-quarter | `blur.scale = quarter` | 21.8 | 0.35 | 0.12 | 8.32 | 12.19 | 0.31 | 0.09 | 4.97 | Strongest, smoothest blur for the least GPU time. No blockiness along the outline in the stills. |
| box-kernel | `blur.kernel = box` | 20.8 | 0.50 | 0.17 | 8.06 | 12.38 | 0.34 | 0.12 | 4.97 | Same cost as the Gaussian; slightly stronger, flatter blur; no visible ringing. |
| radius-4 | `blur.radius = 4` | 21.1 | 0.37 | 0.12 | 8.35 | 10.68 | 0.34 | 0.10 | 4.97 | Weak blur: background detail stays recognisable. |
| radius-16 | `blur.radius = 16` | 20.6 | 0.80 | 0.27 | 8.24 | 10.86 | 0.35 | 0.17 | 4.97 | Strong blur; background reads as soft colour. |
| two-passes | `blur.passes = 2` | 21.0 | 0.89 | 0.30 | 7.91 | 12.87 | 0.33 | 0.17 | 4.97 | Slightly smoother than baseline at 1.75 times the GPU time. |
| no-softening | `edge.softening = false` | 20.5 | 0.51 | 0.17 | 7.54 | 12.45 | 0.29 | 0.12 | 4.97 | Saves the 0.5 ms mask blur on the CPU. A thin band of background stays sharp where the mask is partial; hard to see on this clip. |
| cpu | `backend = cpu` | 483.8 | n/a | n/a | 13.66 | 22.94 | 13.66 | 0.00 | 4.97 | Same image as the GPU within 1 level. Six of 1,794 timed frames went over the 33 ms budget. |

Mean time per frame in each stage, in milliseconds ([`measurements/m1-ultra/results.md`](measurements/m1-ultra/results.md) has every row):

| Variant | Upload | Model, when it runs | Mask smoothing and edge blur | Blur and composite, wall | GPU |
|---|---:|---:|---:|---:|---:|
| baseline | 1.07 | 5.86 | 0.54 | 1.16 | 0.17 |
| mask-128 | 1.63 | 3.69 | 0.21 | 1.24 | 0.17 |
| every-3rd | 1.42 | 7.68 (1 frame in 3) | 0.72 | 1.39 | 0.17 |
| blur-full | 1.04 | 5.90 | 0.54 | 1.45 | 0.43 |
| no-softening | 1.00 | 5.71 | 0.02 | 1.17 | 0.17 |
| cpu | 0.00 | 4.11 | 0.38 | 9.54 | n/a |

### What the numbers say

- The model is most of the cost. On the GPU backend it is about two thirds of the frame time and
  nearly all of the process's CPU energy; the blur and composite take 0.1 to 0.4 ms of GPU time
  in every variant. The mask size is the lever that matters: 128 on the long side uses a third of
  the CPU energy of 256, and 192 a little over half, at the cost of a coarser outline.
- Running the model every 2nd or 3rd frame cuts the median frame time by a third to a half and
  CPU energy by 45 to 60 percent, but p99 rises from 12 ms to about 17 and 18 ms: the frames
  that do run the model start from lower CPU clocks after the idle frames. Moving hands also lag
  behind the reused mask.
- Blur resolution, kernel, radius and passes change only GPU time and GPU power, and the GPU
  stays under 1.5 percent busy in all of them. Apart from that GPU time, their CPU and frame-time
  differences are within the run-to-run noise (see below).
- The CPU backend fits in the 33 ms budget at 720p30 but uses about 4.8 cores and 47 times the
  CPU power of the GPU backend's baseline.
- Uploading a frame from memory costs about 1 ms of CPU per frame. A capture path that hands
  `Blur::process_texture` a frame already on the GPU skips it.
- Back to back with no pacing, as the demo renders, the baseline takes 6.2 ms per frame including
  reading the result back: steady load keeps the CPU clock up. Paced at 30 fps, frames are slower
  (8.7 ms) because the CPU slows down between them. Paced numbers are the ones a camera sees.

### How they were taken

- Machine: Apple M1 Ultra (16 performance and 4 efficiency cores, 48-core GPU, 64 GB), macOS 26.7,
  Metal through wgpu. It is a desktop on mains power. Other programs kept running during the
  runs, among them a remote-desktop host encoding the screen.
- Clip: the 20 second 1280 x 720, 30 fps NIOSH interview cut as `assets/README.md` describes, 600
  frames, decoded into memory before measuring, then played to each variant at 30 fps.
- Each run loads the variant, idles 5 s, processes 30 warm-up frames, then the 600 timed frames.
  Every variant ran three times, interleaved (all variants once, then all again, then a third
  time). Command:
  `person-blur-bench --repeat 3 --snapshots 90,390 --power-sampler macmon`. The harness runs at
  user-interactive QoS, the class Apple gives to work that refreshes what the user sees.
- **CPU %**: user plus system CPU time of the process over wall time, as a percentage of one core.
- **GPU %** and **GPU ms/frame**: GPU execution time of the blur and composite, from timestamp
  queries, as a share of wall time and per frame. The small downscale dispatch for the model
  input is not included. The GPU's system-wide active residency from macmon was 12 to 18 percent
  during every GPU run against 0.6 to 1.7 percent idle; it counts all GPU work, including the frame
  upload copies, and time at the lowest clock.
- **Frame p50 / p99**: from handing the frame to `Blur` until the GPU finishes the composite, with
  the result left on the GPU as a display or virtual camera would use it. For the CPU backend,
  until the output frame is in memory.
- **CPU W (process)**: CPU energy macOS bills to the process (`proc_pid_rusage`,
  `ri_energy_nj`) over the run, divided by its length. It leaves out other programs and the GPU.
- **GPU W (over idle)**: system GPU power from macmon during the run, minus the 5 s idle window
  just before it. The GPU was otherwise nearly idle (under 0.02 W), so this is the blur's own
  draw to within about 0.02 W.
- Whole-chip power was recorded too
  ([`measurements/m1-ultra/results.json`](measurements/m1-ultra/results.json)), but the machine's
  idle draw moved between 3.5 and 18.4 W during the pass as other programs worked, so its
  differences between variants are not meaningful.
- Noise: during the second round, the blur-lever runs (blur-quarter to two-passes) coincided with
  heavy load from other programs, which raised the CPU clock. Their frame times in that round
  were 2 to 3 ms lower and their CPU energy higher than in the other two. The per-run figures are
  in `results.json`.
- **Mask flicker %**: mean frame-to-frame change of the mask in its outline band (values between
  0.1 and 0.9), on a common 256 x 144 grid, as a percentage of the 0..1 range. The speaker's own
  motion adds to it equally for every variant; blur levers do not change the mask, so they share
  the baseline's figure.
- Quality notes come from crops of the stills at frames 90 and 390, the mask view at 256, 192 and
  128, and overlay stills taken one frame after a model run for every-2nd and two frames after
  for every-3rd.

## Sources

| Source | Used for | Licence |
|---|---|---|
| [MediaPipe Selfie Segmenter, landscape](https://huggingface.co/litert-community/MediaPipe-ImageSegmenter-Selfie-Landscape), Google, with its model card | The model, input size 256 x 144 | Apache-2.0 |
| [onnx-community/mediapipe_selfie_segmentation_landscape](https://huggingface.co/onnx-community/mediapipe_selfie_segmentation_landscape) | The ONNX export loaded by the crate (`onnx/model.onnx`, SHA-256 `7a0adcfd…2d24`) | Apache-2.0 |
| [MediaPipe Image Segmenter documentation](https://developers.google.com/edge/mediapipe/solutions/vision/image_segmenter) | Model variants and input shapes | Documentation |
| [tract](https://github.com/sonos/tract), Sonos | ONNX runtime in Rust | MIT or Apache-2.0 |
| [wgpu](https://wgpu.rs) and its [API documentation](https://docs.rs/wgpu/31) | GPU backend | MIT or Apache-2.0 |
| [WGSL specification](https://www.w3.org/TR/WGSL/) and [WebGPU specification](https://www.w3.org/TR/webgpu/), W3C | Shader language, sampler and storage-texture rules | W3C document licence |
| H. Knutsson and C.-F. Westin, "Normalized and Differential Convolution", CVPR 1993 | Dividing a weighted blur by its accumulated weight | Paper |
| W. M. Wells, "Efficient Synthesis of Gaussian Filters by Cascaded Uniform Filters", IEEE PAMI 8(2), 1986 | Repeated box passes approaching a Gaussian | Paper |
| P. Kovesi, "Fast Almost-Gaussian Filtering", DICTA 2010 | Box versus Gaussian trade-off | Paper |
| T. Hou and T. Mullen, ["Background Features in Google Meet, Powered by Web ML"](https://research.google/blog/background-features-in-google-meet-powered-by-web-ml/), Google Research blog, 30 October 2020 | Quality trade-offs to expect: low-resolution segmentation, mask-weighted separable blur to avoid halos, blur at low resolution then blended at full | Public article; no code, shader text or constants were taken from it |
| ["Science Speaks – Talking to Women in Science (Sudha, Medical Officer)"](https://commons.wikimedia.org/wiki/File:Science_Speaks_-_Talking_to_Women_in_Science_%28Sudha%2C_Medical_Officer%29.webm), NIOSH, 2013, via Wikimedia Commons | The recorded test clip, 20 s from 3:20, 1280 x 720 | Public domain (work of the US federal government) |
| [macmon](https://github.com/vladkens/macmon) | Reading GPU and chip power and GPU residency without root during measurement | MIT |
| `proc_pid_rusage` and `struct rusage_info_v6` in the macOS SDK's `<sys/resource.h>` and `<libproc.h>` | Per-process CPU energy (`ri_energy_nj`) in the harness | Apple SDK headers, read for the structure layout only |
| Apple, [Prioritize work with quality-of-service classes](https://developer.apple.com/library/archive/documentation/Performance/Conceptual/EnergyGuide-iOS/PrioritizeWorkWithQoS.html), Energy Efficiency Guide | Running the harness at user-interactive QoS | Documentation |

No vendor binaries, shader text, constants, model files or internal identifiers from any
proprietary implementation were used. The model is Google's public MediaPipe release under
Apache-2.0, not a file taken from a product.
