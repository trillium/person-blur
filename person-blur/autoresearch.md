# Autoresearch: make person-blur cheaper per frame without changing what it shows

Session document for the overnight loop on ultra, shared by its two runners: Claude Code
(the default, `scripts/autoresearch-claude.sh`, with the skill in
`.claude/skills/person-blur-autoresearch/`) and pi with pi-autoresearch on
`ollama-local/qwen3-coder:30b` (`scripts/autoresearch-night.sh`). `scripts/autoresearch.sh`
starts either. The runner copies this document to `.auto/prompt.md`, which the loop resumes from
after every context reset. Run from `person-blur/`, on its own branch, with a clean tree.

## Goal and metric

Lower the CPU work of one frame at 720p30 in the person-blur library. The workload is the
20 second, 600 frame clip `assets/speaker-720p30.mp4`, played at 30 fps to the GPU backend.

- Metric: `instructions_m_per_frame`, instructions retired per timed frame in millions.
- Direction: lower is better. The unchanged code reads about 56.1.
- It repeats to within 0.16% and is unaffected by clock speed, so a change
  is kept only when it is at least 0.5% better than the best kept run (`min_delta_percent` 0.5:
  the best kept reading divided by the new one is at least 1.005).
- One experiment is `scripts/autoresearch-bench.sh`, about 75 seconds with the build and tests.
  It prints the metric and `quality_loss`, and beside them `cpu_ms_per_frame`, `peak_rss_mb` and
  `wall_s`, which are recorded but decide nothing.
- On a Linux machine without a GPU, the metric is counted under valgrind's callgrind on the thread
  that calls the library, the shaders run on Mesa's software renderer, and the experiment also
  prints `software_gpu=1` and `software_gpu_instructions_m_per_frame`, the renderer's own count.
  Those numbers are that machine's: its baseline is measured there, never compared with the 56.1.
  A new machine, even another of the same kind, needs a baseline of its own in a fresh
  `.auto/log.jsonl`: two of GitHub's x86_64 runners read the same code 0.8% apart, more than the
  keep margin. One experiment takes about 2.5 minutes on a 4-core arm64 virtual machine and 6 to 7
  on GitHub's 4-core x86_64 runners, most of it the count.

## How one experiment goes

1. Pick one idea in this run's target (the run prompt names it and its files) and change the code
   with the edit or write tool. `experiment` only builds and measures what is on disk.
2. Call `cargo_check` and fix what it reports. `experiment` is refused until it passes.
3. Call `experiment` with a description of the change. A kept change is committed; anything else
   is reverted, so the next idea starts from a clean tree.

With the Claude runner the tools are `node scripts/claude-experiment.ts check` in place of
`cargo_check`, `... run --description "..."` in place of `experiment`, and `... status`; there is
no `experiment_set`, and a run ends when you end your turn. The rules below hold the same.

With pi, call `experiment_set` once at the start of every pi run, before `experiment`. It always applies
the same setup, whatever you pass: `instructions_m_per_frame` with the 0.5% margin. The first
`experiment` of a session measures the unchanged code as the baseline; after it, an `experiment`
is refused unless a file under `src/` changed. When you have no idea left, call `experiment_set`
with only `mode` `off`: that ends this pi run, and the next one takes the next target.

A reading that would be kept, or misses the margin by no more than the 1.0% that load can add to a
count, is counted again in turn with the last kept code until both counts repeat, and only the change's
gain over the kept code beside it counts. A lucky reading, a busy machine, or a machine that has changed
since the baseline therefore neither keeps nor rejects a change.

How busy the machine is never decides: the metric counts instructions, and no step waits for or times
out on load, so run an experiment whatever else is running. "Not measured" means the machine had too
little free memory or its counts did not repeat; nothing was logged or reverted, so run the same
experiment again. A kept change is confirmed on frame time later, when its branch is timed against main
(README, "Measuring on a busy machine").

## Quality floor (a run that breaks it is a failure and is reverted)

`scripts/autoresearch-bench.sh` enforces all of these and prints no metric when one fails:

1. The GPU/CPU parity tests pass (`cargo test --release`: `tests/backend_parity.rs`,
   `tests/gpu_input.rs`, `tests/model.rs`).
2. Mask flicker does not rise: `mask_flicker_pct` stays at or below 5.02 (unchanged code: 4.97).
3. The output stays the same: `quality_loss` stays at its floor of 0.010, i.e. the masks and
   sampled output frames match a mask-256, every-frame reference run.

A box set up with `scripts/arm64-emulation-setup.sh` adds a fourth check: a change whose x86 count would be
kept, but whose arm64 count (`arm64_instructions_m_per_frame`) is over 0.6% above the kept code's, prints no
metric and is a `CRASH`. That is not a broken floor: the change helps only x86. The Studio comparison
confirms a kept change before it merges.

Do not lower `long_side`, raise `every_n_frames`, change the model or the blur settings, or move
CPU work to the GPU to buy speed: those are quality trades, not speedups.

## Files you may edit

Only your run's target's files, listed in `tuning/targets.json` with the idea for each target. An
edit to any other file is refused, as is `bash` (with Claude, any Bash but the experiment tool).
Everything else, `tests/`, `scripts/`, `tuning/`, `.pi/`, `.claude/`, this document, `Cargo.toml`
and `../obs-person-blur`, defines the measurement or the floor.
No new dependencies, and nothing that changes the shaders' maths.

## Notes

Keep a short log of what was tried and what each change did, below this line.

### 2026-12-14, Claude cloud box (Linux, 4 cores, no GPU: lavapipe and callgrind), demo of 3

Baseline at 880361c: `instructions_m_per_frame` 95.25 (callgrind, main thread),
`software_gpu_instructions_m_per_frame` 640.43, `cpu_ms_per_frame` 66.0, `peak_rss_mb` 2444,
`wall_s` 227. These are software-GPU numbers; they do not compare with ultra's 56.1.

- Kept, 95.25 to 87.79 (8.5%): `blur_mask` in `src/mask.rs`. The edge-softening blur took the
  clamp and a bounds check on every tap; interior pixels now read a slice without the clamp and the
  vertical pass adds a whole row per tap. Taps sum in the same order, so the output is the same to
  the bit. Commit 2f2d15e.
- Tried, not measured (the run was stopped first): `upload_mask` in `src/gpu.rs`, converting both
  masks to f16 a slice at a time with half's `convert_from_f32_slice` and interleaving into a
  pre-sized buffer, in place of a per-value `flat_map(..).collect()`. Worth a run.
- Ideas not tried yet: cache the per-frame texture views and bind groups in `GpuRenderer::render`
  and `segmentation_input` (target gpu-encode); clamp the model output through a contiguous slice
  rather than the ndarray iterator in `src/segment.rs`.

### 2026-12-14 evening, Claude cloud box (Linux, 4 cores, no GPU: lavapipe and callgrind), $15 cap

Baseline at 2a39b4c: `instructions_m_per_frame` 87.79, `software_gpu_instructions_m_per_frame`
640.43, `cpu_ms_per_frame` 66.6, `peak_rss_mb` 2448, `wall_s` 230. Software-GPU numbers.
3 experiments (baseline included), 2 kept, 0 reverted; stopped when the budget was lowered to $15.

- Kept, 87.79 to 86.82 (1.1%): `upload_mask` in `src/gpu.rs` converts both masks to f16 a slice at
  a time with half's `convert_from_f32_slice`, then interleaves into a pre-sized buffer, in place
  of a per-value `f16::from_f32` in `flat_map(..).collect()`. Same rounding. Commit 313ae54.
- Kept, 86.82 to 86.11 (0.8%): `SelfieSegmenter::segment` in `src/segment.rs` clamps the model
  output through `as_slice()` with `map(..).collect()`; the push loop over the ndarray iterator
  stays as the fallback for a strided view. Commit a8d34af.
- `cpu_ms_per_frame` read 76 on both kept runs against 67 at baseline; it is wall-clock CPU on a
  shared box and decides nothing, but worth watching on ultra.
- Ideas not tried yet: cache the per-frame texture views and bind groups in `GpuRenderer::render`
  and `segmentation_input` (target gpu-encode); reuse the f16 scratch buffers in `upload_mask`
  across frames; avoid `rgb.to_vec()` in `segment` by building the tensor from an owned Vec.

### 2026-12-14 night, Claude cloud box (Linux, 4 cores, no GPU: lavapipe and callgrind), $50 cap

Baseline at 9abd6b9: `instructions_m_per_frame` 86.11, `software_gpu_instructions_m_per_frame`
640.43, `cpu_ms_per_frame` 74.2, `peak_rss_mb` 2446, `wall_s` 201. Software-GPU numbers.
5 experiments (baseline included), 2 kept, 2 discarded. Final 83.68 (2.8% fewer). Stopped with
budget left: what remains in the editable files is about 2% of the main thread (see below).

- Kept, 86.11 to 85.67 (0.51%): two copies of the segmentation input dropped. `Segmenter` gains a
  provided `segment_owned(Vec<f32>, ..)`, which `SelfieSegmenter` overrides to build the tensor
  from the Vec itself (no `rgb.to_vec()`); `Blur::run` calls it. `segmentation_input` reads the
  mapped buffer straight into a `Vec<f32>` (`read_buffer_f32`) instead of a byte Vec and a cast
  `to_vec`. Commit 5812e4d.
- Kept, 85.67 to 83.68 (2.4%): `blur_mask` horizontal pass. Interior pixels accumulate tap by tap
  across the row (x innermost, as the vertical pass already did) instead of a per-pixel reduction
  over the taps, which could not vectorize. Same start value and tap order, so bit-identical.
  Commit 97cea90.
- Discarded, +0.10%: texture views and the five bind groups made once per size in
  `ensure_sized` instead of every frame. wgpu's bind-group setup is cheap here; not worth retrying.
- Discarded, +0.20%: one tract `TypedSimpleState` per input size kept across frames (`spawn()`
  once) instead of `plan.run()`. Session setup is not where tract's time goes.

Where the main thread goes (callgrind_annotate on thread 1 of the count run, at 9abd6b9):
`SimplePlan::run` 87% inclusive, of which tract's `Resize::eval` 41% (`resample_axis` 33% self,
plus a `memset` per output element: on the last axis `inner` is 1, so it fills and loops per
float). Convolutions and matmuls most of the rest; `Tensor::deep_clone` from tract's `IntoShape`
and binary ops about 2%. `quality::grid` and `MaskReadings::push` (bench side, not editable) about
5%. `blur_mask` was 3.5% before the change above; upload, render and `segmentation_input` about 2.5%.

Ideas not tried, and why:
- The big lever is tract's bilinear `Resize` (41%). The fix belongs in tract (a fast path for the
  last axis, or a version that has one); `Cargo.toml` and the model are off limits for this loop,
  so it needs the owner's call. Rewriting the graph's Resize nodes would change the model.
- Running tract's matmuls on worker threads would move instructions off the counted thread without
  lowering CPU work: it games the metric, so it stays out.
- Small leftovers, each likely under the 0.5% margin: reuse the f16 scratch Vecs in `upload_mask`;
  drop the `smoothed` clone in `Blur::run`; a persistent staging buffer for the frame upload (the
  `write_texture` copy is about 0.6% and one copy stays either way).

### 2026-12-14 late, Claude cloud box (Linux, 4 cores, no GPU: lavapipe and callgrind), $65–70 budget

From 44d8fd0: 83.68 to 39.37 instructions_m per frame (53% fewer) in 6 kept experiments of 12.
Every kept change is bit-identical to main: unit tests compare against tract to the bit, and a
30-frame hash of the model output, smoothed mask and GPU output frame matches main both natively
and under valgrind (the box has AVX-512 natively; valgrind hides it, so tract picks different
kernels there. Bit tests that depend on the kernel must also be run under `valgrind --tool=none`).

- Kept, 83.68 to 68.26: `FastResize`. tract's bilinear Resize nodes (matched by their ONNX name,
  rank 3 after optimization) become an op with precomputed taps and the same sums.
- Kept, 68.26 to 55.14: two-tap path for the resize. Kept, 55.14 to 50.86: exact 2x W pass.
- Kept, 50.86 to 49.98: `Segmenter::segment_filled`. The GPU readback fills the model's own
  uninitialized input tensor: no zeroed Vec, no copy.
- Kept, 49.98 to 49.19: `OwnedBin`. Same-shape f32 Adds write into whichever input they own.
- Discarded twice, then kept, 49.19 to 42.15: `FastDepthWise`, tract's depthwise sums (bias,
  then `+ k*x` per in-bounds tap in raster order, separate multiply and add). v1 (66.18) left the
  narrow planes on scalar edge paths; v2 (72.68) built lane masks per tap in the hot loop. v3
  precomputes tap offsets and a [block][kx] mask table, runs 4 blocks per tap inside and 2
  masked blocks at the edges, and splits stride-2 rows into even/odd planes.
- Discarded, +0.19%: no zero-filled buffers in `blur_mask` and `upload_mask` (the mask is small).
- Kept, 42.15 to 39.37: `FastSpatialConv`, the dense first conv. It mirrors tract's
  `DirectSpatialConv` zones and runs (patch rebuilt with `PatchSpec` and checked against the op's
  `info()`), uses fused multiply-adds exactly where tract's AVX2+FMA `conv_w4` loop does and a
  separate multiply then add elsewhere. Only swapped when tract would pick that kernel.

How to profile the model: callgrind on the bench binary lost its symbols here; profile a small
binary that runs the model instead (`valgrind --tool=callgrind ./maskhash 3`) and use
`callgrind_annotate --tree=caller` for memcpy and deep_clone callers.

Where the model's time goes now (per frame, about 31M): tract's matmuls about 10M, the
depthwise convs about 8M, the first conv about 2M, the rest small ops and allocation.

Ideas not tried, and why:
- The 4 `IntoShape` reshapes before 1x1 convs deep-clone their input (about 0.8 MB a frame),
  because the same tensor feeds a later skip connection. Avoiding it needs a reshaped view or
  extra plan dependencies; tract's pack keeps the input's Arc between runs, so it is not simple.
- Fusing the ReLU and HardSwish that follow 7 depthwise convs into `FastDepthWise`: about 0.5%.
- Changes that are not bit-identical need the owner's call: moving the decoder's Resize past a
  1x1 conv, or tract's conv knobs.

### 2026-12-15, M1 Ultra (Metal), $19 budget

From 82bcf2d: 45.18 to 31.21 instructions_m per frame (31% fewer) in 39 experiments: the baseline,
9 kept, 24 discarded, 5 crashed (4 of those were tests that fail on purpose to print where the time
goes). Stopped at $16.95, after five Claude processes in a row had no idea left. Most gains are
arm64 code: the x86 swaps from the runs before did not run there. Masks and output frames hash the same as main's
over the clip, on both backends at mask 256, 192 and 128.

- Kept, 45.18 to 42.41: frame upload through a staging buffer kept mapped between frames, in place of
  `queue.write_texture`. Kept, 42.41 to 42.17: the mask the same way, with scratch kept across frames.
- Kept, 42.17 to 35.06: `FastResize` channel last. Two-tap outputs are computed a whole channel run
  at a time, which vectorizes.
- Kept, 35.06 to 34.27: `SuffixBin`. An f32 Add or Mul whose second input repeats over the leading
  axes is one flat pass, in place when it owns the first input. Also runs on x86.
- Kept, 34.27 to 33.71: `FastSpatialConv` on arm64, with the fused multiply-add bounds of tract's
  NEON `conv_w4`.
- Kept, 33.71 to 32.05: `FastDepthWiseHwc`, tract's NEON `depthwise_c` sums in blocks of 16, 8 and 4
  channels, four positions per weight load. The first version, 4 channels by 8 positions, read 34.21.
- Kept, 32.05 to 31.86: bind groups made once per size, buffer reads through one kept flag, the
  smoothed mask copied into last frame's buffer, and the masks converted and interleaved straight into
  the mapped buffer. Each alone is under the margin.
- Kept, 31.86 to 31.51 and 31.51 to 31.21: `FastSpatialConv` keeps its arranged weights across frames,
  and its edge columns and run tails go a vector at a time.
- Discarded: `FastMatMul`, which read the input in place and skipped tract's packing, 36.98 and 34.87
  against 32.05. The packed kernel wins on arm64. Wider `FastDepthWiseHwc` blocks, 31.94 at best,
  under the margin.
- Discarded, within noise: one input tensor kept across frames, the plain topological plan order,
  clamping the model output in place, a one-copy output readback.
### 2026-12-15/16, Claude cloud box (Linux, 4 cores, no GPU: lavapipe and callgrind), $99 minimum

From f16c889 (PR #19 merged): 39.37 to 11.50 instructions_m per frame (71% fewer) in 16 kept experiments of 20 logged
(1 discarded; 2 crashes: the load guard, so set `MAX_LOAD_PER_CPU=100` when several clones bench
at once, the count being deterministic; and #19, a combine step whose tests did not build yet,
re-run whole as #20). Every kept change is bit-identical to
main: to-the-bit unit tests against tract and scalar references (run natively and under
`valgrind --tool=none`), and the 30-frame hashes match main in both modes (native model
84cac6ba3ef8e086, smoothed 9d421dd9a642d7fd, output c13456acc4d651b2; valgrind model
d82d2672f9cefc44, smoothed 048e23ceabddccf3, output b760f4b7f888e256). x86 fallbacks
(Nehalem, Sandy Bridge, Ivy Bridge, Haswell under qemu) and arm64 (qemu-aarch64) also match main.

How it was run: ideas from brainstorm agents, then 3-4 workers at a time in separate clones, each
verified alone, then combined in one worktree and logged through the experiment tool.

- Kept, 39.37 to 30.09: `FastPointwise` replaces tract's pack + matmul for the 23 1x1 convs where
  tract picks an `fma_mmm_f32_*` kernel (accumulator +0.0, one FMA per k in order, then the fused
  ops), reading the reshape's input directly; later an asm channel loop per tile with the five
  epilogue patterns compiled in, and 15-vector tiles.
- Kept, 30.09 to 26.63: AVX elementwise ops (FastHardSwish, OwnedBin, FastMean, FastByScalar, all
  gated on tract's generic kernels) and an AVX mask path (blur, F16C upload).
- Kept, 26.63 to 24.30: FastResize AVX for the decoder's exact 2x; `DeconvScatter2x2` writes the
  last ConvTranspose straight into an uninitialized tensor.
- Kept, 24.30 to 23.86: the model input read in place from the mapped readback (`segment_borrowed`).
- Kept, 23.86 to 22.05: calling-thread cuts (integer floor in `Mask::sample`, blur scratch reused,
  bind groups made once per size).
- Discarded, 22.27: FastDepthWise epilogue fusion on the old depthwise. It pays on the final
  stack (+0.23 when ablated) and is inside the rewrite below.
- Kept, 22.05 to 15.64: FastDepthWise rewrite: each channel copied once into zero-padded planes
  (stride 2: even/odd split), unmasked R x B tiles with each weight broadcast once; same sums.
  Then tiles with one pointer per row (13.48), asm tiles with ReLU/hard swish/add folded (11.80),
  and planes kept between runs with one asm fill pass and one asm block for all channels.
- Kept, 14.97 to 13.99: FastSpatialConv 8 output channels per pass; `FastMatVec` for the 19
  squeeze-excite products where tract picks `fma_mmm_f32_64x1` (valgrind path), in its order.
  Later its rows of three in asm (`fast8_grid`).
- Kept, to 12.65: decoder folds (AddScaled, MeanOfSum), sigmoids folded where tract's kernel is
  provably the same instruction sequence (all 2^32 inputs tested), uploads staged in place, tract's
  leftover IntoShape folded, AVX smoother and edge blur.
- Kept, to 12.16: FastResize duplicated-row 2x path; asm deinterleave.
- Kept, 11.80 to 11.50 (#20, which also carries #19's changes): depthwise planes kept between
  runs, FastSpatialConv rows in asm, 15-vector pointwise tiles, and the ablation below.
- Ablation on the final stack: every pass still pays except the smoother's recycled buffer
  (removed, equal); about 600 lines that later rewrites left unreachable deleted.

Hazards learned:
- An edit anywhere can change the codegen-unit split and flip inlining of `Mask::sample` inside
  `quality.rs`'s grid, a jump of about 1.7M. It is now `#[inline(always)]`; check any odd jump
  with `nm -C -S`.
- Gate every custom op on the kernel tract actually picks (natively AVX-512, under valgrind
  AVX2+FMA), or match tract on both paths.
- Under valgrind, glibc memcpy/memset of 4 KB or more cost about 1 instruction per byte; an AVX
  loop costs 0.05-0.07.
- Memcheck on tract needs `--vex-guest-max-insns=20` or it reports false errors.
- `maskhash model N` totals wobble by up to 0.25M; compare per-function costs.
- A change that pays on this x86 metric can cost on arm64: the integer `Mask::sample` made the
  M1 Studio bench's CPU backend 8% more instructions (5.6% slower), so it is x86-only now. Read
  the PR's Studio bench comment before calling a run done.

Where the time goes now (per frame): the quality grid in `quality.rs` about 2.9M (not editable),
FastPointwise about 3.9M (floor about 3.05M), FastDepthWise about 1.87M per run, FastSpatialConv
about 0.84M, FastResize about 0.36M.

Ideas not done, and why:
- arm64: a NEON FastDepthWise that matches tract's arm64 depthwise exactly. It cannot move this
  x86 metric, but it is the biggest gain left for Apple silicon and arm64 phones.
- The quality grid (about 2.9M a frame) is the biggest single cost left; `quality.rs` is not an
  editable file, so it is the owner's call.
- Small: depthwise stride-1 interior reads without the padded copy (0.02-0.03M), FastSpatialConv
  one asm call per zone (10-12K) and its deinterleave (about 80K total), merging wgpu submits
  (0.03-0.05M), a 15-vector hard swish pointwise epilogue (3K).
- Tried and dropped: ViewShape (FastPointwise reads the reshape input already), a custom
  executor (under 0.1M), folding the SE multiply into pointwise (20-50K), FastResize fused into
  its consumer (redoes work), pre-broadcast pointwise weights (register limits), wider intrinsic
  depthwise tiles (spills), smoother/packing fused into the blur (about 5K).
- Changes that are not bit-identical need the owner's call.

### 2026-12-22, M1 Ultra (Metal), $19 budget

From main with PR #35's arm64 resize fix (the library code of 127a6f7): 31.24 to 13.40
instructions_m per frame (57% fewer) in 22 experiments: the baseline, 13 kept, 4 discarded, 4
crashed (3 were tests that fail on purpose to print each graph node's instructions; 1 was a first
conv test that covered sizes tract does not run as a direct conv, fixed in the next run). $19.30
over two Claude processes on Opus 5.6: `segment-input` for 20 experiments, then `gpu-encode` for 2.
Masks and output frames hash the same as main's over the clip on this Mac (600 GPU and 200 CPU
frames, mask 256, 192 and 128), and over 30 frames on x86_64 and arm64 Linux with a software GPU,
where none of the AMX code runs.

Timed in turn with main (`scripts/bench-ab.mjs`), the GPU backend ran faster in all 60 pairs:
the fastest frames took 42% less time on this Mac (the model 48% less, the median frame 3.88 to
2.35 ms) and 44% less on the Studio's M1 Max. Both still read unsettled. The clock filter left out
every pair, because AMX work lowers the cycles per CPU millisecond the filter reads (2.84 against
3.01 GHz here). The CPU backend, where the model is a small share of the frame, read 6.0% faster.

Most of the gain is Apple's AMX unit, the matrix coprocessor tract's own `apple_amx_mmm_f32` kernels
use. Each AMX op is swapped in only where tract picks that kernel for the model (`tract_uses_amx`),
so Linux arm64, a virtual Mac and qemu keep the NEON paths. AMX is undocumented: the instruction
encodings are written by hand, as in tract (`amx::op`, `amx::set`, `amx::clr`).

- Kept, 31.24 to 20.65: `AmxPointwise`. The 1x1 convs tract runs on NEON tiles go to 64 pixel by
  16 channel AMX tiles that read the activation in place; the same fused sums in the same k order.
- Kept, 20.65 to 19.30: `FastResize` exact 2x in both directions as one NEON pass that shares each
  near and far product between the two outputs reading it.
- Kept, 19.30 to 17.53: the first conv on AMX (the fused points in 64 by 16 tiles, the separate
  multiply and add points 16 channels at a time on NEON).
- Kept, 17.53 to 16.50 and 16.50 to 15.52: the channel-last depthwise convs on AMX (one vector
  multiply-add per tap for 16 channels), then the channel-first 3x3 depthwise conv in 64 column tiles.
- Kept, 15.52 to 14.72: element-wise passes left on scalar fallbacks on arm64 (broadcast multiplies,
  channel-last means, scale then add) in NEON blocks or one AMX pass.
- Kept, 14.72 to 14.44: channel-last activations transposed on AMX, and the matmuls tract
  already runs on AMX taken without its pack.
- Kept, 14.44 to 13.50 in four steps: tighter AMX and NEON loops (one asm block per tile, operands
  in registers, ReLUs and residual adds folded into the depthwise tiles, register pairs for aligned
  loads and stores).
- Kept, 13.50 to 13.40: where the GPU shares memory with the CPU (wgpu `IntegratedGpu` or `Cpu`),
  `MAPPABLE_PRIMARY_BUFFERS`: the GPU writes the segmentation input and the timestamps straight into
  the buffers the CPU maps, so two copies a frame go.
- Discarded: 8x8 activation packs for channel-last inputs (31.16, under the margin); folding the
  ReLUs and residual adds with more operands built in registers than a tile has room for (14.25
  twice, before the leaner version was kept); no Metal debug labels in release builds (13.40).

How to profile the model here: a throwaway test that runs the plan one node at a time and reads
`usage.rs`'s instruction counter around each node, then panics with the list, largest first. The
run did this three times, and the next tries went after the largest nodes.

Ideas not done, and why:
- Hard swish on AMX would lower the count, but is expected to run slower than the NEON version.
- wgpu splits each frame into about nine Metal command buffers. Merging them means encoding through
  `wgpu::hal`, where wgpu no longer tracks what the GPU still reads.
- `gpu-upload` and `mask-smoothing` were not reached: the budget ended in `gpu-encode`. The CPU copy
  of each 3.7 MB frame in `upload` is about 3% of the count.
- The model input still gets a fresh tensor every frame (`segment_filled`).
