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
- It repeats to within 0.16%, and is unaffected by other programs and clock speed, so a change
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

A reading that would be kept is measured a second time and the worse of the two counts, so a
single lucky reading keeps nothing.

## Quality floor (a run that breaks it is a failure and is reverted)

`scripts/autoresearch-bench.sh` enforces all of these and prints no metric when one fails:

1. The GPU/CPU parity tests pass (`cargo test --release`: `tests/backend_parity.rs`,
   `tests/gpu_input.rs`, `tests/model.rs`).
2. Mask flicker does not rise: `mask_flicker_pct` stays at or below 5.02 (unchanged code: 4.97).
3. The output stays the same: `quality_loss` stays at its floor of 0.010, i.e. the masks and
   sampled output frames match a mask-256, every-frame reference run.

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
