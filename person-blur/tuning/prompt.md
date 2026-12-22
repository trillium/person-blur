# Autoresearch: make person-blur cheaper per frame without changing what it shows

Template for `.auto/prompt.md`. Copy it with `measure.sh` and `checks.sh` (see
the README's tuning section). Run from `person-blur/`, on its own branch, with a clean tree.

## Goal

Lower the CPU cost of one frame at 720p30 on this Mac, in the person-blur library, while
the blurred output stays visually the same. The workload is the 20 second, 600 frame clip
in `assets/`, played at 30 fps to the GPU backend.

## Readings

`measure.sh` prints `METRIC name=value`, each the median of its repeats, and for `instructions_m_per_frame` the lowest. Lower is better for all of them.

| Name | Role | What it is |
|---|---|---|
| `instructions_m_per_frame` | primary for code work | Instructions retired by the process per timed frame, in millions. Steady to about 0.1% and unaffected by clock speed; other programs can add up to 1.0% and never take any away. On Linux, counted under valgrind's callgrind on the thread that calls the library, repeating to within a hundredth of a percent. |
| `cycles_m_per_frame` | guard | CPU cycles per timed frame. Moves with clock speed, so it is noisier. |
| `cpu_ms_per_frame` | guard | CPU time per frame. Noisy. |
| `cpu_mw` | guard | CPU energy billed to the process. Noisiest; varied up to 55% between identical runs. |
| `gpu_ms` | guard | GPU time per frame. Moving work to the GPU lowers instructions without saving power, so it must not rise. |
| `frame_p99_ms` | guard | Slowest-frame time; the frame budget is 33.3 ms. |
| `bench_peak_rss_mb` | guard | The most resident memory the bench process held. |
| `mem_growth_mb`, `mem_steady_growth_mb` | guard | Memory the process grew by after the clip was decoded, and while frames flow. The steady one is about -16 MiB on the unchanged code (footprint falls after warm-up), so only a rise above that is growth. On Linux they are resident memory, and the steady one reads 2.1 to 3.6 MiB on the unchanged code. |
| `quality_loss` | objective for settings work | Mask difference in the outline band plus output difference, both against a reference run at mask 256 with the model on every frame, in percent, plus 0.01 because an objective of 0 is discarded as invalid. |
| `quality_mask_diff_pct`, `quality_output_diff_pct` | detail | The two parts of `quality_loss`. |
| `software_gpu` | detail | 1 when the shaders ran on a software renderer on the CPU (a machine without a GPU). Its GPU, frame and CPU times are then this CPU's, not a GPU's. |
| `software_gpu_instructions_m_per_frame` | guard, without a GPU | The software renderer's own instructions per frame under callgrind. Moving work into the shaders lowers `instructions_m_per_frame` and raises this. |

On Linux, `cycles_m_per_frame` and `cpu_mw` have no source and are not printed.

## Two kinds of work

- Code work (the default). Primary `instructions_m_per_frame`. Keep `tuning/candidate.toml`
  as it is: the quality reading then stays at its floor of 0.01, and `checks.sh` holds the
  output to the stills recorded before the loop. A change that raises `quality_loss` above
  the floor, or fails `checks.sh`, is not a speedup.
- Settings work. Two objectives, `cpu_ms_per_frame` or `instructions_m_per_frame` and
  `quality_loss`, with `min_delta_percent` and `max_regression_percent` set from the noise
  table. Edit only `tuning/candidate.toml`. Only `segmentation.long_side` and
  `segmentation.every_n_frames` change CPU cost beyond noise; the blur levers change GPU time.

On a cloud box with the arm64 emulation set up, the bench also prints `arm64_instructions_m_per_frame` and
rejects a change that raises it by more than 0.1% over the last kept code, though its x86 count fell. That
count is a filter only: it cannot see the matrix unit or Metal, and it read one change as 2.0% less work
where the Studio read 6.5%. The Studio comparison confirms a kept change before it merges.

`min_delta_percent`: 0.5 for `instructions_m_per_frame` (ten identical measurements spread 0.16%; see the README's noise section). Re-measure on the Mac that runs the loop.

## Files in scope

- `src/segment.rs`: the model call and its input preparation.
- `src/lib.rs`, `src/gpu.rs`: per-frame encoding, uploads, buffers, the readback wait.
- `src/mask.rs`, `src/cpu.rs`: mask smoothing and edge softening.
- `tuning/candidate.toml`: settings work only.

## Off limits

- `tests/`, `src/bin/person-blur-bench.rs`, `src/quality.rs`, `src/usage.rs`, `tuning/*.sh`,
  `variants.toml`, the shaders' maths, and anything under `../obs-person-blur`: they define
  the measurement, so changing them changes the score instead of the program.
- Do not lower `long_side`, raise `every_n_frames` or change the model to buy speed during
  code work: that is a quality trade, made in settings work.
- Do not add dependencies.

## Ideas to try, from the measured profile (model 5.9 to 6.5 ms of about 8.6 ms)

1. Model inference: reuse the input tensor instead of building a new `Vec` each frame, tract
   plan and threading options.
2. About 1 ms of blur and composite CPU time is encoding, submitting and waiting while the GPU
   is busy 0.17 ms: per-frame bind groups and buffers, the readback wait.
3. Upload of about 1 ms per frame: a persistent staging buffer.
4. Mask smoothing and edge blur, about 0.55 ms, and the mask clone in `Blur::run`.

## Notes

Keep a short log of what was tried and what each change did, here, below this line.
