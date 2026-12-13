# Autoresearch: make person-blur cheaper per frame without changing what it shows

Session document for the overnight loop on ultra (pi with pi-autoresearch, model
`ollama-local/qwen3-coder:30b`). `scripts/autoresearch-night.sh` copies it to
`.auto/prompt.md`, which pi-autoresearch resumes from after every context reset. Run from
`person-blur/`, on its own branch, with a clean tree.

## Goal and metric

Lower the CPU work of one frame at 720p30 in the person-blur library. The workload is the
20 second, 600 frame clip `assets/speaker-720p30.mp4`, played at 30 fps to the GPU backend.

- Metric: `instructions_m_per_frame`, instructions retired per timed frame in millions.
- Direction: lower is better. The unchanged code reads about 56.8.
- It repeats to within 0.16%, and is unaffected by other programs and clock speed, so keep a
  change only when it is at least 0.5% lower (`min_delta_percent`).
- One experiment is `scripts/autoresearch-bench.sh`, about 75 seconds with the build and tests.

Set the session up with one metric, unit `M`, direction `lower`, `min_delta_percent` 0.5.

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

- `src/segment.rs`: the model call and its input preparation.
- `src/lib.rs`, `src/gpu.rs`: per-frame encoding, uploads, buffers, the readback wait.
- `src/mask.rs`, `src/cpu.rs`: mask smoothing and edge softening.

## Off limits

`tests/`, `src/bin/person-blur-bench.rs`, `src/quality.rs`, `src/usage.rs`, `scripts/`,
`tuning/`, `variants.toml`, `autoresearch.md`, `.pi/`, the shaders' maths, `Cargo.toml` and
`Cargo.lock` (no new dependencies), and everything under `../obs-person-blur`. They define the
measurement or the floor, so changing them changes the score instead of the program.

## Ideas to try, from the measured profile (the model takes 5.9 to 6.5 ms of about 8.6 ms)

1. Model inference: reuse the input tensor instead of building a new `Vec` each frame
   (`rgb.to_vec()`); tract plan and threading options.
2. About 1 ms of blur and composite CPU time is encoding, submitting and waiting while the GPU is
   busy 0.17 ms: per-frame bind groups and buffers, the readback wait.
3. Upload of about 1 ms per frame: a persistent staging buffer.
4. Mask smoothing and edge blur, about 0.55 ms, and the mask clone in `Blur::run`.

## Notes

Keep a short log of what was tried and what each change did, below this line.
