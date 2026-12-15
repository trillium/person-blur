# Person Blur on the M1 Studio, after PR 19

Instruction counts per timed frame, before and after PR 19 (the instruction-count change that
merged as `f16c889`), on the six variants the earlier PR 19 re-measure used.

## Result

Instructions per timed frame fell about 4 to 7 percent on every GPU variant. The CPU backend
rose about 1.4 percent. Those counts repeat to within a fraction of a percent across the three
rounds, so the change is real and not noise.

| Variant | Before PR 19 (M/frame) | After PR 19 (M/frame) | Change |
|---|---|---|---|
| baseline (mask 256, every frame) | 48.14 | 44.93 | -6.7% |
| mask 192 | 33.01 | 31.08 | -5.8% |
| mask 128 | 21.95 | 21.03 | -4.2% |
| every 2nd frame | 29.23 | 27.70 | -5.2% |
| radius 16 | 48.08 | 44.91 | -6.6% |
| CPU backend | 1692.77 | 1715.73 | +1.4% |

Each figure is the mean of three rounds. Per round, the baseline reads 48.03, 48.13 and 48.26
before, and 44.89, 45.01 and 44.89 after.

## Timing is not in this result

Frame times from this run are not a comparison. The harness paces frames at the clip's 30 fps,
and an idle Mac slows its processor between frames, so paced frame times depend on clock speed
and on load. The Studio was quiet for these rounds, but the paced numbers still differ from the
earlier PR 19 re-measure by about twice. Time comparisons wait for the unpaced A/B measurement.

## x86 is unverified

The x86 path from PR 19 has not been run. These numbers are arm64 only.

## How they were taken

- Machine: Apple M1 Max Mac Studio, 10 cores, 32 GB, macOS, Metal through wgpu.
- Clip: `assets/speaker-720p30.mp4`, 600 frames at 30 fps, the same clip as before.
- Builds: the pre-PR-19 base `44d8fd0`, and current main `f16c889`, both with
  `cargo build --release --bin person-blur-bench`.
- Command, per round and build:
  `person-blur-bench --clip assets/speaker-720p30.mp4 --variants variants.toml --repeat 1
  --idle-seconds 2 --snapshots 90,390 --only baseline,mask-192,mask-128,every-2nd,radius-16,cpu`
- Three rounds, alternating the two builds, so each round ran the old build and then the new.
- Instructions are the `rusage_info_v6` count over the timed frames.
