# person-blur

Person-aware background blur in Rust: the speaker stays sharp and everything else is blurred,
at a cost low enough to leave running beside other work. It is a library with a demo and a
measurement harness; the blur runs as wgpu compute shaders or on the CPU with the same maths.

Choices, measurements and sources are in [REPORT.md](./REPORT.md).

## Set up

```sh
cargo build --release
```

`assets/` holds the two inputs, so nothing is downloaded (sources, licenses and checksums in
[assets/README.md](./assets/README.md)):

- MediaPipe Selfie Segmentation, landscape variant, as an ONNX export (Apache-2.0, 451 KiB).
- A public-domain NIOSH interview from Wikimedia Commons, cut to a 20 second 720p30 clip (11.2 MiB).

The demo and harness read and write video through the `ffmpeg` and `ffprobe` command-line tools.
The harness reads power through [`macmon`](https://github.com/vladkens/macmon) when given
`--power-sampler`; `cargo install macmon --root <dir>` installs it without root.

### Without a GPU

On a Linux machine with no GPU, such as a cloud virtual machine, wgpu runs the shaders on Mesa's
software Vulkan driver, lavapipe, so the GPU backend, its tests and the harness all run on the CPU.
On Ubuntu:

```sh
sudo apt install mesa-vulkan-drivers ffmpeg valgrind   # valgrind only for the instruction count
```

`scripts/autoresearch-bench.sh` runs `scripts/linux-setup.sh` first, which installs any of these that
are missing when it can do so without a password (as root or through `sudo -n`, as on a cloud box),
and otherwise prints the command and stops. `AUTORESEARCH_SKIP_LINUX_SETUP=1` skips it.

lavapipe filters 8-bit textures in 8-bit fixed point by default, which puts its output a mean 0.23
to 0.24 levels from the CPU backend's, over the parity tests' 0.1. `.cargo/config.toml` sets
`GALLIVM_PERF=no_aos_sampling` for `cargo test` and `cargo run`, and the harness sets it itself, so
lavapipe filters in floating point. Other drivers ignore the variable.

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
# The background replaced: a colour, a picture, or nothing (the mask as alpha)
target/release/person-blur-demo --input assets/speaker-720p30.mp4 --output green.mp4 --background color --background-color 00b140
target/release/person-blur-demo --input assets/speaker-720p30.mp4 --output office.mp4 --background-image office.jpg
target/release/person-blur-demo --input assets/speaker-720p30.mp4 --output person.mov --background transparent
```

`--config file.toml` loads a config, `--snapshot 90=frame.png` saves a frame, `--frames N` stops early.
With `--background transparent` the output must be a `.mov` (ProRes 4444) or `.webm` (VP9 with
alpha), and snapshots are PNGs with alpha. ffmpeg reads a WebM's alpha back only through libvpx
(`ffmpeg -c:v libvpx-vp9 -i person.webm ...`).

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

Each run also reports how far its memory grew after the clip was decoded and the most resident
memory the process held (`bench_peak_rss_mb`); on macOS also the instructions and cycles it
retired per timed frame. macOS readings come from `proc_pid_rusage` flavor `rusage_info_v6`; on
Linux, memory is resident memory from `/proc/self/statm` and the peak from `getrusage`. Unless
`--no-quality` is given, each run also reports how far it is from a reference run of
the same clip: the mean difference of the masks in the outline band over every frame, and of
the output at the `--snapshots` frames, against mask 256 with the model on every frame and
library defaults for everything else. `--metrics` prints the median of each reading over the
repeats, and the lowest instruction count, as `METRIC name=value` lines instead of the table.

`--unpaced` plays the frames without pauses, for comparing the frame times of two builds
([Measuring on a busy machine](#measuring-on-a-busy-machine)).

A run whose shaders ran on a software renderer is marked: `(software GPU)` after the variant in the
tables, under a note naming the renderer, `software_gpu` in `results.json`, and a
`METRIC software_gpu=1` line. Its GPU, frame and CPU times are this CPU's, not a GPU's, so compare
them only with runs on the same machine.

### Timings from a real M1 on GitHub

[`.github/workflows/studio-bench.yml`](../.github/workflows/studio-bench.yml) runs the harness on a
self-hosted Mac Studio (`runs-on: studio`) for every pull request from a branch of this repository
(in quick mode, below), weekly on `main`, and on demand from the Actions page. The full bench, which
the weekly run and a dispatch without `quick` do, plays the clip three times to `baseline` (GPU, Metal)
and `cpu` from `variants.toml` and posts the tables to the job summary and an artifact (`studio-bench`,
with `results.json` and the stills); a pull request's quick run posts the timing comment, which later
runs update.
Other work on that Mac moves the times in those tables (see [Noise](#noise)), so the summary gives the
load average before the build.

Above the tables it gives a verdict on the change, which load does not decide: the job builds the commit
and the code it changes, and plays the clip to each in turn
([Measuring on a busy machine](#measuring-on-a-busy-machine)). A branch is compared with the commit of
`main` it started from, and `main` with its commit before. A change to nothing that the bench builds or
plays is not timed. `scripts/studio-compare.mjs` writes the verdict from that run's own pairs, three answers
to a line each, and never compares with a number stored from another day or another Mac:

- **Work**, from the M1's instructions per frame: *less work*, *more work* or *the same work*. A change
  counts when it is at least 0.5% (the loop's keep rule) and more than how far each side's second-lowest count sits
  above its lowest. Load only adds to a count, so the highest says how busy the Mac was once and the lowest pair
  is the estimate: a side whose lowest count does not repeat needs a larger gain.
- **Frame time**, unpaced: *faster*, *slower*, *the same speed* or *unsettled*, which `bench-ab` gives only when the range of the
  pairs' changes lies clear of zero (or, for the same speed, within 2 points). Time can be unsettled while work
  is decided, since the clock moves frame times and counts it does not.
- **Disturbance**: whether heat or waiting for a core marked a run, how many were played again clean, and
  how many pairs stayed marked and were left out of the frame times.

A pull request's one comment, updated by each run, carries this verdict. The verdict is a report, not a
check: the job passes whatever it says and it never blocks a merge. A change tuned in the cloud (the
autoresearch loop's x86 count, or its arm64 filter below) needs this Studio comparison before it merges: the
cloud count is a filter, and only this comment shows what the M1 does.

Every pull request gets quick mode, which keeps the job to a few minutes and is what an autoresearch run waits on: only
the in-turn timing of the GPU backend, at 150 frames a run, with no report tables. Its builds and crates
stay between jobs in `studio-bench-cache` beside the checkout, so a later run compiles only person-blur.
The verdict and the M1's own instruction count per frame come as before. Quick mode, and a commit to
compare with, can also be asked for from the Actions page.

#### A try from the autoresearch loop

`studio-bench.yml` takes one more input, `try`: a commit on an `autoresearch/` branch. A cloud box's loop
dispatches the workflow on `main` with `quick`, `base` (the last kept commit) and `try`
(`scripts/claude-experiment.ts`, `studio run`), so the code that judges is always `main`'s, never the try's.
The job refuses a `try` that is not a 40-character commit of an `autoresearch/` branch with `base` among its
ancestors, and one that differs from where it left `main` in a file outside `tuning/targets.json`. In the
sandbox it then runs `cargo test --release` and the output floor (mask flicker at most 5.02, quality loss at
most 0.011) on the try, and lets `scripts/bench-ab.mjs` count `base` and the try in turn. The verdict
(`scripts/studio-verdict.mjs`) is `KEEP` when `base` divided by the try is at least 1.005, `DISCARD` when
the gain is smaller or nothing the bench builds differs, `FAILED` when a check fails (and names it) and
`NOT MEASURED` when a count is missing. It is published as a one-line JSON notice annotation of the job, as
`result.json` in the artifact and in the job summary; the loop reads the annotation, which needs no
storage host. Runs without a `try` are as before.

The job runs on the Mac itself, so it never runs for a fork, and it builds and times inside
[`.github/studio-bench.sb`](../.github/studio-bench.sb), a sandbox that allows writes only in the
job's own folders and no access to the user's home folder or keychain.
A try's own code (its tests, the floor bench and the counted bench) runs in the stricter
[`.github/studio-try.sb`](../.github/studio-try.sb): main's checkout, which holds the judge, and the
runner's temporary folder are read-only there, and the try writes only in the build cache, a scratch
folder that `scripts/studio-try.sh` copies the readings from afterwards, and the two places under the user's
per-user temporary folder where Core ML compiles its model. It does not protect the cache,
which a try can fill with builds that the same run's base build and later jobs reuse.

### Instruction count on Linux

Most Linux virtual machines give a process no hardware instruction counter. There,
`--count-instructions` plays each variant once more under valgrind's callgrind, which runs every
instruction through its own translator, and counts the timed frames only (not decoding, model
loading or the warm-up). The thread that calls the library is `instructions_m_per_frame`; on a
software GPU, the renderer's own threads are counted apart as `software_gpu_instructions_m_per_frame`.
On the CPU backend every thread counts toward `instructions_m_per_frame`. Counts of the same code
differ by less than a hundredth of a percent, whatever else the machine is doing (see [Noise](#noise)).
Callgrind is slow, 35 seconds to 4.5 minutes for 12 frames on 4 cores, so give a short `--frames`:

```sh
target/release/person-blur-bench --clip assets/speaker-720p30.mp4 --variants tuning/candidate.toml \
    --out results --frames 12 --warmup 3 --count-instructions
```

It writes `instructions.md` and `instructions.json`, and with `--metrics` prints the two counts as
`METRIC` lines.

### arm64 under emulation

An x86_64 count does not say how a change does on an M1: tract picks different kernels on each
(AVX2 and FMA on one, NEON on the other), keeps some tensors in another layout on arm64, and
rounds differently where it fuses a multiply and an add. On an x86_64 Ubuntu box with no arm64
machine at hand, the library can be built for aarch64 and run under qemu's user-mode emulation:

```sh
scripts/arm64-emulation-setup.sh   # once per box, about a minute after the packages
scripts/arm64-count.sh --tests     # about 2 minutes after the first build: arm64 tests, then the count
```

The setup script installs the arm64 cross linker and arm64 libraries (Mesa's lavapipe included)
from Ubuntu's archive, adds Rust's aarch64 target, and builds `qemu-aarch64` from Ubuntu's own
qemu source package with TCG plugins on, which Ubuntu's `qemu-user` package leaves off. It also
builds `scripts/qemu-insn-per-thread.c`, a plugin that counts the instructions each guest thread
retires. Everything it builds goes to `~/.cache/person-blur-arm64` (`ARM64_EMU_DIR`).

`scripts/arm64-count.sh` plays the clip to `tuning/candidate.toml` as arm64 twice at once, 12 and
24 timed frames after 3 warm-up frames, counts the library's thread in each and prints the
difference per frame as `METRIC arm64_instructions_m_per_frame`. Decoding, model loading and the
warm-up cancel out. Repeat runs of the same build read within 0.06% of each other, and two
builds of the same code within 0.03%. `--tests` first runs `cargo test --release` as arm64: the
GPU/CPU parity tests on arm64 lavapipe, and the unit tests that compare person-blur's ops with
tract's to the bit, so a change that matches tract on x86 but not on arm64 fails there.

The emulated CPU is `neoverse-n1` (`QEMU_CPU`): NEON, fp16 and dot product, no SVE, like an M1.
qemu's default CPU has SVE, and tract then runs SVE matrix kernels that no Mac has. What the
emulation cannot copy: on macOS tract runs its f32 matrix multiplies on Apple's AMX unit, and
wherever it does, person-blur runs its own AMX versions of the 1x1, first and depthwise
convolutions; the GPU work runs on Metal. So a change to person-blur's NEON code or to tract's NEON
paths (resize, element-wise ops) reads true to arm64 here; a change to the convolutions or one that
mainly saves matrix-multiply work still needs a run on the Mac.

On 2026-12-15, main (44d8fd0) read 42.12 and PR 19's branch (9c1ceae) 41.28: 2.0% fewer on
arm64, where its callgrind count on x86 read 53% fewer. With PR 19's x86-only gate on
`FastDepthWise` taken out, `--tests` fails: `fast_depthwise_matches_tract_to_the_bit`, depthwise 10
differs, the mismatch PR 19 found on an arm64 machine.

#### The arm64 filter in the tuning loop

Where the setup script has been run, `scripts/autoresearch-bench.sh` also prints
`METRIC arm64_instructions_m_per_frame`, the change's count under emulation, beside the x86 one. A
change whose x86 count would be kept, but whose arm64 count is more than `ARM64_MARGIN_PCT` (0.6%)
above the last kept code's, exits 1 with `arm64 filter: not kept`, so the cloud loop does not keep a
change that helps only x86. The margin comes from repeats: 20 counts of one build on an arm64 Linux machine under emulation
read 29.787 to 29.937, 17 of them 29.831 to 29.890. The margin is 0.6%, past that spread. The kept code's count is the lowest of
two, and a change is rejected only when the lowest of up to three counts of it is over the margin.
(An x86_64 box read 0.06% between repeats in PR 20.) `ARM64_FILTER=0` turns the filter off and `ARM64_FILTER=1` makes a box
without the setup fail instead of skipping it.

The count is a filter, not the score of record. It read PR 19 as 2.0% less work where the Studio
read 6.5%, and it cannot model the matrix unit or Metal. The Studio comparison (Studio bench,
its pull request comment) confirms a kept change before it merges: a change tuned in the cloud is not
merged on the cloud's count alone.

## Tuning kit for pi-autoresearch

`tuning/` holds what a [pi-autoresearch](https://github.com/davebcn87/pi-autoresearch) loop
needs; the kit does not install it or run it. The extension keeps `.auto/` out of git, so the
config being tuned lives in the tracked `tuning/candidate.toml`, and the scripts are copied in:

```sh
cargo build --release
mkdir -p .auto && cp tuning/measure.sh tuning/checks.sh tuning/prompt.md .auto/
.auto/checks.sh --record      # once, on the untouched branch: reference stills for the output check
.auto/measure.sh              # prints the METRIC lines of one measurement, about 90 seconds
```

- `measure.sh` plays the clip to `tuning/candidate.toml` three times (`REPEAT`) and prints the
  medians: `instructions_m_per_frame` (the lowest), `cycles_m_per_frame`, `cpu_ms_per_frame`, `cpu_mw`,
  `frame_p50_ms`, `frame_p99_ms`, `segment_ms`, `gpu_ms`, `mask_flicker_pct`, `mem_growth_mb`,
  `mem_steady_growth_mb`, `bench_peak_rss_mb` (the highest), and the quality readings
  `quality_mask_diff_pct`, `quality_output_diff_pct` and `quality_loss`, their sum plus 0.01,
  because pi-autoresearch discards an objective of 0 as invalid. On Linux it then counts
  instructions under callgrind (`COUNT_FRAMES` 12 after `COUNT_WARMUP` 3) for
  `instructions_m_per_frame`; `cycles_m_per_frame` and `cpu_mw` have no Linux source and are left
  out. Without a GPU it also prints `software_gpu=1` and `software_gpu_instructions_m_per_frame`.
- `checks.sh` runs the tests, clippy, and compares two stills rendered on the CPU backend with
  the recorded ones (at most 2 levels, mean 0.1), so a code change cannot alter the output.
- `prompt.md` is the session document: goal, readings and their roles, files in scope, off limits.

The quality reading compares against a reference rendered by the code being measured, so it
tells a settings change from the reference but not a code change that alters both; the
recorded stills in `checks.sh` cover that.

### Noise

Ten runs of `measure.sh` (three repeats each, 600 frames, GPU backend, mask 256, every frame)
on an M1 Ultra with other work running on the Mac, as the loop would see it:

| Reading | Mean | Spread (max - min, as % of mean) |
|---|---:|---:|
| `instructions_m_per_frame` | 56.76 | 0.16% |
| `gpu_ms` | 0.167 | 4.2% |
| `cycles_m_per_frame` | 15.44 | 8.6% |
| `mem_growth_mb` | 56.4 | 10.6% |
| `cpu_ms_per_frame` | 8.00 | 39% |
| `segment_ms` | 5.95 | 41% |
| `frame_p50_ms` | 8.78 | 46% |
| `frame_p99_ms` | 13.05 | 47% |
| `cpu_mw` | 334 | 60% |

`mask_flicker_pct` (4.97) and the quality readings (0.000, so `quality_loss` 0.010) were
identical in all ten runs. `mem_steady_growth_mb` ranged from -18.8 to -8.0 MiB: the footprint
falls during the timed frames on unchanged code, so only a rise above that is growth.

So instructions per frame is the one reading steady enough to be the primary metric, and
**`min_delta_percent` should be 0.5**, about three times its spread. Time and energy readings
move by tens of percent between identical runs and belong in the loop only as guards. Measure
again on the Mac that will run the loop, since the spread depends on what else it is doing.

On Linux the callgrind count barely spreads. On an Ubuntu 24.04 virtual machine with 4 arm64
cores and no GPU, ten counts of the same code, five of them beside four busy loops, read
`instructions_m_per_frame` 52.53 or 52.54: the raw totals lay within 0.0093% of each other, about
fifty times under the 0.5% keep margin. `software_gpu_instructions_m_per_frame` read 1060.80 every
time. Only glibc's allocator moves the count, since the calling thread shares its heap with the
software GPU's threads. On the virtual machine, going back from the push loop that fills the
segmentation mask to `map(..).collect()` read 53.20 twice, 1.26% more; the M1 Ultra's kernel
reading had measured that change at 1.2%.

The count depends on the machine, not only on the instruction set, the compiler and the Mesa
version. Two of GitHub's 4-core x86_64 runners, with the same image and toolchain, each repeated
their own count, 93.16 and 93.17 on one and 93.87 three times on the other, 0.8% apart; the
software GPU read 640.43 on both. That is more than the 0.5% keep margin, so compare counts from
the same machine only, and give a new machine a baseline of its own.

### Measuring on a busy machine

Whether a change is kept must not depend on what else the computer is doing. Instruction counts filter,
and frame times taken in turn confirm.

**1. Count first.** `instructions_m_per_frame` is the work a frame costs, not the time it took. A
change that does not lower it by at least 0.5% is dropped. This is the autoresearch loop's keep rule
(`scripts/autoresearch-bench.sh`).

Load does move the count on macOS a little, and only up: other programs' interrupts and context
switches are billed to the run. One build on an M1 Max counted 48.00 to 48.07 million idle and up to
48.42 beside 20 busy loops and a compile, 0.9% more, and its successor up to 1.0% more. That is above
the margin, so:

- A run's repeats give their lowest count, not their median.
- A reading that misses the margin by more than 1.0% is dropped at once. Any other is counted again in
  turn with the last kept code, kept code, change, kept code, change, until the two lowest counts of
  each lie within 0.1%. Only the lowest counts are compared, so what load adds to both cancels out.
- Counts that do not repeat in 12 rounds decide nothing: the experiment was not measured.

Callgrind's count on Linux does not move with load, so there one count of each is enough.

**2. Then time, in turn.** A count misses what memory and caches cost. Pull request 8 runs 1.4% fewer
instructions and saves no time. `scripts/bench-ab.mjs` times the code before and after a change:

```sh
node scripts/bench-ab.mjs --base main --head HEAD --out results
```

- It plays the clip without pauses (`--unpaced`). At 30 frames a second an idle Mac lowers its clock
  between frames and a busy one does not, so load makes paced frames *faster*: the build above had a
  median frame of 10.3 to 11.5 ms idle, at about 1.55 GHz, and 8.4 to 11.8 ms beside the busy loops, at
  about 2.5 GHz. Taking the fastest paced frames or runs would pick the most loaded ones. Without
  pauses load can only slow a frame.
- A run's reading is the time that its fastest twentieth of frames stay within (`fastest` in
  `results.json`). Under load most frames wait for a processor, and for how long is up to the other
  programs, but the fastest waited least: beside the busy loops the median frame went from 4.6 to
  19.4 ms and the fastest twentieth from 4.5 to 6.0 ms. A variant that runs the model on every third
  frame is read by its stretches of three frames, so the model's cost stays in.
- It runs the two builds in pairs, one right after the other, the order alternating, and looks only at
  the change within each pair. Load that outlasts a pair falls on both.
- Each run records the clock of those fastest frames (cycles over CPU time), and a pair whose two clocks
  differ by more than 2% is left out. Linux and virtual machines report no clock, so there every pair
  counts.
- On a Mac each run says whether it was disturbed (`disturbed` in `results.json`, empty when clean), from
  three readings that need no administrator rights: the share of its cycles on performance cores
  (`p_core_pct`, `ri_pcycles` over `ri_cycles`), the time per frame its threads waited for a core
  (`waited_ms_per_frame`: `ri_runnable_time` minus CPU time, in mach time units, which the kernel counts
  in steps of a few milliseconds, so it is read over a whole run), and the heat level before and after
  (`thermal_before`, `thermal_after`, the notify key `com.apple.system.thermalpressurelevel`, 0 normal).
  A run is disturbed when its threads waited for more than a quarter of their CPU time, kept under 80% of
  its cycles on performance cores (checked only for an unpaced run that kept under 1.5 cores busy: the cpu
  variant uses every core, efficiency cores included, by design, and a paced run that keeps a fifth of a
  core busy sits on efficiency cores on a quiet Mac), or saw the heat level rise. `bench-ab` plays a disturbed run again at once, up to
  twice, and never waits for a quiet Mac. A pair with a run still disturbed is left out of the frame
  times and counted in the table, so a comparison with too few clean pairs is `unsettled`; counts still
  use every run, since load only adds to them. Only unpaced runs are compared. The two limits are
  provisional: they come from quiet runs on an M4, and no loaded reading has separated from them yet
  (busy loops at ordinary priority did not disturb the bench there). On the M1 Studio, unpaced baseline runs read well clear of both limits at a load average of about 5 (waits under 13% of CPU time, on performance cores), and none of the 60 pairs at about 500 was marked, so there its marks have not yet caught any load. The cpu variant's waits ran from 13% to 93% of CPU time in one continuum, with 25% in the middle, so its marks say "slower than the quietest runs", not "loaded". No idle Studio has been read yet.
- The result is the median change over at least 12 pairs, with the range that holds it at 99.8%
  confidence. It is `faster` or `slower` when that range lies on one side of zero and the median is at
  least 1%, and `same` when the median is under 1% and the range is at most 2 points wide. Until then
  more pairs follow, up to 60 pairs or 20 minutes (`--minutes`; pull request quick runs and autoresearch tries pass 8, to end inside their 15-minute job), and after that it is `unsettled`, which decides
  nothing.

So load costs pairs rather than the answer. Each row is 4,000 comparisons drawn from 24 recorded rounds
on an M1 Max with 10 processors, of pull request 19, which saves 7%, and of two builds of the code
before it, with the pairs that half of the comparisons took:

| Load | Pull request 19 | The same code |
|---|---|---|
| none | `faster` 100%, in 14 pairs | `same` 100%, in 18 pairs |
| three more copies of the harness | `faster` 100%, in 24 pairs | `same` 67%, `unsettled` 33%, in 52 pairs |
| 20 busy loops, on for 1 to 6 seconds and off for 1 to 6 | `faster` 99.8%, in 18 pairs | `same` 44%, `unsettled` 56%, in 60 pairs |
| 20 busy loops and a compile, all the time | `faster` 99.5%, in 18 pairs | `unsettled` 98.5%, `slower` 1.5%, in 40 pairs, about what 20 minutes hold |

A real gain of that size is found under any of these loads, but how large it is reads only roughly:
timed live, it was 8.0% idle (7.6 to 9.3%, 12 pairs) and 10.0% under the last one (2.4 to 14.5%, 16
pairs). Two answers take a machine that is not overloaded all the time, and stay `unsettled` on one that
is: that a change makes *no* difference, and anything about the CPU backend, whose every frame needs all
the processors.
The rounds are a test fixture, and the rules are tested on them (`node --test scripts/bench-ab.test.mjs`).

The fastest frames say what every frame costs. A change that slows only some of them, such as one in
ten, does not show there. The instruction count covers every frame.

**What a result means for a change**

| Instructions | Time | Do |
|---|---|---|
| not 0.5% lower | not timed | drop it |
| at least 0.5% lower | `faster` | keep it: a real gain |
| at least 0.5% lower | `same` | harmless, but not a speed gain: do not report it as one |
| at least 0.5% lower | `slower` | revert it |
| at least 0.5% lower | `unsettled` | no answer yet: time it again |

A single kept experiment is often smaller than the 1% that timing can tell, so the loop decides on the
count, and timing confirms its whole branch against `main`.

**To use this method in another project**

1. Find a count of the work that load barely moves (retired instructions, or callgrind's), and measure
   how far load moves it. Let the count reject; let timing only confirm or veto.
2. Near the margin, count the old and the new code in turn, and compare their lowest counts.
3. Never compare a time, or a close count, with one stored from another run. Run both sides now, on
   this machine, in turn.
4. Time without idle gaps. Where the program waits between pieces of work, load keeps the clock up and
   speeds it up, and the fastest reading is then the most loaded one.
5. Time many short pieces of work in each run and read the fastest few of them, which waited least for
   a processor, with their clock. Compare two runs only at the same clock.
6. Compare within back-to-back pairs and take the median of the changes. Do not pick the fastest run.
7. When the pairs do not agree, say so and decide nothing: not a keep, and not a reject.
8. Nothing that runs an experiment may wait for, or fail on, processor load or the time of day. Limit a
   command by the processor time it used, and keep "could not measure" apart from "the change failed".

## Library

```rust
use person_blur::{Blur, Config, Frame};

let mut blur = Blur::new(Config::default())?;      // loads config.model_path
let out: Frame = blur.process(&frame)?;             // RGBA in, RGBA out
blur.process_resident(&frame)?;                     // GPU: result stays in blur.output_texture()
```

`Blur::with_segmenter` takes any `Segmenter`, for example a fixed mask.
`Blur::set_background_image` hands over the picture of `background.mode = "image"` as pixels, in
place of a file named in the config. On the GPU backend,
`Blur::gpu()` exposes the device and queue so a capture path can create textures on it, and
`Blur::process_texture` takes a frame that is already on the GPU: its callback copies or renders
the frame into the backend's `Rgba8Unorm` frame texture, so the frame never passes through memory.

### Config

Every lever is a config value; a TOML file may set any subset.

```toml
backend = "gpu"            # gpu | cpu
debug = "off"              # off | overlay | mask
model_path = "assets/selfie_segmentation_landscape.onnx"
coreml_model_path = "assets/selfie_segmentation_landscape_256x144.mlpackage"

[segmentation]
long_side = 256            # model input and mask size on the long side: 128, 192, 256, ...
every_n_frames = 1         # run the model every Nth frame, reuse the smoothed mask between
temporal_alpha = 0.6       # weight of the newest mask in the per-frame average; 1 = off
runtime = "auto"           # auto: Core ML on a Mac, else tract | tract (CPU, everywhere) | coreml (see below)
compute_units = "cpu_and_neural_engine"  # coreml only: all | cpu_and_neural_engine | cpu_and_gpu | cpu_only

[blur]
scale = "half"             # full | half | quarter resolution, then upsampled
kernel = "gaussian"        # gaussian (sigma = radius / 2) | box
radius = 8                 # taps each side, in blur-resolution pixels, up to 32
passes = 1                 # horizontal + vertical iterations
person_step = 0.25         # sampling step on the person relative to the background

[edge]
softening = true           # multiply the mask by its blurred copy
radius = 2                 # mask blur radius, in mask pixels

[background]
mode = "blur"              # blur | color | image | transparent
color = [0, 177, 64]       # 8-bit RGB of mode = "color"
# image = "office.jpg"     # mode = "image": any still ffmpeg reads, scaled to cover the frame, centred
```

### Core ML (macOS)

On a Mac the model runs through Apple's Core ML, which can put it on the Neural Engine instead of
the CPU cores. That is `segmentation.runtime = "auto"`, the default: Core ML where the build and
machine have it, tract everywhere else. If Core ML fails to load or to run, the model moves to
tract and says so once on stderr. `runtime = "tract"` keeps the model on tract; `runtime =
"coreml"` asks for Core ML only and is an error where it is missing or fails. The `coreml`
feature is on by default but its dependencies are macOS-only, so other systems build nothing
extra. The OBS plugin builds the crate without default features, so it stays on tract.

- The Core ML model, `assets/selfie_segmentation_landscape_256x144.mlpackage`, is the same
  network converted by `scripts/coreml/convert.py` (see the script for how to rerun it). It
  computes in float16, so its mask differs slightly from tract's; `tests/coreml.rs` holds it to a
  largest difference of 0.3, a mean of 0.002 and at most 0.5% of pixels flipping sides of 0.5.
- A package has one input size, 256x144 here (`long_side = 256` on 16:9 video). At any other
  size the frame goes to tract, so every `long_side` still works. Convert another package with
  `--width` and `--height` to run that size on Core ML.
- The package is compiled for the machine each time it loads, which adds a moment at start.
- `compute_units = "cpu_and_neural_engine"` (the default) keeps the GPU free for the blur;
  `all` lets Core ML choose, which may put the model on the GPU.

`color`, `image` and `transparent` skip the blur passes: the composite puts the sharp frame over
the colour or the picture with the same mask weight as the blur mode, edge softening included,
or writes the frame's own colours with that weight as alpha (straight, not premultiplied). The
picture is fitted to the frame once per frame size on the CPU (bilinear when enlarging, an average
of up to 8x8 samples per pixel when shrinking), and both backends read the fitted copy texel for
texel. The C API and the OBS filter still blur only.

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
eight configurations, four of them background replacements; on an Apple M1 Ultra (Metal) the largest difference is 1 level and the mean
at most 0.07. On Mesa's lavapipe with floating-point filtering (see [Without a GPU](#without-a-gpu))
the largest is 1 level and the mean at most 0.065.

## Tests

```sh
cargo test --release                          # unit tests, the model on the clip, and GPU/CPU parity (a GPU or lavapipe)
cargo test --release -- --include-ignored     # also runs the bench on the clip and checks its METRIC output, and on Linux its callgrind count
cargo clippy --all-targets -- -D warnings
```

### Overnight loop on ultra

`autoresearch.md` is the session document (metric `instructions_m_per_frame`, lower is better, the
quality floor, the files the loop may edit). `scripts/autoresearch-bench.sh` is the experiment: release
build, the GPU/CPU parity tests, then `person-blur-bench` on `assets/speaker-720p30.mp4` with at least
3 repeats; it prints `METRIC` lines for the metric and `quality_loss`, and beside them what the bench
run cost: `cpu_ms_per_frame` (the bench's CPU time per timed frame), `peak_rss_mb` (the most resident
memory the run held, polled once a second) and `wall_s`. Without a GPU it also passes on
`software_gpu=1` and `software_gpu_instructions_m_per_frame`, so the loop's log marks those runs. It exits 1 if a test fails,
`mask_flicker_pct` rises above 5.02 or `quality_loss` leaves its floor, and 75 when the machine had too
little free memory to run it or its counts did not repeat. That says nothing about the change, so the
Claude runner neither logs nor reverts it; pi waits for memory before it starts, and logs counts that
did not repeat as a crash, since pi-autoresearch knows no other result.
How busy the processors are never decides ([Measuring on a busy machine](#measuring-on-a-busy-machine)).
Inside Infinitary it runs under `infinitary-load-axi run`, declaring the `JOBS` processors (8) its builds
use. A night already inside a hold (`INFINITARY_LOAD_HOLD` set) runs it directly, since a nested run
from pi-autoresearch's detached spawn is refused, so that hold must declare at least `JOBS` processors
and 4096 MiB. `.pi/settings.json` pins
`pi-autoresearch` 2.4.0 and the local model.

#### Two runners

The loop has two runners that share that session document, that bench, the keep margin, the
experiment cap and the log, `.auto/log.jsonl` in pi-autoresearch 2.4.0's format, so a session either
one started can be resumed by the other and the runs page compares them. They differ in the agent
that proposes the changes. `scripts/autoresearch.sh` starts one:

```sh
scripts/autoresearch.sh                          # Claude Code, the default
AUTORESEARCH_RUNNER=pi scripts/autoresearch.sh   # pi with pi-autoresearch on ultra's local qwen3-coder:30b
```

`tuning/ultra-night-job.json` runs `scripts/autoresearch.sh`, so the night job now uses Claude; put
`AUTORESEARCH_RUNNER=pi` in its command to go back to the local model.

#### The Claude Code runner (default)

It needs [Claude Code](https://docs.anthropic.com/en/docs/claude-code) on the machine, signed in
(`claude`, then `/login`) or with `ANTHROPIC_API_KEY` set, plus `node` 22.18 or newer and `jq`. The
loop is a skill in the repo rather than a plugin, so nothing is installed and the version is the
commit:

- `.claude/skills/person-blur-autoresearch/SKILL.md`: what the model does each experiment and when
  it stops.
- `scripts/claude-experiment.ts`: the one command the model may run, the counterpart of
  pi-autoresearch's `experiment` and the pi extension. `check` is `cargo_check`; `run --description
  "..."` runs `scripts/autoresearch-bench.sh`, keeps and commits a change only when
  `instructions_m_per_frame` is at least 0.5% below the best kept reading, reverts anything else, and
  logs the experiment; `status` prints the baseline, the best kept reading and what is left. It
  refuses a tree with a change outside the run's target, code that has not passed `check`, a second
  measurement of unchanged code, and any experiment past `MAX_EXPERIMENTS` or the deadline.
  `studio run` and `studio wait` are its Studio mode, which sends the try to Studio bench instead.
- `scripts/claude-guard.ts`: a PreToolUse hook that refuses Edit and Write outside the target's files
  (`tuning/targets.json`, `PERSON_BLUR_TARGET`) and any Bash but the experiment tool.
- `tuning/claude-settings.json`: the hook, permission rules that allow the file tools and the
  experiment tool and nothing else, and a 40 minute Bash timeout for a slow experiment.

Interactive, to watch it or try one experiment, from `person-blur/` on a branch of its own (the
hook is found from the folder Claude Code starts in):

```sh
cargo build --release
PERSON_BLUR_TARGET=segment-input claude --settings tuning/claude-settings.json --permission-mode dontAsk
> /person-blur-autoresearch one experiment, then stop
```

Unattended, which is what the night job does:

```sh
MAX_EXPERIMENTS=100 MAX_BUDGET_USD=20 scripts/autoresearch-claude.sh
```

On a cloud box with no Apple GPU the loop runs in Studio mode: one agent, no helper agents and no manager, each
try judged by Studio bench (see "A try from the autoresearch loop"), a pull request only for a winner and never
a merge. `node scripts/claude-experiment.ts studio run --description "..."` asks and waits, `studio wait` goes on
after a stretch of under 10 minutes. A run queued for 20 minutes is cancelled and stops the session; one running
past 45 minutes is cancelled and read as not measured, as is a missing verdict, which is asked for once more and
never a discard. When the default backend on a Mac is Core ML, aim tries at the GPU and mask code.

`scripts/autoresearch-claude.sh` branches to `autoresearch/<stamp>`, then starts headless
`claude -p --output-format stream-json` processes, one target each in the order of
`tuning/targets.json`, with the settings above, no user or local settings, `--permission-mode
dontAsk`, only the tools Read, Grep, Glob, Edit, Write and Bash, and no MCP servers. It stops at
`MAX_EXPERIMENTS` (default 100), at `MAX_BUDGET_USD` (default 20, summed over the processes' result
events, and each process gets what is left as `--max-budget-usd`), at `AUTORESEARCH_DEADLINE` or
`ULTRA_NIGHT_DEADLINE` (epoch seconds), or after `STALLED_RUNS` (default 5) processes in a row that log
nothing. `CLAUDE_MODEL` and `CLAUDE_EFFORT` pass through as `--model` and `--effort`; unset, Claude
Code uses the account's default. Each process's events go through `scripts/claude-progress.mjs`, which
prints a line per tool start and end and per run end, so ultra-night does not take a long experiment
for a stall, and into the run store, where the runs page reads turns, tokens and cost from them.
Nothing is pushed or merged: kept changes are commits on the branch, for review.

A scheduled Claude Code cloud session could run the same command. Cloud sessions have no GPU, so on
Linux the bench runs the shaders on Mesa's software renderer and the metric is the callgrind count
(see [Without a GPU](#without-a-gpu) and [Instruction count on Linux](#instruction-count-on-linux)).
Such a machine needs `mesa-vulkan-drivers`, `ffmpeg` and `valgrind`, and its runs keep a baseline of
their own, since its counts are not comparable with ultra's.

The runner does not use [uditgoenka/autoresearch](https://github.com/uditgoenka/autoresearch) (2.3,
MIT), the Claude Code skill it was modelled on: that skill logs to its own TSV, commits before it
measures, retries a change that fails its guard, and has no keep margin or per-file scope, so it would
neither share this loop's log nor hold its floor. The skill here is one page and does only this loop.

```sh
node --test scripts/claude-experiment.test.ts scripts/claude-progress.test.mjs scripts/studio-verdict.test.mjs scripts/studio-compare.test.mjs
bash scripts/autoresearch-claude.test.sh       # the runner end to end, with a stand-in claude
```

#### The pi runner

`scripts/autoresearch-night.sh` is the pi runner, and was the `ultra-night` job command before Claude
became the default (the job file is copied to `~/.config/ultra-night/jobs/person-blur.json` on ultra): it needs `ollama-local/qwen3-coder:30b`, never
another model, branches, and runs `pi -p --approve --mode json "/autoresearch ..." /wait-until-settled` with
`MAX_EXPERIMENTS` (default 100). pi reads the project's `.pi/` only for a trusted project and print mode
cannot ask, so without `--approve` neither pi-autoresearch nor the extensions in `.pi/extensions/` load.
Print mode exits as soon as `/autoresearch` returns, which aborts the loop it just started;
`/wait-until-settled` (`.pi/extensions/wait-until-settled/`) holds pi until that loop's agent run
settles. A pi run ends when a model turn fails or an agent run logs nothing, so the script starts a
fresh one that resumes from `.auto/`, until the cap, `ULTRA_NIGHT_DEADLINE` (epoch seconds), or
`STALLED_RUNS` (default 5) runs in a row that log nothing.
Each experiment is a line in `.auto/log.jsonl` with status `keep` or `discard` (`crash` and
`checks_failed` also revert). A kept experiment is committed on the loop's branch.

ultra-night stops a job whose output has not grown for 30 minutes, and pi's text mode prints nothing
until it exits. So pi's JSON event stream goes through `scripts/pi-progress.mjs`
(`node --test scripts/pi-progress.test.mjs`), which prints one line per tool start and end, per model
turn end and per error, each after the local time, as in this experiment of a run on ultra:

```
21:19:01 tool experiment start: Try reusing input tensor in model call
21:20:18 tool experiment end (ok, 77.1 s): ✅ KEEP #2: Try reusing input tensor in model call
21:20:18 turn end (toolUse, 78.9 s, 8105 tokens in, 70 out): Now let me run a second experiment with a potential optimization:
```

Token deltas print nothing themselves; while they arrive, a `model writing` line follows once a minute
has passed since the last line. Nothing prints on a timer, so a model server that hangs still leaves the
log silent and ultra-night stops it as a stall. The pipe keeps pi's exit status, but in JSON mode pi exits
0 after a failed model turn too; its `turn end (error, ...)` and `error:` lines say so.

`.pi/extensions/autoresearch-session/` holds the loop to `autoresearch.md`, which pi-autoresearch 2.4.0
does not do by itself (`node --test .pi/extensions/autoresearch-session/session.test.ts`):

- A keep needs the 0.5% margin. pi-autoresearch applies `min_delta_percent` only with two or more
  objectives, and a new pi process reads the objectives back without it. So every `experiment_set`
  call gets the session's fixed setup instead of its own arguments: the metric with the margin,
  plus `quality_loss` at a negligible weight, and a `mode`, so a call in a restarted pi run keeps
  the results and baseline already logged instead of measuring a new baseline. A call that stops
  or pauses the loop keeps only its `mode`, so the model can end a pi run; the night script starts
  the next. `experiment` is refused until `experiment_set` has run in the pi process.
- Each experiment measures a code change. qwen3-coder would call `experiment` without editing, as
  if the tool made the change. The session's first experiment measures the unchanged code as its
  baseline; after it, `experiment` is refused while no committed file under `src/` differs from the
  last kept commit. A new file alone builds the same code, so it counts only with an edit to a file
  that uses it, such as a `mod` line in `src/lib.rs`.

Loop-side checks keep a small local model on the task:

- pi gets an allowlist (`--tools read,grep,find,ls,edit,write,cargo_check,experiment*`): no `bash`.
- One target per pi run. `tuning/targets.json` lists each target's files and idea; the night script
  gives each pi run the next one (`PERSON_BLUR_TARGET`), and the extension's `tool_call` hook refuses
  `edit` and `write` outside its files, so the tests, scripts and measurement stay out of reach.
- `cargo_check` (an extension tool, `cargo check -j 4`) must pass on the exact code on disk before
  `experiment` runs, so a compile error costs seconds, not a 75 second experiment.
- The bench counts any reading that would be kept (best kept / new at least 1.005), or would be but for
  the 1.0% load can add, in turn with the last kept code, and reports the change's share of it
  ([Measuring on a busy machine](#measuring-on-a-busy-machine)).
- The bench guards the machine (`scripts/resource-guard.sh`, macOS and Linux). It waits up to
  `MEMORY_WAIT_S` (120) for `MIN_FREE_MEM_MIB` (4096) free (`MemAvailable` on Linux). It stops a build,
  test or benchmark by the work it did, never by the clock: one process past `EXPERIMENT_CPU_S` (900)
  seconds of processor time, under 2% of one processor for `EXPERIMENT_STALL_S` (300), or past
  `MAX_RSS_MIB` (4096) resident. It fails a run whose `mem_steady_growth_mb` rises above
  `MEM_STEADY_MAX_MB` (0 on macOS, 12 on Linux, where the reading is resident memory: 2.1 to 3.6 MiB on
  the unchanged code).
- pi-autoresearch gives an experiment 10 minutes by the clock and records a longer one as a crash, so
  the extension's `tool_call` hook sets 25 and refuses `experiment` while memory is short.

```sh
bash scripts/resource-guard.test.sh
bash scripts/autoresearch-bench.test.sh
node --test .pi/extensions/autoresearch-session/
```

pi reads qwen3-coder's tool calls itself rather than through Ollama's qwen3-coder parser (0.40.21),
in `.pi/extensions/qwen3-coder-tool-calls/`
(`node --test .pi/extensions/qwen3-coder-tool-calls/recover.test.ts`):

- Ollama's parser fails the whole model turn (`XML syntax error ... unexpected EOF`, upstream
  ollama/ollama#14834) when a parameter is left open. qwen3-coder does that on every edit it writes
  as nested `oldText`/`newText` parameters, so the model could not change code. The extension adds
  `</tool_call>` to each request's stop list, so Ollama returns the call as text, and reads it the
  way Qwen's reference parser does, nested edits included.
- It also reads an `edits` list written as JSON with raw line breaks or raw double quotes inside its
  strings, such as `expect("sized above")` copied from the code, which pi would otherwise refuse, and
  a bare `<function=NAME>` block written without `<tool_call>`. A raw quote ends a string only where
  the text after it goes on as JSON, and a key always ends at its first quote.

### On a cloud box

The same session document, bench, targets and experiment tool also run on a fresh cloud machine
without a GPU, driven by an AI agent session such as a Claude cloud session: `autoresearch-box/` at
the repository top, which reads person-blur's settings from `autoresearch-box.json` there and runs
`scripts/claude-experiment.ts` for each experiment, following this folder's
`person-blur-autoresearch` skill. Its runs start a fresh `.auto/log.jsonl` with their own baseline,
since counts from different machines are not comparable, and keep no state on the machine; the
result arrives as a pull request. See [`../autoresearch-box/README.md`](../autoresearch-box/README.md).

### Runs page

Every run of the night script is kept in a run store, `$AUTORESEARCH_RUNS` (by default
`~/.local/share/person-blur/autoresearch-runs`), one folder per run named after its branch:
`run.json` (model, start, end), a copy of `.auto/log.jsonl`, and pi's session files, which the
script has pi write there with `--session-dir`. The script records the start at once, the log after
every pi run and the end on exit, including when ultra-night stops it, then redraws
`site/index.html`. A failure to record only prints; it never stops the loop.

`scripts/autoresearch-runs.mjs` (`node --test scripts/autoresearch-runs.test.mjs`) draws that page:
one self-contained HTML file, readable on a phone, that compares the runs side by side and charts
each run's experiments. For each run it shows the model, the effort (thinking level and model
turns), the time and how much of it went to the benchmark, the expense (pi's cost of every model
turn, and tokens in and out), the experiments logged, kept, discarded and failed, and the gain of
the best kept reading against the run's baseline. `.auto/log.jsonl` outlives a run, since the next
run in the same checkout resumes its session, so a run counts only the experiments logged between
its start and end, and its baseline is the best kept reading when it began.

```sh
node scripts/autoresearch-runs.mjs page                 # redraw the page from the store
node scripts/autoresearch-runs.mjs record <store>/<run> --model ollama-local/qwen3-coder:30b \
  --started <epoch s> --ended <epoch s> --log path/to/log.jsonl --sessions path/to/pi/sessions
```

`record` also takes a run that did not go through the night script: `--sessions` copies pi's session
files of the run, `--progress` the night script's output when the session files are gone (tokens
only), and `--title` and `--note` label it. Serve `site/` to read the page from another device.
