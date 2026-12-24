//! Measurement harness: runs every variant over the same recorded clip, paced at the clip's
//! frame rate the way a live camera delivers frames, and writes one table.
//!
//!     person-blur-bench --clip assets/speaker-720p30.mp4 --variants variants.toml
//!         --out results [--power-sampler macmon] [--repeat N] [--idle-seconds S] [--unpaced]
//!
//! `--unpaced` plays the frames one right after the other. Pacing leaves the CPU idle between frames,
//! so an idle Mac lowers its clock and a busy one does not, and the same code then takes less time per
//! frame on the busy Mac: medians of 10.3 to 11.5 ms idle and 5.5 to 11.9 ms under load on an M1 Max.
//! Without pauses load can only slow a frame, so a comparison of two builds' frame times is made
//! unpaced (`scripts/bench-ab.mjs`), from the frames that other programs slowed least
//! ([`fastest_frames`]). What a live camera costs (CPU %, watts) is read paced.
//!
//! Per variant it records the process's CPU time as a percentage of one core, frame time
//! p50 and p99 (upload to GPU completion, without reading the result back), GPU execution
//! time from timestamp queries, the CPU energy the kernel bills to this process (macOS), and,
//! when a sampler is given, system GPU utilisation and GPU and chip power from `macmon pipe`
//! (https://github.com/vladkens/macmon), which reads Apple's energy counters without root.
//! System readings include everything else running on the machine, so each run is preceded
//! by an idle window of the same harness and reported as the difference from it. The clip is
//! decoded into memory first so no decoder runs during measurement.
//!
//! Beyond those, every run reports the instructions and cycles retired per timed frame (macOS
//! `rusage_info_v6`), the memory the process grew by after decoding and its peak resident memory
//! (macOS and Linux), and, unless `--no-quality` is given, how far its masks and sampled output
//! frames are from a reference run of the same clip at mask 256 with the model on every frame.
//! `--metrics` prints the median of each reading over the repeats, and the lowest instruction count,
//! as `METRIC name=value` lines, the format pi-autoresearch's measure script expects, instead of the
//! table.
//!
//! On a machine without a GPU, wgpu runs the shaders on Mesa's software Vulkan driver
//! (lavapipe). Every reading from such a run is marked: `(software GPU)` after the variant in the
//! tables, `software_gpu` in `results.json`, and a `METRIC software_gpu=1` line. Its GPU, frame
//! and CPU times are the CPU's, not a GPU's.
//!
//! `--count-instructions` (Linux) plays each variant again under valgrind's callgrind, counting
//! the instructions of the timed frames, which repeat to within a hundredth of a percent. The
//! thread that calls the library is counted apart from the rest, which on the GPU backend are the
//! software GPU's own threads. Callgrind is slow, 35 seconds to 4.5 minutes for 12 frames on 4
//! cores, so pass a short `--frames`. See [`count_instructions`].

use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use person_blur::config::{load_variants, Variant};
use person_blur::config::{Backend, Config, SegmentationConfig};
use person_blur::video::{self, Decoder};
use person_blur::{quality, usage, Blur, Frame, Mask};
use serde::Serialize;

struct Args {
    clip: PathBuf,
    variants: PathBuf,
    out: PathBuf,
    frames: Option<usize>,
    warmup: usize,
    repeat: usize,
    sampler: Option<PathBuf>,
    idle_seconds: f64,
    snapshots: Vec<usize>,
    only: Option<Vec<String>>,
    quality: bool,
    metrics: bool,
    count_instructions: bool,
    unpaced: bool,
}

fn parse() -> Result<Args> {
    let mut a = Args {
        clip: PathBuf::new(),
        variants: PathBuf::from("variants.toml"),
        out: PathBuf::from("results"),
        frames: None,
        warmup: 30,
        repeat: 1,
        sampler: None,
        idle_seconds: 5.0,
        snapshots: vec![150, 420],
        only: None,
        quality: true,
        metrics: false,
        count_instructions: false,
        unpaced: false,
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut value = || it.next().with_context(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--clip" => a.clip = PathBuf::from(value()?),
            "--variants" => a.variants = PathBuf::from(value()?),
            "--out" => a.out = PathBuf::from(value()?),
            "--frames" => a.frames = Some(value()?.parse()?),
            "--warmup" => a.warmup = value()?.parse()?,
            "--repeat" => a.repeat = value()?.parse()?,
            "--power-sampler" => a.sampler = Some(PathBuf::from(value()?)),
            "--idle-seconds" => a.idle_seconds = value()?.parse()?,
            "--snapshots" => {
                a.snapshots = value()?.split(',').filter(|s| !s.is_empty()).map(str::parse).collect::<Result<_, _>>()?
            }
            "--no-quality" => a.quality = false,
            "--metrics" => a.metrics = true,
            "--count-instructions" => a.count_instructions = true,
            "--unpaced" => a.unpaced = true,
            "--only" => a.only = Some(value()?.split(',').map(str::to_owned).collect()),
            other => bail!("unknown argument {other}"),
        }
    }
    if a.clip.as_os_str().is_empty() {
        bail!("--clip is required");
    }
    Ok(a)
}

#[derive(Clone, Copy, Debug)]
struct PowerSample {
    at: Instant,
    chip_w: f64,
    cpu_w: f64,
    gpu_w: f64,
    gpu_active: f64,
}

/// `macmon pipe` prints one JSON object per interval with power in watts and GPU
/// residency as a ratio.
struct Sampler {
    child: Child,
    samples: Arc<Mutex<Vec<PowerSample>>>,
    interval: Duration,
}

impl Sampler {
    fn start(path: &Path) -> Result<Sampler> {
        let interval = Duration::from_millis(250);
        let mut child = Command::new(path)
            .args(["pipe", "-i", &interval.as_millis().to_string()])
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .with_context(|| format!("starting power sampler {}", path.display()))?;
        let stdout = child.stdout.take().context("sampler has no output")?;
        let samples = Arc::new(Mutex::new(Vec::new()));
        let sink = samples.clone();
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                let Ok(v) = serde_json::from_str::<serde_json::Value>(&line) else { continue };
                let f = |k: &str| v[k].as_f64().unwrap_or(f64::NAN);
                sink.lock().unwrap().push(PowerSample {
                    at: Instant::now(),
                    chip_w: f("all_power"),
                    cpu_w: f("cpu_power"),
                    gpu_w: f("gpu_power"),
                    gpu_active: f("gpu_active_ratio"),
                });
            }
        });
        Ok(Sampler { child, samples, interval })
    }

    /// Samples whose whole interval lies inside `[from, to]`.
    fn window(&self, from: Instant, to: Instant) -> Vec<PowerSample> {
        self.samples
            .lock()
            .unwrap()
            .iter()
            .filter(|s| s.at >= from + self.interval && s.at <= to)
            .copied()
            .collect()
    }
}

impl Drop for Sampler {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[derive(Clone, Debug, Default, Serialize)]
struct Power {
    samples: usize,
    chip_w: f64,
    cpu_w: f64,
    gpu_w: f64,
    gpu_active_pct: f64,
}

fn summarise_power(samples: &[PowerSample]) -> Option<Power> {
    if samples.is_empty() {
        return None;
    }
    let n = samples.len() as f64;
    let mean = |f: fn(&PowerSample) -> f64| samples.iter().map(f).sum::<f64>() / n;
    Some(Power {
        samples: samples.len(),
        chip_w: mean(|s| s.chip_w),
        cpu_w: mean(|s| s.cpu_w),
        gpu_w: mean(|s| s.gpu_w),
        gpu_active_pct: mean(|s| s.gpu_active) * 100.0,
    })
}

/// User plus system CPU time of this process, in seconds. Child processes such as the
/// sampler are not included.
fn cpu_seconds() -> f64 {
    let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
    // SAFETY: getrusage only writes into the struct we pass.
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut usage) };
    let tv = |t: libc::timeval| t.tv_sec as f64 + t.tv_usec as f64 / 1e6;
    tv(usage.ru_utime) + tv(usage.ru_stime)
}

#[derive(Clone, Debug, Default, Serialize)]
struct RunResult {
    variant: String,
    note: String,
    repeat: usize,
    frames: usize,
    /// Frames came at the clip's rate; false with `--unpaced`, where they came back to back.
    paced: bool,
    cpu_pct: f64,
    /// CPU time of the whole process per timed frame.
    cpu_ms_per_frame: f64,
    /// Only with `--unpaced`: see [`fastest_frames`].
    fastest: Option<Fastest>,
    /// Share of the run's cycles that ran on performance cores (macOS on a real Mac).
    p_core_pct: Option<f64>,
    /// Time per frame the process's threads waited for a core: runnable time minus CPU time. The
    /// kernel counts it in steps of a few milliseconds, so read it over a whole run, not a frame.
    waited_ms_per_frame: Option<f64>,
    /// The system's heat level (0 is normal) before the run and after it.
    thermal_before: Option<u32>,
    thermal_after: Option<u32>,
    /// What disturbed the run, from [`disturbance`]; empty is a clean run, absent where the readings
    /// are not available.
    disturbed: Option<Vec<&'static str>>,
    /// CPU energy billed to this process over the run divided by its length.
    cpu_w: Option<f64>,
    /// GPU execution time of blur and composite as a share of wall time.
    gpu_pct: Option<f64>,
    frame_p50_ms: f64,
    frame_p99_ms: f64,
    frame_mean_ms: f64,
    over_budget_frames: usize,
    upload_ms_mean: f64,
    segment_ms_mean: f64,
    segmented_frames: usize,
    mask_ms_mean: f64,
    render_ms_mean: f64,
    gpu_ms_mean: Option<f64>,
    /// The harness idling just before this run, for the same system readings.
    idle: Option<Power>,
    power: Option<Power>,
    mask_flicker_pct: f64,
    /// The variant ran on the GPU backend and the GPU is a software renderer on the CPU.
    software_gpu: bool,
    /// Instructions and cycles retired by the whole process per timed frame, in millions;
    /// macOS only. Includes the harness's own per-frame work, the same for every variant.
    instructions_m_per_frame: Option<f64>,
    cycles_m_per_frame: Option<f64>,
    /// Footprint growth from just after decoding, before any reference render or model load,
    /// to the end of this run with its pipeline alive, in MiB, less what the harness holds
    /// (reference masks and frames, timings, snapshots).
    mem_growth_mb: Option<f64>,
    /// The same, from the end of the warm-up: growth while frames flow, which a leak shows in.
    mem_steady_growth_mb: Option<f64>,
    /// Highest resident memory of the bench process so far, at the end of this run, in MiB, from
    /// the kernel's own high-water mark (`ru_maxrss`). It holds the decoded clip, about 2.1 GiB for
    /// 600 frames of 720p. Named apart from autoresearch-bench.sh's `peak_rss_mb`, which polls
    /// the whole measure script.
    bench_peak_rss_mb: Option<f64>,
    /// Against the reference run; absent with `--no-quality`.
    quality: Option<Quality>,
}

#[derive(Clone, Copy, Debug, Serialize)]
struct Quality {
    /// Mean outline-band difference of the masks over every frame, percent of the 0..1 range.
    mask_diff_pct: f64,
    /// Mean difference of the sampled output frames, percent of full range; absent without snapshots.
    output_diff_pct: Option<f64>,
}

/// The reference render the quality reading compares against: every frame's mask and the
/// output at the snapshot frames.
struct Reference {
    masks: Vec<Mask>,
    outputs: Vec<(usize, Frame)>,
}

impl Reference {
    /// Memory the harness itself holds for it, which the memory-growth reading leaves out.
    fn bytes(&self) -> usize {
        self.masks.iter().map(|m| m.data.len() * 4).sum::<usize>() + self.outputs.iter().map(|(_, f)| f.rgba.len()).sum::<usize>()
    }
}

/// Mask 256, model on every frame, and the library's defaults for everything else, on the
/// variant's backend and model so a backend difference is not counted as quality loss.
fn reference_config(variant: &Config) -> Config {
    Config {
        backend: variant.backend,
        model_path: variant.model_path.clone(),
        segmentation: SegmentationConfig { long_side: 256, every_n_frames: 1, ..Default::default() },
        ..Default::default()
    }
}

fn reference_key(c: &Config) -> String {
    format!("{:?}|{}", c.backend, c.model_path.display())
}

fn render_reference(config: &Config, frames: &[Frame], args: &Args) -> Result<Reference> {
    let mut blur = Blur::new(config.clone()).context("reference run")?;
    for f in frames.iter().take(args.warmup) {
        blur.process_resident(f)?;
    }
    let mut masks = Vec::with_capacity(frames.len());
    let mut outputs = Vec::new();
    for (i, f) in frames.iter().enumerate() {
        if args.snapshots.contains(&i) {
            outputs.push((i, blur.process(f)?));
        } else {
            blur.process_resident(f)?;
        }
        masks.push(blur.current_mask().expect("a frame was processed").clone());
    }
    Ok(Reference { masks, outputs })
}

fn compare(reference: &Reference, mask_diff_pct: f64, snapshots: &[(usize, Frame)]) -> Quality {
    let diffs: Vec<f64> = snapshots
        .iter()
        .filter_map(|(i, f)| reference.outputs.iter().find(|(j, _)| j == i).map(|(_, r)| quality::output_difference(r, f)))
        .collect();
    Quality {
        mask_diff_pct,
        output_diff_pct: (!diffs.is_empty()).then(|| diffs.iter().sum::<f64>() / diffs.len() as f64),
    }
}

/// One timed frame: its time, and the process's CPU time and cycles since the frame before.
#[derive(Clone, Copy)]
struct Lap {
    ms: f64,
    cpu_ms: f64,
    cycles: Option<u64>,
}

/// The frame time that the fastest twentieth of a run's frames stay within, and the clock of just
/// those frames: cycles over CPU time, macOS only.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
struct Fastest {
    frame_ms: f64,
    clock_ghz: Option<f64>,
}

/// Under load most frames wait for a processor, and how long is up to the other programs; the fastest
/// waited least, so they say most of what the code costs. They can do so only for frames without
/// pauses: between paced frames load raises the clock, and the fastest frames would be the most loaded
/// ones. Their own clock is what makes two runs comparable: the whole run's also moves with the frames
/// that waited.
///
/// With the model on every `cycle`th frame, the frames without it would be the fastest and hide what
/// the model costs, so every stretch of `cycle` frames in a row is read as one, by its mean. `None`
/// is a frame that was not timed, and leaves out the stretches over it.
fn fastest_frames(laps: &[Option<Lap>], cycle: usize) -> Option<Fastest> {
    let mut stretches: Vec<Lap> = laps
        .windows(cycle)
        .filter_map(|laps| laps.iter().copied().collect::<Option<Vec<Lap>>>())
        .map(|laps| Lap {
            ms: laps.iter().map(|l| l.ms).sum::<f64>() / cycle as f64,
            cpu_ms: laps.iter().map(|l| l.cpu_ms).sum(),
            cycles: laps.iter().map(|l| l.cycles).sum(),
        })
        .collect();
    stretches.sort_by(|a, b| a.ms.total_cmp(&b.ms));
    let fastest = &stretches[..stretches.len().div_ceil(20)];
    let cycles: Option<u64> = fastest.iter().map(|l| l.cycles).sum();
    let cpu_ms: f64 = fastest.iter().map(|l| l.cpu_ms).sum();
    Some(Fastest { frame_ms: fastest.last()?.ms, clock_ghz: cycles.map(|c| c as f64 / 1e6 / cpu_ms) })
}

/// A run waited when its threads spent more than this share of their CPU time runnable without
/// running. A share, so that a run on many threads (the cpu variant's rayon pool) is held to the same
/// limit as one thread. Provisional: quiet GPU-backend runs on an M4 read 0.5% to 6%, a lone thread beside
/// 60 other runnable processes 5%; no loaded reading from an idle-enough Mac has separated from them yet.
const WAITED_SHARE_MAX: f64 = 0.25;
/// A run left the performance cores when less than this share of its cycles ran on them. Checked only
/// for a run that kept under [`FEW_CORES`] cores busy: a run on every core uses the efficiency cores by
/// design (the cpu variant read 53% to 60% on an M4 with 4 performance cores among 10), and never for a
/// paced run: the scheduler puts a run that keeps a fifth of a core busy on efficiency cores when the
/// Mac is quiet (the paced GPU baseline read 3% to 4% on the Studio at a load average of 5).
const P_CORE_PCT_MIN: f64 = 80.0;
const FEW_CORES: f64 = 1.5;

/// Why a run cannot be trusted to say what the code costs, from its readings: it waited for a core
/// (another program had them), it ran off the performance cores, or the heat level rose during it.
/// `cores_busy` is CPU time over wall time. Empty is a clean run. A reading that is absent says nothing.
fn disturbance(
    p_core_pct: Option<f64>,
    waited_share: Option<f64>,
    cores_busy: f64,
    paced: bool,
    thermal: (Option<u32>, Option<u32>),
) -> Vec<&'static str> {
    let mut why = Vec::new();
    if waited_share.is_some_and(|w| w > WAITED_SHARE_MAX) {
        why.push("waited for a core");
    }
    if !paced && cores_busy < FEW_CORES && p_core_pct.is_some_and(|p| p < P_CORE_PCT_MIN) {
        why.push("left the performance cores");
    }
    if let (Some(before), Some(after)) = thermal {
        if after > before {
            why.push("heat level rose");
        }
    }
    why
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

/// What every run is compared with: the reference render, and the process just after decoding.
struct Baseline<'a> {
    reference: Option<&'a Reference>,
    usage_decoded: Option<usage::Usage>,
}

fn run_variant(
    variant: &Variant,
    repeat: usize,
    frames: &[Frame],
    fps: f64,
    args: &Args,
    sampler: Option<&Sampler>,
    baseline: Baseline<'_>,
) -> Result<RunResult> {
    let Baseline { reference, usage_decoded } = baseline;
    let mut blur = Blur::new(variant.config.clone()).with_context(|| format!("variant {}", variant.name))?;
    let thermal_before = usage::thermal_level();
    let idle_power = idle(args.idle_seconds, sampler);
    for f in frames.iter().take(args.warmup) {
        blur.process_resident(f)?;
    }
    let usage_warm = usage::read();
    let period = Duration::from_secs_f64(1.0 / fps);
    let mut times = Vec::with_capacity(frames.len());
    let mut laps = Vec::with_capacity(if args.unpaced { frames.len() } else { 0 });
    let mut readings = quality::MaskReadings::default();
    let mut snapshots = Vec::new();
    let (mut seg_ms, mut seg_n, mut gpu_ms, mut gpu_n) = (0.0, 0usize, 0.0, 0usize);
    let (mut upload_ms, mut mask_ms, mut render_ms) = (0.0, 0.0, 0.0);
    let cpu0 = cpu_seconds();
    let usage0 = usage::read();
    let counting = args.count_instructions && usage::valgrind::running();
    if counting {
        usage::valgrind::start_counting();
    }
    let start = Instant::now();
    let mut lap_from = (cpu0, usage0);
    for (i, f) in frames.iter().enumerate() {
        if !args.unpaced {
            let deadline = start + period * i as u32;
            std::thread::sleep(deadline.saturating_duration_since(Instant::now()));
        }
        let t = Instant::now();
        let snapshot = args.snapshots.contains(&i);
        if snapshot {
            snapshots.push((i, blur.process(f)?));
        } else {
            blur.process_resident(f)?;
            times.push(t.elapsed().as_secs_f64() * 1000.0);
        }
        if args.unpaced {
            let now = (cpu_seconds(), usage::read());
            laps.push((!snapshot).then(|| Lap {
                ms: times[times.len() - 1],
                cpu_ms: (now.0 - lap_from.0) * 1000.0,
                cycles: now.1.zip(lap_from.1).and_then(|(b, a)| Some(b.cycles? - a.cycles?)),
            }));
            lap_from = now;
        }
        let stats = blur.last_stats();
        if !snapshot {
            upload_ms += stats.upload_ms;
            mask_ms += stats.mask_ms;
            render_ms += stats.render_ms;
        }
        if stats.segmented {
            seg_ms += stats.segment_ms;
            seg_n += 1;
        }
        if let Some(g) = stats.gpu_ms {
            gpu_ms += g;
            gpu_n += 1;
        }
        let mask = blur.current_mask().expect("a frame was processed");
        readings.push(mask, reference.map(|r| &r.masks[i]));
    }
    if counting {
        usage::valgrind::stop_counting();
    }
    if !args.unpaced {
        let end_deadline = start + period * frames.len() as u32;
        std::thread::sleep(end_deadline.saturating_duration_since(Instant::now()));
    }
    let wall = start.elapsed().as_secs_f64();
    let cpu = cpu_seconds() - cpu0;
    let usage1 = usage::read();
    let thermal_after = usage::thermal_level();
    let energy = usage1.zip(usage0).and_then(|(b, a)| Some(b.energy_j? - a.energy_j?));
    let end = Instant::now();
    let per_frame = |f: fn(&usage::Usage) -> Option<u64>| {
        usage1.zip(usage0).and_then(|(b, a)| Some((f(&b)? - f(&a)?) as f64 / 1e6 / frames.len() as f64))
    };
    let p_core_pct = usage1
        .zip(usage0)
        .and_then(|(b, a)| Some((b.pcycles? - a.pcycles?) as f64 / (b.cycles? - a.cycles?) as f64 * 100.0));
    let waited_ms_per_frame = usage1.zip(usage0).and_then(|(b, a)| {
        Some(((b.runnable_ms? - a.runnable_ms?) - (b.cpu_ms? - a.cpu_ms?)).max(0.0) / frames.len() as f64)
    });
    let disturbed = (p_core_pct.is_some() || waited_ms_per_frame.is_some() || thermal_after.is_some())
        .then(|| {
            let waited_share = waited_ms_per_frame.map(|w| w / (cpu * 1000.0 / frames.len() as f64));
            disturbance(p_core_pct, waited_share, cpu / wall, !args.unpaced, (thermal_before, thermal_after))
        });
    let held_by_run = (snapshots.iter().map(|(_, f)| f.rgba.len()).sum::<usize>()
        + times.capacity() * 8
        + laps.capacity() * std::mem::size_of::<Option<Lap>>()) as f64;
    let held_by_reference = reference.map_or(0, Reference::bytes) as f64;
    let growth = |from: Option<usage::Usage>, held: f64| {
        usage1.zip(from).map(|(b, a)| (b.footprint_bytes as f64 - a.footprint_bytes as f64 - held) / 1048576.0)
    };

    let dir = args.out.join("snapshots");
    std::fs::create_dir_all(&dir)?;
    for (i, frame) in &snapshots {
        video::write_png(&dir.join(format!("{}-f{i}.png", variant.name)), frame)?;
    }

    let budget_ms = period.as_secs_f64() * 1000.0;
    let over = times.iter().filter(|&&t| t > budget_ms).count();
    let mean = times.iter().sum::<f64>() / times.len() as f64;
    let n = times.len() as f64;
    times.sort_by(f64::total_cmp);
    Ok(RunResult {
        variant: variant.name.clone(),
        note: variant.note.clone(),
        repeat,
        frames: frames.len(),
        paced: !args.unpaced,
        cpu_pct: cpu / wall * 100.0,
        cpu_ms_per_frame: cpu * 1000.0 / frames.len() as f64,
        fastest: fastest_frames(&laps, variant.config.segmentation.every_n_frames as usize),
        p_core_pct,
        waited_ms_per_frame,
        thermal_before,
        thermal_after,
        disturbed,
        cpu_w: energy.map(|e| e / wall),
        gpu_pct: (gpu_n > 0).then(|| gpu_ms / 1000.0 / wall * 100.0),
        frame_p50_ms: percentile(&times, 0.5),
        frame_p99_ms: percentile(&times, 0.99),
        frame_mean_ms: mean,
        over_budget_frames: over,
        upload_ms_mean: upload_ms / n,
        segment_ms_mean: if seg_n > 0 { seg_ms / seg_n as f64 } else { 0.0 },
        segmented_frames: seg_n,
        mask_ms_mean: mask_ms / n,
        render_ms_mean: render_ms / n,
        gpu_ms_mean: (gpu_n > 0).then(|| gpu_ms / gpu_n as f64),
        idle: idle_power,
        power: sampler.and_then(|s| summarise_power(&s.window(start, end))),
        mask_flicker_pct: readings.flicker_pct(),
        software_gpu: blur.gpu().is_some_and(|g| g.is_software()),
        instructions_m_per_frame: per_frame(|u| u.instructions),
        cycles_m_per_frame: per_frame(|u| u.cycles),
        mem_growth_mb: growth(usage_decoded, held_by_run + held_by_reference),
        mem_steady_growth_mb: growth(usage_warm, held_by_run),
        bench_peak_rss_mb: usage1.map(|u| u.peak_bytes as f64 / 1048576.0),
        quality: reference.map(|r| compare(r, readings.difference_pct(), &snapshots)),
    })
}

fn idle(seconds: f64, sampler: Option<&Sampler>) -> Option<Power> {
    let start = Instant::now();
    std::thread::sleep(Duration::from_secs_f64(seconds));
    sampler.and_then(|s| summarise_power(&s.window(start, Instant::now())))
}

#[derive(Serialize)]
struct Report {
    clip: String,
    width: u32,
    height: u32,
    fps: f64,
    frames: usize,
    gpu_adapter: Option<String>,
    /// The adapter is a software renderer on the CPU, such as Mesa's lavapipe.
    gpu_software: Option<bool>,
    runs: Vec<RunResult>,
}

fn fmt_opt(v: Option<f64>, digits: usize) -> String {
    v.map_or("n/a".into(), |v| format!("{v:.digits$}"))
}

fn table(report: &Report) -> String {
    let mut names: Vec<&str> = Vec::new();
    for r in &report.runs {
        if !names.contains(&r.variant.as_str()) {
            names.push(&r.variant);
        }
    }
    let mut main = String::from(
        "| Variant | Lever | CPU % | GPU % | GPU % (system) | Frame p50 ms | Frame p99 ms | CPU W (process) | GPU W Δ idle | Chip W Δ idle | Mask flicker % |\n\
         |---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n",
    );
    let mut stages = String::from(
        "| Variant | Upload ms | Segment ms (when run) | Segmented frames | Mask ms | Render ms | GPU ms |\n\
         |---|---:|---:|---:|---:|---:|---:|\n",
    );
    let mut cost = String::from(
        "| Variant | Instructions M/frame | Cycles M/frame | Memory growth MiB | Steady growth MiB | Mask diff % | Output diff % |\n\
         |---|---:|---:|---:|---:|---:|---:|\n",
    );
    for name in names {
        let runs: Vec<&RunResult> = report.runs.iter().filter(|r| r.variant == name).collect();
        let label = if runs[0].software_gpu { format!("{name} {SOFTWARE_MARK}") } else { name.to_owned() };
        let mean = |f: &dyn Fn(&RunResult) -> Option<f64>| -> Option<f64> {
            let v: Vec<f64> = runs.iter().filter_map(|r| f(r)).collect();
            (!v.is_empty()).then(|| v.iter().sum::<f64>() / v.len() as f64)
        };
        let delta = |f: fn(&Power) -> f64| {
            mean(&|r| r.power.as_ref().zip(r.idle.as_ref()).map(|(p, i)| f(p) - f(i)))
        };
        main.push_str(&format!(
            "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |\n",
            label,
            runs[0].note,
            fmt_opt(mean(&|r| Some(r.cpu_pct)), 1),
            fmt_opt(mean(&|r| r.gpu_pct), 1),
            fmt_opt(mean(&|r| r.power.as_ref().map(|p| p.gpu_active_pct)), 1),
            fmt_opt(mean(&|r| Some(r.frame_p50_ms)), 2),
            fmt_opt(mean(&|r| Some(r.frame_p99_ms)), 2),
            fmt_opt(mean(&|r| r.cpu_w), 2),
            fmt_opt(delta(|p| p.gpu_w), 2),
            fmt_opt(delta(|p| p.chip_w), 2),
            fmt_opt(mean(&|r| Some(r.mask_flicker_pct)), 2),
        ));
        cost.push_str(&format!(
            "| {} | {} | {} | {} | {} | {} | {} |\n",
            label,
            fmt_opt(mean(&|r| r.instructions_m_per_frame), 1),
            fmt_opt(mean(&|r| r.cycles_m_per_frame), 1),
            fmt_opt(mean(&|r| r.mem_growth_mb), 1),
            fmt_opt(mean(&|r| r.mem_steady_growth_mb), 1),
            fmt_opt(mean(&|r| r.quality.map(|q| q.mask_diff_pct)), 2),
            fmt_opt(mean(&|r| r.quality.and_then(|q| q.output_diff_pct)), 2),
        ));
        stages.push_str(&format!(
            "| {} | {} | {} | {} | {} | {} | {} |\n",
            label,
            fmt_opt(mean(&|r| Some(r.upload_ms_mean)), 2),
            fmt_opt(mean(&|r| Some(r.segment_ms_mean)), 2),
            fmt_opt(mean(&|r| Some(r.segmented_frames as f64)), 0),
            fmt_opt(mean(&|r| Some(r.mask_ms_mean)), 2),
            fmt_opt(mean(&|r| Some(r.render_ms_mean)), 2),
            fmt_opt(mean(&|r| r.gpu_ms_mean), 2),
        ));
    }
    let idle: Vec<f64> = report.runs.iter().filter_map(|r| r.idle.as_ref().map(|p| p.chip_w)).collect();
    let mut md = software_note(report).map(|n| format!("{n}\n\n")).unwrap_or_default();
    if let Some(n) = disturbed_note(report) {
        md.push_str(&format!("{n}\n\n"));
    }
    md.push_str(&main);
    if !idle.is_empty() {
        let lo = idle.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = idle.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        md.push_str(&format!("\nIdle chip power in the windows before each run: {lo:.2} to {hi:.2} W.\n"));
    }
    md.push_str("\nMean time per frame in each stage, in milliseconds:\n\n");
    md.push_str(&stages);
    md.push_str("\nWork per timed frame, memory growth after decoding, and difference from the mask-256, every-frame reference:\n\n");
    md.push_str(&cost);
    md
}

/// Follows the variant name of every row whose shaders ran on a software GPU.
const SOFTWARE_MARK: &str = "(software GPU)";

/// The line above the tables when any run used a software GPU.
fn software_note(report: &Report) -> Option<String> {
    report.runs.iter().any(|r| r.software_gpu).then(|| {
        format!(
            "**Software GPU.** {} is a software renderer running on the CPU. Rows marked {SOFTWARE_MARK} ran \
             their shaders on it: their GPU, frame and CPU times and instructions are this CPU's work, not a GPU's \
             speed, so compare them only with runs on the same machine.",
            report.gpu_adapter.as_deref().unwrap_or("The GPU adapter")
        )
    })
}

/// The line above the tables when any run was disturbed: its timings are not the code's alone.
fn disturbed_note(report: &Report) -> Option<String> {
    let rows: Vec<String> = report
        .runs
        .iter()
        .filter_map(|r| {
            let why = r.disturbed.as_ref().filter(|w| !w.is_empty())?;
            Some(format!("{} (repeat {}): {}", r.variant, r.repeat, why.join(", ")))
        })
        .collect();
    (!rows.is_empty()).then(|| format!("**Disturbed runs.** Their times are not the code's alone, so do not compare them: {}.", rows.join("; ")))
}

/// Added to the quality loss so a candidate identical to the reference reads above zero:
/// pi-autoresearch discards an objective value of 0 as invalid.
const QUALITY_FLOOR: f64 = 0.01;

fn median(mut v: Vec<f64>) -> Option<f64> {
    if v.is_empty() {
        return None;
    }
    v.sort_by(f64::total_cmp);
    let mid = v.len() / 2;
    Some(if v.len() % 2 == 1 { v[mid] } else { (v[mid - 1] + v[mid]) / 2.0 })
}

/// `METRIC name=value` lines for pi-autoresearch: the median over all runs in the report of
/// each reading, which assumes one variant; `bench_peak_rss_mb` is the highest, and
/// `instructions_m_per_frame` the lowest, because other programs add up to 1.0% to a run's count
/// (interrupts and context switches are billed to it) and never take any away. A reading that no run
/// has is left out. `software_gpu=1` marks a report with a run on a software GPU.
fn metric_lines(report: &Report) -> String {
    let med = |f: &dyn Fn(&RunResult) -> Option<f64>| median(report.runs.iter().filter_map(f).collect());
    let mask = med(&|r| r.quality.map(|q| q.mask_diff_pct));
    let output = med(&|r| r.quality.and_then(|q| q.output_diff_pct));
    let rows: Vec<(&str, Option<f64>, usize)> = vec![
        ("instructions_m_per_frame", report.runs.iter().filter_map(|r| r.instructions_m_per_frame).reduce(f64::min), 2),
        ("cycles_m_per_frame", med(&|r| r.cycles_m_per_frame), 2),
        ("cpu_ms_per_frame", med(&|r| Some(r.cpu_ms_per_frame)), 3),
        ("cpu_mw", med(&|r| r.cpu_w.map(|w| w * 1000.0)), 1),
        ("frame_p50_ms", med(&|r| Some(r.frame_p50_ms)), 2),
        ("frame_p99_ms", med(&|r| Some(r.frame_p99_ms)), 2),
        ("segment_ms", med(&|r| Some(r.segment_ms_mean)), 3),
        ("gpu_ms", med(&|r| r.gpu_ms_mean), 3),
        ("mask_flicker_pct", med(&|r| Some(r.mask_flicker_pct)), 2),
        ("mem_growth_mb", med(&|r| r.mem_growth_mb), 1),
        ("mem_steady_growth_mb", med(&|r| r.mem_steady_growth_mb), 1),
        ("bench_peak_rss_mb", report.runs.iter().filter_map(|r| r.bench_peak_rss_mb).reduce(f64::max), 1),
        ("quality_mask_diff_pct", mask, 3),
        ("quality_output_diff_pct", output, 3),
        ("quality_loss", mask.map(|m| m + output.unwrap_or(0.0) + QUALITY_FLOOR), 3),
        ("software_gpu", report.runs.iter().any(|r| r.software_gpu).then_some(1.0), 0),
    ];
    rows.into_iter()
        .filter_map(|(name, v, digits)| v.map(|v| format!("METRIC {name}={v:.digits$}\n")))
        .collect()
}

/// Live video is work the user watches frame by frame, which Apple's QoS guide places in the
/// user-interactive class, so the harness measures at that class.
#[cfg(target_os = "macos")]
fn camera_qos() {
    // SAFETY: changes only the calling thread's scheduling class.
    unsafe { libc::pthread_set_qos_class_self_np(libc::qos_class_t::QOS_CLASS_USER_INTERACTIVE, 0) };
}

#[cfg(not(target_os = "macos"))]
fn camera_qos() {}

/// Mesa's software Vulkan driver filters 8-bit textures in 8-bit fixed point unless told
/// otherwise, which fails the GPU/CPU parity tests; they get the floating-point setting from
/// `.cargo/config.toml`, so the bench measures the software GPU those tests check, however it is
/// started. Only Mesa's llvmpipe reads the variable. It is set before any thread starts, since
/// changing the environment is unsafe while another thread may read it.
fn software_gpu_as_tested() {
    if std::env::var_os("GALLIVM_PERF").is_none() {
        std::env::set_var("GALLIVM_PERF", "no_aos_sampling");
    }
}

/// Where callgrind writes, inside each variant's folder; `--separate-threads=yes` adds `-NN`.
const CALLGRIND_OUT: &str = "callgrind.out";

/// One variant's instructions per timed frame under callgrind, in millions.
#[derive(Clone, Debug, Serialize)]
struct InstructionCount {
    variant: String,
    frames: usize,
    gpu_backend: bool,
    software_gpu: bool,
    /// The thread that calls the library, valgrind's thread 1.
    calling_thread_m_per_frame: f64,
    /// Every other thread.
    other_threads_m_per_frame: f64,
}

impl InstructionCount {
    fn new(variant: &Variant, frames: usize, software_gpu: bool, threads: &[(u32, u64)]) -> InstructionCount {
        let m_per_frame = |ir: u64| ir as f64 / 1e6 / frames as f64;
        let calling: u64 = threads.iter().filter(|(t, _)| *t == 1).map(|(_, ir)| ir).sum();
        let others: u64 = threads.iter().filter(|(t, _)| *t != 1).map(|(_, ir)| ir).sum();
        let gpu_backend = variant.config.backend == Backend::Gpu;
        InstructionCount {
            variant: variant.name.clone(),
            frames,
            gpu_backend,
            software_gpu: gpu_backend && software_gpu,
            calling_thread_m_per_frame: m_per_frame(calling),
            other_threads_m_per_frame: m_per_frame(others),
        }
    }

    /// `instructions_m_per_frame`, the library's own work. The GPU backend does all of it on
    /// the calling thread (upload, model, mask, encoding, waiting), and its other threads are
    /// the GPU driver's; the CPU backend spreads it over the rayon pool.
    fn instructions_m_per_frame(&self) -> f64 {
        if self.gpu_backend {
            self.calling_thread_m_per_frame
        } else {
            self.calling_thread_m_per_frame + self.other_threads_m_per_frame
        }
    }

    /// `software_gpu_instructions_m_per_frame`: the shaders and copies a software GPU ran.
    fn software_gpu_m_per_frame(&self) -> Option<f64> {
        self.software_gpu.then_some(self.other_threads_m_per_frame)
    }
}

/// Valgrind thread number and instructions of each file callgrind wrote with
/// `--separate-threads=yes`: `<prefix>-NN`, each with a `totals: <Ir>` line.
fn thread_totals(dir: &Path, prefix: &str) -> Result<Vec<(u32, u64)>> {
    let mut out = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let name = entry?.file_name().to_string_lossy().into_owned();
        let Some(thread) = name.strip_prefix(prefix).and_then(|r| r.strip_prefix('-')).and_then(|n| n.parse().ok()) else {
            continue;
        };
        let text = std::fs::read_to_string(dir.join(&name))?;
        let total = text
            .lines()
            .find_map(|l| l.strip_prefix("totals:"))
            .and_then(|v| v.split_whitespace().next()?.parse().ok())
            .with_context(|| format!("no totals line in {name}"))?;
        out.push((thread, total));
    }
    if !out.iter().any(|(t, _)| *t == 1) {
        bail!("callgrind wrote no file for thread 1 in {}", dir.display());
    }
    out.sort();
    Ok(out)
}

/// `--count-instructions`: plays each variant once more under valgrind's callgrind and counts
/// the instructions of its timed frames. Callgrind runs every instruction through its own
/// translator, so the count works in a virtual machine that gives no hardware counter and does
/// not move with clock speed or other programs. Only the allocator moves it: the calling thread
/// shares glibc's heap with the software GPU's threads, whose timing changes how much work a
/// `free` or `calloc` does, up to about a hundredth of a percent between runs. The run below
/// starts with counting off; [`run_variant`] turns it on for the timed frames only, so decoding,
/// model loading, shader compiling and the warm-up are left out. Repeats would read within that
/// spread, so there is one.
fn count_instructions(args: &Args, variants: &[Variant]) -> Result<()> {
    if !cfg!(target_os = "linux") {
        bail!("--count-instructions runs valgrind, on Linux; on macOS every run reads instructions from the kernel");
    }
    let exe = std::env::current_exe()?;
    let mut counts = Vec::new();
    for v in variants {
        let dir = args.out.join(format!("count-{}", v.name));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir)?;
        let log = dir.join("valgrind.log");
        eprintln!("counting {} under callgrind, a few seconds a frame (log: {})", v.name, log.display());
        let mut cmd = Command::new("valgrind");
        cmd.args(["--tool=callgrind", "--separate-threads=yes", "--instr-atstart=no"])
            .arg(format!("--callgrind-out-file={}", dir.join(CALLGRIND_OUT).display()))
            .arg(&exe)
            .arg("--clip")
            .arg(&args.clip)
            .arg("--variants")
            .arg(&args.variants)
            .args(["--only", &v.name, "--repeat", "1", "--idle-seconds", "0", "--snapshots", "", "--no-quality"])
            .args(["--count-instructions", "--warmup", &args.warmup.to_string()])
            .arg("--out")
            .arg(&dir);
        if let Some(n) = args.frames {
            cmd.args(["--frames", &n.to_string()]);
        }
        let status = cmd
            .stdout(Stdio::null())
            .stderr(std::fs::File::create(&log)?)
            .status()
            .context("starting valgrind (on Ubuntu: apt install valgrind)")?;
        if !status.success() {
            bail!("the run under callgrind failed ({status}); see {}", log.display());
        }
        let child: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("results.json"))?)?;
        let run = &child["runs"][0];
        let frames = run["frames"].as_u64().context("the run under callgrind reported no frames")? as usize;
        let count = InstructionCount::new(v, frames, run["software_gpu"].as_bool().unwrap_or(false), &thread_totals(&dir, CALLGRIND_OUT)?);
        eprintln!(
            "{:>14}: {:.2} M instructions a frame{}",
            count.variant,
            count.instructions_m_per_frame(),
            count.software_gpu_m_per_frame().map_or(String::new(), |g| format!(", software GPU {g:.2} M"))
        );
        counts.push((count, child["gpu_adapter"].as_str().map(str::to_owned)));
    }
    let adapter = counts.iter().find_map(|(c, a)| c.software_gpu.then(|| a.clone()).flatten());
    let counts: Vec<InstructionCount> = counts.into_iter().map(|(c, _)| c).collect();
    std::fs::write(args.out.join("instructions.json"), serde_json::to_string_pretty(&counts)?)?;
    let md = count_table(&counts, adapter.as_deref());
    std::fs::write(args.out.join("instructions.md"), &md)?;
    if args.metrics {
        print!("{}", count_metric_lines(&counts));
    } else {
        println!("{md}");
    }
    Ok(())
}

fn count_table(counts: &[InstructionCount], adapter: Option<&str>) -> String {
    let mut md = String::new();
    if counts.iter().any(|c| c.software_gpu) {
        md.push_str(&format!(
            "**Software GPU.** {} is a software renderer running on the CPU. Rows marked {SOFTWARE_MARK} ran their \
             shaders on it; the software GPU column is that renderer's work, not a GPU's.\n\n",
            adapter.unwrap_or("The GPU adapter")
        ));
    }
    md.push_str(
        "Instructions per timed frame under valgrind's callgrind, in millions:\n\n\
         | Variant | Frames | Instructions M/frame | Software GPU instructions M/frame |\n\
         |---|---:|---:|---:|\n",
    );
    for c in counts {
        let label = if c.software_gpu { format!("{} {SOFTWARE_MARK}", c.variant) } else { c.variant.clone() };
        md.push_str(&format!(
            "| {label} | {} | {:.2} | {} |\n",
            c.frames,
            c.instructions_m_per_frame(),
            fmt_opt(c.software_gpu_m_per_frame(), 2)
        ));
    }
    md
}

/// The count's `METRIC` lines, the median over the variants like [`metric_lines`], which
/// assumes one. A software GPU's own count is named for it; the `software_gpu=1` mark comes from
/// the ordinary run beside it, so a measure script that runs both prints it once.
fn count_metric_lines(counts: &[InstructionCount]) -> String {
    let mut out = String::new();
    if let Some(v) = median(counts.iter().map(InstructionCount::instructions_m_per_frame).collect()) {
        out.push_str(&format!("METRIC instructions_m_per_frame={v:.2}\n"));
    }
    if let Some(v) = median(counts.iter().filter_map(InstructionCount::software_gpu_m_per_frame).collect()) {
        out.push_str(&format!("METRIC software_gpu_instructions_m_per_frame={v:.2}\n"));
    }
    out
}

fn main() -> Result<()> {
    software_gpu_as_tested();
    camera_qos();
    // New threads start at the default class rather than their creator's, so the CPU
    // backend's pool sets it on each of its threads.
    rayon::ThreadPoolBuilder::new().start_handler(|_| camera_qos()).build_global()?;
    let args = parse()?;
    let mut variants = load_variants(&args.variants)?;
    if let Some(only) = &args.only {
        variants.retain(|v| only.contains(&v.name));
    }
    std::fs::create_dir_all(&args.out)?;
    if args.count_instructions && !usage::valgrind::running() {
        return count_instructions(&args, &variants);
    }
    eprintln!("decoding {} into memory", args.clip.display());
    let decoder = Decoder::open(&args.clip)?;
    let info = decoder.info;
    let frames = decoder.read_all(args.frames)?;
    eprintln!("{} frames of {}x{} at {:.2} fps", frames.len(), info.width, info.height, info.fps);

    let sampler = args.sampler.as_deref().map(Sampler::start).transpose()?;
    let gpu = person_blur::gpu::GpuContext::new().ok();
    let gpu_adapter = gpu.as_ref().map(|g| format!("{} ({:?})", g.adapter.name, g.adapter.backend));
    let gpu_software = gpu.as_ref().map(|g| g.is_software());
    drop(gpu);
    // Rendered before any timed run, so its load and heat are over by the idle window.
    let usage_decoded = usage::read();
    let mut references: Vec<(String, Reference)> = Vec::new();
    if args.quality {
        for v in &variants {
            let config = reference_config(&v.config);
            let key = reference_key(&config);
            if !references.iter().any(|(k, _)| *k == key) {
                eprintln!("rendering the mask-256, every-frame reference ({key})");
                references.push((key, render_reference(&config, &frames, &args)?));
            }
        }
    }
    let mut runs = Vec::new();
    for rep in 0..args.repeat {
        for v in &variants {
            let key = reference_key(&reference_config(&v.config));
            let reference = references.iter().find(|(k, _)| *k == key).map(|(_, r)| r);
            let r = run_variant(v, rep, &frames, info.fps, &args, sampler.as_ref(), Baseline { reference, usage_decoded })?;
            eprintln!(
                "{:>14} rep {}: cpu {:5.1}%  {} W  p50 {:6.2} ms  p99 {:6.2} ms  seg {:5.2} ms  gpu {} ms  chip {} W over idle {} W  flicker {:.2}%{}",
                r.variant,
                rep,
                r.cpu_pct,
                fmt_opt(r.cpu_w, 2),
                r.frame_p50_ms,
                r.frame_p99_ms,
                r.segment_ms_mean,
                fmt_opt(r.gpu_ms_mean, 2),
                fmt_opt(r.power.as_ref().map(|p| p.chip_w), 2),
                fmt_opt(r.idle.as_ref().map(|p| p.chip_w), 2),
                r.mask_flicker_pct,
                if r.software_gpu { format!("  {SOFTWARE_MARK}") } else { String::new() }
            );
            runs.push(r);
        }
    }
    let report = Report {
        clip: args.clip.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
        width: info.width,
        height: info.height,
        fps: info.fps,
        frames: frames.len(),
        gpu_adapter,
        gpu_software,
        runs,
    };
    std::fs::write(args.out.join("results.json"), serde_json::to_string_pretty(&report)?)?;
    let md = table(&report);
    std::fs::write(args.out.join("results.md"), &md)?;
    if args.metrics {
        print!("{}", metric_lines(&report));
    } else {
        println!("{md}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Intent: the bench marks a run disturbed when it waited, left the performance cores or the heat
    /// level rose, and marks nothing for a clean run, for cooling or for readings that are absent.
    #[test]
    fn a_run_is_disturbed_by_waiting_by_leaving_performance_cores_or_by_heat() {
        // One thread on an M4: 99.97% on performance cores, 0.039 of 2.0 ms CPU time waited.
        assert!(disturbance(Some(99.97), Some(0.02), 0.7, false, (Some(0), Some(0))).is_empty());
        assert_eq!(disturbance(Some(48.7), Some(0.02), 0.7, false, (Some(0), Some(0))), ["left the performance cores"]);
        assert_eq!(disturbance(Some(99.9), Some(0.6), 0.7, false, (Some(0), Some(0))), ["waited for a core"]);
        assert_eq!(disturbance(Some(99.9), Some(0.02), 0.7, false, (Some(0), Some(1))), ["heat level rose"]);
        assert!(disturbance(Some(99.9), Some(0.02), 0.7, false, (Some(1), Some(0))).is_empty());
        assert!(disturbance(None, None, 0.7, false, (None, None)).is_empty());
        // The cpu variant on an M4: 10 threads, 53% on performance cores by design, not a disturbance.
        assert!(disturbance(Some(53.0), Some(0.05), 9.5, false, (Some(0), Some(0))).is_empty());
        assert_eq!(disturbance(Some(53.0), Some(2.1), 9.5, false, (Some(0), Some(0))), ["waited for a core"]);
        // The paced GPU baseline on a quiet M1 Max Studio: 3.9% on performance cores at 0.19 cores busy.
        assert!(disturbance(Some(3.9), Some(0.05), 0.19, true, (Some(0), Some(0))).is_empty());
        assert_eq!(disturbance(Some(3.9), Some(0.6), 0.19, true, (Some(0), Some(0))), ["waited for a core"]);
    }

    fn run(cpu_ms_per_frame: f64, instr: f64, mask: f64, output: Option<f64>) -> RunResult {
        RunResult {
            cpu_ms_per_frame,
            instructions_m_per_frame: Some(instr),
            quality: Some(Quality { mask_diff_pct: mask, output_diff_pct: output }),
            ..Default::default()
        }
    }

    fn report(runs: Vec<RunResult>) -> Report {
        Report { clip: "c".into(), width: 1280, height: 720, fps: 30.0, frames: 600, gpu_adapter: None, gpu_software: None, runs }
    }

    fn value(lines: &str, name: &str) -> Option<f64> {
        lines.lines().find_map(|l| l.strip_prefix(&format!("METRIC {name}="))?.parse().ok())
    }

    /// Intent: pi-autoresearch reads the median of the repeats, so one outlier run must not move it.
    #[test]
    fn metrics_are_the_median_over_the_repeats() {
        let r = report(vec![run(6.7, 48.0, 1.0, None), run(8.0, 48.0, 1.0, None), run(26.7, 48.0, 1.0, None)]);
        assert_eq!(value(&metric_lines(&r), "cpu_ms_per_frame"), Some(8.0));
    }

    /// Intent: the loop keeps a change on its count, and load must not decide that. Three counts of one
    /// build on an M1 Max under 20 busy loops and a compile; idle, its ten counts were 48.00 to 48.07.
    #[test]
    fn the_count_is_the_one_load_added_least_to() {
        let r = report([48.416, 48.392, 48.131].map(|count| run(8.0, count, 0.0, None)).to_vec());
        assert_eq!(value(&metric_lines(&r), "instructions_m_per_frame"), Some(48.13));
    }

    /// Frame ms, CPU ms and million cycles of 40 frames in a row, unpaced, on an M1 Max beside 20 busy
    /// loops and a compile. Idle, the same build's frames took 4.6 ms at 3.2 GHz.
    const OVERLOADED: [(f64, f64, f64); 40] = [
        (10.621, 6.250, 16.094), (5.131, 4.507, 13.566), (41.345, 7.493, 18.327), (9.355, 5.339, 15.257),
        (21.798, 6.177, 16.112), (16.489, 8.500, 19.728), (5.191, 4.542, 13.689), (54.657, 7.509, 18.450),
        (13.047, 5.677, 15.964), (32.827, 8.580, 20.488), (8.564, 5.939, 15.628), (6.267, 5.258, 15.067),
        (27.210, 8.186, 19.438), (17.804, 5.294, 15.400), (28.113, 8.661, 19.566), (8.770, 6.167, 16.191),
        (21.882, 8.208, 19.119), (26.751, 7.014, 17.946), (7.784, 5.920, 15.959), (17.210, 8.489, 19.286),
        (13.206, 5.833, 15.362), (47.062, 8.682, 20.284), (20.591, 7.985, 19.486), (11.081, 6.945, 17.169),
        (34.478, 8.436, 19.657), (12.342, 7.670, 18.732), (36.208, 7.815, 19.292), (32.898, 9.979, 22.350),
        (23.233, 8.085, 19.584), (6.373, 6.077, 16.141), (41.694, 8.985, 20.489), (24.209, 8.660, 20.134),
        (25.689, 8.499, 20.599), (18.508, 7.693, 19.312), (32.120, 7.597, 18.590), (5.768, 5.140, 15.012),
        (15.468, 4.886, 14.224), (37.256, 8.758, 20.240), (10.309, 7.936, 19.025), (7.396, 6.505, 16.593),
    ];

    fn lap((ms, cpu_ms, m_cycles): (f64, f64, f64)) -> Option<Lap> {
        Some(Lap { ms, cpu_ms, cycles: Some((m_cycles * 1e6).round() as u64) })
    }

    /// Intent: a build's time must not depend on whether the computer is under load. The middle one of
    /// these frames took 18.2 ms, and the clock over all of them was 2.50 GHz.
    #[test]
    fn frames_that_waited_for_a_processor_do_not_move_the_fastest() {
        let fastest = fastest_frames(&OVERLOADED.map(lap), 1).unwrap();
        assert_eq!(fastest.frame_ms, 5.191);
        assert_eq!(format!("{:.2}", fastest.clock_ghz.unwrap()), "3.01");
        let uncounted = OVERLOADED.map(|l| lap(l).map(|l| Lap { cycles: None, ..l }));
        assert_eq!(fastest_frames(&uncounted, 1), Some(Fastest { frame_ms: 5.191, clock_ghz: None }));
    }

    /// Intent: the timing confirms what the count found, also for a variant that runs the model on every
    /// third frame. On an M1 Max the model takes 3.2 ms of a 4.6 ms frame.
    #[test]
    fn what_the_model_costs_shows_when_it_skips_frames() {
        let clip = |model_ms: f64| -> Vec<_> {
            (0..60).map(|i| lap((if i % 3 == 0 { 1.4 + model_ms } else { 1.4 }, 1.0, 3.0))).collect()
        };
        assert_eq!(format!("{:.3}", fastest_frames(&clip(3.2), 3).unwrap().frame_ms), "2.467");
        assert_eq!(format!("{:.3}", fastest_frames(&clip(2.9), 3).unwrap().frame_ms), "2.367");
        // Two frames that ran the model were not timed. The frames around them are not a stretch of three.
        let mut laps = clip(3.2);
        (laps[30], laps[45]) = (None, None);
        assert_eq!(format!("{:.3}", fastest_frames(&laps, 3).unwrap().frame_ms), "2.467");
        assert_eq!(fastest_frames(&[], 1), None);
    }

    /// Intent: pi-autoresearch discards an objective of 0 as invalid, and a candidate equal to
    /// the reference reads 0 for the quality differences.
    #[test]
    fn quality_loss_is_never_zero_and_adds_both_differences() {
        let same = metric_lines(&report(vec![run(10.0, 1.0, 0.0, Some(0.0))]));
        assert_eq!(value(&same, "quality_loss"), Some(QUALITY_FLOOR));
        let worse = metric_lines(&report(vec![run(10.0, 1.0, 2.0, Some(0.5))]));
        assert_eq!(value(&worse, "quality_loss"), Some(2.51));
    }

    #[test]
    fn readings_no_run_has_are_left_out() {
        let mut r = run(10.0, 1.0, 0.0, None);
        r.instructions_m_per_frame = None;
        r.quality = None;
        let lines = metric_lines(&report(vec![r]));
        assert_eq!(value(&lines, "instructions_m_per_frame"), None);
        assert_eq!(value(&lines, "quality_loss"), None);
        assert!(value(&lines, "cpu_ms_per_frame").is_some());
    }

    const LAVAPIPE: &str = "llvmpipe (LLVM 20.1.2, 128 bits) (Vulkan)";

    /// Intent: cloud results from a software GPU must not be mistaken for a real GPU's speed, so
    /// every output of a software-GPU run says so, and a hardware GPU's say nothing of it.
    #[test]
    fn software_gpu_runs_are_marked_in_the_tables_and_metrics() {
        let mut soft = run(330.0, 52.5, 0.0, Some(0.0));
        soft.variant = "candidate".into();
        soft.software_gpu = true;
        let mut r = report(vec![soft.clone()]);
        r.gpu_adapter = Some(LAVAPIPE.into());
        r.gpu_software = Some(true);
        let md = table(&r);
        assert!(md.starts_with(&format!("**Software GPU.** {LAVAPIPE} is a software renderer")), "{md}");
        assert_eq!(md.matches("| candidate (software GPU) |").count(), 3, "{md}");
        assert_eq!(value(&metric_lines(&r), "software_gpu"), Some(1.0));

        soft.software_gpu = false;
        let hard = report(vec![soft]);
        assert!(!table(&hard).contains("oftware GPU"));
        assert_eq!(value(&metric_lines(&hard), "software_gpu"), None);
    }

    /// Intent: the bench's peak memory is the most the process held, so it is the highest run's.
    #[test]
    fn bench_peak_memory_is_the_highest_run() {
        let runs = [2310.0, 2398.5, 2350.0]
            .map(|peak| RunResult { bench_peak_rss_mb: Some(peak), ..run(10.0, 1.0, 0.0, None) })
            .to_vec();
        assert_eq!(value(&metric_lines(&report(runs)), "bench_peak_rss_mb"), Some(2398.5));
    }

    /// Writes what callgrind's `--separate-threads=yes` left after the count of the shipped
    /// candidate over 12 frames on lavapipe (4-core arm64 VM, the push-loop change undone): an
    /// empty file without a thread number, and one per thread with its real total.
    fn callgrind_files(dir: &Path) {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(dir.join(CALLGRIND_OUT), "").unwrap();
        let totals = [
            (1, 638388255u64),
            (2, 0),
            (5, 0),
            (6, 16164887),
            (7, 37473),
            (8, 31907),
            (9, 33041),
            (10, 36060),
            (11, 5806279372),
            (12, 2669616595),
            (13, 2261041751),
            (14, 1976375114),
        ];
        for (thread, total) in totals {
            let text = format!(
                "version: 1\ncreator: callgrind-3.22.0\npart: 1\nthread: {thread}\npositions: line\nevents: Ir\n\n\
                 ob=(1) /usr/lib/aarch64-linux-gnu/libc.so.6\nfn=(1) memcpy\n0 {total}\n\ntotals: {total}\n"
            );
            std::fs::write(dir.join(format!("{CALLGRIND_OUT}-{thread:02}")), text).unwrap();
        }
    }

    /// Intent: on Linux the loop's metric counts the library's own work, the calling thread on the
    /// GPU backend, and a software GPU's threads are counted apart and marked as such.
    #[test]
    fn a_count_splits_the_calling_thread_from_the_software_gpu() {
        let dir = std::env::temp_dir().join(format!("callgrind-{}", std::process::id()));
        callgrind_files(&dir);
        let threads = thread_totals(&dir, CALLGRIND_OUT).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let mut variant = Variant { name: "candidate".into(), note: String::new(), config: Config::default() };

        let gpu = InstructionCount::new(&variant, 12, true, &threads);
        // 638388255 / 12 and the other threads' 12729616200 / 12, in millions.
        assert!((gpu.instructions_m_per_frame() - 53.199_021).abs() < 1e-6, "{gpu:?}");
        assert!((gpu.software_gpu_m_per_frame().unwrap() - 1_060.801_35).abs() < 1e-6, "{gpu:?}");
        let lines = count_metric_lines(std::slice::from_ref(&gpu));
        assert_eq!(value(&lines, "instructions_m_per_frame"), Some(53.20));
        assert_eq!(value(&lines, "software_gpu_instructions_m_per_frame"), Some(1060.80));
        assert!(count_table(&[gpu], Some(LAVAPIPE)).contains("| candidate (software GPU) | 12 | 53.20 | 1060.80 |"));

        let hardware = InstructionCount::new(&variant, 12, false, &threads);
        assert_eq!(hardware.software_gpu_m_per_frame(), None);
        assert!(!count_metric_lines(&[hardware]).contains("software_gpu"));

        // The CPU backend's blur runs on the rayon pool, so every thread is the library's.
        variant.config.backend = Backend::Cpu;
        let cpu = InstructionCount::new(&variant, 12, true, &threads);
        assert!((cpu.instructions_m_per_frame() - 1_114.000_371).abs() < 1e-6, "{cpu:?}");
        assert_eq!(cpu.software_gpu_m_per_frame(), None);
    }
}
