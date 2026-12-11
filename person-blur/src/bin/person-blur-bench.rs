//! Measurement harness: runs every variant over the same recorded clip, paced at the clip's
//! frame rate the way a live camera delivers frames, and writes one table.
//!
//!     person-blur-bench --clip assets/speaker-720p30.mp4 --variants variants.toml
//!         --out results [--power-sampler macmon] [--repeat N] [--idle-seconds S]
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
//! Beyond those, every run reports the instructions and cycles retired per timed frame and
//! the memory the process grew by after decoding (macOS `rusage_info_v6`), and, unless
//! `--no-quality` is given, how far its masks and sampled output frames are from a reference
//! run of the same clip at mask 256 with the model on every frame. `--metrics` prints the
//! median of each reading over the repeats as `METRIC name=value` lines, the format
//! pi-autoresearch's measure script expects, instead of the table.

use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use person_blur::config::{load_variants, Variant};
use person_blur::config::{Config, SegmentationConfig};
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
            "--snapshots" => a.snapshots = value()?.split(',').map(str::parse).collect::<Result<_, _>>()?,
            "--no-quality" => a.quality = false,
            "--metrics" => a.metrics = true,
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
    cpu_pct: f64,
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
    let idle_power = idle(args.idle_seconds, sampler);
    for f in frames.iter().take(args.warmup) {
        blur.process_resident(f)?;
    }
    let usage_warm = usage::read();
    let period = Duration::from_secs_f64(1.0 / fps);
    let mut times = Vec::with_capacity(frames.len());
    let mut readings = quality::MaskReadings::default();
    let mut snapshots = Vec::new();
    let (mut seg_ms, mut seg_n, mut gpu_ms, mut gpu_n) = (0.0, 0usize, 0.0, 0usize);
    let (mut upload_ms, mut mask_ms, mut render_ms) = (0.0, 0.0, 0.0);
    let cpu0 = cpu_seconds();
    let usage0 = usage::read();
    let start = Instant::now();
    for (i, f) in frames.iter().enumerate() {
        let deadline = start + period * i as u32;
        let now = Instant::now();
        if now < deadline {
            std::thread::sleep(deadline - now);
        }
        let t = Instant::now();
        let snapshot = args.snapshots.contains(&i);
        if snapshot {
            snapshots.push((i, blur.process(f)?));
        } else {
            blur.process_resident(f)?;
            times.push(t.elapsed().as_secs_f64() * 1000.0);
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
    let end_deadline = start + period * frames.len() as u32;
    let now = Instant::now();
    if now < end_deadline {
        std::thread::sleep(end_deadline - now);
    }
    let wall = start.elapsed().as_secs_f64();
    let cpu = cpu_seconds() - cpu0;
    let usage1 = usage::read();
    let energy = usage1.zip(usage0).map(|(b, a)| b.energy_j - a.energy_j);
    let end = Instant::now();
    let per_frame = |f: fn(&usage::Usage) -> u64| usage1.zip(usage0).map(|(b, a)| (f(&b) - f(&a)) as f64 / 1e6 / frames.len() as f64);
    let held_by_run = (snapshots.iter().map(|(_, f)| f.rgba.len()).sum::<usize>() + times.capacity() * 8) as f64;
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
        cpu_pct: cpu / wall * 100.0,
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
        instructions_m_per_frame: per_frame(|u| u.instructions),
        cycles_m_per_frame: per_frame(|u| u.cycles),
        mem_growth_mb: growth(usage_decoded, held_by_run + held_by_reference),
        mem_steady_growth_mb: growth(usage_warm, held_by_run),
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
        let mean = |f: &dyn Fn(&RunResult) -> Option<f64>| -> Option<f64> {
            let v: Vec<f64> = runs.iter().filter_map(|r| f(r)).collect();
            (!v.is_empty()).then(|| v.iter().sum::<f64>() / v.len() as f64)
        };
        let delta = |f: fn(&Power) -> f64| {
            mean(&|r| r.power.as_ref().zip(r.idle.as_ref()).map(|(p, i)| f(p) - f(i)))
        };
        main.push_str(&format!(
            "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |\n",
            name,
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
            name,
            fmt_opt(mean(&|r| r.instructions_m_per_frame), 1),
            fmt_opt(mean(&|r| r.cycles_m_per_frame), 1),
            fmt_opt(mean(&|r| r.mem_growth_mb), 1),
            fmt_opt(mean(&|r| r.mem_steady_growth_mb), 1),
            fmt_opt(mean(&|r| r.quality.map(|q| q.mask_diff_pct)), 2),
            fmt_opt(mean(&|r| r.quality.and_then(|q| q.output_diff_pct)), 2),
        ));
        stages.push_str(&format!(
            "| {} | {} | {} | {} | {} | {} | {} |\n",
            name,
            fmt_opt(mean(&|r| Some(r.upload_ms_mean)), 2),
            fmt_opt(mean(&|r| Some(r.segment_ms_mean)), 2),
            fmt_opt(mean(&|r| Some(r.segmented_frames as f64)), 0),
            fmt_opt(mean(&|r| Some(r.mask_ms_mean)), 2),
            fmt_opt(mean(&|r| Some(r.render_ms_mean)), 2),
            fmt_opt(mean(&|r| r.gpu_ms_mean), 2),
        ));
    }
    let idle: Vec<f64> = report.runs.iter().filter_map(|r| r.idle.as_ref().map(|p| p.chip_w)).collect();
    let mut md = main;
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
/// each reading, which assumes one variant. A reading that no run has is left out.
fn metric_lines(report: &Report) -> String {
    let med = |f: &dyn Fn(&RunResult) -> Option<f64>| median(report.runs.iter().filter_map(f).collect());
    let mask = med(&|r| r.quality.map(|q| q.mask_diff_pct));
    let output = med(&|r| r.quality.and_then(|q| q.output_diff_pct));
    let rows: Vec<(&str, Option<f64>, usize)> = vec![
        ("instructions_m_per_frame", med(&|r| r.instructions_m_per_frame), 2),
        ("cycles_m_per_frame", med(&|r| r.cycles_m_per_frame), 2),
        ("cpu_ms_per_frame", med(&|r| Some(r.cpu_pct / 100.0 * 1000.0 / report.fps)), 3),
        ("cpu_mw", med(&|r| r.cpu_w.map(|w| w * 1000.0)), 1),
        ("frame_p50_ms", med(&|r| Some(r.frame_p50_ms)), 2),
        ("frame_p99_ms", med(&|r| Some(r.frame_p99_ms)), 2),
        ("segment_ms", med(&|r| Some(r.segment_ms_mean)), 3),
        ("gpu_ms", med(&|r| r.gpu_ms_mean), 3),
        ("mask_flicker_pct", med(&|r| Some(r.mask_flicker_pct)), 2),
        ("mem_growth_mb", med(&|r| r.mem_growth_mb), 1),
        ("mem_steady_growth_mb", med(&|r| r.mem_steady_growth_mb), 1),
        ("quality_mask_diff_pct", mask, 3),
        ("quality_output_diff_pct", output, 3),
        ("quality_loss", mask.map(|m| m + output.unwrap_or(0.0) + QUALITY_FLOOR), 3),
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

fn main() -> Result<()> {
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
    eprintln!("decoding {} into memory", args.clip.display());
    let decoder = Decoder::open(&args.clip)?;
    let info = decoder.info;
    let frames = decoder.read_all(args.frames)?;
    eprintln!("{} frames of {}x{} at {:.2} fps", frames.len(), info.width, info.height, info.fps);

    let sampler = args.sampler.as_deref().map(Sampler::start).transpose()?;
    let gpu_adapter = person_blur::gpu::GpuContext::new()
        .ok()
        .map(|g| format!("{} ({:?})", g.adapter.name, g.adapter.backend));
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
                "{:>14} rep {}: cpu {:5.1}%  {} W  p50 {:6.2} ms  p99 {:6.2} ms  seg {:5.2} ms  gpu {} ms  chip {} W over idle {} W  flicker {:.2}%",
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
                r.mask_flicker_pct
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

    fn run(cpu_pct: f64, instr: f64, mask: f64, output: Option<f64>) -> RunResult {
        RunResult {
            cpu_pct,
            instructions_m_per_frame: Some(instr),
            quality: Some(Quality { mask_diff_pct: mask, output_diff_pct: output }),
            ..Default::default()
        }
    }

    fn report(runs: Vec<RunResult>) -> Report {
        Report { clip: "c".into(), width: 1280, height: 720, fps: 30.0, frames: 600, gpu_adapter: None, runs }
    }

    fn value(lines: &str, name: &str) -> Option<f64> {
        lines.lines().find_map(|l| l.strip_prefix(&format!("METRIC {name}="))?.parse().ok())
    }

    /// Intent: pi-autoresearch reads the median of the repeats, so one outlier run must not move it.
    #[test]
    fn metrics_are_the_median_over_the_repeats() {
        let r = report(vec![run(20.0, 100.0, 1.0, None), run(24.0, 90.0, 1.0, None), run(80.0, 95.0, 1.0, None)]);
        let lines = metric_lines(&r);
        assert_eq!(value(&lines, "instructions_m_per_frame"), Some(95.0));
        // 24% of one core over a 30 fps frame is 8 ms.
        assert_eq!(value(&lines, "cpu_ms_per_frame"), Some(8.0));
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
}
