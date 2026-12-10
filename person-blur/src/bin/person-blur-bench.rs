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

use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use person_blur::config::{load_variants, Variant};
use person_blur::video::{self, Decoder};
use person_blur::{Blur, Frame, Mask};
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

/// CPU energy the kernel attributes to this process, in joules, from `proc_pid_rusage`.
/// Unlike system power it leaves out other programs, and the sampler, which is a child.
#[cfg(target_os = "macos")]
fn cpu_energy_j() -> Option<f64> {
    /// `struct rusage_info_v6` from the macOS SDK's <sys/resource.h>; the libc crate's
    /// newest is v4, which has no energy counter that is filled on Apple silicon.
    #[repr(C)]
    struct RusageInfoV6 {
        uuid: [u8; 16],
        /// `ri_user_time` through `ri_pcycles`.
        before: [u64; 40],
        energy_nj: u64,
        /// `ri_penergy_nj` through `ri_reserved[9]`.
        after: [u64; 15],
    }
    const _: () = assert!(std::mem::size_of::<RusageInfoV6>() == 464);
    const RUSAGE_INFO_V6: libc::c_int = 6;
    let mut info: RusageInfoV6 = unsafe { std::mem::zeroed() };
    // SAFETY: the kernel writes at most size_of::<RusageInfoV6>() bytes for flavor 6.
    let rc = unsafe { libc::proc_pid_rusage(libc::getpid(), RUSAGE_INFO_V6, (&mut info as *mut RusageInfoV6).cast()) };
    (rc == 0).then(|| info.energy_nj as f64 / 1e9)
}

#[cfg(not(target_os = "macos"))]
fn cpu_energy_j() -> Option<f64> {
    None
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

#[derive(Clone, Debug, Serialize)]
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
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

/// Mean frame-to-frame change of the mask in the outline band, as a percentage of the
/// full 0..1 range, measured on a common 256x144 grid so every mask size is compared alike.
/// The speaker's own motion contributes too, equally for every variant on the same clip.
fn mask_flicker(masks: &[Mask]) -> f64 {
    let (gw, gh) = (256usize, 144usize);
    let grid = |m: &Mask| -> Vec<f32> {
        let mut out = Vec::with_capacity(gw * gh);
        for y in 0..gh {
            for x in 0..gw {
                out.push(m.sample((x as f32 + 0.5) / gw as f32, (y as f32 + 0.5) / gh as f32));
            }
        }
        out
    };
    let mut total = 0.0;
    let mut count = 0;
    let mut prev = grid(&masks[0]);
    for m in &masks[1..] {
        let cur = grid(m);
        let (mut sum, mut n) = (0.0f64, 0usize);
        for (a, b) in prev.iter().zip(&cur) {
            let band = (0.1..=0.9).contains(a) || (0.1..=0.9).contains(b);
            if band {
                sum += (a - b).abs() as f64;
                n += 1;
            }
        }
        if n > 0 {
            total += sum / n as f64;
            count += 1;
        }
        prev = cur;
    }
    if count == 0 {
        0.0
    } else {
        total / count as f64 * 100.0
    }
}

fn run_variant(
    variant: &Variant,
    repeat: usize,
    frames: &[Frame],
    fps: f64,
    args: &Args,
    sampler: Option<&Sampler>,
) -> Result<RunResult> {
    let mut blur = Blur::new(variant.config.clone()).with_context(|| format!("variant {}", variant.name))?;
    let idle_power = idle(args.idle_seconds, sampler);
    for f in frames.iter().take(args.warmup) {
        blur.process_resident(f)?;
    }
    let period = Duration::from_secs_f64(1.0 / fps);
    let mut times = Vec::with_capacity(frames.len());
    let mut masks = Vec::with_capacity(frames.len());
    let mut snapshots = Vec::new();
    let (mut seg_ms, mut seg_n, mut gpu_ms, mut gpu_n) = (0.0, 0usize, 0.0, 0usize);
    let (mut upload_ms, mut mask_ms, mut render_ms) = (0.0, 0.0, 0.0);
    let cpu0 = cpu_seconds();
    let energy0 = cpu_energy_j();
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
        masks.push(blur.current_mask().expect("a frame was processed").clone());
    }
    let end_deadline = start + period * frames.len() as u32;
    let now = Instant::now();
    if now < end_deadline {
        std::thread::sleep(end_deadline - now);
    }
    let wall = start.elapsed().as_secs_f64();
    let cpu = cpu_seconds() - cpu0;
    let energy = cpu_energy_j().zip(energy0).map(|(b, a)| b - a);
    let end = Instant::now();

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
        mask_flicker_pct: mask_flicker(&masks),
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
    md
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
    let mut runs = Vec::new();
    for rep in 0..args.repeat {
        for v in &variants {
            let r = run_variant(v, rep, &frames, info.fps, &args, sampler.as_ref())?;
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
    println!("{md}");
    Ok(())
}
