//! The tuning kit's readings, end to end: the bench on the real model and clip prints the
//! METRIC lines pi-autoresearch reads. Needs a GPU, or Mesa's software one, and the Linux count
//! needs valgrind, so they are ignored by default:
//! `cargo test --release --test bench_metrics -- --include-ignored`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

/// A path in the temporary folder that no other bench run of this process uses: the tests run in
/// parallel, and one removing its output must not remove another's.
fn scratch(name: &str) -> PathBuf {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("{name}-{}-{n}", std::process::id()))
}

fn metrics(variants: &Path) -> HashMap<String, f64> {
    bench(variants, &["--frames", "90", "--warmup", "10", "--repeat", "1", "--idle-seconds", "0", "--snapshots", "40,70"])
}

fn bench(variants: &Path, args: &[&str]) -> HashMap<String, f64> {
    let out = scratch("bench-metrics");
    let run = Command::new(env!("CARGO_BIN_EXE_person-blur-bench"))
        .args(["--clip", "assets/speaker-720p30.mp4", "--metrics"])
        .args(args)
        .arg("--out")
        .arg(&out)
        .arg("--variants")
        .arg(variants)
        .output()
        .expect("the bench starts");
    let _ = std::fs::remove_dir_all(&out);
    assert!(run.status.success(), "bench failed: {}", String::from_utf8_lossy(&run.stderr));
    String::from_utf8(run.stdout)
        .unwrap()
        .lines()
        .filter_map(|l| {
            let (name, value) = l.strip_prefix("METRIC ")?.split_once('=')?;
            Some((name.to_owned(), value.parse().ok()?))
        })
        .collect()
}

/// Intent: a candidate equal to the reference reads at the quality floor, and cutting the mask
/// size and the model cadence reads as quality lost and instructions saved.
#[test]
#[ignore = "needs a GPU or Mesa's software one"]
fn the_shipped_candidate_reads_no_quality_loss_and_a_cheaper_one_reads_some() {
    let shipped = metrics(Path::new("tuning/candidate.toml"));
    assert!(shipped["quality_mask_diff_pct"] <= 0.001, "{shipped:?}");
    assert!(shipped["quality_output_diff_pct"] <= 0.001, "{shipped:?}");
    assert!((shipped["quality_loss"] - 0.01).abs() < 0.002, "{shipped:?}");
    for name in ["cpu_ms_per_frame", "frame_p99_ms", "segment_ms", "gpu_ms", "mask_flicker_pct"] {
        assert!(shipped.contains_key(name), "{name} missing from {shipped:?}");
    }
    for name in ["mem_growth_mb", "mem_steady_growth_mb", "bench_peak_rss_mb"] {
        assert!(shipped.contains_key(name), "{name} missing from {shipped:?}");
    }
    #[cfg(target_os = "macos")]
    for name in ["instructions_m_per_frame", "cycles_m_per_frame"] {
        assert!(shipped.contains_key(name), "{name} missing from {shipped:?}");
    }
    // Readings from a software GPU are marked, and only those.
    let software = person_blur::gpu::GpuContext::new().expect("a GPU adapter").is_software();
    assert_eq!(shipped.get("software_gpu").copied(), software.then_some(1.0), "{shipped:?}");

    let path = cheaper_candidate();
    let low = metrics(&path);
    let _ = std::fs::remove_file(&path);

    assert!(low["quality_mask_diff_pct"] > 5.0, "{low:?}");
    assert!(low["quality_loss"] > shipped["quality_loss"] + 5.0, "{low:?}");
    #[cfg(target_os = "macos")]
    assert!(low["instructions_m_per_frame"] < shipped["instructions_m_per_frame"] * 0.7, "{low:?} vs {shipped:?}");
}

/// The shipped candidate with a smaller model input and the model on every other frame.
fn cheaper_candidate() -> PathBuf {
    let text = std::fs::read_to_string("tuning/candidate.toml").unwrap();
    let cheap = text.replace("long_side = 256", "long_side = 128").replace("every_n_frames = 1", "every_n_frames = 2");
    assert_ne!(cheap, text, "tuning/candidate.toml no longer has the levers this test lowers");
    let path = scratch("cheap").with_extension("toml");
    std::fs::write(&path, cheap).unwrap();
    path
}

/// Intent: without a hardware instruction counter, as in a cloud VM, the loop can still prove a
/// change is faster: two counts under callgrind of the same code differ by far less than the 0.5%
/// the loop keeps a change on (`KEEP_RATIO` in `scripts/autoresearch-bench.sh`), and less work
/// reads less.
#[cfg(target_os = "linux")]
#[test]
#[ignore = "needs valgrind and a GPU or Mesa's software one; about a minute"]
fn the_count_under_callgrind_repeats_within_the_keep_margin_and_falls_with_the_work() {
    let args = ["--count-instructions", "--frames", "6", "--warmup", "2"];
    let first = bench(Path::new("tuning/candidate.toml"), &args);
    let second = bench(Path::new("tuning/candidate.toml"), &args);
    let (a, b) = (first["instructions_m_per_frame"], second["instructions_m_per_frame"]);
    // A tenth of the keep margin. glibc's allocator on the calling thread shares its heap with
    // the software GPU's threads, so the count moves by up to about a hundredth of a percent.
    assert!((a - b).abs() <= a * 0.0005, "{first:?} vs {second:?}");
    let cheap = cheaper_candidate();
    let low = bench(&cheap, &args);
    let _ = std::fs::remove_file(&cheap);
    assert!(low["instructions_m_per_frame"] < first["instructions_m_per_frame"] * 0.7, "{low:?} vs {first:?}");
    let software = person_blur::gpu::GpuContext::new().expect("a GPU adapter").is_software();
    assert_eq!(first.contains_key("software_gpu_instructions_m_per_frame"), software, "{first:?}");
}
