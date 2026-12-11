//! The tuning kit's readings, end to end: the bench on the real model and clip prints the
//! METRIC lines pi-autoresearch reads. Needs `assets/` and a GPU, so it is ignored by default:
//! `cargo test --release --test bench_metrics -- --include-ignored`.

use std::collections::HashMap;
use std::path::Path;
use std::process::Command;

fn metrics(variants: &Path) -> HashMap<String, f64> {
    let out = std::env::temp_dir().join(format!("bench-metrics-{}", std::process::id()));
    let run = Command::new(env!("CARGO_BIN_EXE_person-blur-bench"))
        .args(["--clip", "assets/speaker-720p30.mp4", "--frames", "90", "--warmup", "10"])
        .args(["--repeat", "1", "--idle-seconds", "0", "--snapshots", "40,70", "--metrics", "--out"])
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
#[ignore = "needs assets/ and a GPU"]
fn the_shipped_candidate_reads_no_quality_loss_and_a_cheaper_one_reads_some() {
    let shipped = metrics(Path::new("tuning/candidate.toml"));
    assert!(shipped["quality_mask_diff_pct"] <= 0.001, "{shipped:?}");
    assert!(shipped["quality_output_diff_pct"] <= 0.001, "{shipped:?}");
    assert!((shipped["quality_loss"] - 0.01).abs() < 0.002, "{shipped:?}");
    for name in ["cpu_ms_per_frame", "frame_p99_ms", "segment_ms", "gpu_ms", "mask_flicker_pct"] {
        assert!(shipped.contains_key(name), "{name} missing from {shipped:?}");
    }
    #[cfg(target_os = "macos")]
    for name in ["instructions_m_per_frame", "cycles_m_per_frame", "mem_growth_mb", "mem_steady_growth_mb"] {
        assert!(shipped.contains_key(name), "{name} missing from {shipped:?}");
    }

    let text = std::fs::read_to_string("tuning/candidate.toml").unwrap();
    let cheap = text.replace("long_side = 256", "long_side = 128").replace("every_n_frames = 1", "every_n_frames = 2");
    assert_ne!(cheap, text, "tuning/candidate.toml no longer has the levers this test lowers");
    let path = std::env::temp_dir().join(format!("cheap-{}.toml", std::process::id()));
    std::fs::write(&path, cheap).unwrap();
    let low = metrics(&path);
    let _ = std::fs::remove_file(&path);

    assert!(low["quality_mask_diff_pct"] > 5.0, "{low:?}");
    assert!(low["quality_loss"] > shipped["quality_loss"] + 5.0, "{low:?}");
    #[cfg(target_os = "macos")]
    assert!(low["instructions_m_per_frame"] < shipped["instructions_m_per_frame"] * 0.7, "{low:?} vs {shipped:?}");
}
