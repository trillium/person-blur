//! Source: the build request asks for a wgpu backend with a CPU fallback that produces the
//! same result within a stated tolerance. The tolerance is stated in `MAX_DIFF` and
//! `MEAN_DIFF` below and in the README.
//!
//! The GPU reads the mask through a 16-bit float texture and hardware bilinear filtering and
//! keeps the blur sums in 16-bit floats; the CPU uses 32-bit floats throughout. Those
//! precision differences are what the tolerance covers.

mod common;

use common::{test_card, EllipseSegmenter};
use person_blur::config::{BlurScale, Kernel};
use person_blur::{Backend, Blur, Config, DebugView, Frame};

/// Largest per-channel difference allowed between the backends, in 8-bit levels.
const MAX_DIFF: u8 = 2;
/// Mean per-channel difference allowed, in 8-bit levels.
const MEAN_DIFF: f64 = 0.1;

fn run(config: &Config, frames: usize) -> Frame {
    let mut blur = Blur::with_segmenter(config.clone(), Box::new(EllipseSegmenter)).expect("backend starts");
    let card = test_card();
    let mut out = None;
    for _ in 0..frames {
        out = Some(blur.process(&card).expect("frame processes"));
    }
    out.unwrap()
}

fn compare(name: &str, mut config: Config) {
    config.backend = Backend::Cpu;
    let cpu = run(&config, 2);
    config.backend = Backend::Gpu;
    let gpu = run(&config, 2);
    let diffs: Vec<u8> = cpu.rgba.iter().zip(&gpu.rgba).map(|(a, b)| a.abs_diff(*b)).collect();
    let max = *diffs.iter().max().unwrap();
    let mean = diffs.iter().map(|&d| d as f64).sum::<f64>() / diffs.len() as f64;
    eprintln!("{name}: max {max}, mean {mean:.4}");
    assert!(max <= MAX_DIFF, "{name}: max difference {max} > {MAX_DIFF}");
    assert!(mean <= MEAN_DIFF, "{name}: mean difference {mean:.4} > {MEAN_DIFF}");
    // The card is not left untouched: the background really was blurred on both backends.
    let card = test_card();
    let changed = card.rgba.iter().zip(&cpu.rgba).filter(|(a, b)| a.abs_diff(**b) > 8).count();
    assert!(changed > card.rgba.len() / 10, "{name}: blur changed only {changed} values");
}

#[test]
fn gpu_matches_cpu_on_the_default_config() {
    compare("default", Config::default());
}

#[test]
fn gpu_matches_cpu_at_full_resolution_with_a_box_kernel_and_two_passes() {
    let mut c = Config::default();
    c.blur.scale = BlurScale::Full;
    c.blur.kernel = Kernel::Box;
    c.blur.radius = 6;
    c.blur.passes = 2;
    compare("full-box-2pass", c);
}

#[test]
fn gpu_matches_cpu_at_quarter_resolution_without_edge_softening() {
    let mut c = Config::default();
    c.blur.scale = BlurScale::Quarter;
    c.edge.softening = false;
    c.segmentation.long_side = 128;
    compare("quarter-nosoft", c);
}

#[test]
fn gpu_matches_cpu_in_the_debug_overlay() {
    compare("overlay", Config { debug: DebugView::Overlay, ..Config::default() });
}
