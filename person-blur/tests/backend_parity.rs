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
use person_blur::{Backend, BackgroundMode, Blur, Config, DebugView, Frame};

/// Largest per-channel difference allowed between the backends, in 8-bit levels.
const MAX_DIFF: u8 = 2;
/// Mean per-channel difference allowed, in 8-bit levels.
const MEAN_DIFF: f64 = 0.1;

fn run(config: &Config, frames: usize) -> Frame {
    let mut blur = Blur::with_segmenter(config.clone(), Box::new(EllipseSegmenter)).expect("backend starts");
    if config.background.mode == BackgroundMode::Image {
        blur.set_background_image(picture());
    }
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
    // The card is not left untouched: the background really was blurred (or replaced) on
    // both backends.
    let card = test_card();
    let changed = card.rgba.iter().zip(&cpu.rgba).filter(|(a, b)| a.abs_diff(**b) > 8).count();
    assert!(changed > card.rgba.len() / 10, "{name}: blur changed only {changed} values");
}

/// A 500x500 picture of diagonal bands, square so that it is cropped to cover the card.
fn picture() -> Frame {
    let mut rgba = Vec::new();
    for y in 0..500u32 {
        for x in 0..500u32 {
            let band = ((x + y) / 25 % 3) as usize;
            let mut px = [30u8, 60, 90, 255];
            px[band] = 230;
            rgba.extend_from_slice(&px);
        }
    }
    Frame::new(500, 500, rgba).unwrap()
}

fn with_background(mode: BackgroundMode) -> Config {
    let mut c = Config::default();
    c.background.mode = mode;
    c.background.color = [40, 90, 200];
    c
}

#[test]
fn gpu_matches_cpu_on_a_colour_background() {
    compare("colour", with_background(BackgroundMode::Color));
}

#[test]
fn gpu_matches_cpu_on_a_picture_background() {
    compare("picture", with_background(BackgroundMode::Image));
}

#[test]
fn gpu_matches_cpu_with_a_transparent_background() {
    compare("transparent", with_background(BackgroundMode::Transparent));
}

#[test]
fn gpu_matches_cpu_on_a_colour_background_without_edge_softening_in_the_overlay() {
    let mut c = with_background(BackgroundMode::Color);
    c.edge.softening = false;
    c.debug = DebugView::Overlay;
    compare("colour-nosoft-overlay", c);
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
