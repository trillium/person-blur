//! The Core ML runtime against tract, on the recorded clip, and how `runtime = "auto"` (the
//! default) chooses between them. The comparisons run only on macOS builds with the `coreml`
//! feature (the default there); elsewhere the tests check that `auto` means tract and an
//! explicit `coreml` is refused.
//!
//! Core ML runs the model in float16 where tract runs float32, so the masks are compared within
//! a tolerance rather than bit for bit. A float16 simulation of the converted graph
//! (scripts/coreml/convert.py's ops, every value rounded to float16) gave, on frames 0, 300 and
//! 599 at 256x144: largest difference 0.028, mean 0.00005, and 0.008% of pixels on the other
//! side of 0.5. The limits leave room for the rounding of Core ML's own engines:
//! - largest absolute difference at most 0.3,
//! - mean absolute difference at most 0.002,
//! - at most 0.5% of pixels on the other side of 0.5.
//!
//! The largest difference is one pixel on the mask's edge, and Core ML moves it without any change
//! here: in a sandbox that hides its cache of compiled models (~/Library/Caches) it runs the same
//! model with other rounding, up to 0.22 away on one pixel. Over the clip's 600 frames on an M1
//! Ultra, on the CPU and the Neural Engine, with and without that cache, it stays within 0.241 of
//! tract. A wrong mask is further off: red and blue swapped in the input read at least 0.57, a mask
//! one pixel to the side at least 0.97.

use std::path::{Path, PathBuf};

use person_blur::config::Runtime;
use person_blur::{segment, Config};

fn asset(name: &str) -> PathBuf {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("assets").join(name);
    assert!(p.exists(), "{} is missing from the checkout", p.display());
    p
}

fn coreml_config() -> Config {
    let mut config = Config {
        model_path: asset("selfie_segmentation_landscape.onnx"),
        coreml_model_path: asset("selfie_segmentation_landscape_256x144.mlpackage"),
        ..Config::default()
    };
    config.segmentation.runtime = Runtime::Coreml;
    config
}

#[cfg(not(all(feature = "coreml", target_os = "macos")))]
#[test]
fn runtime_choice_refuses_coreml_without_it() {
    let err = segment::open(&coreml_config()).err().expect("Core ML must be refused here");
    assert!(err.to_string().contains("coreml"), "{err}");
    let mut tract = coreml_config();
    tract.segmentation.runtime = Runtime::Tract;
    segment::open(&tract).unwrap();
}

#[cfg(not(all(feature = "coreml", target_os = "macos")))]
#[test]
fn auto_is_tract_without_core_ml() {
    let mut auto = coreml_config();
    auto.segmentation.runtime = Runtime::Auto;
    assert_eq!(Config::default().segmentation.runtime, Runtime::Auto);
    assert_eq!(segment::open(&auto).unwrap().runtime(256, 144), "tract");
}

#[cfg(all(feature = "coreml", target_os = "macos"))]
mod mac {
    use super::*;
    use person_blur::config::ComputeUnits;
    use person_blur::segment::{downscale_planar, segmentation_size};
    use person_blur::video::Decoder;
    use person_blur::{Mask, Segmenter, SelfieSegmenter};

    struct Diff {
        max: f32,
        mean: f32,
        flipped: f32,
    }

    fn diff(a: &Mask, b: &Mask) -> Diff {
        assert_eq!((a.width, a.height), (b.width, b.height));
        let n = a.data.len() as f32;
        let mut max = 0f32;
        let mut sum = 0f32;
        let mut flipped = 0usize;
        for (x, y) in a.data.iter().zip(&b.data) {
            let d = (x - y).abs();
            max = max.max(d);
            sum += d;
            flipped += ((*x > 0.5) != (*y > 0.5)) as usize;
        }
        Diff { max, mean: sum / n, flipped: flipped as f32 / n }
    }

    fn frames() -> Vec<(usize, person_blur::Frame)> {
        let mut decoder = Decoder::open(&asset("speaker-720p30.mp4")).unwrap();
        let mut out = Vec::new();
        let mut i = 0;
        while let Some(frame) = decoder.next_frame().unwrap() {
            if [0, 300, 599].contains(&i) {
                out.push((i, frame));
            }
            i += 1;
        }
        assert_eq!(out.len(), 3, "the clip has {i} frames");
        out
    }

    fn check(units: ComputeUnits) {
        let mut config = coreml_config();
        config.segmentation.compute_units = units;
        let mut coreml = segment::open(&config).unwrap();
        let mut tract = SelfieSegmenter::load(&config.model_path).unwrap();
        for (i, frame) in frames() {
            let (w, h) = segmentation_size(frame.width, frame.height, 256);
            let rgb = downscale_planar(&frame, w, h);
            let want = tract.segment(&rgb, w, h).unwrap();
            let got = coreml.segment(&rgb, w, h).unwrap();
            let d = diff(&got, &want);
            eprintln!("{units:?} frame {i}: max {:.4}, mean {:.5}, flipped {:.3}%", d.max, d.mean, d.flipped * 100.0);
            assert!(d.max <= 0.3, "{units:?} frame {i}: largest difference {}", d.max);
            assert!(d.mean <= 0.002, "{units:?} frame {i}: mean difference {}", d.mean);
            assert!(d.flipped <= 0.005, "{units:?} frame {i}: {} of pixels flipped", d.flipped);
            // In this shot the speaker's face sits at about (0.62, 0.35) and the upper left is wall.
            assert!(got.sample(0.62, 0.35) > 0.9 && got.sample(0.15, 0.2) < 0.1);
            // The in-place path, as the GPU backend calls it, gives the same mask.
            let filled = coreml
                .segment_filled(w, h, &mut |dst| {
                    dst.copy_from_slice(&rgb);
                    Ok(())
                })
                .unwrap();
            assert_eq!(filled.data, got.data, "{units:?} frame {i}: segment_filled differs from segment");
        }
    }

    #[test]
    fn coreml_matches_tract_on_the_neural_engine() {
        check(ComputeUnits::CpuAndNeuralEngine);
    }

    #[test]
    fn coreml_matches_tract_on_the_cpu() {
        check(ComputeUnits::CpuOnly);
    }

    #[test]
    fn auto_picks_core_ml_where_it_fits() {
        let mut config = coreml_config();
        config.segmentation.runtime = Runtime::Auto;
        assert_eq!(Config::default().segmentation.runtime, Runtime::Auto);
        let model = segment::open(&config).unwrap();
        assert_eq!(model.runtime(256, 144), "coreml");
        assert_eq!(model.runtime(192, 112), "tract");
    }

    #[test]
    fn auto_falls_back_to_tract_when_core_ml_will_not_load() {
        let mut config = coreml_config();
        config.segmentation.runtime = Runtime::Auto;
        config.coreml_model_path = PathBuf::from("/nonexistent/model.mlpackage");
        let mut model = segment::open(&config).unwrap();
        assert_eq!(model.runtime(256, 144), "tract");
        let mut tract = SelfieSegmenter::load(&config.model_path).unwrap();
        let (_, frame) = frames().remove(0);
        let rgb = downscale_planar(&frame, 256, 144);
        assert_eq!(model.segment(&rgb, 256, 144).unwrap().data, tract.segment(&rgb, 256, 144).unwrap().data);
        // The explicit setting refuses instead.
        config.segmentation.runtime = Runtime::Coreml;
        assert!(segment::open(&config).is_err());
    }

    #[test]
    fn other_sizes_fall_back_to_tract_exactly() {
        let config = coreml_config();
        let mut coreml = segment::open(&config).unwrap();
        let mut tract = SelfieSegmenter::load(&config.model_path).unwrap();
        let (_, frame) = frames().remove(0);
        let (w, h) = segmentation_size(frame.width, frame.height, 192);
        let rgb = downscale_planar(&frame, w, h);
        assert_eq!(coreml.segment(&rgb, w, h).unwrap().data, tract.segment(&rgb, w, h).unwrap().data);
    }
}
