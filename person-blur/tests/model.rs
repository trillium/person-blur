//! Source: the build request's segmentation lever, model input and mask at 128, 192 and 256
//! on the long side, run on the recorded clip. Needs `scripts/fetch-assets.sh` first, so the
//! tests are ignored by default: `cargo test --release -- --include-ignored`.

use std::path::{Path, PathBuf};

use person_blur::segment::{downscale_planar, segmentation_size};
use person_blur::video::Decoder;
use person_blur::{Segmenter, SelfieSegmenter};

fn asset(name: &str) -> PathBuf {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("assets").join(name);
    assert!(p.exists(), "{} is missing; run scripts/fetch-assets.sh", p.display());
    p
}

#[test]
#[ignore = "needs assets from scripts/fetch-assets.sh"]
fn the_model_finds_the_speaker_at_every_mask_size() {
    let frame = Decoder::open(&asset("speaker-720p30.mp4")).unwrap().next_frame().unwrap().unwrap();
    let mut model = SelfieSegmenter::load(&asset("selfie_segmentation_landscape.onnx")).unwrap();
    for long_side in [256, 192, 128] {
        let (w, h) = segmentation_size(frame.width, frame.height, long_side);
        let mask = model.segment(&downscale_planar(&frame, w, h), w, h).unwrap();
        assert_eq!((mask.width, mask.height), (w, h));
        // In this shot the speaker's face sits at about (0.62, 0.35) of the frame and the
        // upper-left quarter is wall.
        let face = mask.sample(0.62, 0.35);
        let wall = mask.sample(0.15, 0.2);
        assert!(face > 0.9, "mask {long_side}: face {face}");
        assert!(wall < 0.1, "mask {long_side}: wall {wall}");
        let person_share = mask.data.iter().filter(|&&v| v > 0.5).count() as f32 / mask.data.len() as f32;
        assert!((0.2..0.5).contains(&person_share), "mask {long_side}: person covers {person_share}");
    }
}
