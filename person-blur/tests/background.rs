//! The background replacement modes end to end: the picture from a config path, the picture
//! from a program, frame-size changes, and a video file that keeps the alpha of the
//! transparent mode. CPU backend, so no GPU is needed; ffmpeg reads and writes the files.

mod common;

use common::{test_card, EllipseSegmenter};
use std::path::Path;
use std::process::Command;

use person_blur::video::{self, Encoder};
use person_blur::{Backend, BackgroundMode, Blur, Config, Frame};

fn config(mode: BackgroundMode) -> Config {
    let mut c = Config { backend: Backend::Cpu, ..Config::default() };
    c.background.mode = mode;
    c
}

fn blur(config: Config) -> Blur {
    Blur::with_segmenter(config, Box::new(EllipseSegmenter)).expect("backend starts")
}

fn flat(w: u32, h: u32, px: [u8; 4]) -> Frame {
    Frame::new(w, h, px.repeat((w * h) as usize)).unwrap()
}

#[test]
fn image_mode_without_a_picture_says_what_is_missing() {
    let err = blur(config(BackgroundMode::Image)).process(&test_card()).unwrap_err();
    assert!(err.to_string().contains("background.image"), "{err}");
}

#[test]
fn a_picture_from_the_program_fills_the_background_at_any_frame_size() {
    let mut b = blur(config(BackgroundMode::Image));
    b.set_background_image(flat(64, 64, [12, 34, 56, 255]));
    let out = b.process(&test_card()).unwrap();
    // The ellipse mask leaves the top-left corner as background.
    assert_eq!(out.pixel(2, 2), [12, 34, 56, 255]);
    // A different frame size gets the picture fitted again.
    let small = Frame::new(160, 90, test_card().rgba[..160 * 90 * 4].to_vec()).unwrap();
    let out = b.process(&small).unwrap();
    assert_eq!((out.width, out.height), (160, 90));
    assert_eq!(out.pixel(1, 1), [12, 34, 56, 255]);
}

#[test]
fn a_picture_named_in_the_config_is_read_from_disk() {
    let dir = std::env::temp_dir().join(format!("person-blur-bg-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("picture.png");
    video::write_png(&path, &flat(40, 30, [200, 10, 90, 255])).unwrap();
    let mut c = config(BackgroundMode::Image);
    c.background.image = Some(path);
    let out = blur(c).process(&test_card()).unwrap();
    assert_eq!(out.pixel(2, 2), [200, 10, 90, 255]);
    let mut c = config(BackgroundMode::Image);
    c.background.image = Some(dir.join("missing.png"));
    assert!(Blur::with_segmenter(c, Box::new(EllipseSegmenter)).is_err());
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The first frame of a video as RGBA. VP9 goes through libvpx, because ffmpeg's own VP9
/// decoder drops the alpha plane.
fn first_frame_rgba(path: &Path) -> Vec<u8> {
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-v", "error"]);
    if path.extension().is_some_and(|e| e == "webm") {
        cmd.args(["-c:v", "libvpx-vp9"]);
    }
    let out = cmd.arg("-i").arg(path).args(["-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgba", "-"]).output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    out.stdout
}

#[test]
fn the_transparent_mode_survives_a_video_with_alpha() {
    let out = blur(config(BackgroundMode::Transparent)).process(&test_card()).unwrap();
    let alpha: Vec<u8> = out.rgba.iter().skip(3).step_by(4).copied().collect();
    assert_eq!(alpha.iter().min(), Some(&0));
    assert_eq!(alpha.iter().max(), Some(&255));
    let dir = std::env::temp_dir().join(format!("person-blur-alpha-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for name in ["out.mov", "out.webm"] {
        let path = dir.join(name);
        let mut enc = Encoder::create_with_alpha(&path, out.width, out.height, 30.0).unwrap();
        enc.write(&out).unwrap();
        enc.write(&out).unwrap();
        enc.finish().unwrap();
        let back = first_frame_rgba(&path);
        let worst = back.iter().skip(3).step_by(4).zip(&alpha).map(|(a, b)| a.abs_diff(*b)).max().unwrap();
        // ProRes 4444 keeps alpha almost exactly; VP9's alpha plane is lossy.
        let limit = if name.ends_with("mov") { 2 } else { 24 };
        assert!(worst <= limit, "{name}: alpha off by {worst}");
    }
    assert!(Encoder::create_with_alpha(&dir.join("out.mp4"), 8, 8, 30.0).is_err());
    std::fs::remove_dir_all(&dir).unwrap();
}
