//! Inputs shared by the GPU tests.

use anyhow::Result;
use person_blur::{Frame, Mask, Segmenter};

/// Returns an elliptical person mask with a soft rim at whatever size is asked for,
/// ignoring the image, so every backend and input path sees the same mask.
pub struct EllipseSegmenter;

impl Segmenter for EllipseSegmenter {
    fn segment(&mut self, _rgb: &[f32], width: usize, height: usize) -> Result<Mask> {
        let mut data = Vec::with_capacity(width * height);
        for y in 0..height {
            for x in 0..width {
                let dx = (x as f32 + 0.5) / width as f32 - 0.55;
                let dy = (y as f32 + 0.5) / height as f32 - 0.6;
                let r = ((dx / 0.22).powi(2) + (dy / 0.45).powi(2)).sqrt();
                data.push(((1.15 - r) / 0.3).clamp(0.0, 1.0));
            }
        }
        Ok(Mask::new(width, height, data))
    }
}

/// A 320x180 test card: colour gradients, a fine checker and a fixed pseudo-random speckle,
/// so the blur has detail to remove everywhere.
pub fn test_card() -> Frame {
    let (w, h) = (320u32, 180u32);
    let mut rgba = Vec::with_capacity((w * h * 4) as usize);
    let mut seed = 0x2545_f491_u32;
    for y in 0..h {
        for x in 0..w {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            let checker = if (x / 4 + y / 4) % 2 == 0 { 40 } else { 0 };
            let r = (x * 255 / w) as i32 + checker;
            let g = (y * 255 / h) as i32 - checker;
            let b = ((x + y) % 64 * 4) as i32 + (seed % 32) as i32;
            rgba.extend_from_slice(&[r.clamp(0, 255) as u8, g.clamp(0, 255) as u8, b.clamp(0, 255) as u8, 255]);
        }
    }
    Frame::new(w, h, rgba).unwrap()
}
