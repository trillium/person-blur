//! Background images for `background.mode = "image"`: scaling a picture to cover the frame.
//!
//! The picture is fitted once per frame size on the CPU, and both backends then read the
//! fitted copy texel for texel, so the background is the same on the GPU and the CPU and
//! costs one texel read per pixel.

use rayon::prelude::*;

use crate::frame::Frame;
use crate::mask;

/// The most samples per axis taken for one output pixel when the picture is shrunk.
const MAX_SAMPLES: usize = 8;

#[derive(Clone, Copy)]
struct V3([f32; 3]);

impl std::ops::Mul<f32> for V3 {
    type Output = V3;
    #[inline]
    fn mul(self, s: f32) -> V3 {
        V3([self.0[0] * s, self.0[1] * s, self.0[2] * s])
    }
}

impl std::ops::Add for V3 {
    type Output = V3;
    #[inline]
    fn add(self, o: V3) -> V3 {
        V3([self.0[0] + o.0[0], self.0[1] + o.0[1], self.0[2] + o.0[2]])
    }
}

/// The part of the picture that covers a `frame` sized output with the picture's aspect
/// ratio kept, centred, as `[u_scale, v_scale, u_offset, v_offset]`: an output coordinate
/// `u` in [0, 1] reads the picture at `u * u_scale + u_offset`.
pub fn cover_uv(frame: (u32, u32), image: (u32, u32)) -> [f32; 4] {
    let frame_aspect = frame.0 as f64 / frame.1 as f64;
    let image_aspect = image.0 as f64 / image.1 as f64;
    let (su, sv) = if image_aspect > frame_aspect {
        // Wider than the frame: crop the sides.
        (frame_aspect / image_aspect, 1.0)
    } else {
        // Taller than the frame: crop top and bottom.
        (1.0, image_aspect / frame_aspect)
    };
    [su as f32, sv as f32, ((1.0 - su) / 2.0) as f32, ((1.0 - sv) / 2.0) as f32]
}

/// Scales `image` to cover a `width` x `height` frame, centred, cropping whatever sticks out.
/// Enlarging is bilinear; shrinking averages a grid of bilinear samples over each output
/// pixel's footprint, so a large picture does not alias. The result is opaque.
pub fn fit_cover(image: &Frame, width: u32, height: u32) -> Frame {
    let [su, sv, ou, ov] = cover_uv((width, height), (image.width, image.height));
    let (iw, ih) = (image.width as usize, image.height as usize);
    let (w, h) = (width as usize, height as usize);
    // Picture pixels under one output pixel along each axis.
    let samples = |scale: f32, src: usize, dst: usize| {
        ((scale * src as f32 / dst as f32).ceil() as usize).clamp(1, MAX_SAMPLES)
    };
    let (nx, ny) = (samples(su, iw, w), samples(sv, ih, h));
    let norm = 1.0 / (nx * ny) as f32;
    let read = |u: f32, v: f32| {
        mask::bilinear(iw, ih, u, v, |x, y| {
            let i = (y * iw + x) * 4;
            let p = &image.rgba[i..i + 3];
            V3([p[0] as f32, p[1] as f32, p[2] as f32])
        })
    };
    let mut rgba = vec![0u8; w * h * 4];
    rgba.par_chunks_mut(w * 4).enumerate().for_each(|(y, row)| {
        for (x, px) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let mut acc = V3([0.0; 3]);
            for j in 0..ny {
                let v = (y as f32 + (j as f32 + 0.5) / ny as f32) / h as f32 * sv + ov;
                for i in 0..nx {
                    let u = (x as f32 + (i as f32 + 0.5) / nx as f32) / w as f32 * su + ou;
                    acc = acc + read(u, v);
                }
            }
            let [r, g, b] = acc.0.map(|c| (c * norm + 0.5).clamp(0.0, 255.0) as u8);
            *px = [r, g, b, 255];
        }
    });
    Frame { width, height, rgba }
}

/// A picture and its copy fitted to the last frame size asked for.
#[derive(Clone, Debug)]
pub struct BackgroundImage {
    source: Frame,
    fitted: Option<Frame>,
}

impl BackgroundImage {
    pub fn new(source: Frame) -> BackgroundImage {
        BackgroundImage { source, fitted: None }
    }

    pub fn source(&self) -> &Frame {
        &self.source
    }

    /// The picture fitted to `width` x `height`, made on the first call for that size.
    /// The flag is true when the copy was just made, for a backend that uploads it.
    pub fn fitted(&mut self, width: u32, height: u32) -> (&Frame, bool) {
        let stale = !self.fitted.as_ref().is_some_and(|f| (f.width, f.height) == (width, height));
        if stale {
            self.fitted = Some(fit_cover(&self.source, width, height));
        }
        (self.fitted.as_ref().expect("fitted above"), stale)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solid(w: u32, h: u32, f: impl Fn(u32, u32) -> [u8; 3]) -> Frame {
        let mut rgba = Vec::new();
        for y in 0..h {
            for x in 0..w {
                let [r, g, b] = f(x, y);
                rgba.extend_from_slice(&[r, g, b, 255]);
            }
        }
        Frame::new(w, h, rgba).unwrap()
    }

    #[test]
    fn cover_crops_the_long_side_and_keeps_the_centre() {
        // A square picture on a 16:9 frame keeps its full width and the middle 9/16 of its
        // height.
        let [su, sv, ou, ov] = cover_uv((1600, 900), (1000, 1000));
        assert_eq!((su, ou), (1.0, 0.0));
        assert!((sv - 0.5625).abs() < 1e-6 && (ov - 0.21875).abs() < 1e-6, "{sv} {ov}");
        // A 21:9 picture on the same frame keeps its full height and crops the sides.
        let [su, sv, ou, _] = cover_uv((1600, 900), (2100, 900));
        assert_eq!(sv, 1.0);
        assert!((su - (16.0 / 9.0) / (21.0 / 9.0)).abs() < 1e-6 && (ou - (1.0 - su) / 2.0).abs() < 1e-6);
        // Same aspect: the whole picture.
        assert_eq!(cover_uv((640, 360), (1280, 720)), [1.0, 1.0, 0.0, 0.0]);
    }

    #[test]
    fn a_tall_picture_shows_its_middle_band() {
        // Top third red, middle third green, bottom third blue, on a frame wider than the
        // picture: only the green band covers the frame.
        let img = solid(30, 90, |_, y| match y / 30 {
            0 => [255, 0, 0],
            1 => [0, 255, 0],
            _ => [0, 0, 255],
        });
        let out = fit_cover(&img, 60, 20);
        assert_eq!((out.width, out.height), (60, 20));
        for y in 0..20 {
            for x in 0..60 {
                assert_eq!(out.pixel(x, y), [0, 255, 0, 255], "at {x},{y}");
            }
        }
    }

    #[test]
    fn shrinking_averages_instead_of_aliasing() {
        // A one-pixel black and white checker shrunk 4x is flat grey, where point sampling
        // would land on one colour.
        let img = solid(64, 64, |x, y| if (x + y) % 2 == 0 { [0, 0, 0] } else { [255, 255, 255] });
        let out = fit_cover(&img, 16, 16);
        for p in out.rgba.as_chunks::<4>().0 {
            assert!((p[0] as i32 - 128).abs() <= 1, "{p:?}");
        }
    }

    #[test]
    fn the_same_size_is_copied_unchanged() {
        let img = solid(32, 18, |x, y| [(x * 7) as u8, (y * 13) as u8, ((x + y) * 3) as u8]);
        assert_eq!(fit_cover(&img, 32, 18), img);
    }

    #[test]
    fn the_fitted_copy_is_made_once_per_size() {
        let mut bg = BackgroundImage::new(solid(8, 8, |_, _| [9, 9, 9]));
        assert!(bg.fitted(4, 4).1);
        assert!(!bg.fitted(4, 4).1);
        assert!(bg.fitted(6, 4).1);
        assert_eq!(bg.fitted(6, 4).0.width, 6);
    }
}
