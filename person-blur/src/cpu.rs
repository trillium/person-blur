//! CPU fallback: the same mask-aware separable blur and composite as the wgpu shaders, in
//! f32, threaded over rows with rayon. Reads follow the GPU sampler convention (texel
//! centres, bilinear, clamp-to-edge) so both backends agree within the stated tolerance.

use rayon::prelude::*;

use crate::config::{BackgroundMode, Config, DebugView};
use crate::frame::Frame;
use crate::mask::{self, Mask};

#[derive(Clone, Copy, Default, Debug, PartialEq)]
struct V4([f32; 4]);

impl std::ops::Mul<f32> for V4 {
    type Output = V4;
    #[inline]
    fn mul(self, s: f32) -> V4 {
        V4([self.0[0] * s, self.0[1] * s, self.0[2] * s, self.0[3] * s])
    }
}

impl std::ops::Add for V4 {
    type Output = V4;
    #[inline]
    fn add(self, o: V4) -> V4 {
        V4([self.0[0] + o.0[0], self.0[1] + o.0[1], self.0[2] + o.0[2], self.0[3] + o.0[3]])
    }
}

/// Bilinear sample of an 8-bit RGBA frame as floats in [0, 1].
#[inline]
fn sample_frame(frame: &Frame, u: f32, v: f32) -> V4 {
    let w = frame.width as usize;
    mask::bilinear(w, frame.height as usize, u, v, |x, y| {
        let i = (y * w + x) * 4;
        let p = &frame.rgba[i..i + 3];
        V4([p[0] as f32 / 255.0, p[1] as f32 / 255.0, p[2] as f32 / 255.0, 0.0])
    })
}

struct Accum {
    width: usize,
    height: usize,
    data: Vec<V4>,
}

impl Accum {
    #[inline]
    fn sample(&self, u: f32, v: f32) -> V4 {
        mask::bilinear(self.width, self.height, u, v, |x, y| self.data[y * self.width + x])
    }
}

pub struct CpuRenderer {
    weights: Vec<f32>,
    radius: i32,
    passes: u32,
    person_step: f32,
    divisor: u32,
    softening: bool,
    debug: DebugView,
    background: BackgroundMode,
    color: [f32; 3],
}

impl CpuRenderer {
    pub fn new(config: &Config) -> CpuRenderer {
        CpuRenderer {
            weights: mask::kernel_weights(config.blur.kernel, config.blur.radius),
            radius: config.blur.radius as i32,
            passes: config.blur.passes,
            person_step: config.blur.person_step,
            divisor: config.blur.scale.divisor(),
            softening: config.edge.softening,
            debug: config.debug,
            background: config.background.mode,
            color: config.background.color_f32(),
        }
    }

    /// Blurs and composites one frame. `soft` is the edge-softening copy of `mask`.
    pub fn render(&self, frame: &Frame, mask: &Mask, soft: &Mask) -> Frame {
        self.render_with(frame, mask, soft, None)
    }

    /// [`CpuRenderer::render`] with the background picture of `background.mode = "image"`,
    /// already fitted to the frame's size (see [`crate::background::fit_cover`]).
    pub fn render_with(&self, frame: &Frame, mask: &Mask, soft: &Mask, image: Option<&Frame>) -> Frame {
        if self.background != BackgroundMode::Blur {
            return self.replace(frame, mask, soft, image);
        }
        let bw = (frame.width.div_ceil(self.divisor)) as usize;
        let bh = (frame.height.div_ceil(self.divisor)) as usize;
        let texel = [1.0 / bw as f32, 1.0 / bh as f32];

        // First horizontal pass reads the frame and weights every tap by (1 - mask).
        let mut a = Accum { width: bw, height: bh, data: vec![V4::default(); bw * bh] };
        a.data.par_chunks_mut(bw).enumerate().for_each(|(y, row)| {
            let v = (y as f32 + 0.5) * texel[1];
            for (x, out) in row.iter_mut().enumerate() {
                let u = (x as f32 + 0.5) * texel[0];
                let step = mask::sample_step(mask.sample(u, v), self.person_step) * texel[0];
                let mut acc = V4::default();
                for k in -self.radius..=self.radius {
                    let su = u + k as f32 * step;
                    let w = self.weights[(k + self.radius) as usize] * mask::background_weight(mask.sample(su, v));
                    let c = sample_frame(frame, su, v);
                    acc = acc + V4([c.0[0], c.0[1], c.0[2], 1.0]) * w;
                }
                *out = acc;
            }
        });

        let mut b = Accum { width: bw, height: bh, data: vec![V4::default(); bw * bh] };
        self.accum_pass(&a, &mut b, mask, [0.0, 1.0], texel);
        for _ in 1..self.passes {
            self.accum_pass(&b, &mut a, mask, [1.0, 0.0], texel);
            self.accum_pass(&a, &mut b, mask, [0.0, 1.0], texel);
        }

        let (fw, fh) = (frame.width as usize, frame.height as usize);
        let mut out = vec![0u8; fw * fh * 4];
        out.par_chunks_mut(fw * 4).enumerate().for_each(|(y, row)| {
            let v = (y as f32 + 0.5) / fh as f32;
            for (x, px) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let u = (x as f32 + 0.5) / fw as f32;
                let i = (y * fw + x) * 4;
                let sharp = [
                    frame.rgba[i] as f32 / 255.0,
                    frame.rgba[i + 1] as f32 / 255.0,
                    frame.rgba[i + 2] as f32 / 255.0,
                ];
                let m = mask.sample(u, v);
                let rgb = match self.debug {
                    DebugView::Mask => [m, m, m],
                    view => {
                        let c = mask::composite(sharp, b.sample(u, v).0, m, soft.sample(u, v), self.softening);
                        if view == DebugView::Overlay {
                            mask::debug_overlay(c, m)
                        } else {
                            c
                        }
                    }
                };
                for c in 0..3 {
                    px[c] = (rgb[c].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                }
                px[3] = 255;
            }
        });
        Frame { width: frame.width, height: frame.height, rgba: out }
    }

    /// The composite of the modes that do not blur: the sharp frame over a colour or a
    /// picture, or over nothing with the sharp weight as alpha. The weight is the blur
    /// mode's, edge softening included, so the outline matches.
    fn replace(&self, frame: &Frame, mask: &Mask, soft: &Mask, image: Option<&Frame>) -> Frame {
        let image = match self.background {
            BackgroundMode::Image => {
                let image = image.expect("background.mode = \"image\" renders with a picture");
                assert_eq!((image.width, image.height), (frame.width, frame.height), "picture not fitted to the frame");
                Some(image)
            }
            _ => None,
        };
        let (fw, fh) = (frame.width as usize, frame.height as usize);
        let mut out = vec![0u8; fw * fh * 4];
        out.par_chunks_mut(fw * 4).enumerate().for_each(|(y, row)| {
            let v = (y as f32 + 0.5) / fh as f32;
            for (x, px) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let u = (x as f32 + 0.5) / fw as f32;
                let i = (y * fw + x) * 4;
                let sharp = [
                    frame.rgba[i] as f32 / 255.0,
                    frame.rgba[i + 1] as f32 / 255.0,
                    frame.rgba[i + 2] as f32 / 255.0,
                ];
                let m = mask.sample(u, v);
                let mut alpha = 1.0;
                let rgb = match self.debug {
                    DebugView::Mask => [m, m, m],
                    view => {
                        let w = mask::sharp_weight(m, soft.sample(u, v), self.softening);
                        let c = match (self.background, image) {
                            (BackgroundMode::Transparent, _) => {
                                alpha = w;
                                sharp
                            }
                            (_, Some(img)) => {
                                let bg = [img.rgba[i] as f32 / 255.0, img.rgba[i + 1] as f32 / 255.0, img.rgba[i + 2] as f32 / 255.0];
                                mask::replace(sharp, bg, w)
                            }
                            _ => mask::replace(sharp, self.color, w),
                        };
                        if view == DebugView::Overlay {
                            mask::debug_overlay(c, m)
                        } else {
                            c
                        }
                    }
                };
                for c in 0..3 {
                    px[c] = to_u8(rgb[c]);
                }
                px[3] = to_u8(alpha);
            }
        });
        Frame { width: frame.width, height: frame.height, rgba: out }
    }

    /// Later passes sum already-weighted colour and weight with the kernel alone.
    fn accum_pass(&self, src: &Accum, dst: &mut Accum, mask: &Mask, dir: [f32; 2], texel: [f32; 2]) {
        let bw = dst.width;
        dst.data.par_chunks_mut(bw).enumerate().for_each(|(y, row)| {
            let v = (y as f32 + 0.5) * texel[1];
            for (x, out) in row.iter_mut().enumerate() {
                let u = (x as f32 + 0.5) * texel[0];
                let step = mask::sample_step(mask.sample(u, v), self.person_step);
                let mut acc = V4::default();
                for k in -self.radius..=self.radius {
                    let o = k as f32 * step;
                    let s = src.sample(u + dir[0] * o * texel[0], v + dir[1] * o * texel[1]);
                    acc = acc + s * self.weights[(k + self.radius) as usize];
                }
                *out = acc;
            }
        });
    }
}

/// A value in [0, 1] as an 8-bit level, rounded the way a `Rgba8Unorm` store rounds.
#[inline]
fn to_u8(x: f32) -> u8 {
    (x.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

#[cfg(test)]
mod tests {
    //! Source: the build request's acceptance criteria, unit tests of the composite
    //! renormalisation and edge softening on synthetic images.
    use super::*;
    use crate::config::{BlurScale, Kernel};

    /// A 64x32 frame: flat grey background at 100 with a red person block in columns 32..
    fn person_block_frame() -> (Frame, Mask) {
        let (w, h) = (64u32, 32u32);
        let mut rgba = Vec::new();
        let mut mask = Vec::new();
        for _y in 0..h {
            for x in 0..w {
                let person = x >= 32;
                rgba.extend_from_slice(if person { &[220, 20, 20, 255] } else { &[100, 100, 100, 255] });
                mask.push(if person { 1.0 } else { 0.0 });
            }
        }
        (Frame::new(w, h, rgba).unwrap(), Mask::new(w as usize, h as usize, mask))
    }

    fn config() -> Config {
        let mut c = Config::default();
        c.blur.scale = BlurScale::Full;
        c.blur.kernel = Kernel::Box;
        c.blur.radius = 6;
        c.edge.softening = false;
        c
    }

    #[test]
    fn background_next_to_the_person_keeps_its_brightness() {
        let (frame, mask) = person_block_frame();
        let out = CpuRenderer::new(&config()).render(&frame, &mask, &mask);
        // Every background pixel, including those whose kernel reached into the red block,
        // stays at the background grey: no darkening and no red halo.
        for y in 0..32 {
            for x in 0..32 {
                assert_eq!(out.pixel(x, y), [100, 100, 100, 255], "at {x},{y}");
            }
        }
        // The person stays sharp.
        assert_eq!(out.pixel(40, 10), [220, 20, 20, 255]);
    }

    #[test]
    fn without_mask_weights_the_same_blur_would_bleed_the_person_into_the_background() {
        // The control for the test above: with an empty mask the blur mixes red into the
        // grey next to the block, which is the halo the mask weights remove.
        let (frame, _) = person_block_frame();
        let empty = Mask::filled(64, 32, 0.0);
        let out = CpuRenderer::new(&config()).render(&frame, &empty, &empty);
        let p = out.pixel(30, 10);
        assert!(p[0] > 120 && p[1] < 90, "expected red bleed at the edge, got {p:?}");
    }

    #[test]
    fn edge_softening_holds_back_the_sharp_frame_in_a_leaked_mask_band() {
        // The mask leaks 3 pixels (x = 29..32) past the person over a 30/230 checker. Without
        // softening the leak keeps that background fully sharp. With a radius-3 mask blur
        // (sigma 1.5) the first leaked column's softened mask is 2.347 / 3.694 = 0.635, so
        // it keeps 0.635 of the sharp checker and takes the rest from the blur, which is the
        // flat 130 average of the six background taps to its left.
        let (w, h) = (64u32, 32u32);
        let mut rgba = Vec::new();
        let mut m = Vec::new();
        for y in 0..h {
            for x in 0..w {
                let person = x >= 32;
                let stripe = if (x + y) % 2 == 0 { 30 } else { 230 };
                let px: [u8; 4] = if person { [220, 20, 20, 255] } else { [stripe, stripe, stripe, 255] };
                rgba.extend_from_slice(&px);
                m.push(if x >= 29 { 1.0 } else { 0.0 });
            }
        }
        let frame = Frame::new(w, h, rgba).unwrap();
        let mask = Mask::new(w as usize, h as usize, m);
        let soft = mask::blur_mask(&mask, 3);
        let mut cfg = config();
        cfg.blur.person_step = 1.0;
        let hard = CpuRenderer::new(&cfg).render(&frame, &mask, &soft);
        cfg.edge.softening = true;
        let softened = CpuRenderer::new(&cfg).render(&frame, &mask, &soft);
        let contrast = |f: &Frame, x: u32| (f.pixel(x, 10)[0] as i32 - f.pixel(x, 11)[0] as i32).abs();
        assert_eq!(contrast(&hard, 29), 200);
        let c = contrast(&softened, 29);
        assert!((124..=131).contains(&c), "softened contrast {c}, expected about 0.635 * 200");
        // Inside the person both agree.
        assert_eq!(hard.pixel(50, 10), softened.pixel(50, 10));
    }

    #[test]
    fn colour_mode_puts_the_person_on_the_colour() {
        let (frame, mask) = person_block_frame();
        let mut cfg = config();
        cfg.background.mode = BackgroundMode::Color;
        cfg.background.color = [0, 177, 64];
        let out = CpuRenderer::new(&cfg).render(&frame, &mask, &mask);
        for y in 0..32 {
            for x in 0..32 {
                assert_eq!(out.pixel(x, y), [0, 177, 64, 255], "at {x},{y}");
            }
            for x in 32..64 {
                assert_eq!(out.pixel(x, y), [220, 20, 20, 255], "at {x},{y}");
            }
        }
    }

    #[test]
    fn a_half_mask_mixes_the_person_and_the_colour_evenly() {
        let (frame, _) = person_block_frame();
        let half = Mask::filled(64, 32, 0.5);
        let mut cfg = config();
        cfg.background.mode = BackgroundMode::Color;
        cfg.background.color = [0, 0, 255];
        let out = CpuRenderer::new(&cfg).render(&frame, &half, &half);
        // 0.5 * 100 + 0.5 * (0, 0, 255) on the grey, rounded.
        assert_eq!(out.pixel(5, 5), [50, 50, 178, 255]);
        // Edge softening multiplies by the softened mask, as in the blur mode: 0.25 sharp.
        cfg.edge.softening = true;
        let out = CpuRenderer::new(&cfg).render(&frame, &half, &half);
        assert_eq!(out.pixel(5, 5), [25, 25, 216, 255]);
    }

    #[test]
    fn image_mode_reads_the_fitted_picture_texel_for_texel() {
        let (frame, mask) = person_block_frame();
        let mut rgba = Vec::new();
        for y in 0..32u32 {
            for x in 0..64u32 {
                rgba.extend_from_slice(&[x as u8 * 4, y as u8 * 8, 7, 255]);
            }
        }
        let picture = Frame::new(64, 32, rgba).unwrap();
        let mut cfg = config();
        cfg.background.mode = BackgroundMode::Image;
        let out = CpuRenderer::new(&cfg).render_with(&frame, &mask, &mask, Some(&picture));
        assert_eq!(out.pixel(3, 9), picture.pixel(3, 9));
        assert_eq!(out.pixel(31, 31), picture.pixel(31, 31));
        assert_eq!(out.pixel(40, 9), [220, 20, 20, 255]);
    }

    #[test]
    fn transparent_mode_keeps_the_frame_and_writes_the_mask_as_alpha() {
        let (frame, mut mask) = person_block_frame();
        mask.data[3 * 64 + 10] = 0.4;
        let mut cfg = config();
        cfg.background.mode = BackgroundMode::Transparent;
        let out = CpuRenderer::new(&cfg).render(&frame, &mask, &mask);
        assert_eq!(out.pixel(5, 5), [100, 100, 100, 0]);
        assert_eq!(out.pixel(40, 5), [220, 20, 20, 255]);
        // Straight alpha: the colour stays the frame's, only alpha follows the mask.
        assert_eq!(out.pixel(10, 3), [100, 100, 100, 102]);
    }

    #[test]
    fn mask_debug_view_shows_the_mask() {
        let (frame, mask) = person_block_frame();
        let mut cfg = config();
        cfg.debug = DebugView::Mask;
        let out = CpuRenderer::new(&cfg).render(&frame, &mask, &mask);
        assert_eq!(out.pixel(5, 5), [0, 0, 0, 255]);
        assert_eq!(out.pixel(50, 5), [255, 255, 255, 255]);
    }
}
