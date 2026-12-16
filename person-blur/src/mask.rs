//! Mask maths shared by both backends: sampling, kernels, temporal smoothing, edge softening
//! and the per-pixel weights of the mask-aware blur and the composite.

use crate::config::Kernel;

/// One value per pixel from 0 (background) to 1 (person), row-major.
#[derive(Clone, Debug, PartialEq)]
pub struct Mask {
    pub width: usize,
    pub height: usize,
    pub data: Vec<f32>,
}

impl Mask {
    pub fn new(width: usize, height: usize, data: Vec<f32>) -> Mask {
        assert_eq!(data.len(), width * height, "mask data does not match {width}x{height}");
        Mask { width, height, data }
    }

    pub fn filled(width: usize, height: usize, value: f32) -> Mask {
        Mask::new(width, height, vec![value; width * height])
    }

    pub fn at(&self, x: usize, y: usize) -> f32 {
        self.data[y * self.width + x]
    }

    /// Bilinear read at normalised coordinates with texel centres at `(i + 0.5) / size` and
    /// clamp-to-edge addressing: the convention of a GPU sampler with linear filtering and
    /// `ClampToEdge`, so the CPU backend reads the mask the way the shaders do.
    pub fn sample(&self, u: f32, v: f32) -> f32 {
        bilinear(self.width, self.height, u, v, |x, y| self.data[y * self.width + x])
    }
}

/// Bilinear interpolation over a `width` x `height` grid read through `get`.
#[inline]
pub fn bilinear<T, F>(width: usize, height: usize, u: f32, v: f32, get: F) -> T
where
    F: Fn(usize, usize) -> T,
    T: Copy + std::ops::Mul<f32, Output = T> + std::ops::Add<Output = T>,
{
    let x = u * width as f32 - 0.5;
    let y = v * height as f32 - 0.5;
    let x0f = x.floor();
    let y0f = y.floor();
    let fx = x - x0f;
    let fy = y - y0f;
    let clamp = |i: f32, n: usize| (i.max(0.0) as usize).min(n - 1);
    let x0 = clamp(x0f, width);
    let x1 = clamp(x0f + 1.0, width);
    let y0 = clamp(y0f, height);
    let y1 = clamp(y0f + 1.0, height);
    let top = get(x0, y0) * (1.0 - fx) + get(x1, y0) * fx;
    let bottom = get(x0, y1) * (1.0 - fx) + get(x1, y1) * fx;
    top * (1.0 - fy) + bottom * fy
}

/// Normalised 1-D weights for taps `-radius..=radius`. The Gaussian uses sigma = radius / 2,
/// so the outermost tap sits at two sigma.
pub fn kernel_weights(kernel: Kernel, radius: u32) -> Vec<f32> {
    let r = radius as i32;
    let raw: Vec<f32> = match kernel {
        Kernel::Box => vec![1.0; (2 * r + 1) as usize],
        Kernel::Gaussian => {
            let sigma = (radius as f32 / 2.0).max(0.5);
            (-r..=r).map(|k| (-((k * k) as f32) / (2.0 * sigma * sigma)).exp()).collect()
        }
    };
    let sum: f32 = raw.iter().sum();
    raw.into_iter().map(|w| w / sum).collect()
}

/// Separable Gaussian blur of the mask with clamp-to-edge borders; radius 0 copies it.
///
/// Each output value sums its taps in the same order, `-radius..=radius`, as a plain per-pixel
/// loop would, so the result is the same to the bit; the interior skips the edge clamp and the
/// vertical pass runs a whole row at a time.
pub fn blur_mask(mask: &Mask, radius: u32) -> Mask {
    if radius == 0 {
        return mask.clone();
    }
    let weights = kernel_weights(Kernel::Gaussian, radius);
    let r = radius as usize;
    let (w, h) = (mask.width, mask.height);
    let mut tmp = vec![0.0f32; mask.data.len()];
    for (src, dst) in mask.data.chunks_exact(w).zip(tmp.chunks_exact_mut(w)) {
        let clamped = |x: usize, k: usize| src[(x + k).saturating_sub(r).min(w - 1)];
        let edge = |x: usize| {
            let mut acc = 0.0;
            for (k, &wk) in weights.iter().enumerate() {
                acc += wk * clamped(x, k);
            }
            acc
        };
        if w > 2 * r {
            for x in 0..r {
                dst[x] = edge(x);
            }
            // Interior: tap by tap across the whole row, so the inner loop runs over x and
            // vectorizes. Each pixel still starts at 0.0 and adds its taps in the same order,
            // so the sums are the same to the bit.
            let interior = &mut dst[r..w - r];
            for (k, &wk) in weights.iter().enumerate() {
                for (o, &v) in interior.iter_mut().zip(&src[k..k + (w - 2 * r)]) {
                    *o += wk * v;
                }
            }
            for x in w - r..w {
                dst[x] = edge(x);
            }
        } else {
            for (x, out) in dst.iter_mut().enumerate() {
                *out = edge(x);
            }
        }
    }
    let mut out = vec![0.0f32; mask.data.len()];
    for (y, row) in out.chunks_exact_mut(w).enumerate() {
        for (k, &wk) in weights.iter().enumerate() {
            let sy = (y + k).saturating_sub(r).min(h - 1);
            let src = &tmp[sy * w..(sy + 1) * w];
            for (o, &v) in row.iter_mut().zip(src) {
                *o += wk * v;
            }
        }
    }
    Mask::new(mask.width, mask.height, out)
}

/// Exponential moving average of the mask across frames: `m += alpha * (latest - m)`.
/// It runs every frame, also on frames that reuse an older model output, so a mask that is
/// refreshed every Nth frame eases towards the new shape instead of jumping.
#[derive(Clone, Debug)]
pub struct MaskSmoother {
    alpha: f32,
    state: Option<Mask>,
}

impl MaskSmoother {
    pub fn new(alpha: f32) -> MaskSmoother {
        MaskSmoother { alpha, state: None }
    }

    pub fn update(&mut self, latest: &Mask) -> &Mask {
        let alpha = self.alpha;
        match &mut self.state {
            Some(state) if state.width == latest.width && state.height == latest.height => {
                for (s, &l) in state.data.iter_mut().zip(&latest.data) {
                    *s += alpha * (l - *s);
                }
            }
            slot => *slot = Some(latest.clone()),
        }
        self.state.as_ref().expect("state was just set")
    }
}

/// Sampling step of the mask-aware blur at a pixel with mask value `m`, in blur texels:
/// 1 on background, `person_step` on the person, linear in between.
#[inline]
pub fn sample_step(m: f32, person_step: f32) -> f32 {
    1.0 + (person_step - 1.0) * m
}

/// Weight of a blur sample taken at a pixel with mask value `m`: person pixels add nothing.
#[inline]
pub fn background_weight(m: f32) -> f32 {
    1.0 - m
}

/// How much of the sharp frame a pixel keeps. With edge softening the mask is multiplied by
/// its own blurred copy: inside the person both are 1, but where the mask reaches out over
/// the background, or forms a small speck, the blurred copy is low and holds the sharp frame
/// back, so the outline does not drag sharp background along with it.
#[inline]
pub fn sharp_weight(m: f32, m_soft: f32, softening: bool) -> f32 {
    if softening {
        m * m_soft
    } else {
        m
    }
}

/// Keeps the composite finite where the accumulated blur weight is near zero, the inside of
/// the person, by leaning on the sharp pixel there; it is 1/255 of one full-weight tap.
pub const RENORM_EPSILON: f32 = 1.0 / 255.0;

/// Final pixel: `accum` holds the mask-weighted colour sum in rgb and the summed weight in
/// alpha. Dividing by the weight renormalises the blur so that background next to the person
/// keeps its brightness instead of darkening by the share of excluded person samples.
#[inline]
pub fn composite(sharp: [f32; 3], accum: [f32; 4], m: f32, m_soft: f32, softening: bool) -> [f32; 3] {
    let w = sharp_weight(m, m_soft, softening);
    let mut out = [0.0; 3];
    for c in 0..3 {
        let blurred = (accum[c] + RENORM_EPSILON * sharp[c]) / (accum[3] + RENORM_EPSILON);
        out[c] = w * sharp[c] + (1.0 - w) * blurred;
    }
    out
}

/// Final pixel of the colour and image modes: the sharp frame over `background`, weighted
/// by the sharp weight `w` from [`sharp_weight`].
#[inline]
pub fn replace(sharp: [f32; 3], background: [f32; 3], w: f32) -> [f32; 3] {
    let mut out = [0.0; 3];
    for c in 0..3 {
        out[c] = w * sharp[c] + (1.0 - w) * background[c];
    }
    out
}

/// Tint used by the overlay debug view, and how strongly a full-person pixel takes it.
pub const DEBUG_TINT: [f32; 3] = [0.1, 0.95, 0.35];
pub const DEBUG_TINT_STRENGTH: f32 = 0.5;

#[inline]
pub fn debug_overlay(out: [f32; 3], m: f32) -> [f32; 3] {
    let t = DEBUG_TINT_STRENGTH * m;
    [
        out[0] * (1.0 - t) + DEBUG_TINT[0] * t,
        out[1] * (1.0 - t) + DEBUG_TINT[1] * t,
        out[2] * (1.0 - t) + DEBUG_TINT[2] * t,
    ]
}

#[cfg(test)]
mod tests {
    //! Source: the build request's acceptance criteria ask for unit tests of the mask maths,
    //! the composite renormalisation and edge softening on synthetic images.
    use super::*;

    fn close(a: f32, b: f32, tol: f32) -> bool {
        (a - b).abs() <= tol
    }

    #[test]
    fn bilinear_reads_texel_centres_exactly_and_averages_between_them() {
        let m = Mask::new(2, 1, vec![0.0, 1.0]);
        assert_eq!(m.sample(0.25, 0.5), 0.0);
        assert_eq!(m.sample(0.75, 0.5), 1.0);
        assert!(close(m.sample(0.5, 0.5), 0.5, 1e-6));
        // Outside the centres the read clamps to the edge texel instead of wrapping.
        assert_eq!(m.sample(0.0, 0.5), 0.0);
        assert_eq!(m.sample(1.0, 0.5), 1.0);
    }

    #[test]
    fn low_resolution_mask_upsamples_into_a_ramp_one_mask_texel_wide() {
        // A 4-texel mask with a hard step read at 16x: the soft band spans one mask texel.
        let m = Mask::new(4, 1, vec![0.0, 0.0, 1.0, 1.0]);
        let ramp: Vec<f32> = (0..16).map(|i| m.sample((i as f32 + 0.5) / 16.0, 0.5)).collect();
        assert_eq!(&ramp[..6], &[0.0; 6]);
        assert_eq!(&ramp[10..], &[1.0; 6]);
        assert!(ramp[6] > 0.0 && ramp[9] < 1.0);
        assert!(ramp.windows(2).all(|w| w[1] >= w[0]));
    }

    #[test]
    fn kernels_are_normalised_and_symmetric() {
        for kernel in [Kernel::Box, Kernel::Gaussian] {
            for radius in [1, 4, 8, 32] {
                let w = kernel_weights(kernel, radius);
                assert_eq!(w.len(), 2 * radius as usize + 1);
                assert!(close(w.iter().sum(), 1.0, 1e-5), "{kernel:?} r={radius}");
                for k in 0..w.len() {
                    assert!(close(w[k], w[w.len() - 1 - k], 1e-7));
                }
            }
        }
        let g = kernel_weights(Kernel::Gaussian, 4);
        // sigma = 2: the outer tap is exp(-2) of the centre.
        assert!(close(g[0] / g[4], (-2.0f32).exp(), 1e-5));
        assert!(close(kernel_weights(Kernel::Box, 2)[0], 0.2, 1e-7));
    }

    #[test]
    fn temporal_smoothing_damps_flicker_and_converges_on_a_still_mask() {
        let mut s = MaskSmoother::new(0.5);
        assert_eq!(s.update(&Mask::filled(1, 1, 1.0)).data[0], 1.0, "the first mask passes through");
        // A pixel that flips 0, 1, 0, 1 settles to swinging between 1/3 and 2/3 at alpha 0.5:
        // the steady-state amplitude is alpha / (2 - alpha) of the input swing.
        let mut last = 0.0;
        for i in 0..40 {
            last = s.update(&Mask::filled(1, 1, (i % 2) as f32)).data[0];
        }
        assert!(close(last, 2.0 / 3.0, 1e-4), "got {last}");
        let mut s = MaskSmoother::new(0.6);
        s.update(&Mask::filled(1, 1, 0.0));
        let mut v = 0.0;
        for _ in 0..30 {
            v = s.update(&Mask::filled(1, 1, 0.8)).data[0];
        }
        assert!(close(v, 0.8, 1e-5));
    }

    #[test]
    fn mask_blur_keeps_flat_regions_and_spreads_a_step_both_ways() {
        let flat = blur_mask(&Mask::filled(5, 4, 0.7), 2);
        assert!(flat.data.iter().all(|&v| close(v, 0.7, 1e-6)));
        let values = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
        for step in [Mask::new(8, 1, values.clone()), Mask::new(1, 8, values)] {
            let b = blur_mask(&step, 2);
            assert!(b.data[3] > 0.0 && b.data[3] < 0.5, "background side rises: {}", b.data[3]);
            assert!(b.data[4] < 1.0 && b.data[4] > 0.5, "person side falls: {}", b.data[4]);
            assert!(close(b.data[0], 0.0, 1e-6) && close(b.data[7], 1.0, 1e-6));
        }
    }

    #[test]
    fn sampling_step_shrinks_on_the_person() {
        assert_eq!(sample_step(0.0, 0.25), 1.0);
        assert_eq!(sample_step(1.0, 0.25), 0.25);
        assert!(close(sample_step(0.5, 0.25), 0.625, 1e-7));
        assert_eq!(background_weight(1.0), 0.0);
        assert_eq!(background_weight(0.0), 1.0);
    }

    #[test]
    fn composite_renormalises_by_the_accumulated_weight() {
        // Background grey 0.4 next to a person: half the taps were person and got weight 0,
        // so the colour sum is 0.5 * 0.4 with weight 0.5. Renormalised, the blur is 0.4 again.
        let sharp = [0.4, 0.4, 0.4];
        let out = composite(sharp, [0.2, 0.2, 0.2, 0.5], 0.0, 0.0, true);
        assert!(out.iter().all(|&c| close(c, 0.4, 1e-6)), "{out:?}");
    }

    #[test]
    fn composite_keeps_the_sharp_frame_where_the_mask_is_full() {
        let out = composite([0.9, 0.1, 0.3], [0.0, 0.0, 0.0, 0.0], 1.0, 1.0, true);
        assert!(out.iter().zip([0.9, 0.1, 0.3]).all(|(&a, b)| close(a, b, 1e-6)));
        // With no background taps at all the epsilon term falls back to the sharp pixel.
        let out = composite([0.9, 0.1, 0.3], [0.0, 0.0, 0.0, 0.0], 0.0, 0.0, true);
        assert!(out.iter().zip([0.9, 0.1, 0.3]).all(|(&a, b)| close(a, b, 1e-6)));
    }

    #[test]
    fn edge_softening_holds_back_sharp_frame_on_the_background_side_only() {
        // A synthetic 16-texel mask: person on the right, a soft edge, and an isolated
        // one-texel speck of mask leak on the far left.
        let mut data = vec![0.0f32; 16];
        data[1] = 1.0;
        data[8] = 0.3;
        data[9] = 0.7;
        for v in &mut data[10..] {
            *v = 1.0;
        }
        let mask = Mask::new(16, 1, data);
        let soft = blur_mask(&mask, 2);
        let w = |i: usize, on: bool| sharp_weight(mask.data[i], soft.data[i], on);
        // Deep inside the person nothing changes.
        assert!(close(w(15, true), w(15, false), 1e-6));
        assert!(close(w(15, true), 1.0, 1e-6));
        // On the outline's background side the sharp frame is held back.
        assert!(w(8, true) < w(8, false) * 0.7, "{} vs {}", w(8, true), w(8, false));
        // The speck of leaked mask loses most of its sharp weight instead of showing a sharp dot.
        assert!(w(1, true) < 0.5, "speck keeps {}", w(1, true));
        assert_eq!(w(1, false), 1.0);
    }

    #[test]
    fn debug_overlay_tints_only_the_person() {
        assert_eq!(debug_overlay([0.2, 0.3, 0.4], 0.0), [0.2, 0.3, 0.4]);
        let t = debug_overlay([0.0, 0.0, 0.0], 1.0);
        assert!(close(t[1], DEBUG_TINT[1] * DEBUG_TINT_STRENGTH, 1e-6));
    }
}
