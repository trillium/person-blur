//! How far a candidate's output is from a reference render: the cost side of every setting
//! that saves CPU. The reference is the same clip run with a 256 mask on every frame.

use crate::frame::Frame;
use crate::mask::Mask;

/// Masks are compared on this grid whatever their own size, so a 128 mask and a 256 mask are
/// read alike.
const GRID: (usize, usize) = (256, 144);

/// A mask value inside this range is part of the outline: neither clearly background nor
/// clearly person.
const BAND: std::ops::RangeInclusive<f32> = 0.1..=0.9;

fn grid(m: &Mask) -> Vec<f32> {
    let (gw, gh) = GRID;
    let mut out = Vec::with_capacity(gw * gh);
    for y in 0..gh {
        for x in 0..gw {
            out.push(m.sample((x as f32 + 0.5) / gw as f32, (y as f32 + 0.5) / gh as f32));
        }
    }
    out
}

/// Mean absolute difference between two grids over the cells where either is in the outline
/// band, as a share of the 0..1 range; `None` when no cell is.
fn band_difference(a: &[f32], b: &[f32]) -> Option<f64> {
    let (mut sum, mut n) = (0.0f64, 0usize);
    for (x, y) in a.iter().zip(b) {
        if BAND.contains(x) || BAND.contains(y) {
            sum += (x - y).abs() as f64;
            n += 1;
        }
    }
    (n > 0).then(|| sum / n as f64)
}

/// Reads masks one frame at a time, so a long run keeps no masks in memory: the outline-band
/// difference from a reference run's mask of the same frame, and the frame-to-frame change
/// of the outline. Frames with no outline in either mask are skipped in both means.
#[derive(Default)]
pub struct MaskReadings {
    prev: Option<Vec<f32>>,
    difference: Mean,
    flicker: Mean,
}

#[derive(Default)]
struct Mean {
    sum: f64,
    n: usize,
}

impl Mean {
    fn add(&mut self, v: Option<f64>) {
        if let Some(v) = v {
            self.sum += v;
            self.n += 1;
        }
    }

    fn percent(&self) -> f64 {
        if self.n == 0 {
            0.0
        } else {
            self.sum / self.n as f64 * 100.0
        }
    }
}

impl MaskReadings {
    /// The next frame's mask, with the reference run's mask for the same frame if there is one.
    pub fn push(&mut self, mask: &Mask, reference: Option<&Mask>) {
        let cur = grid(mask);
        if let Some(r) = reference {
            self.difference.add(band_difference(&grid(r), &cur));
        }
        if let Some(prev) = &self.prev {
            self.flicker.add(band_difference(prev, &cur));
        }
        self.prev = Some(cur);
    }

    /// Mean outline-band difference from the reference, percent of the 0..1 range.
    pub fn difference_pct(&self) -> f64 {
        self.difference.percent()
    }

    /// Mean frame-to-frame change of the outline, percent of the 0..1 range. The speaker's own
    /// motion contributes too, equally for every variant on one clip.
    pub fn flicker_pct(&self) -> f64 {
        self.flicker.percent()
    }
}

/// [`MaskReadings::difference_pct`] over whole runs, which must hold the same frames in order.
pub fn mask_band_difference(reference: &[Mask], candidate: &[Mask]) -> f64 {
    assert_eq!(reference.len(), candidate.len(), "runs must cover the same frames");
    let mut r = MaskReadings::default();
    for (m, rm) in candidate.iter().zip(reference) {
        r.push(m, Some(rm));
    }
    r.difference_pct()
}

/// [`MaskReadings::flicker_pct`] over a whole run.
pub fn mask_flicker(masks: &[Mask]) -> f64 {
    let mut r = MaskReadings::default();
    for m in masks {
        r.push(m, None);
    }
    r.flicker_pct()
}

/// Mean absolute difference over all colour channels of two same-size frames, in percent of
/// full range (255).
pub fn output_difference(a: &Frame, b: &Frame) -> f64 {
    assert_eq!((a.width, a.height), (b.width, b.height), "frames must be the same size");
    let sum: u64 = a
        .rgba
        .as_chunks::<4>()
        .0
        .iter()
        .zip(b.rgba.as_chunks::<4>().0)
        .map(|(p, q)| (0..3).map(|c| p[c].abs_diff(q[c]) as u64).sum::<u64>())
        .sum();
    sum as f64 / (a.width as f64 * a.height as f64 * 3.0) / 255.0 * 100.0
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A person-shaped mask: a disc of radius `r` with a soft rim of width `rim`, on a
    /// `w` x `h` grid, centred at (cx, cy) in normalised coordinates.
    fn disc(w: usize, h: usize, cx: f32, cy: f32, r: f32, rim: f32) -> Mask {
        let mut data = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                let dx = (x as f32 + 0.5) / w as f32 - cx;
                let dy = ((y as f32 + 0.5) / h as f32 - cy) * (h as f32 / w as f32);
                let d = (dx * dx + dy * dy).sqrt();
                data.push(((r - d) / rim + 0.5).clamp(0.0, 1.0));
            }
        }
        Mask::new(w, h, data)
    }

    fn solid(w: u32, h: u32, v: u8) -> Frame {
        Frame::new(w, h, [v, v, v, 255].repeat((w * h) as usize)).unwrap()
    }

    #[test]
    fn identical_runs_differ_by_nothing() {
        let m = disc(256, 144, 0.5, 0.5, 0.2, 0.05);
        assert_eq!(mask_band_difference(&[m.clone(), m.clone()], &[m.clone(), m]), 0.0);
        assert_eq!(output_difference(&solid(8, 8, 90), &solid(8, 8, 90)), 0.0);
    }

    #[test]
    fn a_shifted_outline_is_read_as_a_difference_and_a_bigger_shift_as_more() {
        let reference = disc(256, 144, 0.5, 0.5, 0.2, 0.04);
        let near = disc(256, 144, 0.52, 0.5, 0.2, 0.04);
        let far = disc(256, 144, 0.58, 0.5, 0.2, 0.04);
        let d_near = mask_band_difference(std::slice::from_ref(&reference), &[near]);
        let d_far = mask_band_difference(&[reference], &[far]);
        assert!(d_near > 1.0, "a small shift should show, got {d_near}");
        assert!(d_far > d_near, "{d_far} should exceed {d_near}");
    }

    /// Intent: the reading is the outline band only, so a solid mask that differs from the
    /// reference everywhere but has no outline in either run reads as zero rather than 100.
    #[test]
    fn cells_outside_the_outline_band_are_not_counted() {
        let background = Mask::filled(64, 36, 0.0);
        let person = Mask::filled(64, 36, 1.0);
        assert_eq!(mask_band_difference(&[background], &[person]), 0.0);
    }

    /// Intent: a mask-size lever is compared with the 256 reference on one grid, so the same
    /// shape drawn at 128 must read far closer to the reference than a shifted one does.
    #[test]
    fn the_same_shape_at_half_size_reads_small() {
        let reference = disc(256, 144, 0.5, 0.5, 0.2, 0.06);
        let half = disc(128, 72, 0.5, 0.5, 0.2, 0.06);
        let moved = disc(256, 144, 0.56, 0.5, 0.2, 0.06);
        let same_shape = mask_band_difference(std::slice::from_ref(&reference), &[half]);
        assert!(same_shape < 2.0, "{same_shape}");
        assert!(same_shape * 3.0 < mask_band_difference(&[reference], &[moved]));
    }

    #[test]
    fn output_difference_is_percent_of_full_range() {
        // 51 of 255 levels on every channel is 20%.
        let d = output_difference(&solid(4, 4, 100), &solid(4, 4, 151));
        assert!((d - 20.0).abs() < 1e-9, "{d}");
        // One pixel of four differing by 255 on one channel of three.
        let mut b = solid(2, 2, 0);
        b.rgba[0] = 255;
        let d = output_difference(&solid(2, 2, 0), &b);
        assert!((d - 100.0 / 12.0).abs() < 1e-9, "{d}");
    }

    #[test]
    fn flicker_reads_a_moving_outline_and_not_a_still_one() {
        let a = disc(256, 144, 0.5, 0.5, 0.2, 0.04);
        let b = disc(256, 144, 0.53, 0.5, 0.2, 0.04);
        assert_eq!(mask_flicker(&[a.clone(), a.clone(), a.clone()]), 0.0);
        assert!(mask_flicker(&[a.clone(), b, a]) > 1.0);
    }
}
