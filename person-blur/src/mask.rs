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
    ///
    /// The same float operations as [`bilinear`], in the same order, so the result is the same
    /// to the bit, with the floor, clamp and reads done in integers: the coordinate is
    /// truncated to an i32 once (NaN and anything beyond i32 read as `i32::MIN` and take
    /// [`bilinear`] itself), stepped down by one where truncation rounded up, and the data
    /// length is checked once instead of per read.
    ///
    /// Always inlined: the quality grid calls it 36864 times a frame, and whether the compiler
    /// inlined it on its own changed with how the crate happened to be split into codegen
    /// units (about 1.7M instructions a frame under callgrind when it was a call).
    ///
    /// Off x86-64 it is [`bilinear`] itself, as on main: there `floor` is one instruction, and
    /// the integer path made the CPU backend's render about 8% more instructions on an M1.
    #[cfg_attr(target_arch = "x86_64", inline(always))]
    pub fn sample(&self, u: f32, v: f32) -> f32 {
        #[cfg(not(target_arch = "x86_64"))]
        {
            bilinear(self.width, self.height, u, v, |x, y| self.data[y * self.width + x])
        }
        #[cfg(target_arch = "x86_64")]
        self.sample_int(u, v)
    }

    /// [`Mask::sample`] on x86-64: the floor, clamp and reads in integers.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn sample_int(&self, u: f32, v: f32) -> f32 {
        let (w, h) = (self.width, self.height);
        let x = u * w as f32 - 0.5;
        let y = v * h as f32 - 0.5;
        // Sizes up to 2^24 keep `x0f + 1.0` exact wherever it is not clamped to the edge.
        const MAX_SIDE: usize = 1 << 24;
        let sizes_fit = (1..=MAX_SIDE).contains(&w) && (1..=MAX_SIDE).contains(&h) && w * h <= self.data.len();
        let (xt, yt) = (trunc_i32(x), trunc_i32(y));
        if !sizes_fit || xt == i32::MIN || yt == i32::MIN {
            return bilinear(w, h, u, v, |x, y| self.data[y * w + x]);
        }
        // floor(t) for |t| < 2^31: truncation is exact, and below 2^23 it is one too high for a
        // negative non-integer; at and above 2^23 every float is an integer. `t` is never -0.0
        // here (a difference that rounds to zero is +0.0, and `-0.0 * n - 0.5` is -0.5), so the
        // sign of a zero floor matches too.
        let floor = |t: f32, i: i32| {
            let f = i as f32;
            if f > t {
                (f - 1.0, i - 1)
            } else {
                (f, i)
            }
        };
        let (x0f, xi) = floor(x, xt);
        let (y0f, yi) = floor(y, yt);
        let fx = x - x0f;
        let fy = y - y0f;
        // `(i.max(0.0) as usize).min(n - 1)` in integers; n - 1 < 2^24 fits an i32.
        let clamp = |i: i32, n: usize| i.max(0).min((n - 1) as i32) as usize;
        let x0 = clamp(xi, w);
        let x1 = clamp(xi + 1, w);
        let r0 = clamp(yi, h) * w;
        let r1 = clamp(yi + 1, h) * w;
        // SAFETY: x0, x1 < w and r0, r1 <= (h - 1) * w, so every index is below w * h, which
        // `sizes_fit` checked is at most data.len().
        let get = |i: usize| unsafe { *self.data.get_unchecked(i) };
        let top = get(r0 + x0) * (1.0 - fx) + get(r0 + x1) * fx;
        let bottom = get(r1 + x0) * (1.0 - fx) + get(r1 + x1) * fx;
        top * (1.0 - fy) + bottom * fy
    }
}

/// `t` truncated towards zero, or `i32::MIN` for NaN and anything at or beyond 2^31 either way
/// (x86's `cvttss2si`; -2^31 itself also reads as `i32::MIN`).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn trunc_i32(t: f32) -> i32 {
    // SAFETY: SSE is part of the x86_64 baseline.
    unsafe { std::arch::x86_64::_mm_cvttss_si32(std::arch::x86_64::_mm_set_ss(t)) }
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
    blur_mask_with(mask, radius, &mut Vec::new(), Vec::new())
}

/// [`blur_mask`] in recycled buffers: `scratch` holds the horizontal pass and `out`'s
/// allocation becomes the result's, so a caller that hands both back every frame allocates
/// nothing. Where the AVX sums write every value, a buffer that already has the mask's length
/// is not zeroed first; the plain loops add into zeros as before. Same result to the bit.
pub fn blur_mask_with(mask: &Mask, radius: u32, scratch: &mut Vec<f32>, out: Vec<f32>) -> Mask {
    if radius == 0 {
        return mask.clone();
    }
    let weights = kernel_weights(Kernel::Gaussian, radius);
    #[cfg(target_arch = "x86_64")]
    if has_avx() && mask.width > 2 * radius as usize && mask.data.len() == mask.width * mask.height {
        match radius {
            1 => return blur_fixed::<1, 3>(mask, &weights, scratch, out),
            2 => return blur_fixed::<2, 5>(mask, &weights, scratch, out),
            3 => return blur_fixed::<3, 7>(mask, &weights, scratch, out),
            _ => {}
        }
    }
    blur_mask_general(mask, &weights, scratch, out)
}

/// [`blur_mask_with`] for a radius known at compile time (`T = 2 * R + 1` taps) on rows wider
/// than `2 * R`, with AVX. The same sums as [`blur_mask_general`], to the bit: every value
/// starts at 0.0 and adds `w[k] * v[k]` for k = 0..T in order, with a separate multiply and add.
///
/// The horizontal pass runs over the whole mask as one flat array (a value's taps are its
/// neighbours `-R..=R` in memory, which inside a row are its row's own pixels), then rewrites
/// the `R` pixels at each end of every row, where the taps clamp to the edge, with the clamped
/// taps. The vertical pass runs the rows whose taps stay inside the mask as one flat array as
/// well, and the `R` rows at each end with clamped row pointers.
#[cfg(target_arch = "x86_64")]
fn blur_fixed<const R: usize, const T: usize>(mask: &Mask, weights: &[f32], scratch: &mut Vec<f32>, out: Vec<f32>) -> Mask {
    let wt: [f32; T] = weights.try_into().expect("2R + 1 weights");
    let (w, h) = (mask.width, mask.height);
    let n = mask.data.len();
    assert!(T == 2 * R + 1 && w > 2 * R && n == w * h && has_avx(), "blur_fixed: bad arguments");
    // Every value of both buffers is assigned below, so a buffer of the right length is not
    // cleared first.
    let size = |buf: &mut Vec<f32>| {
        if buf.len() != n {
            buf.clear();
            buf.resize(n, 0.0);
        }
    };
    size(scratch);
    let mut out = out;
    size(&mut out);
    let src = &mask.data[..];
    let tmp = &mut scratch[..];
    // Horizontal pass. SAFETY: AVX is present (asserted above); for outputs i in R..n-R each
    // tap pointer `src + i - R + k` (k < T = 2R + 1) stays inside `src`, and the outputs are
    // inside `tmp`.
    unsafe {
        let base = src.as_ptr();
        let ptrs: [*const f32; T] = std::array::from_fn(|k| base.add(k));
        sum_fixed_avx::<T>(tmp.as_mut_ptr().add(R), n - 2 * R, ptrs, wt);
    }
    for (row, dst) in src.chunks_exact(w).zip(tmp.chunks_exact_mut(w)) {
        // Left end: pixel x reads row[max(x + k - R, 0)]; right end: pixel w - R + j reads
        // row[min(w - 2R + j + k, w - 1)]. With w > 2R neither end reaches the other clamp.
        let head: &[f32; T] = row[..T].try_into().expect("w > 2R");
        for x in 0..R {
            let mut acc = 0.0f32;
            for k in 0..T {
                acc += wt[k] * head[(x + k).saturating_sub(R)];
            }
            dst[x] = acc;
        }
        // The last T pixels: pixel w - R + j is tail[R + 1 + j], its tap k tail[min(j + k + 1, 2R)].
        let tail: &[f32; T] = row[w - T..].try_into().expect("w > 2R");
        for j in 0..R {
            let mut acc = 0.0f32;
            for k in 0..T {
                acc += wt[k] * tail[(j + k + 1).min(2 * R)];
            }
            dst[w - R + j] = acc;
        }
    }
    // Vertical pass: rows R..h-R read rows y - R..=y + R directly, as one flat run.
    let tp = scratch.as_ptr();
    let op = out.as_mut_ptr();
    if h > 2 * R {
        // SAFETY: AVX is present; for outputs (R * w)..((h - R) * w) each tap pointer
        // `tmp + i + (k - R) * w` stays inside `tmp`, and the outputs are inside `out`.
        unsafe {
            let ptrs: [*const f32; T] = std::array::from_fn(|k| tp.add(k * w));
            sum_fixed_avx::<T>(op.add(R * w), (h - 2 * R) * w, ptrs, wt);
        }
    }
    // The rows within R of the top or bottom (every row when h <= 2R).
    for y in (0..h).filter(|&y| y < R || y + R >= h) {
        // SAFETY: AVX is present; each tap points at a whole row of `tmp`, the output at row y.
        unsafe {
            let ptrs: [*const f32; T] = std::array::from_fn(|k| tp.add((y + k).saturating_sub(R).min(h - 1) * w));
            sum_fixed_avx::<T>(op.add(y * w), w, ptrs, wt);
        }
    }
    Mask::new(w, h, out)
}

/// `out[i] = 0.0 + w[0] * p[0][i] + ... + w[T-1] * p[T-1][i]` for i in 0..len, left to right
/// with a separate multiply and add per tap, as [`sum_taps_avx`], with the tap count fixed so
/// the weights are broadcast once and the taps unrolled.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn sum_fixed_avx<const T: usize>(out: *mut f32, len: usize, p: [*const f32; T], wt: [f32; T]) {
    use std::arch::x86_64::*;
    let wv: [__m256; T] = std::array::from_fn(|k| _mm256_set1_ps(wt[k]));
    let zero = _mm256_setzero_ps();
    let mut i = 0;
    while i + 32 <= len {
        let (mut a0, mut a1, mut a2, mut a3) = (zero, zero, zero, zero);
        for k in 0..T {
            let q = p[k].add(i);
            a0 = _mm256_add_ps(a0, _mm256_mul_ps(wv[k], _mm256_loadu_ps(q)));
            a1 = _mm256_add_ps(a1, _mm256_mul_ps(wv[k], _mm256_loadu_ps(q.add(8))));
            a2 = _mm256_add_ps(a2, _mm256_mul_ps(wv[k], _mm256_loadu_ps(q.add(16))));
            a3 = _mm256_add_ps(a3, _mm256_mul_ps(wv[k], _mm256_loadu_ps(q.add(24))));
        }
        _mm256_storeu_ps(out.add(i), a0);
        _mm256_storeu_ps(out.add(i + 8), a1);
        _mm256_storeu_ps(out.add(i + 16), a2);
        _mm256_storeu_ps(out.add(i + 24), a3);
        i += 32;
    }
    while i + 8 <= len {
        let mut a = zero;
        for k in 0..T {
            a = _mm256_add_ps(a, _mm256_mul_ps(wv[k], _mm256_loadu_ps(p[k].add(i))));
        }
        _mm256_storeu_ps(out.add(i), a);
        i += 8;
    }
    while i < len {
        let mut acc = 0.0f32;
        for k in 0..T {
            acc += wt[k] * *p[k].add(i);
        }
        *out.add(i) = acc;
        i += 1;
    }
}

/// [`blur_mask_with`] for any radius and size: AVX sums where present, plain loops otherwise.
fn blur_mask_general(mask: &Mask, weights: &[f32], scratch: &mut Vec<f32>, out: Vec<f32>) -> Mask {
    let r = (weights.len() - 1) / 2;
    let (w, h) = (mask.width, mask.height);
    let avx = has_avx();
    let n = mask.data.len();
    // Every value of `tmp` and `out` is assigned (not added to) on the AVX path: rows of `tmp`
    // by the edge sums and sum_taps_avx, rows of `out` by sum_taps_avx.
    let prepare = |buf: &mut Vec<f32>| {
        if buf.len() != n {
            buf.clear();
            buf.resize(n, 0.0);
        } else if !avx {
            buf.fill(0.0);
        }
    };
    prepare(scratch);
    let tmp = scratch;
    let mut taps: Vec<*const f32> = Vec::with_capacity(weights.len());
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
            if avx {
                taps.clear();
                taps.extend((0..weights.len()).map(|k| src[k..k + (w - 2 * r)].as_ptr()));
                // SAFETY: AVX is present, and each tap points at `interior.len()` floats of `src`.
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    sum_taps_avx(interior, &taps, &weights)
                };
            } else {
                for (k, &wk) in weights.iter().enumerate() {
                    for (o, &v) in interior.iter_mut().zip(&src[k..k + (w - 2 * r)]) {
                        *o += wk * v;
                    }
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
    let mut out = out;
    prepare(&mut out);
    for (y, row) in out.chunks_exact_mut(w).enumerate() {
        if avx {
            taps.clear();
            taps.extend((0..weights.len()).map(|k| tmp[((y + k).saturating_sub(r).min(h - 1)) * w..].as_ptr()));
            // SAFETY: AVX is present, and each tap points at a whole row of `tmp`.
            #[cfg(target_arch = "x86_64")]
            unsafe {
                sum_taps_avx(row, &taps, &weights)
            };
            continue;
        }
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

fn has_avx() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// `out[i] = 0.0 + w[0] * taps[0][i] + w[1] * taps[1][i] + ...`, added left to right with a
/// separate multiply and add per tap: the sums of [`blur_mask`]'s plain loops (which start
/// from a zeroed buffer), kept in registers eight outputs at a time and stored once.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn sum_taps_avx(out: &mut [f32], taps: &[*const f32], weights: &[f32]) {
    use std::arch::x86_64::*;
    debug_assert_eq!(taps.len(), weights.len());
    let n = out.len();
    let o = out.as_mut_ptr();
    let mut i = 0;
    while i + 32 <= n {
        let (mut a0, mut a1, mut a2, mut a3) = (_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps());
        for (&t, &wk) in taps.iter().zip(weights) {
            let wv = _mm256_set1_ps(wk);
            let p = t.add(i);
            a0 = _mm256_add_ps(a0, _mm256_mul_ps(wv, _mm256_loadu_ps(p)));
            a1 = _mm256_add_ps(a1, _mm256_mul_ps(wv, _mm256_loadu_ps(p.add(8))));
            a2 = _mm256_add_ps(a2, _mm256_mul_ps(wv, _mm256_loadu_ps(p.add(16))));
            a3 = _mm256_add_ps(a3, _mm256_mul_ps(wv, _mm256_loadu_ps(p.add(24))));
        }
        _mm256_storeu_ps(o.add(i), a0);
        _mm256_storeu_ps(o.add(i + 8), a1);
        _mm256_storeu_ps(o.add(i + 16), a2);
        _mm256_storeu_ps(o.add(i + 24), a3);
        i += 32;
    }
    while i + 8 <= n {
        let mut a = _mm256_setzero_ps();
        for (&t, &wk) in taps.iter().zip(weights) {
            a = _mm256_add_ps(a, _mm256_mul_ps(_mm256_set1_ps(wk), _mm256_loadu_ps(t.add(i))));
        }
        _mm256_storeu_ps(o.add(i), a);
        i += 8;
    }
    while i < n {
        let mut acc = 0.0f32;
        for (&t, &wk) in taps.iter().zip(weights) {
            acc += wk * *t.add(i);
        }
        *o.add(i) = acc;
        i += 1;
    }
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

    /// [`MaskSmoother::update`] with the same arithmetic, but the new mask is written into a
    /// new buffer and the previous state is handed back instead of overwritten, so a caller can
    /// keep it without copying a mask.
    pub fn advance(&mut self, latest: &Mask) -> Option<Mask> {
        let alpha = self.alpha;
        match self.state.take() {
            Some(state) if state.width == latest.width && state.height == latest.height => {
                let mut data = Vec::new();
                #[cfg(target_arch = "x86_64")]
                if has_avx() && state.data.len() == latest.data.len() {
                    let n = latest.data.len();
                    data.reserve(n);
                    // SAFETY: AVX is present, `data` has room for n values and both inputs
                    // hold n; all n values are written before the length is set.
                    unsafe {
                        smooth_avx(data.as_mut_ptr(), state.data.as_ptr(), latest.data.as_ptr(), n, alpha);
                        data.set_len(n);
                    }
                }
                if data.is_empty() {
                    data.extend(state.data.iter().zip(&latest.data).map(|(&s, &l)| s + alpha * (l - s)));
                }
                self.state = Some(Mask::new(latest.width, latest.height, data));
                Some(state)
            }
            previous => {
                self.state = Some(latest.clone());
                previous
            }
        }
    }

    /// The smoothed mask after the last update, if any.
    pub fn state(&self) -> Option<&Mask> {
        self.state.as_ref()
    }
}

/// `out[i] = s[i] + alpha * (l[i] - s[i])` for i in 0..n with AVX: a subtract, a multiply and
/// an add per value, as [`MaskSmoother::update`]'s plain loop (Rust never fuses them).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn smooth_avx(out: *mut f32, s: *const f32, l: *const f32, n: usize, alpha: f32) {
    use std::arch::x86_64::*;
    let a = _mm256_set1_ps(alpha);
    macro_rules! step {
        ($i:expr) => {{
            let sv = _mm256_loadu_ps(s.add($i));
            let d = _mm256_sub_ps(_mm256_loadu_ps(l.add($i)), sv);
            _mm256_storeu_ps(out.add($i), _mm256_add_ps(sv, _mm256_mul_ps(a, d)));
        }};
    }
    let mut i = 0;
    while i + 32 <= n {
        step!(i);
        step!(i + 8);
        step!(i + 16);
        step!(i + 24);
        i += 32;
    }
    while i + 8 <= n {
        step!(i);
        i += 8;
    }
    while i < n {
        let (sv, lv) = (*s.add(i), *l.add(i));
        *out.add(i) = sv + alpha * (lv - sv);
        i += 1;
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


    /// The blur as it was before the vectorized sums, kept as the reference.
    fn blur_mask_reference(mask: &Mask, radius: u32) -> Mask {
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

    /// `advance` gives the same masks as `update`, to the bit, and hands back the old state.
    #[test]
    fn smoother_advance_matches_update_to_the_bit() {
        let mut seed = 0x2545f4914f6cdd1du64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let (mut a, mut b) = (MaskSmoother::new(0.6), MaskSmoother::new(0.6));
        for frame in 0..12 {
            let (w, h) = if frame == 6 { (5, 3) } else { (37, 11) };
            let latest = Mask::new(w, h, (0..w * h).map(|_| (next() % 10_001) as f32 / 10_000.0).collect());
            let before = a.state().cloned();
            let want = b.update(&latest).clone();
            let previous = a.advance(&latest);
            assert_eq!(previous, before, "frame {frame}");
            let bits = |m: &Mask| m.data.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(a.state().unwrap()), bits(&want), "frame {frame}");
        }
    }

    /// The vectorized blur against the plain loops it replaced, to the bit, over row widths
    /// that hit the 32-, 8- and 1-wide paths, narrow masks and several radii.
    #[test]
    fn blur_mask_matches_plain_loops_to_the_bit() {
        let mut seed = 0x2545f4914f6cdd1du64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for (w, h) in [(256usize, 144usize), (77, 9), (41, 3), (5, 6), (1, 4), (33, 1)] {
            for radius in [1u32, 2, 3, 8] {
                for case in 0..3 {
                    let data: Vec<f32> = (0..w * h)
                        .map(|i| {
                            let r = next();
                            match case {
                                0 => (r % 1001) as f32 / 1000.0,
                                1 => if i % 3 == 0 { -0.0 } else { (r as i32) as f32 / 3.0e8 },
                                _ => f32::from_bits((r as u32 & 0x807f_ffff) | 0x3000_0000 | ((r >> 40) as u32 & 0x0f80_0000)),
                            }
                        })
                        .collect();
                    let mask = Mask::new(w, h, data);
                    let bits = |m: &Mask| m.data.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                    assert_eq!(bits(&blur_mask(&mask, radius)), bits(&blur_mask_reference(&mask, radius)), "{w}x{h} radius {radius} case {case}");
                }
            }
        }
    }

    /// The fixed-radius AVX blur (radii 1 to 3) against the plain loops, to the bit, at the
    /// sizes where its flat runs and edge fix-ups meet: rows just wider than 2R, masks with
    /// fewer than 2R + 1 rows (every row an edge row), lengths that leave 8-wide and scalar
    /// tails, -0.0 (also in whole windows), tiny and random-bit values, in recycled buffers
    /// with stale contents.
    #[test]
    fn blur_fixed_matches_plain_loops_to_the_bit() {
        let mut seed = 0x51afd7ed558ccd1du64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let bits = |m: &Mask| m.data.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        let (mut scratch, mut spare) = (vec![7.0f32; 3], vec![f32::NAN; 99]);
        for radius in [1u32, 2, 3] {
            let r = radius as usize;
            let widths = [2 * r + 1, 2 * r + 2, 2 * r + 9, 37, 64, 256];
            let heights = [1, r, 2 * r, 2 * r + 1, 2 * r + 2, 11, 144];
            for &w in &widths {
                for &h in &heights {
                    for case in 0..4 {
                        let data: Vec<f32> = (0..w * h)
                            .map(|i| {
                                let r = next();
                                match case {
                                    0 => (r % 1001) as f32 / 1000.0,
                                    // Mostly -0.0, so whole windows of taps are -0.0 (their
                                    // sums are +0.0 from the 0.0 start) and the rest is mixed.
                                    3 if r % 23 != 0 => -0.0,
                                    3 => (r as i32) as f32 / 3.0e8,
                                    1 => match i % 4 {
                                        0 => -0.0,
                                        1 => -1e-42,
                                        2 => 0.0,
                                        _ => (r as i32) as f32 / 3.0e8,
                                    },
                                    _ => f32::from_bits((r as u32 & 0x807f_ffff) | 0x3000_0000 | ((r >> 40) as u32 & 0x0f80_0000)),
                                }
                            })
                            .collect();
                        let mask = Mask::new(w, h, data);
                        let got = blur_mask_with(&mask, radius, &mut scratch, std::mem::take(&mut spare));
                        assert_eq!(bits(&got), bits(&blur_mask_reference(&mask, radius)), "{w}x{h} radius {radius} case {case}");
                        spare = got.data;
                    }
                }
            }
        }
    }

    /// The AVX smoother against `update`'s plain loop, to the bit, at lengths that leave every
    /// tail, with -0.0, subnormal and random-bit values.
    #[test]
    fn smoother_avx_matches_update_to_the_bit() {
        let mut seed = 0x2545f4914f6cdd1du64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let bits = |m: &Mask| m.data.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        for n in [1usize, 7, 8, 9, 31, 32, 33, 40, 47, 256 * 144] {
            for alpha in [0.6f32, 0.25, 1.0, 0.1] {
                let (mut a, mut b) = (MaskSmoother::new(alpha), MaskSmoother::new(alpha));
                for frame in 0..4 {
                    let latest = Mask::new(
                        n,
                        1,
                        (0..n)
                            .map(|i| match (i + frame) % 5 {
                                0 => -0.0,
                                1 => 1e-40,
                                2 => (next() % 10_001) as f32 / 10_000.0,
                                3 => f32::from_bits((next() as u32 & 0x807f_ffff) | 0x3000_0000),
                                _ => 0.0,
                            })
                            .collect(),
                    );
                    let want = b.update(&latest).clone();
                    a.advance(&latest);
                    assert_eq!(bits(a.state().unwrap()), bits(&want), "n {n} alpha {alpha} frame {frame}");
                }
            }
        }
    }

    /// `blur_mask_with` in buffers recycled from earlier calls (stale values, other sizes)
    /// against the plain loops, to the bit.
    #[test]
    fn blur_mask_with_recycled_buffers_matches_plain_loops_to_the_bit() {
        let mut seed = 0x9e3779b97f4a7c15u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let (mut scratch, mut spare) = (Vec::new(), Vec::new());
        let bits = |m: &Mask| m.data.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        for (i, (w, h)) in [(256usize, 144usize), (256, 144), (77, 9), (256, 144), (5, 6), (5, 6), (33, 1), (256, 144)].into_iter().enumerate() {
            for radius in [1u32, 2, 3, 8] {
                let data: Vec<f32> = (0..w * h).map(|_| (next() % 1001) as f32 / 1000.0).collect();
                let mask = Mask::new(w, h, data);
                let got = blur_mask_with(&mask, radius, &mut scratch, std::mem::take(&mut spare));
                assert_eq!(bits(&got), bits(&blur_mask_reference(&mask, radius)), "call {i}: {w}x{h} radius {radius}");
                spare = got.data;
            }
        }
    }

    /// `Mask::sample`'s integer floor and clamp against [`bilinear`] with `floor`, to the bit:
    /// the quality grid's coordinates, random ones inside and outside 0..1, texel centres and
    /// edges, huge and non-finite ones, on masks of several sizes holding -0.0 and infinities.
    #[test]
    fn mask_sample_matches_bilinear_to_the_bit() {
        let mut seed = 0x2545f4914f6cdd1du64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let reference = |m: &Mask, u: f32, v: f32| bilinear(m.width, m.height, u, v, |x, y| m.data[y * m.width + x]);
        for (w, h) in [(256usize, 144usize), (128, 72), (1, 1), (1, 7), (9, 1), (3, 2), (300, 5)] {
            let data: Vec<f32> = (0..w * h)
                .map(|i| match next() % 17 {
                    0 => -0.0,
                    1 => 0.0,
                    2 => 1.0,
                    3 if i % 5 == 0 => f32::INFINITY,
                    _ => (next() % 100_001) as f32 / 100_000.0,
                })
                .collect();
            let m = Mask::new(w, h, data);
            let mut coords: Vec<(f32, f32)> = Vec::new();
            for y in 0..144 {
                for x in 0..256 {
                    coords.push(((x as f32 + 0.5) / 256.0, (y as f32 + 0.5) / 144.0));
                }
            }
            for i in 0..=(2 * w) {
                for j in 0..=(2 * h).min(40) {
                    coords.push((i as f32 / (2 * w) as f32, j as f32 / (2 * h) as f32));
                }
            }
            for _ in 0..20_000 {
                let f = |r: u64| (r % 4_000_001) as f32 / 1_000_000.0 - 1.5;
                coords.push((f(next()), f(next())));
            }
            for _ in 0..2_000 {
                coords.push((f32::from_bits(next() as u32), f32::from_bits((next() >> 32) as u32)));
            }
            let special = [
                0.0, -0.0, 0.5, 1.0, -1.0, 1e-30, -1e-30, 3.3e4, 32_767.998, 65_536.01, 1e5, 1e6, -1e6, 8e6, -8e6, 8_388_607.5, 1.6777217e7, 1e7, -1e7,
                2.147_483_6e9, -2.147_483_6e9, 1e30, -1e30, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, f32::MAX, f32::MIN,
            ];
            for &a in &special {
                for &b in &special {
                    coords.push((a, b));
                }
            }
            for (u, v) in coords {
                let (got, want) = (m.sample(u, v), reference(&m, u, v));
                assert!(got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()), "{w}x{h} at ({u:e}, {v:e}): {got:e} vs {want:e}");
            }
        }
        // A mask whose data is shorter than width x height still panics on the read, as before.
        let short = Mask { width: 4, height: 4, data: vec![0.5; 15] };
        assert!(std::panic::catch_unwind(|| short.sample(0.99, 0.99)).is_err());
    }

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
