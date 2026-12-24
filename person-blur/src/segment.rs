//! Person segmentation: a small public model run on the CPU with tract, a pure-Rust ONNX
//! runtime, on a downscaled copy of the frame.

use std::collections::HashMap;
use std::mem::MaybeUninit;
use std::path::Path;

use anyhow::{bail, ensure, Context, Result};
use tract_onnx::pb;
use tract_onnx::prelude::*;
use tract_onnx::tract_core::internal::*;
use tract_onnx::tract_core::ops::nn::resize::{CoordTransformer, Interpolator, Nearest, Resize};

use crate::frame::Frame;
use crate::mask::Mask;

/// Produces a soft person mask from planar RGB (all red values, then green, then blue) in
/// [0, 1] at `width` x `height`.
pub trait Segmenter: Send {
    fn segment(&mut self, rgb: &[f32], width: usize, height: usize) -> Result<Mask>;

    /// What runs the model at `width` x `height`, for reports and tests: "tract", "coreml", or
    /// "other" for a segmenter that does not say.
    fn runtime(&self, _width: usize, _height: usize) -> &'static str {
        "other"
    }

    /// [`Segmenter::segment`] on an input the caller no longer needs, so a segmenter that wants
    /// an owned buffer can take it without a copy.
    fn segment_owned(&mut self, rgb: Vec<f32>, width: usize, height: usize) -> Result<Mask> {
        self.segment(&rgb, width, height)
    }

    /// Segments a planar RGB input that `fill` writes, given a buffer of `width * height * 3`
    /// values. `fill` must write every value: a segmenter may hand it uninitialized memory, so
    /// it can be the model's own input buffer and the input needs no zeroing or copy.
    fn segment_filled(
        &mut self,
        width: usize,
        height: usize,
        fill: &mut dyn FnMut(&mut [f32]) -> Result<()>,
    ) -> Result<Mask> {
        let mut rgb = vec![0.0f32; width * height * 3];
        fill(&mut rgb)?;
        self.segment_owned(rgb, width, height)
    }

    /// Segments a planar RGB input borrowed only for this call, such as a mapped GPU readback.
    /// A segmenter may read it in place while its model runs instead of copying it out; this
    /// default copies it into [`Segmenter::segment_filled`]'s buffer.
    fn segment_borrowed(&mut self, rgb: &[f32], width: usize, height: usize) -> Result<Mask> {
        self.segment_filled(width, height, &mut |out| {
            ensure!(out.len() == rgb.len(), "segmentation input has the wrong size");
            out.copy_from_slice(rgb);
            Ok(())
        })
    }
}

/// Model input and mask size for a frame: `long_side` on the frame's long side and the
/// short side kept to the frame's aspect ratio, rounded to a multiple of 16.
pub fn segmentation_size(frame_width: u32, frame_height: u32, long_side: u32) -> (usize, usize) {
    let short = |s: u32, l: u32| {
        let exact = s as f32 * long_side as f32 / l as f32;
        ((exact / 16.0).round().max(1.0) * 16.0) as usize
    };
    if frame_width >= frame_height {
        (long_side as usize, short(frame_height, frame_width))
    } else {
        (short(frame_width, frame_height), long_side as usize)
    }
}

/// Area-average downscale into planar RGB in [0, 1]. Each output pixel averages the whole
/// integer footprint of source pixels it covers; the GPU shader `downscale.wgsl` uses the
/// same footprints.
pub fn downscale_planar(frame: &Frame, width: usize, height: usize) -> Vec<f32> {
    let (fw, fh) = (frame.width as usize, frame.height as usize);
    let plane = width * height;
    let mut out = vec![0.0f32; plane * 3];
    for y in 0..height {
        let y0 = y * fh / height;
        let y1 = ((y + 1) * fh / height).max(y0 + 1);
        for x in 0..width {
            let x0 = x * fw / width;
            let x1 = ((x + 1) * fw / width).max(x0 + 1);
            let mut sum = [0u32; 3];
            for sy in y0..y1 {
                let row = &frame.rgba[(sy * fw + x0) * 4..(sy * fw + x1) * 4];
                for px in row.as_chunks::<4>().0 {
                    sum[0] += px[0] as u32;
                    sum[1] += px[1] as u32;
                    sum[2] += px[2] as u32;
                }
            }
            let n = ((x1 - x0) * (y1 - y0)) as f32 * 255.0;
            let i = y * width + x;
            out[i] = sum[0] as f32 / n;
            out[plane + i] = sum[1] as f32 / n;
            out[2 * plane + i] = sum[2] as f32 / n;
        }
    }
    out
}

type Plan = std::sync::Arc<TypedSimplePlan>;

/// Loads the segmentation model on the runtime the config names. `auto` (the default) takes
/// Core ML on macOS builds with the `coreml` feature and tract everywhere else; if Core ML
/// will not load, it says so once on stderr and uses tract. `coreml` is Core ML or an error.
pub fn open(config: &crate::Config) -> Result<Box<dyn Segmenter>> {
    use crate::config::Runtime;
    match config.segmentation.runtime {
        Runtime::Tract => Ok(Box::new(SelfieSegmenter::load(&config.model_path)?)),
        #[cfg(all(feature = "coreml", target_os = "macos"))]
        Runtime::Coreml => Ok(Box::new(crate::coreml::CoreMlSegmenter::load(
            &config.coreml_model_path,
            config.segmentation.compute_units,
            &config.model_path,
            false,
        )?)),
        #[cfg(not(all(feature = "coreml", target_os = "macos")))]
        Runtime::Coreml => {
            bail!("segmentation.runtime = \"coreml\" needs a macOS build with the coreml feature; use \"auto\" or \"tract\"")
        }
        #[cfg(all(feature = "coreml", target_os = "macos"))]
        Runtime::Auto => {
            match crate::coreml::CoreMlSegmenter::load(
                &config.coreml_model_path,
                config.segmentation.compute_units,
                &config.model_path,
                true,
            ) {
                Ok(s) => Ok(Box::new(s)),
                Err(e) => {
                    eprintln!("person-blur: Core ML did not load ({e:#}); running the model on tract");
                    Ok(Box::new(SelfieSegmenter::load(&config.model_path)?))
                }
            }
        }
        #[cfg(not(all(feature = "coreml", target_os = "macos")))]
        Runtime::Auto => Ok(Box::new(SelfieSegmenter::load(&config.model_path)?)),
    }
}

/// MediaPipe Selfie Segmentation (landscape), Apache-2.0, loaded from its ONNX export.
///
/// The export bakes the decoder's three upsampling targets in as constants for its native
/// 256x144 input. To run it at other sizes the loader rewrites each target to the size of the
/// encoder level it rejoins, computed for the requested input; the weights are untouched.
pub struct SelfieSegmenter {
    proto: pb::ModelProto,
    native: (usize, usize),
    plans: HashMap<(usize, usize), (Plan, bool)>,
    /// Per input size, whether the model's output is already inside `[0, 1]` (or NaN), so the
    /// clamp in [`SelfieSegmenter::run_model`] would return every value unchanged.
    unit_output: HashMap<(usize, usize), bool>,
}

impl SelfieSegmenter {
    pub fn load(path: &Path) -> Result<SelfieSegmenter> {
        let proto = onnx_loader()
            .proto_model_for_path(path)
            .with_context(|| format!("reading segmentation model {}", path.display()))?;
        let native = native_input_size(&proto)?;
        Ok(SelfieSegmenter { proto, native, plans: HashMap::new(), unit_output: HashMap::new() })
    }

    fn plan(&mut self, width: usize, height: usize) -> Result<&Plan> {
        Ok(&self.plan_and_borrow(width, height)?.0)
    }

    /// The plan for this input size, and whether its input goes only to [`FastSpatialConv`],
    /// which can read a [`BorrowedInput`] in place (any other reader would have to copy it).
    fn plan_and_borrow(&mut self, width: usize, height: usize) -> Result<&(Plan, bool)> {
        if !self.plans.contains_key(&(width, height)) {
            let mut proto = self.proto.clone();
            retarget_decoder(&mut proto, self.native, (width, height))?;
            let mut model = onnx_loader()
                .model_for_proto_model(&proto)?
                .with_input_fact(0, f32::fact([1, 3, height, width]).into())?
                .into_optimized()?;
            swap_in_fast_resize(&proto, &mut model)?;
            swap_in_fast_depthwise(&proto, &mut model)?;
            #[cfg(target_arch = "aarch64")]
            swap_in_fast_depthwise_hwc(&proto, &mut model)?;
            swap_in_fast_spatial(&proto, &mut model)?;
            swap_in_owned_bin(&mut model)?;
            swap_in_fast_pointwise(&mut model)?;
            swap_in_fast_matvec(&mut model)?;
            swap_in_fast_hard_swish(&mut model)?;
            swap_in_fast_mean(&mut model)?;
            swap_in_fast_by_scalar(&mut model)?;
            swap_in_deconv_scatter(&mut model)?;
            fuse_depthwise_epilogues(&mut model)?;
            fuse_decoder_elementwise(&mut model)?;
            fold_reshapes_into_producers(&mut model)?;
            if fuse_sigmoids(&mut model)? > 0 {
                fold_reshapes_into_producers(&mut model)?;
            }
            swap_in_suffix_bin(&mut model)?;
            #[cfg(target_arch = "aarch64")]
            use_amx_in_fast_spatial(&mut model)?;
            #[cfg(target_arch = "aarch64")]
            use_amx_in_depthwise_hwc(&mut model)?;
            #[cfg(target_arch = "aarch64")]
            swap_in_amx_depthwise_chw(&proto, &mut model)?;
            #[cfg(target_arch = "aarch64")]
            fold_into_amx_depthwise(&mut model)?;
            #[cfg(target_arch = "aarch64")]
            swap_in_leading_mean(&mut model)?;
            #[cfg(target_arch = "aarch64")]
            swap_in_amx_add_scaled(&mut model)?;
            #[cfg(target_arch = "aarch64")]
            swap_in_amx_pointwise(&mut model)?;
            #[cfg(target_arch = "aarch64")]
            swap_in_neon_hard_swish(&mut model)?;
            let borrows = input_read_by_fast_spatial(&model)?;
            self.unit_output.insert((width, height), output_is_unit_sigmoid(&model)?);
            let plan = model.into_runnable()?;
            self.plans.insert((width, height), (plan, borrows));
        }
        Ok(&self.plans[&(width, height)])
    }
}

impl Segmenter for SelfieSegmenter {
    fn runtime(&self, _width: usize, _height: usize) -> &'static str {
        "tract"
    }

    fn segment(&mut self, rgb: &[f32], width: usize, height: usize) -> Result<Mask> {
        self.segment_owned(rgb.to_vec(), width, height)
    }

    /// Builds the model's input tensor from the buffer itself rather than a copy of it.
    fn segment_owned(&mut self, rgb: Vec<f32>, width: usize, height: usize) -> Result<Mask> {
        ensure!(rgb.len() == width * height * 3, "segmentation input has the wrong size");
        let input = tract_ndarray::Array4::from_shape_vec((1, 3, height, width), rgb)?.into_tensor();
        self.run_model(input, width, height)
    }

    /// Fills the model's input tensor in place, skipping the zeroed buffer and the copy into
    /// an aligned tensor that [`Segmenter::segment_owned`] needs.
    fn segment_filled(
        &mut self,
        width: usize,
        height: usize,
        fill: &mut dyn FnMut(&mut [f32]) -> Result<()>,
    ) -> Result<Mask> {
        // SAFETY: f32 has no invalid bit patterns, and `fill` writes every value (the
        // Segmenter::segment_filled contract) before the tensor is read.
        let mut input = unsafe { Tensor::uninitialized::<f32>(&[1, 3, height, width])? };
        {
            let mut view = input.try_as_plain_ram_mut()?;
            fill(view.as_slice_mut::<f32>()?)?;
        }
        self.run_model(input, width, height)
    }

    /// Runs the model on `rgb` where it lies when the first conv is [`FastSpatialConv`] and the
    /// only reader of the input: the input tensor's storage, a [`BorrowedInput`], points at
    /// `rgb` for this call and is revoked before it returns. Otherwise copies it into the
    /// model's input tensor.
    fn segment_borrowed(&mut self, rgb: &[f32], width: usize, height: usize) -> Result<Mask> {
        ensure!(rgb.len() == width * height * 3, "segmentation input has the wrong size");
        if !self.plan_and_borrow(width, height)?.1 {
            return self.segment_filled(width, height, &mut |out| {
                out.copy_from_slice(rgb);
                Ok(())
            });
        }
        BorrowedInput::with_tensor(rgb, &[1, 3, height, width], |input| self.run_model(input, width, height))
    }
}

impl SelfieSegmenter {
    fn run_model(&mut self, input: Tensor, width: usize, height: usize) -> Result<Mask> {
        let outputs = self.plan(width, height)?.run(tvec!(input.into()))?;
        let alphas = outputs[0].to_plain_array_view::<f32>()?;
        ensure!(alphas.len() == width * height, "model returned {} values for {width}x{height}", alphas.len());
        // The model ends in a sigmoid whose kernel only returns values in [0, 1] or NaN, which
        // the clamp below returns unchanged (-0.0 and NaN included): copy them as they are.
        if let (true, Some(values)) = (self.unit_output.get(&(width, height)) == Some(&true), alphas.as_slice()) {
            return Ok(Mask::new(width, height, copy_floats(values)));
        }
        // The output is contiguous, so clamp through a plain slice, which the compiler can
        // vectorize. A strided view falls back to the ndarray iterator, filled with a push loop:
        // over that iterator, with rustc 1.100, a push loop measured about 1.2% fewer
        // instructions per frame than map(..).collect() in scripts/autoresearch-bench.sh.
        let data: Vec<f32> = match alphas.as_slice() {
            Some(values) => values.iter().map(|v| v.clamp(0.0, 1.0)).collect(),
            None => {
                let mut data = Vec::with_capacity(width * height);
                for v in alphas.iter() {
                    data.push(v.clamp(0.0, 1.0));
                }
                data
            }
        };
        Ok(Mask::new(width, height, data))
    }
}

/// `values.to_vec()` through AVX loads and stores where AVX is there. glibc copies a buffer
/// this size with `rep movsb`, which valgrind counts as one instruction per byte.
fn copy_floats(values: &[f32]) -> Vec<f32> {
    #[cfg(target_arch = "x86_64")]
    if has_avx() {
        let n = values.len();
        let mut out = Vec::with_capacity(n);
        // SAFETY: AVX is present; `out` has room for `n` floats, all written before `set_len`.
        unsafe {
            copy_floats_avx(values.as_ptr(), out.as_mut_ptr(), n);
            out.set_len(n);
        }
        return out;
    }
    values.to_vec()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn copy_floats_avx(src: *const f32, dst: *mut f32, n: usize) {
    use std::arch::x86_64::*;
    let mut i = 0;
    while i + 32 <= n {
        let (a, b, c, d) = (_mm256_loadu_ps(src.add(i)), _mm256_loadu_ps(src.add(i + 8)), _mm256_loadu_ps(src.add(i + 16)), _mm256_loadu_ps(src.add(i + 24)));
        _mm256_storeu_ps(dst.add(i), a);
        _mm256_storeu_ps(dst.add(i + 8), b);
        _mm256_storeu_ps(dst.add(i + 16), c);
        _mm256_storeu_ps(dst.add(i + 24), d);
        i += 32;
    }
    while i < n {
        *dst.add(i) = *src.add(i);
        i += 1;
    }
}

fn onnx_loader() -> tract_onnx::Onnx {
    // The export records intermediate shapes for its native size; they would contradict any
    // other input size, so tract re-derives them.
    tract_onnx::onnx().with_ignore_output_shapes(true).with_ignore_value_info(true)
}

fn native_input_size(proto: &pb::ModelProto) -> Result<(usize, usize)> {
    use pb::tensor_shape_proto::dimension::Value;
    let graph = proto.graph.as_ref().context("model has no graph")?;
    let input = graph.input.first().context("model has no input")?;
    let Some(pb::type_proto::Value::TensorType(t)) = input.r#type.as_ref().and_then(|t| t.value.as_ref()) else {
        bail!("model input is not a tensor");
    };
    let dims: Vec<Option<i64>> = t
        .shape
        .as_ref()
        .context("model input has no shape")?
        .dim
        .iter()
        .map(|d| match d.value {
            Some(Value::DimValue(v)) => Some(v),
            _ => None,
        })
        .collect();
    match dims.as_slice() {
        [_, Some(3), Some(h), Some(w)] => Ok((*w as usize, *h as usize)),
        _ => bail!("expected an NCHW RGB input, got {dims:?}"),
    }
}

/// Size of an encoder level `level` stride-2 steps below `n`, with "same" padding.
fn level_size(mut n: usize, level: u32) -> usize {
    for _ in 0..level {
        n = n.div_ceil(2);
    }
    n
}

/// Points every decoder `Resize` at the size of the encoder level it rejoins for an input
/// of `size`, where the export fixed it for `native`.
fn retarget_decoder(proto: &mut pb::ModelProto, native: (usize, usize), size: (usize, usize)) -> Result<()> {
    let graph = proto.graph.as_mut().context("model has no graph")?;
    let concat_by_output: HashMap<String, Vec<String>> = graph
        .node
        .iter()
        .filter(|n| n.op_type == "Concat")
        .map(|n| (n.output[0].clone(), n.input.clone()))
        .collect();
    let mut targets = Vec::new();
    for node in graph.node.iter().filter(|n| n.op_type == "Resize") {
        let sizes = node.input.get(3).filter(|s| !s.is_empty()).context("Resize without a sizes input")?;
        let parts = concat_by_output.get(sizes).context("Resize sizes do not come from a Concat")?;
        targets.push(parts.get(1).context("Resize sizes Concat has one input")?.clone());
    }
    ensure!(!targets.is_empty(), "model has no decoder Resize to retarget");
    for name in targets {
        let init = graph
            .initializer
            .iter_mut()
            .find(|t| t.name == name)
            .with_context(|| format!("Resize target {name} is not a constant"))?;
        let values: Vec<i64> = if !init.int64_data.is_empty() {
            init.int64_data.clone()
        } else {
            init.raw_data.as_chunks::<8>().0.iter().map(|&c| i64::from_le_bytes(c)).collect()
        };
        let [h, w] = values[..] else { bail!("Resize target {name} is not [height, width]") };
        let level = (1..=6)
            .find(|&l| level_size(native.1, l) as i64 == h && level_size(native.0, l) as i64 == w)
            .with_context(|| format!("Resize target {name} = {h}x{w} matches no encoder level"))?;
        let new = [level_size(size.1, level) as i64, level_size(size.0, level) as i64];
        init.int64_data.clear();
        init.raw_data = new.iter().flat_map(|v| v.to_le_bytes()).collect();
    }
    Ok(())
}

/// Replaces each ONNX `Resize` left in an optimized model with [`FastResize`], which does the
/// same sums in the same order (so the same bits) without tract's per-element overhead. Only
/// the attributes this model uses are taken (linear, no antialias, no exclude_outside, a
/// coordinate mode tract shares between its ONNX and core ops); any other Resize stays as is.
fn swap_in_fast_resize(proto: &pb::ModelProto, model: &mut TypedModel) -> Result<usize> {
    let graph = proto.graph.as_ref().context("model has no graph")?;
    let mut swapped = 0;
    for id in 0..model.nodes.len() {
        if model.nodes[id].op.name() != "Resize" {
            continue;
        }
        let Some(onnx) = graph.node.iter().find(|n| n.op_type == "Resize" && n.name == model.nodes[id].name) else {
            continue;
        };
        let Some(op) = linear_resize(onnx) else { continue };
        let input = model.outlet_fact(model.nodes[id].inputs[0])?;
        let output = &model.nodes[id].outputs[0].fact;
        let (Some(i), Some(o)) = (input.shape.as_concrete(), output.shape.as_concrete()) else { continue };
        // tract drops the batch axis of 1, so the decoder's tensors arrive as CHW on x86 and
        // mostly as HWC (channel last) on arm64; FastResize::new finds the two resized axes.
        if input.datum_type != f32::datum_type() {
            continue;
        }
        let Some(fast) = FastResize::new(&op, i, o)? else { continue };
        model.nodes[id].op = Box::new(fast);
        swapped += 1;
    }
    Ok(swapped)
}

/// Swaps tract's same-shape f32 `Add` and `Mul` nodes (`OptBinUnicast`) for [`OwnedBin`]. Returns
/// how many it swapped.
fn swap_in_owned_bin(model: &mut TypedModel) -> Result<usize> {
    let mut swapped = 0;
    for id in 0..model.nodes.len() {
        let kind = match model.nodes[id].op.name().as_ref() {
            "OptAddUnicast" => BinKind::Add,
            "OptMulUnicast" => BinKind::Mul,
            _ => continue,
        };
        let node = &model.nodes[id];
        if node.inputs.len() != 2 {
            continue;
        }
        let a = model.outlet_fact(node.inputs[0])?;
        let b = model.outlet_fact(node.inputs[1])?;
        let out = &node.outputs[0].fact;
        let f32_dt = f32::datum_type();
        if a.datum_type != f32_dt || b.datum_type != f32_dt || out.datum_type != f32_dt {
            continue;
        }
        let (Some(sa), Some(sb), Some(so)) = (a.shape.as_concrete(), b.shape.as_concrete(), out.shape.as_concrete())
        else {
            continue;
        };
        if sa != sb || sa != so {
            continue;
        }
        let shape = sa.to_vec();
        model.nodes[id].op = Box::new(OwnedBin { kind, shape });
        swapped += 1;
    }
    Ok(swapped)
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
enum BinKind {
    Add,
    Mul,
}

impl BinKind {
    #[inline(always)]
    fn apply(self, x: f32, y: f32) -> f32 {
        match self {
            BinKind::Add => x + y,
            BinKind::Mul => x * y,
        }
    }
}

/// An element-wise f32 `a + b` or `a * b` on two inputs of the same shape. tract's
/// `OptBinUnicast` takes ownership of `a` and computes in place, so when `a` is still needed by
/// another node (a skip connection) it first deep-copies it. This writes into whichever input
/// it owns, or into a fresh uninitialized tensor when both are shared, so no input is copied.
/// Each output is the one IEEE operation `a[i] op b[i]`; add and multiply are commutative to the
/// bit, so the result does not depend on which buffer receives it.
#[derive(Clone, Debug, Hash, PartialEq, Eq)]
struct OwnedBin {
    kind: BinKind,
    shape: Vec<usize>,
}

impl OwnedBin {
    fn natural(&self, t: &Tensor) -> bool {
        t.datum_type() == f32::datum_type()
            && t.shape() == &self.shape[..]
            && t.len() == self.shape.iter().product::<usize>()
            && t.strides() == &*Tensor::natural_strides(t.shape())
    }

    /// `dst[i] = dst[i] op src[i]` when `dst_is_a`, else `dst[i] = src[i] op dst[i]`.
    fn in_place(&self, dst: &mut [f32], src: &[f32], dst_is_a: bool) {
        let k = self.kind;
        #[cfg(target_arch = "x86_64")]
        if has_avx() {
            let n = dst.len().min(src.len());
            let d = dst.as_mut_ptr();
            let (a, b) = if dst_is_a { (d as *const f32, src.as_ptr()) } else { (src.as_ptr(), d as *const f32) };
            // SAFETY: AVX is present; `d`, `a` and `b` hold `n` floats, and `d` is `a` or `b`.
            unsafe { bin_avx_kind(k, d, a, b, n) };
            return;
        }
        if dst_is_a {
            for (d, s) in dst.iter_mut().zip(src) {
                *d = k.apply(*d, *s);
            }
        } else {
            for (d, s) in dst.iter_mut().zip(src) {
                *d = k.apply(*s, *d);
            }
        }
    }
}

/// `out[i] = a[i] op b[i]` for `i < n`, eight floats at a time with AVX: the same one IEEE add
/// or multiply per element, `a` as the first operand. `out` may be `a` or `b` (each element is
/// read before it is written).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn bin_avx<const MUL: bool>(out: *mut f32, a: *const f32, b: *const f32, n: usize) {
    use std::arch::x86_64::*;
    let op = |x: __m256, y: __m256| if MUL { _mm256_mul_ps(x, y) } else { _mm256_add_ps(x, y) };
    let mut i = 0;
    while i + 32 <= n {
        let r0 = op(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i)));
        let r1 = op(_mm256_loadu_ps(a.add(i + 8)), _mm256_loadu_ps(b.add(i + 8)));
        let r2 = op(_mm256_loadu_ps(a.add(i + 16)), _mm256_loadu_ps(b.add(i + 16)));
        let r3 = op(_mm256_loadu_ps(a.add(i + 24)), _mm256_loadu_ps(b.add(i + 24)));
        _mm256_storeu_ps(out.add(i), r0);
        _mm256_storeu_ps(out.add(i + 8), r1);
        _mm256_storeu_ps(out.add(i + 16), r2);
        _mm256_storeu_ps(out.add(i + 24), r3);
        i += 32;
    }
    while i + 8 <= n {
        _mm256_storeu_ps(out.add(i), op(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i))));
        i += 8;
    }
    while i < n {
        *out.add(i) = if MUL { *a.add(i) * *b.add(i) } else { *a.add(i) + *b.add(i) };
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn bin_avx_kind(k: BinKind, out: *mut f32, a: *const f32, b: *const f32, n: usize) {
    match k {
        BinKind::Add => bin_avx::<false>(out, a, b, n),
        BinKind::Mul => bin_avx::<true>(out, a, b, n),
    }
}

impl Op for OwnedBin {
    fn name(&self) -> StaticName {
        "OwnedBin".into()
    }

    op_as_typed_op!();
}

impl EvalOp for OwnedBin {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let (a, b) = args_2!(inputs);
        if !self.natural(&a) || !self.natural(&b) {
            use tract_onnx::tract_core::ops::binary::BinMiniOp;
            let c = match self.kind {
                BinKind::Add => tract_onnx::tract_core::ops::math::Add.eval(a, b, f32::datum_type())?,
                BinKind::Mul => tract_onnx::tract_core::ops::math::Mul.eval(a, b, f32::datum_type())?,
            };
            return Ok(tvec!(c.into_tvalue()));
        }
        let (mut dst, src, dst_is_a) = if a.is_exclusive() {
            (a.into_tensor(), b, true)
        } else if b.is_exclusive() {
            (b.into_tensor(), a, false)
        } else {
            // SAFETY: f32 has no invalid bit patterns, and every value is written below.
            let mut out = unsafe { Tensor::uninitialized::<f32>(&self.shape)? };
            {
                let av = a.try_as_plain_ram()?;
                let bv = b.try_as_plain_ram()?;
                let mut ov = out.try_as_plain_ram_mut()?;
                let k = self.kind;
                let (o, x, y) = (ov.as_slice_mut::<f32>()?, av.as_slice::<f32>()?, bv.as_slice::<f32>()?);
                #[cfg(target_arch = "x86_64")]
                if has_avx() {
                    let n = o.len().min(x.len()).min(y.len());
                    // SAFETY: AVX is present and all three hold `n` floats.
                    unsafe { bin_avx_kind(k, o.as_mut_ptr(), x.as_ptr(), y.as_ptr(), n) };
                    return Ok(tvec!(out.into_tvalue()));
                }
                for ((o, x), y) in o.iter_mut().zip(x).zip(y) {
                    *o = k.apply(*x, *y);
                }
            }
            return Ok(tvec!(out.into_tvalue()));
        };
        {
            let sv = src.try_as_plain_ram()?;
            let mut dv = dst.try_as_plain_ram_mut()?;
            self.in_place(dv.as_slice_mut::<f32>()?, sv.as_slice::<f32>()?, dst_is_a);
        }
        Ok(tvec!(dst.into_tvalue()))
    }
}

impl TypedOp for OwnedBin {
    fn output_facts(&self, _inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        Ok(tvec!(f32::fact(&self.shape)))
    }

    as_op!();
}

/// Swaps tract's f32 `HardSwish` for [`FastHardSwish`], only on a host where tract runs its
/// generic kernel (`generic_hardswish_f32_4n`, four floats at a time through the scalar path)
/// and AVX is there. Returns how many it swapped.
fn swap_in_fast_hard_swish(model: &mut TypedModel) -> Result<usize> {
    use tract_onnx::tract_core::ops::element_wise::ElementWiseOp;
    use tract_onnx::tract_core::ops::nn::HardSwish;
    use tract_onnx::tract_core::tract_linalg::routines::Func;
    if !has_avx() || Func::Hardswish.ew_f32()?.name() != "generic_hardswish_f32_4n" {
        return Ok(0);
    }
    let mut swapped = 0;
    for id in 0..model.nodes.len() {
        let Some(ew) = model.nodes[id].op_as::<ElementWiseOp>() else { continue };
        if ew.0.downcast_ref::<HardSwish>().is_none() || ew.1.is_some() || model.nodes[id].inputs.len() != 1 {
            continue;
        }
        let input = model.outlet_fact(model.nodes[id].inputs[0])?;
        if input.datum_type != f32::datum_type() || model.nodes[id].outputs[0].fact.datum_type != f32::datum_type() {
            continue;
        }
        model.nodes[id].op = Box::new(FastHardSwish);
        swapped += 1;
    }
    Ok(swapped)
}

/// tract's generic f32 hard swish, `x * (x + 3).clamp(0, 6) * (1 / 6)` evaluated left to right,
/// eight floats at a time with AVX. In place on the input when it owns it, as tract does.
#[derive(Clone, Debug, Hash, PartialEq, Eq)]
struct FastHardSwish;

/// One value of tract's `generic_hardswish_f32_4n`, with the same operations in the same order.
#[inline(always)]
fn hard_swish_scalar(x: f32) -> f32 {
    const INV6: f32 = 1.0 / 6.0;
    let relu6 = (x + 3.0).clamp(0.0, 6.0);
    x * relu6 * INV6
}

/// [`hard_swish_scalar`] over the slice. `clamp(0, 6)` is `max(0, t)` then `min(6, .)` with the
/// constant first, so a NaN `t` passes through as `f32::clamp` lets it (vmaxps/vminps return
/// their second operand when either is NaN); for any other `t`, -0.0 included, the two agree.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn hard_swish_avx(x: &mut [f32]) {
    use std::arch::x86_64::*;
    let (three, six, zero, inv6) = (_mm256_set1_ps(3.0), _mm256_set1_ps(6.0), _mm256_setzero_ps(), _mm256_set1_ps(1.0 / 6.0));
    let n = x.len();
    let p = x.as_mut_ptr();
    let one = |v: __m256| hard_swish_v_with(v, three, six, zero, inv6);
    let mut i = 0;
    while i + 32 <= n {
        let (a, b, c, d) = (_mm256_loadu_ps(p.add(i)), _mm256_loadu_ps(p.add(i + 8)), _mm256_loadu_ps(p.add(i + 16)), _mm256_loadu_ps(p.add(i + 24)));
        _mm256_storeu_ps(p.add(i), one(a));
        _mm256_storeu_ps(p.add(i + 8), one(b));
        _mm256_storeu_ps(p.add(i + 16), one(c));
        _mm256_storeu_ps(p.add(i + 24), one(d));
        i += 32;
    }
    while i + 8 <= n {
        _mm256_storeu_ps(p.add(i), one(_mm256_loadu_ps(p.add(i))));
        i += 8;
    }
    for v in &mut x[i..] {
        *v = hard_swish_scalar(*v);
    }
}

/// One vector of [`hard_swish_avx`], the constants given.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
#[inline]
unsafe fn hard_swish_v_with(v: std::arch::x86_64::__m256, three: std::arch::x86_64::__m256, six: std::arch::x86_64::__m256, zero: std::arch::x86_64::__m256, inv6: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let r = _mm256_min_ps(six, _mm256_max_ps(zero, _mm256_add_ps(v, three)));
    _mm256_mul_ps(_mm256_mul_ps(v, r), inv6)
}

/// One vector of [`hard_swish_avx`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
#[inline]
unsafe fn hard_swish_v(v: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    hard_swish_v_with(v, _mm256_set1_ps(3.0), _mm256_set1_ps(6.0), _mm256_setzero_ps(), _mm256_set1_ps(1.0 / 6.0))
}

/// The operations of tract's `arm64simd_hardswish_f32_8n`, 32 floats a turn rather than 8.
///
/// # Safety
/// `x` is a multiple of 32 long.
#[cfg(target_arch = "aarch64")]
unsafe fn hard_swish_neon(x: &mut [f32]) {
    let turns = x.len() / 32;
    if turns == 0 {
        return;
    }
    unsafe {
        std::arch::asm!(
            "dup v0.4s, {three:v}.s[0]",
            "dup v1.4s, {six:v}.s[0]",
            "dup v2.4s, {inv6:v}.s[0]",
            "movi v3.4s, #0",
            "2:",
            "ldp q4, q5, [{p}]",
            "ldp q6, q7, [{p}, #32]",
            "ldp q16, q17, [{p}, #64]",
            "ldp q18, q19, [{p}, #96]",
            "fadd v20.4s, v4.4s, v0.4s",
            "fadd v21.4s, v5.4s, v0.4s",
            "fadd v22.4s, v6.4s, v0.4s",
            "fadd v23.4s, v7.4s, v0.4s",
            "fadd v24.4s, v16.4s, v0.4s",
            "fadd v25.4s, v17.4s, v0.4s",
            "fadd v26.4s, v18.4s, v0.4s",
            "fadd v27.4s, v19.4s, v0.4s",
            "fmin v20.4s, v20.4s, v1.4s",
            "fmin v21.4s, v21.4s, v1.4s",
            "fmin v22.4s, v22.4s, v1.4s",
            "fmin v23.4s, v23.4s, v1.4s",
            "fmin v24.4s, v24.4s, v1.4s",
            "fmin v25.4s, v25.4s, v1.4s",
            "fmin v26.4s, v26.4s, v1.4s",
            "fmin v27.4s, v27.4s, v1.4s",
            "fmax v20.4s, v20.4s, v3.4s",
            "fmax v21.4s, v21.4s, v3.4s",
            "fmax v22.4s, v22.4s, v3.4s",
            "fmax v23.4s, v23.4s, v3.4s",
            "fmax v24.4s, v24.4s, v3.4s",
            "fmax v25.4s, v25.4s, v3.4s",
            "fmax v26.4s, v26.4s, v3.4s",
            "fmax v27.4s, v27.4s, v3.4s",
            "fmul v20.4s, v20.4s, v4.4s",
            "fmul v21.4s, v21.4s, v5.4s",
            "fmul v22.4s, v22.4s, v6.4s",
            "fmul v23.4s, v23.4s, v7.4s",
            "fmul v24.4s, v24.4s, v16.4s",
            "fmul v25.4s, v25.4s, v17.4s",
            "fmul v26.4s, v26.4s, v18.4s",
            "fmul v27.4s, v27.4s, v19.4s",
            "fmul v20.4s, v20.4s, v2.4s",
            "fmul v21.4s, v21.4s, v2.4s",
            "fmul v22.4s, v22.4s, v2.4s",
            "fmul v23.4s, v23.4s, v2.4s",
            "fmul v24.4s, v24.4s, v2.4s",
            "fmul v25.4s, v25.4s, v2.4s",
            "fmul v26.4s, v26.4s, v2.4s",
            "fmul v27.4s, v27.4s, v2.4s",
            "stp q22, q23, [{p}, #32]",
            "stp q24, q25, [{p}, #64]",
            "stp q26, q27, [{p}, #96]",
            "stp q20, q21, [{p}], #128",
            "subs {n}, {n}, #1",
            "b.ne 2b",
            three = in(vreg) 3.0f32,
            six = in(vreg) 6.0f32,
            inv6 = in(vreg) 1.0f32 / 6.0f32,
            n = inout(reg) turns => _,
            p = inout(reg) x.as_mut_ptr() => _,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _, out("v6") _, out("v7") _,
            out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _, out("v21") _, out("v22") _, out("v23") _,
            out("v24") _, out("v25") _, out("v26") _, out("v27") _,
            options(nostack),
        );
    }
}

/// Swaps the f32 `HardSwish` nodes left in the plan for [`FastHardSwish`] where tract runs its
/// NEON kernel. Last of the swaps, so that none of the folds made for x86 takes them. Returns how
/// many it swapped.
#[cfg(target_arch = "aarch64")]
fn swap_in_neon_hard_swish(model: &mut TypedModel) -> Result<usize> {
    use tract_onnx::tract_core::ops::element_wise::ElementWiseOp;
    use tract_onnx::tract_core::ops::nn::HardSwish;
    use tract_onnx::tract_core::tract_linalg::routines::Func;
    if Func::Hardswish.ew_f32()?.name() != "arm64simd_hardswish_f32_8n" {
        return Ok(0);
    }
    let f32_dt = f32::datum_type();
    let mut swapped = 0;
    for id in 0..model.nodes.len() {
        let node = &model.nodes[id];
        let Some(ew) = node.op_as::<ElementWiseOp>() else { continue };
        if ew.0.downcast_ref::<HardSwish>().is_none() || ew.1.is_some() || node.inputs.len() != 1 {
            continue;
        }
        if model.outlet_fact(node.inputs[0])?.datum_type != f32_dt || node.outputs[0].fact.datum_type != f32_dt {
            continue;
        }
        model.nodes[id].op = Box::new(FastHardSwish);
        swapped += 1;
    }
    Ok(swapped)
}

fn hard_swish_in_place(x: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if has_avx() {
        // SAFETY: AVX is present (checked at run time).
        unsafe { hard_swish_avx(x) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    let x = {
        let (blocks, rest) = x.split_at_mut(x.len() / 32 * 32);
        // SAFETY: NEON is always there on aarch64, and `blocks` is a multiple of 32 long.
        unsafe { hard_swish_neon(blocks) };
        rest
    };
    for v in x {
        *v = hard_swish_scalar(*v);
    }
}

/// Swaps tract's f32 `Reduce<Mean>` over two or more trailing axes (not the first) for
/// [`FastMean`]. tract sums those through ndarray's `sum_axis`, one `unrolled_fold` per row, on
/// every host, so the swap needs no gate. Returns how many it swapped.
fn swap_in_fast_mean(model: &mut TypedModel) -> Result<usize> {
    use tract_onnx::tract_core::ops::nn::{Reduce, Reducer};
    let mut swapped = 0;
    for id in 0..model.nodes.len() {
        let Some(op) = model.nodes[id].op_as::<Reduce>() else { continue };
        if op.reducer != Reducer::Mean || model.nodes[id].inputs.len() != 1 {
            continue;
        }
        let input = model.outlet_fact(model.nodes[id].inputs[0])?;
        let out = &model.nodes[id].outputs[0].fact;
        if input.datum_type != f32::datum_type() || out.datum_type != f32::datum_type() {
            continue;
        }
        let Some(shape) = input.shape.as_concrete() else { continue };
        let rank = shape.len();
        let mut axes = op.axes.to_vec();
        axes.sort_unstable();
        axes.dedup();
        if axes.len() != op.axes.len() || axes.len() < 2 || axes[0] == 0 || axes != (axes[0]..rank).collect::<Vec<_>>() {
            continue;
        }
        let row: usize = shape[axes[0]..].iter().product();
        let rows: usize = shape[..axes[0]].iter().product();
        if row < 2 || rows == 0 {
            continue;
        }
        let output: Vec<usize> = shape.iter().enumerate().map(|(i, &d)| if i >= axes[0] { 1 } else { d }).collect();
        if out.shape.as_concrete() != Some(&output[..]) {
            continue;
        }
        model.nodes[id].op = Box::new(FastMean { rows, row, output });
        swapped += 1;
    }
    Ok(swapped)
}

/// The mean of each row of `row` floats, as tract's `Reducer::Mean` computes it over trailing
/// axes: ndarray's `unrolled_fold` sum (eight partial sums from 0.0, combined as
/// `((0 + (p0 + p4)) + (p1 + p5)) + (p2 + p6)) + (p3 + p7)`, then the leftover floats in
/// order), times `rows as f32 / (rows * row) as f32`. The eight partial sums are the eight
/// lanes of one AVX register.
#[derive(Clone, Debug, Hash, PartialEq, Eq)]
struct FastMean {
    rows: usize,
    row: usize,
    output: Vec<usize>,
}

/// ndarray's `numeric_util::unrolled_fold(xs, f32::zero, f32::add)`.
fn unrolled_sum(mut xs: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    let mut p = [0.0f32; 8];
    while xs.len() >= 8 {
        for k in 0..8 {
            p[k] += xs[k];
        }
        xs = &xs[8..];
    }
    acc += p[0] + p[4];
    acc += p[1] + p[5];
    acc += p[2] + p[6];
    acc += p[3] + p[7];
    for &x in xs {
        acc += x;
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn unrolled_sum_avx(xs: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let (n, p) = (xs.len(), xs.as_ptr());
    let mut acc = _mm256_setzero_ps();
    let mut i = 0;
    while i + 32 <= n {
        acc = _mm256_add_ps(acc, _mm256_loadu_ps(p.add(i)));
        acc = _mm256_add_ps(acc, _mm256_loadu_ps(p.add(i + 8)));
        acc = _mm256_add_ps(acc, _mm256_loadu_ps(p.add(i + 16)));
        acc = _mm256_add_ps(acc, _mm256_loadu_ps(p.add(i + 24)));
        i += 32;
    }
    while i + 8 <= n {
        acc = _mm256_add_ps(acc, _mm256_loadu_ps(p.add(i)));
        i += 8;
    }
    let pairs = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps::<1>(acc));
    let mut q = [0.0f32; 4];
    _mm_storeu_ps(q.as_mut_ptr(), pairs);
    let mut s = 0.0f32;
    s += q[0];
    s += q[1];
    s += q[2];
    s += q[3];
    for &x in &xs[i..] {
        s += x;
    }
    s
}

impl Op for FastMean {
    fn name(&self) -> StaticName {
        "FastMean".into()
    }

    op_as_typed_op!();
}

impl EvalOp for FastMean {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let input = &inputs[0];
        let contiguous = input.strides() == &*Tensor::natural_strides(input.shape()) && input.len() == self.rows * self.row;
        let input_owned;
        let input: &Tensor = if contiguous {
            input
        } else {
            input_owned = input.to_plain_array_view::<f32>()?.as_standard_layout().into_owned().into_tensor();
            &input_owned
        };
        let xv = input.try_as_plain_ram()?;
        let x = xv.as_slice::<f32>()?;
        ensure!(x.len() == self.rows * self.row, "FastMean input size changed");
        let norm = self.rows as f32 / x.len() as f32;
        // SAFETY: f32 has no invalid bit patterns, and every output is written below.
        let mut out = unsafe { Tensor::uninitialized::<f32>(&self.output)? };
        {
            let mut ov = out.try_as_plain_ram_mut()?;
            #[cfg(target_arch = "x86_64")]
            let avx = has_avx();
            for (o, xs) in ov.as_slice_mut::<f32>()?.iter_mut().zip(x.chunks_exact(self.row)) {
                #[cfg(target_arch = "x86_64")]
                let sum = if avx {
                    // SAFETY: AVX is present.
                    unsafe { unrolled_sum_avx(xs) }
                } else {
                    unrolled_sum(xs)
                };
                #[cfg(not(target_arch = "x86_64"))]
                let sum = unrolled_sum(xs);
                *o = sum * norm;
            }
        }
        Ok(tvec!(out.into_tvalue()))
    }
}

impl TypedOp for FastMean {
    fn output_facts(&self, _inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        Ok(tvec!(f32::fact(&self.output)))
    }

    as_op!();
}

/// Swaps tract's f32 multiply and max by a per-block scalar (`OptBinByScalar`) for
/// [`FastByScalar`], on x86-64 with AVX where tract's kernel for the op is the generic one
/// (`SMulByScalar4`, `SMaxByScalar4`). Returns how many it swapped.
fn swap_in_fast_by_scalar(model: &mut TypedModel) -> Result<usize> {
    use tract_onnx::tract_core::ops::binary::OptBinByScalar;
    use tract_onnx::tract_core::tract_linalg::{isa, routines, BinOp};
    if !has_avx() {
        return Ok(0);
    }
    let generic = |op: BinOp, name: &str| {
        routines::best_for(routines::Func::BinByScalar(op), f32::datum_type(), &isa::native()).is_some_and(|r| r.name() == name)
    };
    let (mul_ok, max_ok) = (generic(BinOp::Mul, "SMulByScalar4"), generic(BinOp::Max, "SMaxByScalar4"));
    let mut swapped = 0;
    for id in 0..model.nodes.len() {
        let Some(op) = model.nodes[id].op_as::<OptBinByScalar>() else { continue };
        let kind = match op.linalg_op {
            BinOp::Mul if mul_ok => ScalarKind::Mul,
            BinOp::Max if max_ok => ScalarKind::Max,
            _ => continue,
        };
        let node = &model.nodes[id];
        if node.inputs.len() != 2 {
            continue;
        }
        let (a, b) = (model.outlet_fact(node.inputs[0])?, model.outlet_fact(node.inputs[1])?);
        let f32_dt = f32::datum_type();
        if a.datum_type != f32_dt || b.datum_type != f32_dt || node.outputs[0].fact.datum_type != f32_dt {
            continue;
        }
        model.nodes[id].op = Box::new(FastByScalar { kind });
        swapped += 1;
    }
    Ok(swapped)
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
enum ScalarKind {
    Mul,
    Max,
}

/// tract's `OptBinByScalar` for f32 `a * s` and `max(a, s)`, `s` one value of `b` per block of
/// `a`: in place on `a` (copied only if shared), blocks shorter than 16 floats through tract's
/// own loop (`x * s`, `if x > s { x } else { s }`), longer ones as its generic kernels compute
/// them, eight floats at a time with AVX: `x * s` with `x` as the first source (the operand
/// order of tract's compiled kernel, which decides the NaN returned when both are NaN), and
/// `x.max(s)` as rustc lowered it there: `x` if `s` is NaN, else `if x > s { x } else { s }`
/// (vmaxps x, s).
#[derive(Clone, Debug, Hash, PartialEq, Eq)]
struct FastByScalar {
    kind: ScalarKind,
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn by_scalar_avx(kind: ScalarKind, x: &mut [f32], s: f32) {
    use std::arch::x86_64::*;
    if kind == ScalarKind::Max && s.is_nan() {
        return;
    }
    let sv = _mm256_set1_ps(s);
    let op = |v: __m256| match kind {
        ScalarKind::Mul => {
            // `x * s` with `x` as the first source, as in tract's compiled kernel: LLVM would
            // be free to swap the operands of a plain multiply, which only changes which NaN
            // comes back when both are NaN.
            let r: __m256;
            std::arch::asm!("vmulps {r}, {x}, {s}", r = lateout(ymm_reg) r, x = in(ymm_reg) v, s = in(ymm_reg) sv, options(pure, nomem, nostack, preserves_flags));
            r
        }
        ScalarKind::Max => _mm256_max_ps(v, sv),
    };
    let (n, p) = (x.len(), x.as_mut_ptr());
    let mut i = 0;
    while i + 32 <= n {
        let (a, b, c, d) = (_mm256_loadu_ps(p.add(i)), _mm256_loadu_ps(p.add(i + 8)), _mm256_loadu_ps(p.add(i + 16)), _mm256_loadu_ps(p.add(i + 24)));
        _mm256_storeu_ps(p.add(i), op(a));
        _mm256_storeu_ps(p.add(i + 8), op(b));
        _mm256_storeu_ps(p.add(i + 16), op(c));
        _mm256_storeu_ps(p.add(i + 24), op(d));
        i += 32;
    }
    while i + 8 <= n {
        _mm256_storeu_ps(p.add(i), op(_mm256_loadu_ps(p.add(i))));
        i += 8;
    }
    for v in &mut x[i..] {
        *v = by_scalar_kernel(kind, *v, s);
    }
}

/// One value of tract's generic by-scalar kernel.
#[inline(always)]
fn by_scalar_kernel(kind: ScalarKind, x: f32, s: f32) -> f32 {
    match kind {
        ScalarKind::Mul => x * s,
        ScalarKind::Max => {
            if s.is_nan() || x > s {
                x
            } else {
                s
            }
        }
    }
}

impl Op for FastByScalar {
    fn name(&self) -> StaticName {
        "FastByScalar".into()
    }

    op_as_typed_op!();
}

impl EvalOp for FastByScalar {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        use tract_onnx::tract_core::ops::binary::BinMiniOp;
        let (a, b) = args_2!(inputs);
        let natural = |t: &Tensor| t.len() == t.shape().iter().product::<usize>() && t.strides() == &*Tensor::natural_strides(t.shape());
        let first_unary_axis = b.shape().iter().enumerate().rev().take_while(|&(_, &d)| d == 1).map(|(i, _)| i).last();
        let blocks = first_unary_axis.map(|f| a.shape()[..f].iter().product::<usize>());
        let ok = natural(&a) && natural(&b) && a.datum_type() == f32::datum_type() && b.datum_type() == f32::datum_type();
        let (Some(n_blocks), true) = (blocks, ok) else {
            let c = match self.kind {
                ScalarKind::Mul => tract_onnx::tract_core::ops::math::Mul.eval(a, b, f32::datum_type())?,
                ScalarKind::Max => tract_onnx::tract_core::ops::math::Max.eval(a, b, f32::datum_type())?,
            };
            return Ok(tvec!(c.into_tvalue()));
        };
        let mut a = a.into_tensor();
        if a.len() == 0 {
            return Ok(tvec!(a.into_tvalue()));
        }
        let period = a.len().checked_div(n_blocks).unwrap_or(0);
        ensure!(period > 0 && b.len() == n_blocks && a.len() == period * n_blocks, "FastByScalar shapes do not match");
        {
            let bv = b.try_as_plain_ram()?;
            let bs = bv.as_slice::<f32>()?;
            let mut av = a.try_as_plain_ram_mut()?;
            let x = av.as_slice_mut::<f32>()?;
            if period > 1 && period < 16 {
                for (c, &s) in x.chunks_exact_mut(period).zip(bs) {
                    match self.kind {
                        ScalarKind::Mul => c.iter_mut().for_each(|x| *x *= s),
                        ScalarKind::Max => c.iter_mut().for_each(|x| *x = if *x > s { *x } else { s }),
                    }
                }
            } else {
                for (c, &s) in x.chunks_exact_mut(period).zip(bs) {
                    #[cfg(target_arch = "x86_64")]
                    // SAFETY: only swapped in where AVX is present.
                    unsafe {
                        by_scalar_avx(self.kind, c, s)
                    };
                    #[cfg(not(target_arch = "x86_64"))]
                    c.iter_mut().for_each(|x| *x = by_scalar_kernel(self.kind, *x, s));
                }
            }
        }
        Ok(tvec!(a.into_tvalue()))
    }
}

impl TypedOp for FastByScalar {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        Ok(tvec!(f32::fact(inputs[0].shape.clone())))
    }

    as_op!();
}

impl Op for FastHardSwish {
    fn name(&self) -> StaticName {
        "FastHardSwish".into()
    }

    op_as_typed_op!();
}

impl EvalOp for FastHardSwish {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, mut inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        // Like tract's ElementWiseOp: take the input (copied only if shared) and map its buffer.
        let mut t = inputs.remove(0).into_tensor();
        {
            let mut tv = t.try_as_plain_ram_mut()?;
            hard_swish_in_place(tv.as_slice_mut::<f32>()?);
        }
        Ok(tvec!(t.into_tvalue()))
    }
}

impl TypedOp for FastHardSwish {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        Ok(tvec!(inputs[0].clone().without_value()))
    }

    as_op!();
}

/// Folds the decoder's small element-wise passes into the node that alone reads their output:
/// a [`FastByScalar`] multiply read only by an [`OwnedBin`] add becomes one [`AddScaled`] pass
/// (still the multiply, then the add, with tract's operands in tract's order), and an
/// [`OwnedBin`] add read only by a [`FastMean`] becomes a [`MeanOfSum`] that adds on load
/// (each element still the one add `a + b`, summed in `unrolled_sum`'s order). Returns how many
/// nodes it folded away.
fn fuse_decoder_elementwise(model: &mut TypedModel) -> Result<usize> {
    let f32_dt = f32::datum_type();
    let sole_reader = |model: &TypedModel, outlet: OutletId| -> Option<usize> {
        let succ = &model.nodes[outlet.node].outputs[outlet.slot].successors;
        (model.nodes[outlet.node].outputs.len() == 1 && succ.len() == 1 && !model.outputs.contains(&outlet)).then(|| succ[0].node)
    };
    // Unlinks node `n` from its inputs and readers, so the graph no longer reaches it.
    let unlink = |model: &mut TypedModel, n: usize| {
        for (slot, i) in model.nodes[n].inputs.clone().into_iter().enumerate() {
            model.nodes[i.node].outputs[i.slot].successors.retain(|s| *s != InletId::new(n, slot));
        }
        model.nodes[n].inputs.clear();
        for o in &mut model.nodes[n].outputs {
            o.successors.clear();
        }
    };
    let mut folded = 0;
    for id in 0..model.nodes.len() {
        // A hard swish that alone reads the first conv: done on the conv's outputs as they are stored.
        if model.nodes[id].op_as::<FastSpatialConv>().is_some_and(|c| !c.hard_swish) {
            let Some(hs) = sole_reader(model, OutletId::new(id, 0)) else { continue };
            if model.nodes[hs].op_as::<FastHardSwish>().is_none() || model.nodes[hs].inputs.len() != 1 {
                continue;
            }
            let mut op = model.nodes[id].op_as::<FastSpatialConv>().unwrap().clone();
            op.hard_swish = true;
            model.nodes[id].op = Box::new(op);
            for inlet in model.nodes[hs].outputs[0].successors.clone() {
                model.add_edge(OutletId::new(id, 0), inlet)?;
            }
            for o in model.outputs.iter_mut().filter(|o| **o == OutletId::new(hs, 0)) {
                *o = OutletId::new(id, 0);
            }
            unlink(model, hs);
            folded += 1;
            continue;
        }
        // A multiply by a per-block scalar, read only by a same-shape add.
        if model.nodes[id].op_as::<FastByScalar>().is_some_and(|op| op.kind == ScalarKind::Mul) && model.nodes[id].inputs.len() == 2 {
            let Some(add) = sole_reader(model, OutletId::new(id, 0)) else { continue };
            let Some(op) = model.nodes[add].op_as::<OwnedBin>() else { continue };
            let node = &model.nodes[add];
            let shape = op.shape.clone();
            let mul_out = OutletId::new(id, 0);
            let (x, s) = (model.nodes[id].inputs[0], model.nodes[id].inputs[1]);
            if op.kind != BinKind::Add || node.inputs.len() != 2 || node.inputs[0] == node.inputs[1] {
                continue;
            }
            let scaled_first = node.inputs[0] == mul_out;
            let p = if scaled_first { node.inputs[1] } else { node.inputs[0] };
            let fits = |o: OutletId| model.outlet_fact(o).is_ok_and(|f| f.datum_type == f32_dt);
            if !fits(p) || !fits(x) || !fits(s) || model.outlet_fact(x)?.shape.as_concrete() != Some(&shape[..]) {
                continue;
            }
            unlink(model, id);
            model.add_edge(p, InletId::new(add, 0))?;
            model.add_edge(x, InletId::new(add, 1))?;
            model.add_edge(s, InletId::new(add, 2))?;
            model.nodes[add].op = Box::new(AddScaled { scaled_first, shape });
            folded += 1;
            continue;
        }
        // An add read only by a mean.
        if let Some(op) = model.nodes[id].op_as::<OwnedBin>() {
            if op.kind != BinKind::Add || model.nodes[id].inputs.len() != 2 {
                continue;
            }
            let shape = op.shape.clone();
            let Some(mean) = sole_reader(model, OutletId::new(id, 0)) else { continue };
            let Some(m) = model.nodes[mean].op_as::<FastMean>() else { continue };
            if m.rows * m.row != shape.iter().product::<usize>() || model.nodes[mean].inputs.len() != 1 {
                continue;
            }
            let mean_op = MeanOfSum { mean: m.clone(), shape };
            let (a, b) = (model.nodes[id].inputs[0], model.nodes[id].inputs[1]);
            unlink(model, id);
            model.add_edge(a, InletId::new(mean, 0))?;
            model.add_edge(b, InletId::new(mean, 1))?;
            model.nodes[mean].op = Box::new(mean_op);
            folded += 1;
        }
    }
    if folded > 0 {
        model.compact()?;
    }
    Ok(folded)
}

/// `p + x * s` (or `x * s + p`), the [`FastByScalar`] multiply of `x` by one value of `s` per
/// block, then the [`OwnedBin`] add with `p`, in one pass: each element the same IEEE multiply
/// (`x` the first source) and then the same add, operands in the order the add had them. Inputs
/// are `[p, x, s]`; writes into `p` or `x` when it owns one.
#[derive(Clone, Debug, Hash, PartialEq, Eq)]
struct AddScaled {
    /// The scaled value was the add's first operand.
    scaled_first: bool,
    shape: Vec<usize>,
}

/// `out[i] = p[i] + x[i] * s` (or `x[i] * s + p[i]`) for `i < n`, eight floats at a time: the
/// multiply as [`by_scalar_avx`] does it, the add as [`bin_avx`] does it. `out` may be `p` or `x`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn add_scaled_avx<const SCALED_FIRST: bool>(out: *mut f32, p: *const f32, x: *const f32, s: f32, n: usize) {
    use std::arch::x86_64::*;
    let sv = _mm256_set1_ps(s);
    let one = |pv: __m256, xv: __m256| {
        let m: __m256;
        std::arch::asm!("vmulps {r}, {x}, {s}", r = lateout(ymm_reg) m, x = in(ymm_reg) xv, s = in(ymm_reg) sv, options(pure, nomem, nostack, preserves_flags));
        if SCALED_FIRST {
            _mm256_add_ps(m, pv)
        } else {
            _mm256_add_ps(pv, m)
        }
    };
    let mut i = 0;
    while i + 32 <= n {
        let r0 = one(_mm256_loadu_ps(p.add(i)), _mm256_loadu_ps(x.add(i)));
        let r1 = one(_mm256_loadu_ps(p.add(i + 8)), _mm256_loadu_ps(x.add(i + 8)));
        let r2 = one(_mm256_loadu_ps(p.add(i + 16)), _mm256_loadu_ps(x.add(i + 16)));
        let r3 = one(_mm256_loadu_ps(p.add(i + 24)), _mm256_loadu_ps(x.add(i + 24)));
        _mm256_storeu_ps(out.add(i), r0);
        _mm256_storeu_ps(out.add(i + 8), r1);
        _mm256_storeu_ps(out.add(i + 16), r2);
        _mm256_storeu_ps(out.add(i + 24), r3);
        i += 32;
    }
    while i + 8 <= n {
        _mm256_storeu_ps(out.add(i), one(_mm256_loadu_ps(p.add(i)), _mm256_loadu_ps(x.add(i))));
        i += 8;
    }
    while i < n {
        let m = *x.add(i) * s;
        *out.add(i) = if SCALED_FIRST { m + *p.add(i) } else { *p.add(i) + m };
        i += 1;
    }
}

impl AddScaled {
    /// The two ops it replaces, one after the other.
    fn unfused(&self, p: TValue, x: TValue, s: TValue) -> TractResult<TVec<TValue>> {
        let m = FastByScalar { kind: ScalarKind::Mul }.eval(&EvalContext::out_of_plan(), tvec!(x, s))?.remove(0);
        let inputs = if self.scaled_first { tvec!(m, p) } else { tvec!(p, m) };
        OwnedBin { kind: BinKind::Add, shape: self.shape.clone() }.eval(&EvalContext::out_of_plan(), inputs)
    }
}

impl Op for AddScaled {
    fn name(&self) -> StaticName {
        "AddScaled".into()
    }

    op_as_typed_op!();
}

impl EvalOp for AddScaled {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let (p, x, s) = args_3!(inputs);
        let bin = OwnedBin { kind: BinKind::Add, shape: self.shape.clone() };
        // FastByScalar's blocks: one value of `s` per block of `x`, the block running over the
        // trailing axes where `s` has length 1.
        let first_unary_axis = s.shape().iter().enumerate().rev().take_while(|&(_, &d)| d == 1).map(|(i, _)| i).last();
        let natural_s = s.datum_type() == f32::datum_type() && s.len() == s.shape().iter().product::<usize>() && s.strides() == &*Tensor::natural_strides(s.shape());
        let n = x.len();
        let blocks = first_unary_axis.map(|f| x.shape()[..f].iter().product::<usize>());
        let period = blocks.and_then(|b| n.checked_div(b)).unwrap_or(0);
        if !has_avx() || !bin.natural(&p) || !bin.natural(&x) || !natural_s || n == 0 || period == 0 || blocks != Some(s.len()) || period * s.len() != n {
            return self.unfused(p, x, s);
        }
        let sv = s.try_as_plain_ram()?;
        let ss = sv.as_slice::<f32>()?;
        // The output buffer: `p` or `x` when owned (each element is read before it is written).
        let (mut dst, other, dst_is_p) = if p.is_exclusive() {
            (p.into_tensor(), x, true)
        } else if x.is_exclusive() {
            (x.into_tensor(), p, false)
        } else {
            // SAFETY: f32 has no invalid bit patterns, and every value is written below.
            let out = unsafe { Tensor::uninitialized::<f32>(&self.shape)? };
            let mut out = out;
            {
                let (pv, xv) = (p.try_as_plain_ram()?, x.try_as_plain_ram()?);
                let mut ov = out.try_as_plain_ram_mut()?;
                self.run(ov.as_slice_mut::<f32>()?.as_mut_ptr(), pv.as_slice::<f32>()?.as_ptr(), xv.as_slice::<f32>()?.as_ptr(), ss, period);
            }
            return Ok(tvec!(out.into_tvalue()));
        };
        {
            let ov = other.try_as_plain_ram()?;
            let o = ov.as_slice::<f32>()?.as_ptr();
            let mut dv = dst.try_as_plain_ram_mut()?;
            let d = dv.as_slice_mut::<f32>()?.as_mut_ptr();
            let (pp, xp) = if dst_is_p { (d as *const f32, o) } else { (o, d as *const f32) };
            self.run(d, pp, xp, ss, period);
        }
        Ok(tvec!(dst.into_tvalue()))
    }
}

impl AddScaled {
    /// Every block of `period` floats with its scalar. `out`, `p` and `x` hold
    /// `period * s.len()` floats; `out` may be `p` or `x`. Short blocks (2 to 15) take
    /// FastByScalar's plain loop for the multiply, the rest its AVX kernel.
    fn run(&self, out: *mut f32, p: *const f32, x: *const f32, s: &[f32], period: usize) {
        for (b, &sb) in s.iter().enumerate() {
            let at = b * period;
            // SAFETY: AVX is checked by the caller and each block lies within the buffers.
            unsafe {
                let (o, pb, xb) = (out.add(at), p.add(at), x.add(at));
                if period > 1 && period < 16 {
                    for i in 0..period {
                        let m = *xb.add(i) * sb;
                        *o.add(i) = if self.scaled_first { m + *pb.add(i) } else { *pb.add(i) + m };
                    }
                    continue;
                }
                #[cfg(target_arch = "x86_64")]
                if self.scaled_first {
                    add_scaled_avx::<true>(o, pb, xb, sb, period)
                } else {
                    add_scaled_avx::<false>(o, pb, xb, sb, period)
                }
            }
        }
    }
}

impl TypedOp for AddScaled {
    fn output_facts(&self, _inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        Ok(tvec!(f32::fact(&self.shape)))
    }

    as_op!();
}

/// [`FastMean`] of the [`OwnedBin`] sum of its two inputs, each element added as it is loaded:
/// the same `a + b`, then the same running sums as `unrolled_sum`.
#[derive(Clone, Debug, Hash, PartialEq, Eq)]
struct MeanOfSum {
    mean: FastMean,
    shape: Vec<usize>,
}

/// [`unrolled_sum_avx`] over `a[i] + b[i]`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn unrolled_sum_of_sum_avx(a: *const f32, b: *const f32, n: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_ps();
    let v = |i: usize| _mm256_add_ps(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i)));
    let mut i = 0;
    while i + 32 <= n {
        acc = _mm256_add_ps(acc, v(i));
        acc = _mm256_add_ps(acc, v(i + 8));
        acc = _mm256_add_ps(acc, v(i + 16));
        acc = _mm256_add_ps(acc, v(i + 24));
        i += 32;
    }
    while i + 8 <= n {
        acc = _mm256_add_ps(acc, v(i));
        i += 8;
    }
    let pairs = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps::<1>(acc));
    let mut q = [0.0f32; 4];
    _mm_storeu_ps(q.as_mut_ptr(), pairs);
    let mut s = 0.0f32;
    s += q[0];
    s += q[1];
    s += q[2];
    s += q[3];
    while i < n {
        s += *a.add(i) + *b.add(i);
        i += 1;
    }
    s
}

/// [`unrolled_sum`] over `a[i] + b[i]`: its eight partial sums are the lanes of two registers.
#[cfg(target_arch = "aarch64")]
unsafe fn unrolled_sum_of_sum_neon(a: *const f32, b: *const f32, n: usize) -> f32 {
    use std::arch::aarch64::*;
    unsafe {
        let (mut p0, mut p4) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
        let v = |i: usize| vaddq_f32(vld1q_f32(a.add(i)), vld1q_f32(b.add(i)));
        let mut i = 0;
        while i + 32 <= n {
            let v: [float32x4_t; 8] = std::array::from_fn(|j| v(i + 4 * j));
            for j in 0..4 {
                p0 = vaddq_f32(p0, v[2 * j]);
                p4 = vaddq_f32(p4, v[2 * j + 1]);
            }
            i += 32;
        }
        while i + 8 <= n {
            p0 = vaddq_f32(p0, v(i));
            p4 = vaddq_f32(p4, v(i + 4));
            i += 8;
        }
        let mut pairs = [0.0f32; 4];
        vst1q_f32(pairs.as_mut_ptr(), vaddq_f32(p0, p4));
        let mut s = 0.0f32;
        for q in pairs {
            s += q;
        }
        while i < n {
            s += *a.add(i) + *b.add(i);
            i += 1;
        }
        s
    }
}

impl Op for MeanOfSum {
    fn name(&self) -> StaticName {
        "MeanOfSum".into()
    }

    op_as_typed_op!();
}

impl EvalOp for MeanOfSum {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let (a, b) = args_2!(inputs);
        let bin = OwnedBin { kind: BinKind::Add, shape: self.shape.clone() };
        let m = &self.mean;
        let vectors = has_avx() || cfg!(target_arch = "aarch64");
        if !vectors || !bin.natural(&a) || !bin.natural(&b) || a.len() != m.rows * m.row {
            let sum = bin.eval(&EvalContext::out_of_plan(), tvec!(a, b))?;
            return m.eval(&EvalContext::out_of_plan(), sum);
        }
        let (av, bv) = (a.try_as_plain_ram()?, b.try_as_plain_ram()?);
        let (x, y) = (av.as_slice::<f32>()?, bv.as_slice::<f32>()?);
        ensure!(x.len() == m.rows * m.row && y.len() == x.len(), "MeanOfSum input size changed");
        let norm = m.rows as f32 / x.len() as f32;
        // SAFETY: f32 has no invalid bit patterns, and every output is written below.
        let mut out = unsafe { Tensor::uninitialized::<f32>(&m.output)? };
        {
            let mut ov = out.try_as_plain_ram_mut()?;
            for (r, o) in ov.as_slice_mut::<f32>()?.iter_mut().enumerate().take(m.rows) {
                #[cfg(target_arch = "x86_64")]
                // SAFETY: AVX is present; row `r` lies within both inputs.
                let sum = unsafe { unrolled_sum_of_sum_avx(x.as_ptr().add(r * m.row), y.as_ptr().add(r * m.row), m.row) };
                #[cfg(target_arch = "aarch64")]
                // SAFETY: row `r` lies within both inputs.
                let sum = unsafe { unrolled_sum_of_sum_neon(x.as_ptr().add(r * m.row), y.as_ptr().add(r * m.row), m.row) };
                // Not reached: has_avx() is false off x86-64.
                #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
                let sum = {
                    let _ = r;
                    0.0f32
                };
                *o = sum * norm;
            }
        }
        Ok(tvec!(out.into_tvalue()))
    }
}

impl TypedOp for MeanOfSum {
    fn output_facts(&self, _inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        Ok(tvec!(f32::fact(&self.mean.output)))
    }

    as_op!();
}

/// The f32 sigmoid kernels whose every output, over all 2^32 inputs, is NaN or in `[0, 1]`
/// (checked by `unit_sigmoid_kernels_stay_in_the_unit_interval`).
const UNIT_SIGMOID_KERNELS: [&str; 3] = ["fma_sigmoid_f32", "avx_sigmoid_f32", "avx512_sigmoid_f32"];

/// Whether the model's one output is an f32 tract `Sigmoid` run by one of
/// [`UNIT_SIGMOID_KERNELS`]: then clamping it to `[0, 1]` changes no bit.
fn output_is_unit_sigmoid(model: &TypedModel) -> Result<bool> {
    use tract_onnx::tract_core::ops::element_wise::ElementWiseOp;
    use tract_onnx::tract_core::ops::nn::Sigmoid;
    use tract_onnx::tract_core::tract_linalg::routines::Func;
    let [out] = model.output_outlets()? else { return Ok(false) };
    let node = &model.nodes[out.node];
    // A folded sigmoid is FUSED_SIGMOID_KERNEL's arithmetic to the bit, one of the unit kernels.
    if node.op_as::<DeconvScatter2x2>().is_some_and(|d| d.sigmoid) {
        return Ok(UNIT_SIGMOID_KERNELS.contains(&FUSED_SIGMOID_KERNEL));
    }
    let Some(ew) = node.op_as::<ElementWiseOp>() else { return Ok(false) };
    if ew.0.downcast_ref::<Sigmoid>().is_none() || ew.1.is_some() || node.outputs[out.slot].fact.datum_type != f32::datum_type() {
        return Ok(false);
    }
    let kernel = Func::Sigmoid.ew_f32()?.name();
    Ok(UNIT_SIGMOID_KERNELS.contains(&kernel))
}

/// Whether the model's one input goes to a [`FastSpatialConv`] and nothing else, so a
/// [`BorrowedInput`] is read in place and never copied.
fn input_read_by_fast_spatial(model: &TypedModel) -> Result<bool> {
    let inputs = model.input_outlets()?;
    let [input] = inputs else { return Ok(false) };
    let succ = model.outlet_successors(*input);
    Ok(succ.len() == 1 && succ[0].slot == 0 && model.nodes[succ[0].node].op_as::<FastSpatialConv>().is_some())
}

/// A planar f32 input borrowed for one model run: tensor storage pointing at the caller's
/// slice (for the GPU path, the mapped readback), so the model input needs no copy. Only
/// [`FastSpatialConv`] reads it in place, through [`BorrowedInput::read`]; any other reader
/// asking for plain bytes gets a copy. The pointer sits behind a mutex and is cleared by the
/// [`Revoke`] guard in [`BorrowedInput::with_tensor`] before the borrow ends, so a tensor that
/// outlived the run could only fail to read it, never read freed memory.
#[derive(Debug)]
struct BorrowedInput {
    source: Arc<std::sync::Mutex<Option<RawSlice>>>,
    len: usize,
    copy: std::sync::OnceLock<PlainStorage>,
}

#[derive(Clone, Copy, Debug)]
struct RawSlice(*const f32, usize);

// SAFETY: the pointer is only dereferenced under BorrowedInput's mutex while it is set, and it
// is set only while the slice it was made from is borrowed (see BorrowedInput::tensor).
unsafe impl Send for RawSlice {}
unsafe impl Sync for RawSlice {}

/// Clears a [`BorrowedInput`]'s pointer when dropped.
struct Revoke(Arc<std::sync::Mutex<Option<RawSlice>>>);

impl Drop for Revoke {
    fn drop(&mut self) {
        *self.0.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
}

impl BorrowedInput {
    /// Runs `f` on a tensor of `shape` over `values`, revoking the tensor's pointer when `f`
    /// returns or unwinds, while `values` is still borrowed.
    fn with_tensor<R>(values: &[f32], shape: &[usize], f: impl FnOnce(Tensor) -> R) -> R {
        assert_eq!(values.len(), shape.iter().product::<usize>());
        let source = Arc::new(std::sync::Mutex::new(Some(RawSlice(values.as_ptr(), values.len()))));
        let _revoke = Revoke(source.clone());
        let storage = BorrowedInput { source, len: values.len(), copy: Default::default() };
        f(Tensor::from_storage(f32::datum_type(), shape, storage))
    }

    /// Runs `f` on the borrowed values, or fails once they are revoked.
    fn read<R>(&self, f: impl FnOnce(&[f32]) -> TractResult<R>) -> TractResult<R> {
        let source = self.source.lock().unwrap_or_else(|e| e.into_inner());
        let Some(RawSlice(ptr, len)) = *source else { bail!("borrowed model input read after its run") };
        // SAFETY: set only while `with_tensor` borrows the slice, and the lock is held for as
        // long as `f` reads it.
        f(unsafe { std::slice::from_raw_parts(ptr, len) })
    }

    fn materialize(&self) -> TractResult<&PlainStorage> {
        if let Some(copy) = self.copy.get() {
            return Ok(copy);
        }
        let blob = self.read(|x| Tensor::from_shape(&[x.len()], x)?.into_blob())?;
        Ok(self.copy.get_or_init(|| PlainStorage::from(blob)))
    }
}

impl PartialEq for BorrowedInput {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.source, &other.source)
    }
}

impl Eq for BorrowedInput {}

impl std::fmt::Display for BorrowedInput {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "BorrowedInput of {} f32", self.len)
    }
}

impl TensorStorage for BorrowedInput {
    fn byte_len(&self) -> usize {
        self.len * 4
    }

    fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn deep_clone(&self) -> Box<dyn TensorStorage> {
        Box::new(self.materialize().expect("borrowed model input cloned after its run").clone())
    }

    fn as_plain_ram(&self) -> Option<&PlainStorage> {
        self.copy.get()
    }

    fn as_plain_ram_mut(&mut self) -> Option<&mut PlainStorage> {
        self.materialize().ok()?;
        self.copy.get_mut()
    }

    fn into_plain_ram(self: Box<Self>) -> Option<PlainStorage> {
        self.materialize().ok()?;
        self.copy.into_inner()
    }

    fn dyn_hash(&self, state: &mut dyn std::hash::Hasher) {
        state.write_usize(Arc::as_ptr(&self.source) as usize)
    }

    fn exotic_fact(&self, _shape: &[usize]) -> TractResult<Option<Box<dyn ExoticFact>>> {
        Ok(None)
    }

    fn is_exotic(&self) -> bool {
        false
    }

    fn in_ram(&self) -> bool {
        self.copy.get().is_some()
    }

    fn materialize_plain_ram(&self) -> TractResult<&PlainStorage> {
        self.materialize()
    }
}

/// Swaps tract's generic f32 `Add` and `Mul` nodes whose second input repeats along the leading
/// axes of the first (shape `[1, .., 1, a's trailing axes]`, as a per-channel scale on a
/// channel-last tensor) for [`SuffixBin`]. Returns how many it swapped.
fn swap_in_suffix_bin(model: &mut TypedModel) -> Result<usize> {
    let mut swapped = 0;
    for id in 0..model.nodes.len() {
        let kind = match model.nodes[id].op.name().as_ref() {
            "Add" => BinKind::Add,
            "Mul" => BinKind::Mul,
            // The same operation; its loop calls tract's kernel once per repeat of `b`.
            "OptAddUnicast" if cfg!(target_arch = "aarch64") => BinKind::Add,
            "OptMulUnicast" if cfg!(target_arch = "aarch64") => BinKind::Mul,
            _ => continue,
        };
        let node = &model.nodes[id];
        if node.inputs.len() != 2 {
            continue;
        }
        let a = model.outlet_fact(node.inputs[0])?;
        let b = model.outlet_fact(node.inputs[1])?;
        let out = &node.outputs[0].fact;
        let f32_dt = f32::datum_type();
        if a.datum_type != f32_dt || b.datum_type != f32_dt || out.datum_type != f32_dt {
            continue;
        }
        let (Some(sa), Some(sb), Some(so)) = (a.shape.as_concrete(), b.shape.as_concrete(), out.shape.as_concrete())
        else {
            continue;
        };
        if sa != so || sb.len() != sa.len() {
            continue;
        }
        let lead = sb.iter().take_while(|&&d| d == 1).count();
        if lead == 0 || sb[lead..] != sa[lead..] || sb.iter().product::<usize>() == 0 {
            continue;
        }
        let op = SuffixBin { kind, a: sa.to_vec(), b: sb.to_vec() };
        model.nodes[id].op = Box::new(op);
        swapped += 1;
    }
    Ok(swapped)
}

/// `a op b` for f32 `a` and a `b` of shape `[1, .., 1, a's trailing axes]`: each output is the one
/// IEEE operation `a[i] op b[i % b.len()]`, the value tract's broadcasting eval gives. Written into
/// `a` when this op owns it.
#[derive(Clone, Debug, Hash, PartialEq, Eq)]
struct SuffixBin {
    kind: BinKind,
    a: Vec<usize>,
    b: Vec<usize>,
}

/// `out[i] = a[i] op b[i % b.len()]` for `i < n`, 16 values of `b` at a time over every repeat.
///
/// # Safety
/// `out` (which may be `a`) and `a` hold `n` floats, `n` is a multiple of `b.len()`, and that is a
/// multiple of 16.
#[cfg(target_arch = "aarch64")]
unsafe fn suffix_bin_neon(kind: BinKind, out: *mut f32, a: *const f32, b: &[f32], n: usize) {
    use std::arch::aarch64::*;
    #[inline(always)]
    unsafe fn block<const MUL: bool>(out: *mut f32, a: *const f32, b: *const f32, period: usize, repeats: usize) {
        unsafe {
            let bv: [float32x4_t; 4] = std::array::from_fn(|v| vld1q_f32(b.add(4 * v)));
            let (mut out, mut a) = (out, a);
            for _ in 0..repeats {
                let x: [float32x4_t; 4] = std::array::from_fn(|v| vld1q_f32(a.add(4 * v)));
                for v in 0..4 {
                    vst1q_f32(out.add(4 * v), if MUL { vmulq_f32(x[v], bv[v]) } else { vaddq_f32(x[v], bv[v]) });
                }
                a = a.wrapping_add(period);
                out = out.wrapping_add(period);
            }
        }
    }
    let period = b.len();
    for j in (0..period).step_by(16) {
        unsafe {
            match kind {
                BinKind::Add => block::<false>(out.add(j), a.add(j), b.as_ptr().add(j), period, n / period),
                BinKind::Mul => block::<true>(out.add(j), a.add(j), b.as_ptr().add(j), period, n / period),
            }
        }
    }
}

impl Op for SuffixBin {
    fn name(&self) -> StaticName {
        "SuffixBin".into()
    }

    op_as_typed_op!();
}

impl EvalOp for SuffixBin {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let (a, b) = args_2!(inputs);
        let natural = |t: &Tensor, s: &[usize]| {
            t.datum_type() == f32::datum_type() && t.shape() == s && t.len() == s.iter().product::<usize>() && t.strides() == &*Tensor::natural_strides(s)
        };
        if !natural(&a, &self.a) || !natural(&b, &self.b) {
            use tract_onnx::tract_core::ops::binary::BinMiniOp;
            let c = match self.kind {
                BinKind::Add => tract_onnx::tract_core::ops::math::Add.eval(a, b, f32::datum_type())?,
                BinKind::Mul => tract_onnx::tract_core::ops::math::Mul.eval(a, b, f32::datum_type())?,
            };
            return Ok(tvec!(c.into_tvalue()));
        }
        let k = self.kind;
        let bv = b.try_as_plain_ram()?;
        let bs = bv.as_slice::<f32>()?;
        let period = bs.len();
        if a.is_exclusive() {
            let mut a = a.into_tensor();
            {
                let mut av = a.try_as_plain_ram_mut()?;
                #[cfg(target_arch = "aarch64")]
                if period % 16 == 0 {
                    let d = av.as_slice_mut::<f32>()?;
                    let (p, n) = (d.as_mut_ptr(), d.len());
                    // SAFETY: n floats at p, a whole number of periods (the shapes checked above).
                    unsafe { suffix_bin_neon(k, p, p, bs, n) };
                    return Ok(tvec!(a.into_tvalue()));
                }
                for chunk in av.as_slice_mut::<f32>()?.chunks_exact_mut(period) {
                    for (d, y) in chunk.iter_mut().zip(bs) {
                        *d = k.apply(*d, *y);
                    }
                }
            }
            return Ok(tvec!(a.into_tvalue()));
        }
        // SAFETY: f32 has no invalid bit patterns, and every value is written below.
        let mut out = unsafe { Tensor::uninitialized::<f32>(&self.a)? };
        {
            let av = a.try_as_plain_ram()?;
            let mut ov = out.try_as_plain_ram_mut()?;
            #[cfg(target_arch = "aarch64")]
            if period % 16 == 0 {
                let (o, x) = (ov.as_slice_mut::<f32>()?, av.as_slice::<f32>()?);
                // SAFETY: both hold the same whole number of periods (the shapes checked above).
                unsafe { suffix_bin_neon(k, o.as_mut_ptr(), x.as_ptr(), bs, x.len()) };
                return Ok(tvec!(out.into_tvalue()));
            }
            for (o, x) in ov.as_slice_mut::<f32>()?.chunks_exact_mut(period).zip(av.as_slice::<f32>()?.chunks_exact(period)) {
                for ((o, x), y) in o.iter_mut().zip(x).zip(bs) {
                    *o = k.apply(*x, *y);
                }
            }
        }
        Ok(tvec!(out.into_tvalue()))
    }
}

impl TypedOp for SuffixBin {
    fn output_facts(&self, _inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        Ok(tvec!(f32::fact(&self.a)))
    }

    as_op!();
}

/// The geometry of an ONNX depthwise Conv: kernel, strides, leading pads and trailing pads, or
/// `None` for attributes [`FastDepthWiseHwc`] does not take.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::type_complexity)]
fn dw_geometry(onnx: &pb::NodeProto) -> Option<((usize, usize), (usize, usize), (usize, usize), (usize, usize))> {
    let attr = |name: &str| onnx.attribute.iter().find(|a| a.name == name);
    let ints = |name: &str| attr(name).map(|a| a.ints.clone());
    if attr("auto_pad").is_some_and(|a| !a.s.is_empty() && a.s != b"NOTSET") || ints("dilations").is_some_and(|d| d.iter().any(|&v| v != 1)) {
        return None;
    }
    let (k, strides, pads) = (ints("kernel_shape")?, ints("strides").unwrap_or(vec![1, 1]), ints("pads").unwrap_or(vec![0; 4]));
    if k.len() != 2 || strides.len() != 2 || pads.len() != 4 || k.iter().chain(&strides).any(|&v| v < 1) || pads.iter().any(|&v| v < 0) {
        return None;
    }
    let u = |v: i64| v as usize;
    Some(((u(k[0]), u(k[1])), (u(strides[0]), u(strides[1])), (u(pads[0]), u(pads[1])), (u(pads[2]), u(pads[3]))))
}

/// Swaps tract's channel-last f32 depthwise convolutions for [`FastDepthWiseHwc`] on arm64, where
/// tract runs them through its NEON `depthwise_c` kernel. Returns how many it swapped.
#[cfg(target_arch = "aarch64")]
fn swap_in_fast_depthwise_hwc(proto: &pb::ModelProto, model: &mut TypedModel) -> Result<usize> {
    let graph = proto.graph.as_ref().context("model has no graph")?;
    let mut swapped = 0;
    for id in 0..model.nodes.len() {
        if model.nodes[id].op.name() != "DepthWiseConv" || model.nodes[id].inputs.len() != 3 {
            continue;
        }
        let Some(onnx) = graph.node.iter().find(|n| n.op_type == "Conv" && n.name == model.nodes[id].name) else {
            continue;
        };
        let Some(((kh, kw), (sh, sw), (pt, pl), (pb, pr))) = dw_geometry(onnx) else { continue };
        let node = &model.nodes[id];
        let input = model.outlet_fact(node.inputs[0])?;
        let kernel = model.outlet_fact(node.inputs[1])?;
        let bias = model.outlet_fact(node.inputs[2])?;
        let output = &node.outputs[0].fact;
        let f32_dt = f32::datum_type();
        if [input.datum_type, kernel.datum_type, bias.datum_type, output.datum_type].iter().any(|dt| *dt != f32_dt) {
            continue;
        }
        let (Some(i), Some(o)) = (input.shape.as_concrete(), output.shape.as_concrete()) else { continue };
        let r = i.len();
        if r < 3 || o.len() != r || i[..r - 3].iter().any(|&d| d != 1) || o[..r - 3].iter().any(|&d| d != 1) {
            continue;
        }
        let (ih, iw, c) = (i[r - 3], i[r - 2], i[r - 1]);
        let (oh, ow) = (o[r - 3], o[r - 2]);
        if !depthwise_is_channel_last(&node.op.info()?)
            || o[r - 1] != c
            || c % 4 != 0
            || kernel.shape.as_concrete() != Some(&[1, kh * kw, c][..])
            || bias.shape.as_concrete().map(|s| s.iter().product::<usize>()) != Some(c)
            || ih + pt + pb < kh
            || iw + pl + pr < kw
            || (oh, ow) != ((ih + pt + pb - kh) / sh + 1, (iw + pl + pr - kw) / sw + 1)
        {
            continue;
        }
        let op = FastDepthWiseHwc { output: o.to_vec(), c, ih, iw, kh, kw, sh, sw, pt, pl, oh, ow, amx: false, tail: AmxTail::default() };
        model.nodes[id].op = Box::new(op);
        swapped += 1;
    }
    Ok(swapped)
}

/// Whether a `DepthWiseConv`'s geometry, as its `info` prints it, has channel-last (HWC or
/// NHWC) input and output.
#[cfg(target_arch = "aarch64")]
fn depthwise_is_channel_last(info: &[String]) -> bool {
    let [geometry] = info else { return false };
    let last = |key: &str| geometry.split(key).nth(1).is_some_and(|rest| rest.starts_with("HWC ") || rest.starts_with("NHWC "));
    last("input_shape: ") && last("output_shape: ")
}

/// A channel-last depthwise convolution doing the sums of tract's arm64 `depthwise_c` kernel:
/// each output starts at its channel's bias and takes one fused multiply-add per kernel tap that
/// lands inside the input, taps in raster order (row, then column). Channels go in blocks of up
/// to sixteen (four vectors); interior columns go four output positions per weight load.
#[cfg(target_arch = "aarch64")]
#[derive(Clone, Debug, Hash, PartialEq, Eq)]
struct FastDepthWiseHwc {
    output: Vec<usize>,
    c: usize,
    ih: usize,
    iw: usize,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    pt: usize,
    pl: usize,
    oh: usize,
    ow: usize,
    /// Run on Apple's AMX unit (see [`use_amx_in_depthwise_hwc`]).
    amx: bool,
    /// What follows the sums; only the AMX tiles do it.
    tail: AmxTail,
}

/// Whether tract runs a matmul of the model on its Apple AMX kernel.
#[cfg(target_arch = "aarch64")]
fn tract_uses_amx(model: &TypedModel) -> bool {
    use tract_onnx::tract_core::ops::matmul::optimized::OptMatMul;
    let on_amx = |op: &OptMatMul| op.mmm.len() == 1 && op.mmm[0].name().starts_with("apple_amx_mmm_f32");
    model.nodes.iter().any(|n| n.op_as::<OptMatMul>().is_some_and(on_amx))
}

/// The kernel rows of one AMX depthwise tile, every operand in a register: per row, inputs to X
/// (one load per entry of the first list), weights to Y (the second), then the multiply-adds
/// (the third: a name and its index in `fmas`). `at` is the first input and weight, the step from
/// one load to the next, the steps to the next row's first input and weight, and the row count,
/// which is not 0.
#[cfg(target_arch = "aarch64")]
macro_rules! amx_dw_rows {
    // With a step of its own from one input load to the next, for loads of two registers.
    (step $x_step:expr, $at:expr, $fmas:expr, [$($x:tt)*], [$($y:tt)*], [$($f:ident $i:tt)*]) => {{
        let (x, k, step, x_next, k_next, rows): (u64, u64, u64, u64, u64, usize) = $at;
        std::arch::asm!(
            "2:",
            $(
                concat!(".word (0x201000 + 0{x} - ((0{x} >> 4) * 6)) // input ", stringify!($x)),
                "add {x}, {x}, {x_step}",
            )*
            $(
                concat!(".word (0x201020 + 0{k} - ((0{k} >> 4) * 6)) // weight ", stringify!($y)),
                "add {k}, {k}, {step}",
            )*
            $(
                concat!(".word (0x201180 + 0{", stringify!($f), "} - ((0{", stringify!($f), "} >> 4) * 6))"),
            )*
            "add {x}, {x}, {x_next}",
            "add {k}, {k}, {k_next}",
            "subs {rows}, {rows}, #1",
            "b.ne 2b",
            x = inout(reg) x => _,
            k = inout(reg) k => _,
            step = in(reg) step,
            x_step = in(reg) $x_step,
            x_next = in(reg) x_next,
            k_next = in(reg) k_next,
            rows = inout(reg) rows => _,
            $($f = in(reg) *$fmas.get_unchecked($i),)*
            options(nostack),
        );
    }};
    ($at:expr, $fmas:expr, [$($x:tt)*], [$($y:tt)*], [$($f:ident $i:tt)*]) => {{
        let (x, k, step, x_next, k_next, rows): (u64, u64, u64, u64, u64, usize) = $at;
        std::arch::asm!(
            "2:",
            $(
                concat!(".word (0x201000 + 0{x} - ((0{x} >> 4) * 6)) // input ", stringify!($x)),
                "add {x}, {x}, {step}",
            )*
            $(
                concat!(".word (0x201020 + 0{k} - ((0{k} >> 4) * 6)) // weight ", stringify!($y)),
                "add {k}, {k}, {step}",
            )*
            $(
                concat!(".word (0x201180 + 0{", stringify!($f), "} - ((0{", stringify!($f), "} >> 4) * 6))"),
            )*
            "add {x}, {x}, {x_next}",
            "add {k}, {k}, {k_next}",
            "subs {rows}, {rows}, #1",
            "b.ne 2b",
            x = inout(reg) x => _,
            k = inout(reg) k => _,
            step = in(reg) step,
            x_next = in(reg) x_next,
            k_next = in(reg) k_next,
            rows = inout(reg) rows => _,
            $($f = in(reg) *$fmas.get_unchecked($i),)*
            options(nostack),
        );
    }};
}

/// The element-wise ops folded into an AMX depthwise convolution by [`fold_into_amx_depthwise`]:
/// a max with a scalar (as f32 bits), then an add of the convolution's own input.
#[cfg(target_arch = "aarch64")]
#[derive(Clone, Copy, Debug, Default, Hash, PartialEq, Eq)]
struct AmxTail {
    max: Option<u32>,
    residual: bool,
}

/// What the asm of a depthwise tile's first and last steps reads: the scalar of the max, and the
/// operands for row 0 of Z with the step from row to row where it is no immediate.
#[cfg(target_arch = "aarch64")]
#[repr(C)]
struct AmxTailTable {
    /// The load of `floor` to X7 and the max with X7.
    max: [u64; 2],
    /// The add of Y0, and one row and one register on.
    sum: [u64; 2],
    /// Y7 to a row.
    bias: u64,
    floor: [f32; 16],
}

#[cfg(target_arch = "aarch64")]
impl AmxTail {
    /// Fills `table`, which must stay where it is while [`AmxTail::start`] and
    /// [`AmxTail::store`] read it.
    fn fill(&self, table: &mut AmxTailTable) {
        table.floor = [f32::from_bits(self.max.unwrap_or(0)); 16];
        table.max = [table.floor.as_ptr() as u64 | 7 << 56, amx::MAX_F32 | (7 * 64) << 10];
        table.sum = [amx::VECTOR | amx::SKIP_X, (1 << 20) + 64];
        table.bias = amx::VECTOR | amx::SKIP_X | amx::SKIP_Z | (7 * 64);
        std::hint::black_box(table);
    }

    /// Sets rows `0..P` of Z to Y7.
    ///
    /// # Safety
    /// AMX is on.
    #[inline(always)]
    unsafe fn start<const P: usize>(table: &AmxTailTable) {
        unsafe {
            std::arch::asm!(
                ".rept {p}",
                ".word (0x201180 + 0{f} - ((0{f} >> 4) * 6))",
                "add {f}, {f}, #256, lsl #12",
                ".endr",
                p = const P,
                f = inout(reg) table.bias => _,
                options(nostack, preserves_flags),
            );
        }
    }

    /// Does the ops on rows `0..P` of Z and stores them from `out`. `same` is the input at the
    /// place of the first row, `step` leads from one row's place to the next and one register on.
    ///
    /// # Safety
    /// AMX is on, `table` is as [`AmxTail::fill`] left it, `P` is at most 7, and `out` and (for a
    /// residual) `same` have 16 floats at each of the `P` places. Overwrites X7, and Y0 to
    /// `Y(P - 1)` for a residual.
    #[inline(always)]
    unsafe fn store<const P: usize>(&self, table: &AmxTailTable, same: *const f32, step: u64, out: *mut f32) {
        unsafe {
            if self.max.is_some() {
                std::arch::asm!(
                    "ldp {a}, {f}, [{t}]",
                    ".word (0x201000 + 0{a} - ((0{a} >> 4) * 6))",
                    ".rept {p}",
                    ".word (0x201260 + 0{f} - ((0{f} >> 4) * 6))",
                    "add {f}, {f}, #256, lsl #12",
                    ".endr",
                    p = const P,
                    t = in(reg) table.max.as_ptr(),
                    a = out(reg) _,
                    f = out(reg) _,
                    options(nostack, preserves_flags),
                );
            }
            if self.residual {
                std::arch::asm!(
                    "ldp {f}, {next}, [{t}]",
                    ".rept {p}",
                    ".word (0x201020 + 0{x} - ((0{x} >> 4) * 6))",
                    "add {x}, {x}, {step}",
                    ".endr",
                    ".rept {p}",
                    ".word (0x201180 + 0{f} - ((0{f} >> 4) * 6))",
                    "add {f}, {f}, {next}",
                    ".endr",
                    p = const P,
                    t = in(reg) table.sum.as_ptr(),
                    x = inout(reg) same => _,
                    step = in(reg) step,
                    f = out(reg) _,
                    next = out(reg) _,
                    options(nostack, preserves_flags),
                );
            }
            let mut at = out as u64;
            for _ in 0..P {
                amx::op::<{ amx::STZ }>(at);
                at = at.wrapping_add(step);
            }
        }
    }
}

/// Folds into each depthwise convolution on AMX the max by one constant scalar that alone reads
/// it, and then the [`OwnedBin`] add of the convolution's own input that alone reads the max.
/// Returns how many nodes it folded.
#[cfg(target_arch = "aarch64")]
fn fold_into_amx_depthwise(model: &mut TypedModel) -> Result<usize> {
    use tract_onnx::tract_core::ops::binary::OptBinByScalar;
    use tract_onnx::tract_core::tract_linalg::BinOp;
    let f32_dt = f32::datum_type();
    let mut folded = 0;
    for id in 0..model.nodes.len() {
        let node = &model.nodes[id];
        let on_amx = node.op_as::<FastDepthWiseHwc>().is_some_and(|op| op.amx && op.tail == AmxTail::default())
            || node.op_as::<AmxDepthWiseChw>().is_some_and(|op| op.tail == AmxTail::default());
        if !on_amx {
            continue;
        }
        let conv = OutletId::new(id, 0);
        let input = node.inputs[0];
        let shape = node.outputs[0].fact.shape.as_concrete().map(|s| s.to_vec());
        // The one node reading the convolution so far, when it gives the same shape.
        let reader = |model: &TypedModel| -> Option<usize> {
            let succ = &model.nodes[id].outputs[0].successors;
            let r = (succ.len() == 1 && !model.outputs.contains(&conv)).then(|| succ[0].node)?;
            let out = &model.nodes[r].outputs;
            (out.len() == 1 && out[0].fact.datum_type == f32_dt && out[0].fact.shape.as_concrete().map(|s| s.to_vec()) == shape && model.nodes[r].inputs.len() == 2).then_some(r)
        };
        let Some(r) = reader(model) else { continue };
        let node = &model.nodes[r];
        if !node.op_as::<OptBinByScalar>().is_some_and(|op| matches!(op.linalg_op, BinOp::Max)) || node.inputs[0] != conv {
            continue;
        }
        let Some(scalar) = model.outlet_fact(node.inputs[1])?.konst.clone().filter(|s| s.datum_type() == f32_dt && s.len() == 1) else { continue };
        let scalar = scalar.try_as_plain_ram()?.as_slice::<f32>()?[0];
        if scalar.is_nan() {
            continue;
        }
        let mut tail = AmxTail { max: Some(scalar.to_bits()), residual: false };
        absorb_reader(model, conv, r)?;
        folded += 1;
        let same_shape = model.outlet_fact(input)?.shape.as_concrete().map(|s| s.to_vec()) == shape;
        if let Some(r) = reader(model).filter(|_| same_shape) {
            let node = &model.nodes[r];
            let adds = node.op_as::<OwnedBin>().is_some_and(|op| op.kind == BinKind::Add);
            if adds && (node.inputs[..] == [input, conv] || node.inputs[..] == [conv, input]) {
                tail.residual = true;
                absorb_reader(model, conv, r)?;
                folded += 1;
            }
        }
        if let Some(mut op) = model.nodes[id].op_as::<FastDepthWiseHwc>().cloned() {
            op.tail = tail;
            model.nodes[id].op = Box::new(op);
        } else if let Some(mut op) = model.nodes[id].op_as::<AmxDepthWiseChw>().cloned() {
            op.tail = tail;
            model.nodes[id].op = Box::new(op);
        }
    }
    if folded > 0 {
        model.compact()?;
    }
    Ok(folded)
}

/// Swaps tract's f32 `Reduce<Mean>` over the leading axes (the height and width of a channel-last
/// tensor) for [`LeadingMean`]. Returns how many it swapped.
#[cfg(target_arch = "aarch64")]
fn swap_in_leading_mean(model: &mut TypedModel) -> Result<usize> {
    use tract_onnx::tract_core::ops::nn::{Reduce, Reducer};
    let mut swapped = 0;
    for id in 0..model.nodes.len() {
        let node = &model.nodes[id];
        let Some(op) = node.op_as::<Reduce>() else { continue };
        if op.reducer != Reducer::Mean || node.inputs.len() != 1 {
            continue;
        }
        let (input, out) = (model.outlet_fact(node.inputs[0])?, &node.outputs[0].fact);
        let Some(shape) = input.shape.as_concrete() else { continue };
        let k = op.axes.len();
        if input.datum_type != f32::datum_type() || out.datum_type != f32::datum_type() || k == 0 || k >= shape.len() || op.axes.iter().enumerate().any(|(i, &a)| i != a) {
            continue;
        }
        let (rows, inner): (usize, usize) = (shape[..k].iter().product(), shape[k..].iter().product());
        let output: Vec<usize> = shape.iter().enumerate().map(|(i, &d)| if i < k { 1 } else { d }).collect();
        if rows == 0 || inner == 0 || inner % 16 != 0 || out.shape.as_concrete() != Some(&output[..]) {
            continue;
        }
        model.nodes[id].op = Box::new(LeadingMean { rows, inner, output });
        swapped += 1;
    }
    Ok(swapped)
}

/// The mean over `rows` of each of `inner` columns, as tract computes it: running sums from 0.0
/// over blocks of `32768 / inner` rows, their sum from 0.0 in order, then one multiply by
/// `inner as f32 / (rows * inner) as f32`.
#[cfg(target_arch = "aarch64")]
#[derive(Clone, Debug, Hash, PartialEq, Eq)]
struct LeadingMean {
    rows: usize,
    inner: usize,
    output: Vec<usize>,
}

#[cfg(target_arch = "aarch64")]
impl Op for LeadingMean {
    fn name(&self) -> StaticName {
        "LeadingMean".into()
    }

    op_as_typed_op!();
}

#[cfg(target_arch = "aarch64")]
impl EvalOp for LeadingMean {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        use std::arch::aarch64::*;
        let (rows, inner) = (self.rows, self.inner);
        ensure!(inputs[0].strides() == &*Tensor::natural_strides(inputs[0].shape()), "LeadingMean input is not contiguous");
        let xv = inputs[0].try_as_plain_ram()?;
        let x = xv.as_slice::<f32>()?;
        ensure!(x.len() == rows * inner && inner % 16 == 0, "LeadingMean input size changed");
        let norm = inner as f32 / x.len() as f32;
        let block = (32768 / inner).max(1);
        // SAFETY: f32 has no invalid bit patterns, and every output is written below.
        let mut out = unsafe { Tensor::uninitialized::<f32>(&self.output)? };
        {
            let mut ov = out.try_as_plain_ram_mut()?;
            let o = ov.as_slice_mut::<f32>()?;
            for c in (0..inner).step_by(16) {
                // SAFETY: row r < rows, columns c..c + 16 of inner, checked above.
                unsafe {
                    let mut total = [vdupq_n_f32(0.0); 4];
                    for lo in (0..rows).step_by(block) {
                        let mut sum = [vdupq_n_f32(0.0); 4];
                        let mut p = x.as_ptr().add(lo * inner + c);
                        for _ in lo..(lo + block).min(rows) {
                            for (v, s) in sum.iter_mut().enumerate() {
                                *s = vaddq_f32(*s, vld1q_f32(p.add(4 * v)));
                            }
                            p = p.wrapping_add(inner);
                        }
                        for (t, s) in total.iter_mut().zip(sum) {
                            *t = vaddq_f32(*t, s);
                        }
                    }
                    for (v, t) in total.iter().enumerate() {
                        vst1q_f32(o.as_mut_ptr().add(c + 4 * v), vmulq_n_f32(*t, norm));
                    }
                }
            }
        }
        Ok(tvec!(out.into_tvalue()))
    }
}

#[cfg(target_arch = "aarch64")]
impl TypedOp for LeadingMean {
    fn output_facts(&self, _inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        Ok(tvec!(f32::fact(&self.output)))
    }

    as_op!();
}

/// Folds a multiply of blocks of `x` by one scalar each (tract's `OptBinByScalar`), read only by
/// an [`OwnedBin`] add of `p`, into one [`AmxAddScaled`], where tract uses AMX. Returns how many
/// it folded.
#[cfg(target_arch = "aarch64")]
fn swap_in_amx_add_scaled(model: &mut TypedModel) -> Result<usize> {
    use tract_onnx::tract_core::ops::binary::OptBinByScalar;
    use tract_onnx::tract_core::tract_linalg::BinOp;
    if !tract_uses_amx(model) {
        return Ok(0);
    }
    let mut folded = 0;
    for id in 0..model.nodes.len() {
        let node = &model.nodes[id];
        if !node.op_as::<OptBinByScalar>().is_some_and(|op| matches!(op.linalg_op, BinOp::Mul)) || node.inputs.len() != 2 {
            continue;
        }
        let product = OutletId::new(id, 0);
        let readers = &node.outputs[0].successors;
        if readers.len() != 1 || model.outputs.contains(&product) {
            continue;
        }
        let add = readers[0].node;
        let Some(op) = model.nodes[add].op_as::<OwnedBin>().filter(|op| op.kind == BinKind::Add) else { continue };
        let shape = op.shape.clone();
        let p = model.nodes[add].inputs[1 - readers[0].slot];
        let (x, s) = (node.inputs[0], node.inputs[1]);
        let len: usize = shape.iter().product();
        let of_shape = |o: OutletId| model.outlet_fact(o).is_ok_and(|f| f.datum_type == f32::datum_type() && f.shape.as_concrete() == Some(&shape[..]));
        // One scalar per block: the leading axes as x has them, then ones.
        let s_fact = model.outlet_fact(s)?;
        let Some(ss) = s_fact.shape.as_concrete() else { continue };
        let blocks: usize = ss.iter().product();
        let lead = ss.len() - ss.iter().rev().take_while(|&&d| d == 1).count();
        if s_fact.datum_type != f32::datum_type()
            || !of_shape(p)
            || !of_shape(x)
            || ss.len() != shape.len()
            || ss[..lead] != shape[..lead]
            || blocks == 0
            || !(len / blocks).is_multiple_of(64)
        {
            continue;
        }
        for (slot, i) in [x, s].into_iter().enumerate() {
            model.nodes[i.node].outputs[i.slot].successors.retain(|r| *r != InletId::new(id, slot));
        }
        model.nodes[id].inputs.clear();
        model.nodes[id].outputs[0].successors.clear();
        for (slot, i) in [p, x, s].into_iter().enumerate() {
            model.add_edge(i, InletId::new(add, slot))?;
        }
        model.nodes[add].op = Box::new(AmxAddScaled { shape });
        folded += 1;
    }
    if folded > 0 {
        model.compact()?;
    }
    Ok(folded)
}

/// `p + x * s`, a multiply and then an add as tract does them one after the other, with one value
/// of `s` per block of `x`, on AMX. Inputs are `[p, x, s]`; writes into `p` or `x` when it owns one.
#[cfg(target_arch = "aarch64")]
#[derive(Clone, Debug, Hash, PartialEq, Eq)]
struct AmxAddScaled {
    shape: Vec<usize>,
}

#[cfg(target_arch = "aarch64")]
impl AmxAddScaled {
    /// # Safety
    /// The processor has AMX; `out`, `p` and `x` hold `block * s.len()` floats (`out` may be
    /// either of the others) and `block` is a multiple of 64.
    unsafe fn run(out: *mut f32, p: *const f32, x: *const f32, s: &[f32], block: usize) {
        // 16 values on in memory and one register on.
        let step = 64 + (1u64 << 56);
        let fmas: [u64; 8] = std::hint::black_box(std::array::from_fn(|i| {
            let v = (i % 4) as u64;
            let product = amx::VECTOR | amx::SKIP_Z | (v << 20) | ((v * 64) << 10) | (7 * 64);
            let sum = amx::VECTOR | amx::SKIP_X | (v << 20) | (v * 64);
            if i < 4 { product } else { sum }
        }));
        unsafe {
            amx::set();
            for (b, s) in s.iter().enumerate() {
                let scale = [*s; 16];
                amx::op::<{ amx::LDY }>(scale.as_ptr() as u64 | 7 << 56);
                if block > 0 && (out as usize | p as usize | x as usize).is_multiple_of(amx::PAIR_ALIGN) {
                    // Two registers per load and store: a block is a multiple of 256 bytes.
                    std::arch::asm!(
                        "2:",
                        ".word (0x201000 + 0{x} - ((0{x} >> 4) * 6))",
                        ".word (0x201020 + 0{p} - ((0{p} >> 4) * 6))",
                        "add {x}, {x}, {on}",
                        "add {p}, {p}, {on}",
                        ".word (0x201000 + 0{x} - ((0{x} >> 4) * 6))",
                        ".word (0x201020 + 0{p} - ((0{p} >> 4) * 6))",
                        "add {x}, {x}, {back}",
                        "add {p}, {p}, {back}",
                        ".word (0x201180 + 0{f0} - ((0{f0} >> 4) * 6))",
                        ".word (0x201180 + 0{f1} - ((0{f1} >> 4) * 6))",
                        ".word (0x201180 + 0{f2} - ((0{f2} >> 4) * 6))",
                        ".word (0x201180 + 0{f3} - ((0{f3} >> 4) * 6))",
                        ".word (0x201180 + 0{f4} - ((0{f4} >> 4) * 6))",
                        ".word (0x201180 + 0{f5} - ((0{f5} >> 4) * 6))",
                        ".word (0x201180 + 0{f6} - ((0{f6} >> 4) * 6))",
                        ".word (0x201180 + 0{f7} - ((0{f7} >> 4) * 6))",
                        ".word (0x2010a0 + 0{o} - ((0{o} >> 4) * 6))",
                        "add {o}, {o}, {on}",
                        ".word (0x2010a0 + 0{o} - ((0{o} >> 4) * 6))",
                        "add {o}, {o}, {back}",
                        "subs {n}, {n}, #64",
                        "b.ne 2b",
                        x = inout(reg) x.add(b * block) as u64 | amx::PAIR => _,
                        p = inout(reg) p.add(b * block) as u64 | amx::PAIR => _,
                        o = inout(reg) out.add(b * block) as u64 | amx::PAIR => _,
                        // 32 floats on in memory, and two registers on or back.
                        on = in(reg) 128u64 + (2 << 56),
                        back = in(reg) 128u64.wrapping_sub(2 << 56),
                        n = inout(reg) block => _,
                        f0 = in(reg) fmas[0], f1 = in(reg) fmas[1], f2 = in(reg) fmas[2], f3 = in(reg) fmas[3],
                        f4 = in(reg) fmas[4], f5 = in(reg) fmas[5], f6 = in(reg) fmas[6], f7 = in(reg) fmas[7],
                        options(nostack),
                    );
                    continue;
                }
                for i in (b * block..(b + 1) * block).step_by(64) {
                    let (mut xa, mut pa, mut oa) = (x.add(i) as u64, p.add(i) as u64, out.add(i) as u64);
                    for _ in 0..4 {
                        amx::op::<{ amx::LDX }>(xa);
                        amx::op::<{ amx::LDY }>(pa);
                        xa = xa.wrapping_add(step);
                        pa = pa.wrapping_add(step);
                    }
                    for f in fmas {
                        amx::fma32(f);
                    }
                    for _ in 0..4 {
                        amx::op::<{ amx::STZ }>(oa);
                        oa = oa.wrapping_add(step);
                    }
                }
            }
            amx::clr();
        }
    }
}

#[cfg(target_arch = "aarch64")]
impl Op for AmxAddScaled {
    fn name(&self) -> StaticName {
        "AmxAddScaled".into()
    }

    op_as_typed_op!();
}

#[cfg(target_arch = "aarch64")]
impl EvalOp for AmxAddScaled {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let (p, x, s) = args_3!(inputs);
        let bin = OwnedBin { kind: BinKind::Add, shape: self.shape.clone() };
        let n: usize = self.shape.iter().product();
        ensure!(bin.natural(&p) && bin.natural(&x) && s.strides() == &*Tensor::natural_strides(s.shape()), "AmxAddScaled inputs changed");
        let sv = s.try_as_plain_ram()?;
        let ss = sv.as_slice::<f32>()?;
        ensure!(!ss.is_empty() && n.is_multiple_of(ss.len()) && (n / ss.len()).is_multiple_of(64), "AmxAddScaled scale changed");
        let block = n / ss.len();
        // The output buffer: `p` or `x` when owned (each value is read before it is written).
        // SAFETY for the calls of run: only swapped in where tract runs AMX itself, and every
        // buffer holds the n floats of `shape`. f32 has no invalid bit patterns.
        let (mut dst, other, dst_is_p) = if p.is_exclusive() {
            (p.into_tensor(), x, true)
        } else if x.is_exclusive() {
            (x.into_tensor(), p, false)
        } else {
            let mut out = unsafe { Tensor::uninitialized::<f32>(&self.shape)? };
            {
                let (pv, xv) = (p.try_as_plain_ram()?, x.try_as_plain_ram()?);
                let (p, x) = (pv.as_slice::<f32>()?, xv.as_slice::<f32>()?);
                let mut ov = out.try_as_plain_ram_mut()?;
                unsafe { Self::run(ov.as_slice_mut::<f32>()?.as_mut_ptr(), p.as_ptr(), x.as_ptr(), ss, block) };
            }
            return Ok(tvec!(out.into_tvalue()));
        };
        {
            let ov = other.try_as_plain_ram()?;
            let o = ov.as_slice::<f32>()?.as_ptr();
            let mut dv = dst.try_as_plain_ram_mut()?;
            let d = dv.as_slice_mut::<f32>()?.as_mut_ptr();
            let (p, x) = if dst_is_p { (d as *const f32, o) } else { (o, d as *const f32) };
            unsafe { Self::run(d, p, x, ss, block) };
        }
        Ok(tvec!(dst.into_tvalue()))
    }
}

#[cfg(target_arch = "aarch64")]
impl TypedOp for AmxAddScaled {
    fn output_facts(&self, _inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        Ok(tvec!(f32::fact(&self.shape)))
    }

    as_op!();
}

/// Swaps tract's channel-first 3x3 depthwise convolutions (stride 1, one pixel of padding all
/// round) for [`AmxDepthWiseChw`], where tract uses AMX. Only for planes at least as wide as high,
/// whose rows tract walks along W, and a multiple of 4 wide. Returns how many it swapped.
#[cfg(target_arch = "aarch64")]
fn swap_in_amx_depthwise_chw(proto: &pb::ModelProto, model: &mut TypedModel) -> Result<usize> {
    if !tract_uses_amx(model) {
        return Ok(0);
    }
    let graph = proto.graph.as_ref().context("model has no graph")?;
    let f32_dt = f32::datum_type();
    let mut swapped = 0;
    for id in 0..model.nodes.len() {
        let node = &model.nodes[id];
        if node.op.name() != "DepthWiseConv" || node.inputs.len() != 3 || !depthwise_is_channel_first(&node.op.info()?) {
            continue;
        }
        let Some(onnx) = graph.node.iter().find(|n| n.op_type == "Conv" && n.name == node.name) else { continue };
        if dw_geometry(onnx) != Some(((3, 3), (1, 1), (1, 1), (1, 1))) {
            continue;
        }
        let (input, kernel, bias) = (model.outlet_fact(node.inputs[0])?, model.outlet_fact(node.inputs[1])?, model.outlet_fact(node.inputs[2])?);
        let output = &node.outputs[0].fact;
        if [input, kernel, bias, output].iter().any(|f| f.datum_type != f32_dt) {
            continue;
        }
        let (Some(i), Some(o), Some(k), Some(b)) = (input.shape.as_concrete(), output.shape.as_concrete(), &kernel.konst, &bias.konst) else { continue };
        let r = i.len();
        if r < 3 || i != o || i[..r - 3].iter().any(|&d| d != 1) {
            continue;
        }
        let (c, h, w) = (i[r - 3], i[r - 2], i[r - 1]);
        if k.shape() != [c, 1, 9] || b.len() != c || h < 3 || w < h || w < 68 || w % 4 != 0 {
            continue;
        }
        let (kv, bv) = (k.try_as_plain_ram()?, b.try_as_plain_ram()?);
        let (k, b) = (kv.as_slice::<f32>()?, bv.as_slice::<f32>()?);
        // Padding is read as 0.0 rather than skipped, which changes nothing as long as a sum is
        // never -0.0 and a product with 0.0 is a zero.
        if k.iter().any(|k| !k.is_finite()) || b.iter().any(|b| b.to_bits() == (-0.0f32).to_bits()) {
            continue;
        }
        let table = (0..c).flat_map(|ch| std::iter::once(b[ch]).chain(k[9 * ch..9 * ch + 9].iter().copied())).flat_map(|v| [v.to_bits(); 16]).collect();
        model.nodes[id].op = Box::new(AmxDepthWiseChw { output: o.to_vec(), c, h, w, table, tail: AmxTail::default() });
        swapped += 1;
    }
    Ok(swapped)
}

/// tract's channel-first 3x3 depthwise convolution, see [`swap_in_amx_depthwise_chw`]. Along a row
/// of `w`, tract computes the columns `1..=w - 4` with fused multiply-adds and the first one and
/// the last three with a separate multiply and add; either way from the bias, tap by tap.
#[cfg(target_arch = "aarch64")]
#[derive(Clone, Debug, Hash, PartialEq, Eq)]
struct AmxDepthWiseChw {
    output: Vec<usize>,
    c: usize,
    h: usize,
    w: usize,
    /// Per channel its bias and nine weights, each 16 times over, as f32 bits.
    table: Vec<u32>,
    tail: AmxTail,
}

#[cfg(target_arch = "aarch64")]
impl AmxDepthWiseChw {
    fn run(&self, x: &[f32], out: &mut [f32]) {
        let (c, h, w) = (self.c, self.h, self.w);
        assert!(x.len() == c * h * w && out.len() == x.len() && self.table.len() == c * 160 && h >= 3 && w >= 68 && w % 4 == 0);
        // Operands the compiler keeps in registers: kernel column by kernel column, four blocks.
        let fmas: [u64; 12] = std::hint::black_box(std::array::from_fn(|i| {
            let (kx, v) = ((i / 4) as u64, (i % 4) as u64);
            amx::VECTOR | (v << 20) | ((v * 64 + kx * 4) << 10) | (kx * 64)
        }));
        // 16 values on in memory and one register on.
        let step = 64 + (1u64 << 56);
        let mut end = [0f32; 240];
        let mut tail = AmxTailTable { max: [0; 2], sum: [0; 2], bias: 0, floor: [0.0; 16] };
        self.tail.fill(&mut tail);
        // SAFETY: the op is only swapped in where tract runs AMX itself. Reads stay in x (the ones
        // that would pass its end go through `end`), writes in the plane of their channel; the
        // lengths are asserted above. Nothing between set and clr returns or unwinds.
        unsafe {
            amx::set();
            for ch in 0..c {
                let (xp, o) = (x.as_ptr().add(ch * h * w), out.as_mut_ptr().add(ch * h * w));
                let table = self.table.as_ptr().cast::<f32>().add(ch * 160);
                // This writes column w - 4 too; the tiles below then put the right value there.
                self.ends(xp, table, o);
                // Y7 holds the bias throughout.
                amx::op::<{ amx::LDY }>(table as u64 | 7 << 56);
                let mut s = 1;
                loop {
                    for oy in 0..h {
                        AmxTail::start::<4>(&tail);
                        let ky0 = (oy == 0) as usize;
                        let rows = 3 - ky0 - (oy == h - 1) as usize;
                        let (mut from, mut stride) = (xp.add((oy + ky0 - 1) * w + s - 1), w);
                        if ch == c - 1 && from.offset_from(x.as_ptr()) as usize + (rows - 1) * w + 80 > x.len() {
                            for r in 0..rows {
                                std::ptr::copy_nonoverlapping(from.add(r * w), end.as_mut_ptr().add(r * 80), 66);
                            }
                            (from, stride) = (end.as_ptr(), 80);
                        }
                        // Three loads of two registers read 16 floats past the five a tile needs,
                        // which are in the plane or the one after it.
                        if ch + 1 < c && (from as usize | (4 * stride)).is_multiple_of(amx::PAIR_ALIGN) {
                            let x_step = 128 + (2u64 << 56);
                            let x_next = ((4 * stride) as u64).wrapping_sub(x_step.wrapping_mul(3));
                            let at = (from as u64 | amx::PAIR, table.add(16 + ky0 * 48) as u64, step, x_next, 0u64.wrapping_sub(3 << 56), rows);
                            amx_dw_rows!(step x_step, at, fmas, [0 2 4], [0 1 2], [f0 0 f1 1 f2 2 f3 3 f4 4 f5 5 f6 6 f7 7 f8 8 f9 9 f10 10 f11 11]);
                        } else {
                            let x_next = ((4 * stride) as u64).wrapping_sub(step.wrapping_mul(5));
                            let at = (from as u64, table.add(16 + ky0 * 48) as u64, step, x_next, 0u64.wrapping_sub(3 << 56), rows);
                            amx_dw_rows!(at, fmas, [0 1 2 3 4], [0 1 2], [f0 0 f1 1 f2 2 f3 3 f4 4 f5 5 f6 6 f7 7 f8 8 f9 9 f10 10 f11 11]);
                        }
                        self.tail.store::<4>(&tail, xp.add(oy * w + s), step, o.add(oy * w + s));
                    }
                    // Tiles of 64 columns; the last one ends at column w - 4.
                    if s + 63 >= w - 4 {
                        break;
                    }
                    s = (s + 64).min(w - 67);
                }
            }
            amx::clr();
        }
    }

    /// Columns 0 and `w - 3..w` of every row of a plane (and column `w - 4`, not as tract has it),
    /// as the four lanes of one vector.
    #[inline(always)]
    unsafe fn ends(&self, x: *const f32, table: *const f32, out: *mut f32) {
        use std::arch::aarch64::*;
        unsafe {
            let w = self.w;
            let zero = vdupq_n_f32(0.0);
            let bias = vld1q_f32(table);
            let k: [float32x4_t; 9] = std::array::from_fn(|t| vld1q_f32(table.add(16 + 16 * t)));
            // The inputs left of, at and right of each lane's column, 0.0 outside the plane.
            let line = |y: usize| {
                let p = x.add(y * w);
                let (first, last) = (vld1q_f32(p), vld1q_f32(p.add(w - 4)));
                [vextq_f32::<3>(zero, last), vcopyq_laneq_f32::<0, 0>(last, first), vcopyq_laneq_f32::<0, 1>(vextq_f32::<1>(last, zero), first)]
            };
            let (mut above, mut here) = ([zero; 3], line(0));
            for y in 0..self.h {
                let below = if y + 1 < self.h { line(y + 1) } else { [zero; 3] };
                let mut acc = bias;
                for (r, row) in [above, here, below].iter().enumerate() {
                    for (kx, v) in row.iter().enumerate() {
                        acc = vaddq_f32(acc, vmulq_f32(k[3 * r + kx], *v));
                    }
                }
                if let Some(max) = self.tail.max {
                    acc = vmaxq_f32(acc, vdupq_n_f32(f32::from_bits(max)));
                }
                if self.tail.residual {
                    acc = vaddq_f32(acc, here[1]);
                }
                let o = out.add(y * w);
                vst1q_f32(o.add(w - 4), acc);
                vst1q_lane_f32::<0>(o, acc);
                (above, here) = (here, below);
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
impl Op for AmxDepthWiseChw {
    fn name(&self) -> StaticName {
        "AmxDepthWiseChw".into()
    }

    op_as_typed_op!();
}

#[cfg(target_arch = "aarch64")]
impl EvalOp for AmxDepthWiseChw {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        ensure!(inputs[0].strides() == &*Tensor::natural_strides(inputs[0].shape()), "AmxDepthWiseChw input is not contiguous");
        let xv = inputs[0].try_as_plain_ram()?;
        let x = xv.as_slice::<f32>()?;
        ensure!(x.len() == self.c * self.h * self.w, "AmxDepthWiseChw input size changed");
        // SAFETY: f32 has no invalid bit patterns, and every output is written by run.
        let mut out = unsafe { Tensor::uninitialized::<f32>(&self.output)? };
        self.run(x, out.try_as_plain_ram_mut()?.as_slice_mut::<f32>()?);
        Ok(tvec!(out.into_tvalue()))
    }
}

#[cfg(target_arch = "aarch64")]
impl TypedOp for AmxDepthWiseChw {
    fn output_facts(&self, _inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        Ok(tvec!(f32::fact(&self.output)))
    }

    as_op!();
}

/// Moves the [`FastDepthWiseHwc`] nodes to AMX where tract uses it and the kernel has a tile
/// there. A tile starts from `0.0 + bias`, so no bias may be -0.0. Returns how many it moved.
#[cfg(target_arch = "aarch64")]
fn use_amx_in_depthwise_hwc(model: &mut TypedModel) -> Result<usize> {
    if !tract_uses_amx(model) {
        return Ok(0);
    }
    let mut moved = 0;
    for id in 0..model.nodes.len() {
        let Some(op) = model.nodes[id].op_as::<FastDepthWiseHwc>().filter(|op| op.fits_amx()) else { continue };
        let mut op = op.clone();
        let Some(bias) = model.outlet_fact(model.nodes[id].inputs[2])?.konst.clone() else { continue };
        if bias.try_as_plain_ram()?.as_slice::<f32>()?.iter().any(|b| b.to_bits() == (-0.0f32).to_bits()) {
            continue;
        }
        op.amx = true;
        model.nodes[id].op = Box::new(op);
        moved += 1;
    }
    Ok(moved)
}

/// `P` output positions by `4 * V` channels: positions `ix0 + p * sw` (input column of kernel
/// column 0) of input row `iy0`, taps `ky` x `kx`. `x`, `k` and `b` point at the block's first
/// channel, `out` at the first position's.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn dw_hwc_block<const P: usize, const V: usize>(
    op: &FastDepthWiseHwc,
    x: *const f32,
    k: *const f32,
    b: *const f32,
    out: *mut f32,
    iy0: isize,
    ix0: isize,
    ky: (usize, usize),
    kx: (usize, usize),
) {
    use std::arch::aarch64::*;
    unsafe {
        let c = op.c as isize;
        let step = op.sw as isize * c;
        let mut bias = [vdupq_n_f32(0.0); V];
        for (v, bv) in bias.iter_mut().enumerate() {
            *bv = vld1q_f32(b.add(4 * v));
        }
        let mut acc = [bias; P];
        for ky in ky.0..ky.1 {
            let row = x.offset((iy0 + ky as isize) * op.iw as isize * c);
            let krow = k.add(ky * op.kw * op.c);
            for kx in kx.0..kx.1 {
                let kp = krow.add(kx * op.c);
                let mut kv = [vdupq_n_f32(0.0); V];
                for (v, w) in kv.iter_mut().enumerate() {
                    *w = vld1q_f32(kp.add(4 * v));
                }
                let p0 = row.offset((ix0 + kx as isize) * c);
                for (p, a) in acc.iter_mut().enumerate() {
                    let xp = p0.offset(p as isize * step);
                    for v in 0..V {
                        a[v] = vfmaq_f32(a[v], vld1q_f32(xp.add(4 * v)), kv[v]);
                    }
                }
            }
        }
        for (p, a) in acc.iter().enumerate() {
            for (v, a) in a.iter().enumerate() {
                vst1q_f32(out.add(p * op.c + 4 * v), *a);
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
impl FastDepthWiseHwc {
    /// Kernel columns of output column `ox` that land inside the input.
    fn kx_range(&self, ox: usize) -> (usize, usize) {
        let ix0 = (ox * self.sw) as isize - self.pl as isize;
        ((-ix0).max(0) as usize, (self.iw as isize - ix0).clamp(0, self.kw as isize) as usize)
    }

    /// One output row for the channel block at `cb`, `4 * V` wide: edge columns one at a time,
    /// interior columns four at a time.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn row_block<const V: usize>(&self, x: *const f32, k: *const f32, b: *const f32, out: *mut f32, iy0: isize, ky: (usize, usize), (lo, hi): (usize, usize)) {
        unsafe {
            let c = self.c;
            let ix = |ox: usize| (ox * self.sw) as isize - self.pl as isize;
            for ox in (0..lo).chain(hi..self.ow) {
                dw_hwc_block::<1, V>(self, x, k, b, out.add(ox * c), iy0, ix(ox), ky, self.kx_range(ox));
            }
            let mut ox = lo;
            while ox + 4 <= hi {
                dw_hwc_block::<4, V>(self, x, k, b, out.add(ox * c), iy0, ix(ox), ky, (0, self.kw));
                ox += 4;
            }
            while ox < hi {
                dw_hwc_block::<1, V>(self, x, k, b, out.add(ox * c), iy0, ix(ox), ky, (0, self.kw));
                ox += 1;
            }
        }
    }

    /// The tiles of [`FastDepthWiseHwc::run_amx`] are written for these kernels.
    fn fits_amx(&self) -> bool {
        self.c >= 16 && matches!((self.kw, self.sw), (3 | 5, 1 | 2))
    }

    /// [`FastDepthWiseHwc::run`] on AMX, one instruction per tap for 16 channels. Channels past
    /// the last whole block, and interior columns past the last whole tile, are covered by a
    /// block or tile that ends with them: it writes some outputs again, with the same values.
    fn run_amx(&self, x: &[f32], k: &[f32], b: &[f32], out: &mut [f32]) {
        let (c, ow) = (self.c, self.ow);
        assert!(self.fits_amx() && x.len() == self.ih * self.iw * c && k.len() == self.kh * self.kw * c && b.len() == c && out.len() == self.oh * ow * c);
        assert!(!self.tail.residual || (self.ih, self.iw) == (self.oh, ow));
        let mut tail = AmxTailTable { max: [0; 2], sum: [0; 2], bias: 0, floor: [0.0; 16] };
        self.tail.fill(&mut tail);
        let full = |ox: usize| self.kx_range(ox) == (0, self.kw);
        let lo = (0..ow).find(|&ox| full(ox)).unwrap_or(ow);
        let hi = (lo..ow).find(|&ox| !full(ox)).unwrap_or(ow);
        // SAFETY: the op uses AMX only where tract does. Every read is of a tap inside the input
        // (ky and kx ranges) and every write of an output, at the 16 channels from cb, which end
        // at or below c. Nothing between set and clr returns or unwinds.
        unsafe {
            amx::set();
            let mut cb = 0;
            loop {
                // Y7 holds the biases of the block throughout.
                amx::op::<{ amx::LDY }>(b.as_ptr().add(cb) as u64 | 7 << 56);
                for oy in 0..self.oh {
                    let iy0 = (oy * self.sh) as isize - self.pt as isize;
                    let ky = ((-iy0).max(0) as usize, (self.ih as isize - iy0).clamp(0, self.kh as isize) as usize);
                    let from = x.as_ptr().add((iy0 + ky.0 as isize) as usize * self.iw * c + cb);
                    let kp = k.as_ptr().add(ky.0 * self.kw * c + cb);
                    let o = out.as_mut_ptr().add(oy * ow * c + cb);
                    let rows = ky.1 - ky.0;
                    let same = x.as_ptr().wrapping_add(oy * self.iw * c + cb);
                    for ox in (0..lo).chain(hi..ow) {
                        self.amx_edge(&tail, from, kp, same, o.add(ox * c), ox, rows);
                    }
                    match (self.kw, self.sw) {
                        (3, 1) => self.amx_row::<3, 1, 6, 8, 18>(&tail, from, kp, same, o, rows, (lo, hi)),
                        (5, 1) => self.amx_row::<5, 1, 4, 8, 20>(&tail, from, kp, same, o, rows, (lo, hi)),
                        (3, _) => self.amx_row::<3, 2, 3, 7, 9>(&tail, from, kp, same, o, rows, (lo, hi)),
                        _ => self.amx_row::<5, 2, 2, 7, 10>(&tail, from, kp, same, o, rows, (lo, hi)),
                    }
                }
                if cb + 16 >= c {
                    break;
                }
                cb = (cb + 16).min(c - 16);
            }
            amx::clr();
        }
    }

    /// 16 channels of output column `ox`, from the kernel columns that land inside the input.
    /// `from` is column 0 of the first input row, `k` the kernel row that reads it, and `same`
    /// column 0 of the input row the tail adds, when it adds one.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn amx_edge(&self, tail: &AmxTailTable, from: *const f32, k: *const f32, same: *const f32, out: *mut f32, ox: usize, rows: usize) {
        unsafe {
            let (kx0, kx1) = self.kx_range(ox);
            let ix = (ox * self.sw + kx0).wrapping_sub(self.pl);
            AmxTail::start::<1>(tail);
            for ky in 0..rows {
                let xp = from.add((ky * self.iw).wrapping_add(ix).wrapping_mul(self.c) * (kx1 > kx0) as usize);
                let kp = k.add((ky * self.kw + kx0) * self.c);
                for i in 0..kx1.saturating_sub(kx0) {
                    amx::op::<{ amx::LDX }>(xp.add(i * self.c) as u64);
                    amx::op::<{ amx::LDY }>(kp.add(i * self.c) as u64);
                    amx::op::<{ amx::FMA32 }>(amx::VECTOR);
                }
            }
            self.tail.store::<1>(tail, same.wrapping_add(ox * self.c), 0, out);
        }
    }

    /// 16 channels of the output columns `lo..hi`, whose taps are all inside the input, in tiles
    /// of `P` columns: per kernel row the `NX` input columns they read go to X, the `KW` weights
    /// to Y, and then `NF = P * KW` multiply-adds follow, kernel column by kernel column.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn amx_row<const KW: usize, const SW: usize, const P: usize, const NX: usize, const NF: usize>(
        &self,
        tail: &AmxTailTable,
        from: *const f32,
        k: *const f32,
        same: *const f32,
        out: *mut f32,
        rows: usize,
        (lo, hi): (usize, usize),
    ) {
        const { assert!(NX == (P - 1) * SW + KW && NX <= 8 && KW < 8 && NF == P * KW) };
        unsafe {
            let c = self.c;
            if hi - lo < P {
                for ox in lo..hi {
                    self.amx_edge(tail, from, k, same, out.add(ox * c), ox, rows);
                }
                return;
            }
            // Operands the compiler keeps in registers rather than building again per use.
            let fmas: [u64; NF] = std::hint::black_box(std::array::from_fn(|i| {
                let (kx, p) = ((i / P) as u64, i % P);
                amx::VECTOR | ((p as u64) << 20) | ((((p * SW) as u64 + kx) * 64) << 10) | (kx * 64)
            }));
            // One pixel on in memory and one register on.
            let step = (4 * c) as u64 + (1 << 56);
            // From past a row's last load to the start of the next row.
            let x_next = ((4 * self.iw * c) as u64).wrapping_sub(step.wrapping_mul(NX as u64));
            let k_next = ((4 * KW * c) as u64).wrapping_sub(step.wrapping_mul(KW as u64));
            let mut ox = lo;
            loop {
                AmxTail::start::<P>(tail);
                if rows > 0 {
                    let at = (from.add((ox * SW - self.pl) * c) as u64, k as u64, step, x_next, k_next, rows);
                    match NF {
                        18 => amx_dw_rows!(at, fmas, [0 1 2 3 4 5 6 7], [0 1 2], [f0 0 f1 1 f2 2 f3 3 f4 4 f5 5 f6 6 f7 7 f8 8 f9 9 f10 10 f11 11 f12 12 f13 13 f14 14 f15 15 f16 16 f17 17]),
                        20 => amx_dw_rows!(at, fmas, [0 1 2 3 4 5 6 7], [0 1 2 3 4], [f0 0 f1 1 f2 2 f3 3 f4 4 f5 5 f6 6 f7 7 f8 8 f9 9 f10 10 f11 11 f12 12 f13 13 f14 14 f15 15 f16 16 f17 17 f18 18 f19 19]),
                        9 => amx_dw_rows!(at, fmas, [0 1 2 3 4 5 6], [0 1 2], [f0 0 f1 1 f2 2 f3 3 f4 4 f5 5 f6 6 f7 7 f8 8]),
                        10 => amx_dw_rows!(at, fmas, [0 1 2 3 4 5 6], [0 1 2 3 4], [f0 0 f1 1 f2 2 f3 3 f4 4 f5 5 f6 6 f7 7 f8 8 f9 9]),
                        _ => unreachable!("no AMX depthwise tile of this size"),
                    }
                }
                self.tail.store::<P>(tail, same.wrapping_add(ox * c), step, out.add(ox * c));
                if ox + P >= hi {
                    break;
                }
                ox = (ox + P).min(hi - P);
            }
        }
    }

    fn run(&self, x: &[f32], k: &[f32], b: &[f32], out: &mut [f32]) {
        if self.amx {
            return self.run_amx(x, k, b, out);
        }
        // Output columns whose kernel columns are all inside the input.
        let full = |ox: usize| self.kx_range(ox) == (0, self.kw);
        let lo = (0..self.ow).find(|&ox| full(ox)).unwrap_or(self.ow);
        let hi = (lo..self.ow).find(|&ox| !full(ox)).unwrap_or(self.ow);
        let (c, ow) = (self.c, self.ow);
        for oy in 0..self.oh {
            let iy0 = (oy * self.sh) as isize - self.pt as isize;
            let ky = ((-iy0).max(0) as usize, (self.ih as isize - iy0).clamp(0, self.kh as isize) as usize);
            let mut cb = 0;
            // SAFETY: every read is of a tap inside the input (ky and kx ranges), at channels
            // below c; every write is of an output of row oy.
            unsafe {
                let ptrs = |cb: usize| (x.as_ptr().add(cb), k.as_ptr().add(cb), b.as_ptr().add(cb));
                let ob = out.as_mut_ptr().add(oy * ow * c);
                while cb + 16 <= c {
                    let (xb, kb, bb) = ptrs(cb);
                    self.row_block::<4>(xb, kb, bb, ob.add(cb), iy0, ky, (lo, hi));
                    cb += 16;
                }
                if cb + 8 <= c {
                    let (xb, kb, bb) = ptrs(cb);
                    self.row_block::<2>(xb, kb, bb, ob.add(cb), iy0, ky, (lo, hi));
                    cb += 8;
                }
                if cb + 4 <= c {
                    let (xb, kb, bb) = ptrs(cb);
                    self.row_block::<1>(xb, kb, bb, ob.add(cb), iy0, ky, (lo, hi));
                }
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
impl Op for FastDepthWiseHwc {
    fn name(&self) -> StaticName {
        "FastDepthWiseHwc".into()
    }

    op_as_typed_op!();
}

#[cfg(target_arch = "aarch64")]
impl EvalOp for FastDepthWiseHwc {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let contiguous = |t: &Tensor| t.strides() == &*Tensor::natural_strides(t.shape()) && t.len() == t.shape().iter().product::<usize>();
        let input_owned;
        let input: &Tensor = if contiguous(&inputs[0]) {
            &inputs[0]
        } else {
            input_owned = inputs[0].to_plain_array_view::<f32>()?.as_standard_layout().into_owned().into_tensor();
            &input_owned
        };
        let kernel_owned;
        let kernel: &Tensor = if contiguous(&inputs[1]) {
            &inputs[1]
        } else {
            kernel_owned = inputs[1].to_plain_array_view::<f32>()?.as_standard_layout().into_owned().into_tensor();
            &kernel_owned
        };
        let xv = input.try_as_plain_ram()?;
        let kv = kernel.try_as_plain_ram()?;
        let bv = inputs[2].try_as_plain_ram()?;
        let (x, k, b) = (xv.as_slice::<f32>()?, kv.as_slice::<f32>()?, bv.as_slice::<f32>()?);
        ensure!(
            x.len() == self.ih * self.iw * self.c && k.len() == self.kh * self.kw * self.c && b.len() == self.c,
            "FastDepthWiseHwc input sizes changed"
        );
        // SAFETY: f32 has no invalid bit patterns, and every output is written by run.
        let mut out = unsafe { Tensor::uninitialized::<f32>(&self.output)? };
        {
            let mut ov = out.try_as_plain_ram_mut()?;
            let o = ov.as_slice_mut::<f32>()?;
            self.run(x, k, b, o);
        }
        Ok(tvec!(out.into_tvalue()))
    }
}

#[cfg(target_arch = "aarch64")]
impl TypedOp for FastDepthWiseHwc {
    fn output_facts(&self, _inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        Ok(tvec!(f32::fact(&self.output)))
    }

    as_op!();
}

/// Swaps the f32 matmuls of the 1x1 convolutions for [`AmxPointwise`], on Apple processors where
/// tract runs some of the model's on its AMX kernel: those, whose activation then needs no pack,
/// and the ones it runs on its NEON kernels. Both kernels, and this op, compute an output as +0.0 plus one fused multiply-add per k
/// in order, then the fused ops in order. tract keeps the narrow and the scattered outputs off
/// AMX because its tile is 32x32 and stores them lane by lane. Returns how many it swapped.
#[cfg(target_arch = "aarch64")]
fn swap_in_amx_pointwise(model: &mut TypedModel) -> Result<usize> {
    use tract_onnx::tract_core::ops::matmul::optimized::{MatMulOperand, OptMatMul, ProtoFusedSpec};
    use tract_onnx::tract_core::tract_linalg::mmm::OutputStoreSpec;
    use tract_onnx::tract_core::tract_linalg::BinOp;
    let runs_on = |op: &OptMatMul, prefix: &str| op.mmm.len() == 1 && op.mmm[0].name().starts_with(prefix);
    if !model.nodes.iter().any(|n| n.op_as::<OptMatMul>().is_some_and(|op| runs_on(op, "apple_amx_mmm_f32"))) {
        return Ok(0);
    }
    let f32_dt = f32::datum_type();
    let mut swapped = 0;
    for id in 0..model.nodes.len() {
        let node = &model.nodes[id];
        let Some(op) = node.op_as::<OptMatMul>() else { continue };
        if !(runs_on(op, "arm64simd_mmm_f32") || runs_on(op, "apple_amx_mmm_f32")) || !op.trivial_path || op.c_fact.datum_type != f32_dt {
            continue;
        }
        let (Some(c_shape), Some(cm), Some(cn)) = (op.c_fact.shape.as_concrete(), op.c_m_axis, op.c_n_axis) else { continue };
        if cm == cn || c_shape.iter().enumerate().any(|(i, &d)| i != cm && i != cn && d != 1) {
            continue;
        }
        let (m, n, hwc_out) = (c_shape[cm], c_shape[cn], cm < cn);
        if m < 16 || m % 16 != 0 || n < 2 || (hwc_out && n % 8 != 0) {
            continue;
        }
        let [ProtoFusedSpec::AddMatMul { geo, a: MatMulOperand::Input(act), b: MatMulOperand::Const(w), .. }, epilogue @ .., ProtoFusedSpec::Store(oss)] = &op.micro_ops[..] else {
            continue;
        };
        let Some(k) = geo.k.as_i64().map(|k| k as usize) else { continue };
        if k == 0 || w.k() != k || w.mn() != n || !matches!(oss[..], [OutputStoreSpec::View { m_axis: Some(a), n_axis: Some(b), .. }] if a == cm && b == cn) {
            continue;
        }
        let konst = |slot: usize| -> Option<Vec<f32>> {
            let t = model.outlet_fact(*node.inputs.get(slot)?).ok()?.konst.clone()?;
            if t.datum_type() != f32_dt {
                return None;
            }
            Some(t.try_as_plain_ram().ok()?.as_slice::<f32>().ok()?.to_vec())
        };
        // A bias per channel, then at most one of a scalar max and a matrix of the output's shape.
        let (mut bias, mut max, mut add, mut fits) = (None, None, None, true);
        for (i, o) in epilogue.iter().enumerate() {
            match o {
                ProtoFusedSpec::BinPerCol(v, BinOp::Add, _) if i == 0 => {
                    bias = konst(*v).filter(|b| b.len() == n).map(|b| b.iter().map(|v| v.to_bits()).chain(std::iter::repeat(0)).take(n.next_multiple_of(16)).collect::<Vec<u32>>());
                    fits &= bias.is_some();
                }
                ProtoFusedSpec::BinScalar(v, BinOp::Max) if i + 1 == epilogue.len() => {
                    max = konst(*v).filter(|s| s.len() == 1).map(|s| s[0].to_bits());
                    fits &= max.is_some();
                }
                ProtoFusedSpec::AddUnicast(OutputStoreSpec::View { m_axis: Some(ma), n_axis: Some(na), .. }, v, _) if i + 1 == epilogue.len() && !hwc_out => {
                    let fact = node.inputs.get(*v).and_then(|o| model.outlet_fact(*o).ok());
                    let shape = fact.filter(|f| f.datum_type == f32_dt).and_then(|f| f.shape.as_concrete());
                    fits &= na < ma && shape.is_some_and(|s| s.get(*ma) == Some(&m) && s.get(*na) == Some(&n) && s.iter().product::<usize>() == m * n);
                    add = Some(*v);
                }
                _ => fits = false,
            }
        }
        if !fits {
            continue;
        }
        // The activation's pack: read what it packs instead.
        let pack_outlet = node.inputs[*act];
        let pack = &model.nodes[pack_outlet.node];
        if pack.op.name() != "OptMatMulPack" || pack.inputs.len() != 1 || pack.outputs[0].successors.len() != 1 {
            continue;
        }
        let info = pack.op.info()?.join(" ");
        let axis = |key: &str| info.split(key).nth(1).and_then(|s| s.split(|c: char| !c.is_ascii_digit()).next()?.parse::<usize>().ok());
        let (Some(k_axis), Some(m_axis)) = (axis("k axis: "), axis("mn axis: ")) else { continue };
        let mut src = pack.inputs[0];
        let src_fact = model.outlet_fact(src)?;
        let Some(s) = src_fact.shape.as_concrete() else { continue };
        let hwc_in = m_axis < k_axis;
        if src_fact.datum_type != f32_dt
            || s.get(k_axis) != Some(&k)
            || s.get(m_axis) != Some(&m)
            || s.iter().product::<usize>() != k * m
            || (hwc_in && k % 8 != 0)
        {
            continue;
        }
        // A reshape that only feeds the pack keeps the values in order: read its input.
        while model.nodes[src.node].op.name() == "IntoShape" && model.nodes[src.node].inputs.len() == 1 && model.nodes[src.node].outputs[0].successors.len() == 1 {
            let before = model.nodes[src.node].inputs[0];
            let f = model.outlet_fact(before)?;
            if f.datum_type != f32_dt || f.shape.as_concrete().map(|s| s.iter().product::<usize>()) != Some(k * m) {
                break;
            }
            src = before;
        }
        // Weights in blocks of 16 channels, k by k; channels past n are zero.
        let blocks = n.div_ceil(16);
        let mut weights = vec![0u32; blocks * k * 16];
        let mut row = vec![0.0f32; k];
        for j in 0..n {
            w.extract_at_mn_f32(j, &mut row)?;
            for (kk, v) in row.iter().enumerate() {
                weights[(j / 16 * k + kk) * 16 + j % 16] = v.to_bits();
            }
        }
        let act = *act;
        let fast = AmxPointwise { output: c_shape.to_vec(), act, k, m, n, hwc_in, hwc_out, weights, bias, max, add };
        model.nodes[id].op = Box::new(fast);
        model.add_edge(src, InletId::new(id, act))?;
        swapped += 1;
    }
    if swapped > 0 {
        // The packs now feed nothing; drop them from the graph.
        model.compact()?;
    }
    Ok(swapped)
}

/// A 1x1 convolution of `m` pixels from `k` to `n` channels on Apple's AMX unit, in tiles of 64
/// pixels by 16 channels. See [`swap_in_amx_pointwise`] for the arithmetic it repeats.
#[cfg(target_arch = "aarch64")]
#[derive(Clone, Debug, Hash, PartialEq, Eq)]
struct AmxPointwise {
    output: Vec<usize>,
    /// Input slot of the activation.
    act: usize,
    k: usize,
    m: usize,
    n: usize,
    /// The activation holds each pixel's channels together (else each channel's pixels).
    hwc_in: bool,
    /// The same for the output.
    hwc_out: bool,
    /// `weights[(block * k + kk) * 16 + channel % 16]`, as bits.
    weights: Vec<u32>,
    /// One value per channel, padded to whole blocks, as bits.
    bias: Option<Vec<u32>>,
    max: Option<u32>,
    /// Input slot of a matrix added to the output (channel first, as the output then is).
    add: Option<usize>,
}

/// AMX instruction numbers and operand bits, as tract's `build.rs` and its AMX kernel use them.
#[cfg(target_arch = "aarch64")]
mod amx {
    pub const LDX: u32 = 0;
    pub const LDY: u32 = 1;
    pub const STZ: u32 = 5;
    pub const FMA32: u32 = 12;
    pub const VECFP: u32 = 19;
    /// `fma32`: leave Z, Y or X out of `z + x * y`.
    pub const SKIP_Z: u64 = 1 << 27;
    pub const SKIP_Y: u64 = 1 << 28;
    pub const SKIP_X: u64 = 1 << 29;
    /// `fma32` on one row of Z rather than on a 16x16 tile.
    pub const VECTOR: u64 = 1 << 63;
    /// `fma32` on a tile: only the column of one lane of X, lane 0 here, is written.
    pub const ONE_X_LANE: u64 = 1 << 46;
    /// Added to an operand with [`ONE_X_LANE`]: the lane after.
    pub const NEXT_X_LANE: u64 = 1 << 41;
    /// `vecfp`: `z = max(x, z)` on f32 lanes.
    pub const MAX_F32: u64 = 7 << 47 | 1 << 44;
    /// Loads and stores: this register and the next, 128 bytes at an address that is a multiple
    /// of [`PAIR_ALIGN`].
    pub const PAIR: u64 = 1 << 62;
    pub const PAIR_ALIGN: usize = 128;

    /// One AMX instruction on `operand`.
    ///
    /// # Safety
    /// The processor has AMX and it is switched on; a load or store operand points at 64 bytes.
    #[inline(always)]
    pub unsafe fn op<const OP: u32>(operand: u64) {
        unsafe {
            std::arch::asm!(
                ".word (0x201000 + ({op} << 5) + 0{x} - ((0{x} >> 4) * 6))",
                op = const OP,
                x = in(reg) operand,
                options(nostack, preserves_flags),
            );
        }
    }

    /// `op::<FMA32>`, which touches no memory: operands held in local values stay in registers.
    ///
    /// # Safety
    /// The processor has AMX and it is switched on.
    #[inline(always)]
    pub unsafe fn fma32(operand: u64) {
        unsafe {
            std::arch::asm!(
                ".word (0x201000 + (12 << 5) + 0{x} - ((0{x} >> 4) * 6))",
                x = in(reg) operand,
                options(nomem, nostack, preserves_flags),
            );
        }
    }

    /// Switches AMX on for this thread, all its registers zero.
    ///
    /// # Safety
    /// The processor has AMX.
    pub unsafe fn set() {
        unsafe { std::arch::asm!("nop", "nop", "nop", ".word 0x201220", options(nostack, preserves_flags)) }
    }

    /// Switches AMX off again.
    ///
    /// # Safety
    /// AMX is on.
    pub unsafe fn clr() {
        unsafe { std::arch::asm!("nop", "nop", "nop", ".word 0x201221", options(nostack, preserves_flags)) }
    }
}

/// `Z[v] += pixels[v] (x) weights` for the four 16x16 tiles `v` and every k: `COEF` loads 16
/// weights to register 0 of its file, `PIX` loads 16 pixels per tile to registers 0 to 3 of the
/// other. `fma` holds the four tile operands; `stride` is the bytes from one k's pixels to the next.
/// `whole` says that all four tiles are in use, the second and fourth right after the one before.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn amx_tiles<const COEF: u32, const PIX: u32>(weights: *const f32, pixels: [*const f32; 4], stride: usize, fma: [u64; 4], k: usize, whole: bool) {
    let p = |v: usize| pixels[v] as u64 | (v as u64) << 56;
    if whole && k.is_multiple_of(4) && k > 0 && (pixels[0] as usize | pixels[2] as usize | stride).is_multiple_of(amx::PAIR_ALIGN) {
        // Two registers per load, and four of the k a turn.
        unsafe {
            std::arch::asm!(
                "2:",
                ".rept 4",
                ".word (0x201000 + ({coef} << 5) + 0{w} - ((0{w} >> 4) * 6))",
                ".word (0x201000 + ({pix} << 5) + 0{p0} - ((0{p0} >> 4) * 6))",
                ".word (0x201000 + ({pix} << 5) + 0{p2} - ((0{p2} >> 4) * 6))",
                "add {w}, {w}, #64",
                "add {p0}, {p0}, {s}",
                "add {p2}, {p2}, {s}",
                ".word (0x201000 + (12 << 5) + 0{f0} - ((0{f0} >> 4) * 6))",
                ".word (0x201000 + (12 << 5) + 0{f1} - ((0{f1} >> 4) * 6))",
                ".word (0x201000 + (12 << 5) + 0{f2} - ((0{f2} >> 4) * 6))",
                ".word (0x201000 + (12 << 5) + 0{f3} - ((0{f3} >> 4) * 6))",
                ".endr",
                "subs {k}, {k}, #4",
                "b.ne 2b",
                coef = const COEF,
                pix = const PIX,
                w = inout(reg) weights => _,
                p0 = inout(reg) p(0) | amx::PAIR => _,
                p2 = inout(reg) p(2) | amx::PAIR => _,
                s = in(reg) stride,
                f0 = in(reg) fma[0],
                f1 = in(reg) fma[1],
                f2 = in(reg) fma[2],
                f3 = in(reg) fma[3],
                k = inout(reg) k => _,
                options(nostack),
            );
        }
        return;
    }
    unsafe {
        std::arch::asm!(
            "2:",
            ".word (0x201000 + ({coef} << 5) + 0{w} - ((0{w} >> 4) * 6))",
            ".word (0x201000 + ({pix} << 5) + 0{p0} - ((0{p0} >> 4) * 6))",
            ".word (0x201000 + ({pix} << 5) + 0{p1} - ((0{p1} >> 4) * 6))",
            ".word (0x201000 + ({pix} << 5) + 0{p2} - ((0{p2} >> 4) * 6))",
            ".word (0x201000 + ({pix} << 5) + 0{p3} - ((0{p3} >> 4) * 6))",
            "add {w}, {w}, #64",
            "add {p0}, {p0}, {s}",
            "add {p1}, {p1}, {s}",
            "add {p2}, {p2}, {s}",
            "add {p3}, {p3}, {s}",
            ".word (0x201000 + (12 << 5) + 0{f0} - ((0{f0} >> 4) * 6))",
            ".word (0x201000 + (12 << 5) + 0{f1} - ((0{f1} >> 4) * 6))",
            ".word (0x201000 + (12 << 5) + 0{f2} - ((0{f2} >> 4) * 6))",
            ".word (0x201000 + (12 << 5) + 0{f3} - ((0{f3} >> 4) * 6))",
            "subs {k}, {k}, #1",
            "b.ne 2b",
            coef = const COEF,
            pix = const PIX,
            w = inout(reg) weights => _,
            p0 = inout(reg) p(0) => _,
            p1 = inout(reg) p(1) => _,
            p2 = inout(reg) p(2) => _,
            p3 = inout(reg) p(3) => _,
            s = in(reg) stride,
            f0 = in(reg) fma[0],
            f1 = in(reg) fma[1],
            f2 = in(reg) fma[2],
            f3 = in(reg) fma[3],
            k = inout(reg) k => _,
            options(nostack),
        );
    }
}

/// Transposes `blocks` 8x8 blocks: eight rows of `8 * blocks` floats, `k` apart, into `8 * blocks`
/// rows of eight floats, 32 floats apart.
#[cfg(target_arch = "aarch64")]
unsafe fn transpose_rows8(src: *const f32, k: usize, dst: *mut f32, blocks: usize) {
    unsafe {
        std::arch::asm!(
            "2:",
            "ldp q0, q1, [{p0}], #32",
            "ldp q2, q3, [{p1}], #32",
            "ldp q4, q5, [{p2}], #32",
            "ldp q6, q7, [{p3}], #32",
            "ldp q16, q17, [{p4}], #32",
            "ldp q18, q19, [{p5}], #32",
            "ldp q20, q21, [{p6}], #32",
            "ldp q22, q23, [{p7}], #32",
            // Columns 0 to 3 of rows 0 to 3, then of rows 4 to 7.
            "trn1 v24.4s, v0.4s, v2.4s",
            "trn2 v25.4s, v0.4s, v2.4s",
            "trn1 v26.4s, v4.4s, v6.4s",
            "trn2 v27.4s, v4.4s, v6.4s",
            "trn1 v28.4s, v16.4s, v18.4s",
            "trn2 v29.4s, v16.4s, v18.4s",
            "trn1 v30.4s, v20.4s, v22.4s",
            "trn2 v31.4s, v20.4s, v22.4s",
            "trn1 v0.2d, v24.2d, v26.2d",
            "trn1 v2.2d, v25.2d, v27.2d",
            "trn2 v4.2d, v24.2d, v26.2d",
            "trn2 v6.2d, v25.2d, v27.2d",
            "trn1 v16.2d, v28.2d, v30.2d",
            "trn1 v18.2d, v29.2d, v31.2d",
            "trn2 v20.2d, v28.2d, v30.2d",
            "trn2 v22.2d, v29.2d, v31.2d",
            // Columns 4 to 7.
            "trn1 v24.4s, v1.4s, v3.4s",
            "trn2 v25.4s, v1.4s, v3.4s",
            "trn1 v26.4s, v5.4s, v7.4s",
            "trn2 v27.4s, v5.4s, v7.4s",
            "trn1 v28.4s, v17.4s, v19.4s",
            "trn2 v29.4s, v17.4s, v19.4s",
            "trn1 v30.4s, v21.4s, v23.4s",
            "trn2 v31.4s, v21.4s, v23.4s",
            "trn1 v1.2d, v24.2d, v26.2d",
            "trn1 v3.2d, v25.2d, v27.2d",
            "trn2 v5.2d, v24.2d, v26.2d",
            "trn2 v7.2d, v25.2d, v27.2d",
            "trn1 v17.2d, v28.2d, v30.2d",
            "trn1 v19.2d, v29.2d, v31.2d",
            "trn2 v21.2d, v28.2d, v30.2d",
            "trn2 v23.2d, v29.2d, v31.2d",
            "stp q0, q16, [{d}]",
            "stp q2, q18, [{d}, #128]",
            "stp q4, q20, [{d}, #256]",
            "stp q6, q22, [{d}, #384]",
            "stp q1, q17, [{d}, #512]",
            "stp q3, q19, [{d}, #640]",
            "stp q5, q21, [{d}, #768]",
            "stp q7, q23, [{d}, #896]",
            "add {d}, {d}, #1024",
            "subs {n}, {n}, #1",
            "b.ne 2b",
            p0 = inout(reg) src => _,
            p1 = inout(reg) src.add(k) => _,
            p2 = inout(reg) src.add(2 * k) => _,
            p3 = inout(reg) src.add(3 * k) => _,
            p4 = inout(reg) src.add(4 * k) => _,
            p5 = inout(reg) src.add(5 * k) => _,
            p6 = inout(reg) src.add(6 * k) => _,
            p7 = inout(reg) src.add(7 * k) => _,
            d = inout(reg) dst => _,
            n = inout(reg) blocks => _,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _, out("v6") _, out("v7") _,
            out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _, out("v21") _, out("v22") _, out("v23") _,
            out("v24") _, out("v25") _, out("v26") _, out("v27") _, out("v28") _, out("v29") _, out("v30") _, out("v31") _,
            options(nostack),
        );
    }
}

/// Stores the first `rows` rows of tile `v` of Z, `stride` floats apart from `to`, each after a
/// max with X7 when `max` is set.
///
/// # Safety
/// AMX is on and every row has 16 floats at its place.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn store_tile(to: *mut f32, stride: usize, v: usize, rows: usize, max: bool) {
    unsafe { store_tiles::<0>(to, stride, v, rows, max) };
}

/// [`store_tile`], and with `PAIR` 1 tile `v + 1` as well, each of its rows right after the one of
/// tile `v`; `to` and the bytes of `stride` are then multiples of [`amx::PAIR_ALIGN`].
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn store_tiles<const PAIR: u64>(to: *mut f32, stride: usize, v: usize, rows: usize, max: bool) {
    // Each step: `stride` floats on in memory and one row of the tile on.
    let mut at = (
        to as u64 | (v as u64) << 56 | if PAIR == 1 { amx::PAIR } else { 0 },
        amx::MAX_F32 | (7 * 64) << 10 | (v as u64) << 20,
    );
    let step = (4 * stride) as u64 + (4 << 56);
    unsafe {
        for _ in 0..rows / 8 {
            at = store_rows::<8, PAIR>(at, step, max);
        }
        for _ in 0..rows % 8 {
            at = store_rows::<1, PAIR>(at, step, max);
        }
    }
}

/// `R` rows of [`store_tiles`] from the operands `(store, max)`; returns those of the next row.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn store_rows<const R: usize, const PAIR: u64>((mut to, mut larger): (u64, u64), step: u64, max: bool) -> (u64, u64) {
    unsafe {
        if max {
            std::arch::asm!(
                ".rept {r}",
                ".word (0x201260 + 0{f} - ((0{f} >> 4) * 6))",
                ".if {pair}",
                "add {f}, {f}, #256, lsl #12",
                ".word (0x201260 + 0{f} - ((0{f} >> 4) * 6))",
                "add {f}, {f}, #768, lsl #12",
                ".else",
                "add {f}, {f}, #1024, lsl #12",
                ".endif",
                ".word (0x2010a0 + 0{to} - ((0{to} >> 4) * 6))",
                "add {to}, {to}, {step}",
                ".endr",
                r = const R,
                pair = const PAIR,
                f = inout(reg) larger,
                to = inout(reg) to,
                step = in(reg) step,
                options(nostack, preserves_flags),
            );
        } else {
            std::arch::asm!(
                ".rept {r}",
                ".word (0x2010a0 + 0{to} - ((0{to} >> 4) * 6))",
                "add {to}, {to}, {step}",
                ".endr",
                r = const R,
                to = inout(reg) to,
                step = in(reg) step,
                options(nostack, preserves_flags),
            );
        }
    }
    (to, larger)
}

/// `fma32` with `operand` and with it one, two and three rows of Z on.
///
/// # Safety
/// AMX is on.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn fma_four_tiles(operand: u64) {
    unsafe {
        std::arch::asm!(
            ".rept 4",
            ".word (0x201180 + 0{f} - ((0{f} >> 4) * 6))",
            "add {f}, {f}, #256, lsl #12",
            ".endr",
            f = inout(reg) operand => _,
            options(nostack, preserves_flags),
        );
    }
}

/// Transposes 16 rows of `k` floats, `k` apart, into `k` rows of 16 floats, 32 floats apart: row
/// `p` is written down column `p` of a tile, then the tile is stored by rows. A last block of
/// fewer than 16 columns is taken with the ones before it. Uses Y0 and tile 0 of Z.
///
/// # Safety
/// AMX is on, `k` is at least 16, `src` holds `16 * k` floats and `dst` `32 * k - 16`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn transpose16(src: *const f32, k: usize, dst: *mut f32) {
    let mut c = 0;
    loop {
        unsafe {
            let (mut from, mut column) = (src.add(c) as u64, amx::SKIP_X | amx::SKIP_Z | amx::ONE_X_LANE);
            for _ in 0..16 {
                amx::op::<{ amx::LDY }>(from);
                amx::fma32(column);
                from = from.wrapping_add(4 * k as u64);
                column += amx::NEXT_X_LANE;
            }
            let mut to = dst.add(32 * c) as u64;
            for _ in 0..16 {
                amx::op::<{ amx::STZ }>(to);
                // 32 floats on in memory and one row of the tile on.
                to = to.wrapping_add(128 + (4 << 56));
            }
        }
        if c + 16 >= k {
            break;
        }
        c = (c + 16).min(k - 16);
    }
}

/// [`transpose16`] on 32 rows at once, rows 16 to 31 to the 16 floats after those of rows 0 to 15,
/// two rows per store. Uses Y0, Y1 and tiles 0 and 1 of Z.
///
/// # Safety
/// AMX is on, `k` is at least 16, `src` holds `32 * k` floats and `dst` as many, at a multiple of
/// [`amx::PAIR_ALIGN`].
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn transpose32(src: *const f32, k: usize, dst: *mut f32) {
    let column = amx::SKIP_X | amx::SKIP_Z | amx::ONE_X_LANE;
    let mut c = 0;
    loop {
        unsafe {
            std::arch::asm!(
                ".rept 16",
                ".word (0x201020 + 0{a} - ((0{a} >> 4) * 6))",
                ".word (0x201020 + 0{b} - ((0{b} >> 4) * 6))",
                "add {a}, {a}, {s}",
                "add {b}, {b}, {s}",
                ".word (0x201180 + 0{f} - ((0{f} >> 4) * 6))",
                ".word (0x201180 + 0{g} - ((0{g} >> 4) * 6))",
                "add {f}, {f}, {lane}",
                "add {g}, {g}, {lane}",
                ".endr",
                ".rept 16",
                ".word (0x2010a0 + 0{to} - ((0{to} >> 4) * 6))",
                "add {to}, {to}, {down}",
                ".endr",
                a = inout(reg) src.add(c) as u64 => _,
                b = inout(reg) src.add(16 * k + c) as u64 | 1 << 56 => _,
                s = in(reg) 4 * k,
                f = inout(reg) column => _,
                g = inout(reg) column | 1 << 20 | 64 => _,
                lane = in(reg) amx::NEXT_X_LANE,
                to = inout(reg) dst.add(32 * c) as u64 | amx::PAIR => _,
                // 32 floats on in memory and one row of the tiles on.
                down = in(reg) 128u64 + (4 << 56),
                options(nostack, preserves_flags),
            );
        }
        if c + 16 >= k {
            break;
        }
        c = (c + 16).min(k - 16);
    }
}

#[cfg(target_arch = "aarch64")]
impl AmxPointwise {
    /// The whole product. `add` is there when the op has one, of the output's length.
    fn run(&self, x: &[f32], add: Option<&[f32]>, out: &mut [f32]) {
        let (k, m, n) = (self.k, self.m, self.n);
        assert!(x.len() == k * m && out.len() == m * n && m % 16 == 0 && add.is_none_or(|a| a.len() == m * n && !self.hwc_out));
        assert!(self.weights.len() == n.div_ceil(16) * k * 16 && self.bias.as_ref().is_none_or(|b| b.len() == n.div_ceil(16) * 16));
        assert!(if self.hwc_in { k % 8 == 0 } else { true } && (!self.hwc_out || n % 8 == 0));
        // Two panels of 32 pixels, `panel[kk * 32 + pixel]`, when the input's channels are together.
        // They start at a multiple of 128 bytes, for loads of two registers.
        let mut room = vec![0f32; if self.hwc_in { 64 * k + 32 } else { 0 }];
        let start = room.as_ptr().align_offset(amx::PAIR_ALIGN).min(room.len() - room.len().min(64 * k));
        let panels = &mut room[start..];
        assert!(!self.hwc_in || panels.len() >= 64 * k);
        let floor = [f32::from_bits(self.max.unwrap_or(0)); 16];
        // SAFETY: the op is only swapped in where tract runs AMX itself. Every pointer below is
        // inside the slices whose lengths are asserted above: pixels p0..p0 + 16 * tiles are below
        // m, channels below n (weights and bias are padded to whole blocks), and a tile that is
        // not used reads tile 0's pixels again. Nothing between set and clr returns or unwinds.
        unsafe {
            amx::set();
            // X7 holds the floor of a max throughout.
            amx::op::<{ amx::LDX }>(floor.as_ptr() as u64 | 7 << 56);
            for p0 in (0..m).step_by(64) {
                let tiles = ((m - p0) / 16).min(4);
                let (mut pixels, mut stride) = ([x.as_ptr().wrapping_add(p0); 4], m * 4);
                if self.hwc_in {
                    stride = 128;
                    pixels = [panels.as_ptr(); 4];
                    for v in (0..if k >= 16 { tiles } else { 0 }).step_by(2) {
                        let (from, to) = (x.as_ptr().add((p0 + 16 * v) * k), panels.as_mut_ptr().add(v / 2 * 32 * k));
                        if v + 1 < tiles && (to as usize).is_multiple_of(amx::PAIR_ALIGN) {
                            transpose32(from, k, to);
                            continue;
                        }
                        transpose16(from, k, to);
                        if v + 1 < tiles {
                            transpose16(from.add(16 * k), k, to.add(16));
                        }
                    }
                    for i in (0..if k >= 16 { 0 } else { tiles * 16 }).step_by(8) {
                        transpose_rows8(x.as_ptr().add((p0 + i) * k), k, panels.as_mut_ptr().add(i / 32 * 32 * k + i % 32), k / 8);
                    }
                }
                for (v, p) in pixels.iter_mut().enumerate().take(tiles) {
                    *p = p.add(if self.hwc_in { v / 2 * 32 * k + v % 2 * 16 } else { v * 16 });
                }
                // From the last block back: see the end of tile_hwc.
                for c0 in (0..n).step_by(16).rev() {
                    if self.hwc_out {
                        self.tile_hwc(pixels, stride, p0, tiles, c0, out.as_mut_ptr());
                    } else {
                        self.tile_chw(pixels, stride, p0, tiles, c0, add.map(|a| a.as_ptr()), out.as_mut_ptr());
                    }
                }
            }
            amx::clr();
        }
    }

    /// Pixels on Y, channels on X: a row of Z is one pixel's 16 channels.
    #[inline(always)]
    unsafe fn tile_hwc(&self, pixels: [*const f32; 4], stride: usize, p0: usize, tiles: usize, c0: usize, out: *mut f32) {
        unsafe {
            let n = self.n;
            fma_four_tiles(amx::SKIP_X | amx::SKIP_Y | amx::SKIP_Z);
            let w = self.weights.as_ptr().cast::<f32>().add(c0 * self.k);
            amx_tiles::<{ amx::LDX }, { amx::LDY }>(w, pixels, stride, std::array::from_fn(|v| (v as u64) << 20 | (v as u64) << 6), self.k, tiles == 4);
            if let Some(bias) = &self.bias {
                amx::op::<{ amx::LDX }>(bias.as_ptr().add(c0) as u64 | 4 << 56);
                fma_four_tiles(amx::SKIP_Y | (4 * 64) << 10);
            }
            // The last 8 channels are stored as 16, over the first of the next pixel, which `run`
            // writes later; only the last pixel of all has none after it.
            let ends = n - c0 < 16 && p0 + 16 * tiles == self.m;
            for v in 0..tiles {
                let rows = if ends && v + 1 == tiles { 15 } else { 16 };
                store_tile(out.add((p0 + 16 * v) * n + c0), n, v, rows, self.max.is_some());
            }
            if ends {
                let mut lanes = [0f32; 16];
                let v = tiles - 1;
                if self.max.is_some() {
                    amx::op::<{ amx::VECFP }>(amx::MAX_F32 | (7 * 64) << 10 | (60 + v as u64) << 20);
                }
                amx::op::<{ amx::STZ }>(lanes.as_mut_ptr() as u64 | (60 + v as u64) << 56);
                std::ptr::copy_nonoverlapping(lanes.as_ptr(), out.add((self.m - 1) * n + c0), 8);
            }
        }
    }

    /// Pixels on X, channels on Y: a row of Z is 16 pixels of one channel.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn tile_chw(&self, pixels: [*const f32; 4], stride: usize, p0: usize, tiles: usize, c0: usize, add: Option<*const f32>, out: *mut f32) {
        unsafe {
            fma_four_tiles(amx::SKIP_X | amx::SKIP_Y | amx::SKIP_Z);
            let w = self.weights.as_ptr().cast::<f32>().add(c0 * self.k);
            amx_tiles::<{ amx::LDY }, { amx::LDX }>(w, pixels, stride, std::array::from_fn(|v| (v as u64) << 20 | (v as u64) << 16), self.k, tiles == 4);
            if let Some(bias) = &self.bias {
                amx::op::<{ amx::LDY }>(bias.as_ptr().add(c0) as u64 | 4 << 56);
                fma_four_tiles(amx::SKIP_X | (4 * 64));
            }
            let rows = (self.n - c0).min(16);
            let first = out.add(c0 * self.m + p0);
            let pairs = tiles == 4 && (first as usize | (4 * self.m)).is_multiple_of(amx::PAIR_ALIGN);
            for v in 0..tiles {
                let at = c0 * self.m + p0 + 16 * v;
                if let Some(add) = add {
                    let mut from = add.add(at) as u64 | 5 << 56;
                    let mut sum = amx::VECTOR | amx::SKIP_X | ((v as u64) << 20) | (5 * 64);
                    for _ in 0..rows {
                        amx::op::<{ amx::LDY }>(from);
                        amx::fma32(sum);
                        from = from.wrapping_add(4 * self.m as u64);
                        sum += 4 << 20;
                    }
                }
                if !pairs {
                    store_tile(out.add(at), self.m, v, rows, self.max.is_some());
                }
            }
            if pairs {
                store_tiles::<1>(first, self.m, 0, rows, self.max.is_some());
                store_tiles::<1>(first.add(32), self.m, 2, rows, self.max.is_some());
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
impl Op for AmxPointwise {
    fn name(&self) -> StaticName {
        "AmxPointwise".into()
    }

    op_as_typed_op!();
}

#[cfg(target_arch = "aarch64")]
impl EvalOp for AmxPointwise {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let natural = |t: &Tensor| t.strides() == &*Tensor::natural_strides(t.shape());
        ensure!(natural(&inputs[self.act]) && self.add.is_none_or(|a| natural(&inputs[a])), "AmxPointwise inputs are not contiguous");
        let xv = inputs[self.act].try_as_plain_ram()?;
        let x = xv.as_slice::<f32>()?;
        let av = self.add.map(|a| inputs[a].try_as_plain_ram()).transpose()?;
        let add = av.as_ref().map(|a| a.as_slice::<f32>()).transpose()?;
        ensure!(x.len() == self.k * self.m && add.is_none_or(|a| a.len() == self.m * self.n), "AmxPointwise input sizes changed");
        // SAFETY: f32 has no invalid bit patterns, and every output is written by run.
        let mut out = unsafe { Tensor::uninitialized::<f32>(&self.output)? };
        self.run(x, add, out.try_as_plain_ram_mut()?.as_slice_mut::<f32>()?);
        Ok(tvec!(out.into_tvalue()))
    }
}

#[cfg(target_arch = "aarch64")]
impl TypedOp for AmxPointwise {
    fn output_facts(&self, _inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        Ok(tvec!(f32::fact(&self.output)))
    }

    as_op!();
}


/// Swaps tract's f32 depthwise convolutions (`DepthWiseConv`, NCHW or CHW with leading axes of
/// 1) for [`FastDepthWise`], taking the geometry from the ONNX Conv of the same name. Returns how
/// many it swapped.
fn swap_in_fast_depthwise(proto: &pb::ModelProto, model: &mut TypedModel) -> Result<usize> {
    // FastDepthWise does tract's x86 sums: a separate multiply, then add. On arm64 tract fuses
    // them (vfmaq_f32) for most outputs, so the swap would change the result there.
    if !cfg!(target_arch = "x86_64") {
        return Ok(0);
    }
    let graph = proto.graph.as_ref().context("model has no graph")?;
    let mut swapped = 0;
    for id in 0..model.nodes.len() {
        if model.nodes[id].op.name() != "DepthWiseConv" || model.nodes[id].inputs.len() != 3 {
            continue;
        }
        let Some(onnx) = graph.node.iter().find(|n| n.op_type == "Conv" && n.name == model.nodes[id].name) else {
            continue;
        };
        let attr = |name: &str| onnx.attribute.iter().find(|a| a.name == name);
        let ints = |name: &str| attr(name).map(|a| a.ints.clone());
        if attr("auto_pad").is_some_and(|a| !a.s.is_empty() && a.s != b"NOTSET")
            || ints("dilations").is_some_and(|d| d.iter().any(|&v| v != 1))
        {
            continue;
        }
        let (Some(k), strides, pads) = (ints("kernel_shape"), ints("strides").unwrap_or(vec![1, 1]), ints("pads").unwrap_or(vec![0; 4]))
        else {
            continue;
        };
        if k.len() != 2 || strides.len() != 2 || pads.len() != 4 || k.iter().chain(&strides).any(|&v| v < 1) || pads.iter().any(|&v| v < 0) {
            continue;
        }
        let node = &model.nodes[id];
        let input = model.outlet_fact(node.inputs[0])?;
        let kernel = model.outlet_fact(node.inputs[1])?;
        let bias = model.outlet_fact(node.inputs[2])?;
        let output = &node.outputs[0].fact;
        let f32_dt = f32::datum_type();
        if [input.datum_type, kernel.datum_type, bias.datum_type, output.datum_type].iter().any(|dt| *dt != f32_dt)
            || kernel.konst.is_none()
            || bias.konst.is_none()
        {
            continue;
        }
        let (Some(i), Some(o)) = (input.shape.as_concrete(), output.shape.as_concrete()) else { continue };
        let r = i.len();
        if r < 3 || o.len() != r || i[..r - 3].iter().any(|&d| d != 1) || i[..r - 2] != o[..r - 2] {
            continue;
        }
        let (c, ih, iw) = (i[r - 3], i[r - 2], i[r - 1]);
        // FastDepthWise reads channel-first data and a [C, 1, taps] kernel. Take the layout from
        // what tract reports rather than from the shapes alone: a channel-last (HWC) node whose
        // H happened to equal its channel count would otherwise pass the size checks below.
        if !depthwise_is_channel_first(&model.nodes[id].op.info()?) || kernel.shape.as_concrete() != Some(&[c, 1, (k[0] * k[1]) as usize][..]) {
            continue;
        }
        let (kh, kw, sh, sw) = (k[0] as usize, k[1] as usize, strides[0] as usize, strides[1] as usize);
        let (pt, pl, pb, pr) = (pads[0] as usize, pads[1] as usize, pads[2] as usize, pads[3] as usize);
        // The AVX kernels are 3x3 and 5x5 ones (dwa_all, dw_all); tract keeps any other size.
        if ih + pt + pb < kh || iw + pl + pr < kw || !matches!((kh, kw), (3, 3) | (5, 5)) {
            continue;
        }
        let (oh, ow) = ((ih + pt + pb - kh) / sh + 1, (iw + pl + pr - kw) / sw + 1);
        if (o[r - 2], o[r - 1]) != (oh, ow)
            || kernel.shape.as_concrete().map(|s| s.iter().product::<usize>()) != Some(c * kh * kw)
            || bias.shape.as_concrete().map(|s| s.iter().product::<usize>()) != Some(c)
        {
            continue;
        }
        // The SIMD path reads padding as +0.0 instead of skipping those taps; that is exact
        // only when the bias is never -0.0 and no weight is infinite or NaN (see dw_tile_k).
        let (kc, bc) = (kernel.konst.as_ref().unwrap(), bias.konst.as_ref().unwrap());
        let (kv, bv) = (kc.try_as_plain_ram()?, bc.try_as_plain_ram()?);
        if kv.as_slice::<f32>()?.iter().any(|w| !w.is_finite()) || bv.as_slice::<f32>()?.iter().any(|b| b.to_bits() == (-0.0f32).to_bits()) {
            continue;
        }
        let op = FastDepthWise::new(o.to_vec(), c, (ih, iw), (kh, kw), (sh, sw), (pt, pl), (oh, ow));
        model.nodes[id].op = Box::new(op);
        swapped += 1;
    }
    Ok(swapped)
}

/// Folds into each [`FastDepthWise`] the element-wise nodes that follow it: a [`FastByScalar`]
/// max by one constant scalar (not NaN) or a [`FastHardSwish`] that alone reads its output, and
/// then an [`OwnedBin`] add of the depthwise's own input when that alone reads the result. The
/// followers are matched as the ops swapped in before this, so each is only folded where it
/// already runs as that op (tract's generic kernels), with the same arithmetic. Returns how
/// many nodes it folded.
fn fuse_depthwise_epilogues(model: &mut TypedModel) -> Result<usize> {
    let f32_dt = f32::datum_type();
    // The one node reading `outlet`, if exactly one does and it is not a model output.
    let sole_reader = |model: &TypedModel, outlet: OutletId| -> Option<usize> {
        let succ = &model.nodes[outlet.node].outputs[outlet.slot].successors;
        (model.nodes[outlet.node].outputs.len() == 1 && succ.len() == 1 && !model.outputs.contains(&outlet)).then(|| succ[0].node)
    };
    let mut folded = 0;
    for id in 0..model.nodes.len() {
        let Some(dw) = model.nodes[id].op_as::<FastDepthWise>() else { continue };
        if dw.epi != DwEpi::default() {
            continue;
        }
        let shape = dw.output.clone();
        let same_shape = |model: &TypedModel, n: usize| {
            let out = &model.nodes[n].outputs;
            out.len() == 1 && out[0].fact.datum_type == f32_dt && out[0].fact.shape.as_concrete() == Some(&shape[..])
        };
        let mut epi = DwEpi::default();
        let mut last = id;
        let mut dead = Vec::new();
        // A max by a scalar or a hard swish.
        if let Some(n) = sole_reader(model, OutletId::new(id, 0)) {
            let node = &model.nodes[n];
            let e = if let Some(op) = node.op_as::<FastByScalar>() {
                let scalar = node.inputs.get(1).and_then(|o| model.outlet_fact(*o).ok()).and_then(|f| f.konst.clone());
                match scalar {
                    Some(t) if op.kind == ScalarKind::Max && node.inputs.len() == 2 && node.inputs[0] == OutletId::new(id, 0) && t.datum_type() == f32_dt && t.len() == 1 => {
                        let s = t.try_as_plain_ram()?.as_slice::<f32>()?[0];
                        (!s.is_nan()).then_some(DwFirst::Max(s.to_bits()))
                    }
                    _ => None,
                }
            } else if node.op_as::<FastHardSwish>().is_some() && node.inputs.len() == 1 {
                Some(DwFirst::HardSwish)
            } else {
                None
            };
            if let Some(e) = e.filter(|_| same_shape(model, n)) {
                epi.first = e;
                dead.push(n);
                last = n;
            }
        }
        // Then an add of the depthwise's own input, when the planes have the same shape.
        let input = model.nodes[id].inputs[0];
        let input_shape = model.outlet_fact(input)?.shape.as_concrete().map(|s| s.to_vec());
        if epi.first != DwFirst::None && input_shape.as_deref() == Some(&shape[..]) {
            if let Some(n) = sole_reader(model, OutletId::new(last, 0)) {
                let node = &model.nodes[n];
                let prev = OutletId::new(last, 0);
                if node.op_as::<OwnedBin>().is_some_and(|op| op.kind == BinKind::Add && op.shape == shape)
                    && node.inputs.len() == 2
                    && same_shape(model, n)
                    && ((node.inputs[0] == input && node.inputs[1] == prev) || (node.inputs[0] == prev && node.inputs[1] == input))
                {
                    epi.add = if node.inputs[0] == input { DwAdd::InputFirst } else { DwAdd::InputSecond };
                    dead.push(n);
                    last = n;
                }
            }
        }
        if epi == DwEpi::default() {
            continue;
        }
        let mut op = model.nodes[id].op_as::<FastDepthWise>().unwrap().clone();
        op.epi = epi;
        model.nodes[id].op = Box::new(op);
        for inlet in model.nodes[last].outputs[0].successors.clone() {
            model.add_edge(OutletId::new(id, 0), inlet)?;
        }
        for o in model.outputs.iter_mut().filter(|o| **o == OutletId::new(last, 0)) {
            *o = OutletId::new(id, 0);
        }
        // The folded nodes still read the depthwise output: unlink them so it has no other reader.
        for n in dead {
            for (slot, i) in model.nodes[n].inputs.clone().into_iter().enumerate() {
                model.nodes[i.node].outputs[i.slot].successors.retain(|s| *s != InletId::new(n, slot));
            }
            model.nodes[n].inputs.clear();
            folded += 1;
        }
    }
    if folded > 0 {
        model.compact()?;
    }
    Ok(folded)
}

/// Makes `src` stand in for node `reader`'s one output, whose value `src`'s producer now
/// computes itself: `src` takes the reader's output fact, successors and model outputs, and the
/// reader is unlinked from all its inputs (left for `compact` to drop).
fn absorb_reader(model: &mut TypedModel, src: OutletId, reader: usize) -> Result<()> {
    let fact = model.nodes[reader].outputs[0].fact.clone();
    model.nodes[src.node].outputs[src.slot].fact = fact;
    model.nodes[src.node].outputs[src.slot].successors.clear();
    for inlet in model.nodes[reader].outputs[0].successors.clone() {
        model.add_edge(src, inlet)?;
    }
    for o in model.outputs.iter_mut().filter(|o| **o == OutletId::new(reader, 0)) {
        *o = src;
    }
    for (slot, i) in model.nodes[reader].inputs.clone().into_iter().enumerate() {
        model.nodes[i.node].outputs[i.slot].successors.retain(|s| *s != InletId::new(reader, slot));
    }
    model.nodes[reader].inputs.clear();
    model.nodes[reader].outputs[0].successors.clear();
    Ok(())
}

/// The sigmoid kernel [`sigmoid_fma`] repeats to the bit.
const FUSED_SIGMOID_KERNEL: &str = "fma_sigmoid_f32";

/// Whether tract runs its f32 sigmoids on [`FUSED_SIGMOID_KERNEL`] here (AVX2+FMA without
/// AVX-512, as under valgrind), so [`sigmoid_fma`] may stand in for them.
fn sigmoid_is_fusable() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        use tract_onnx::tract_core::tract_linalg::routines::Func;
        std::arch::is_x86_feature_detected!("avx")
            && std::arch::is_x86_feature_detected!("fma")
            && Func::Sigmoid.ew_f32().is_ok_and(|k| k.name() == FUSED_SIGMOID_KERNEL)
    }
    #[cfg(not(target_arch = "x86_64"))]
    false
}

/// Whether node `id` is tract's f32 `Sigmoid`, computed in its own type.
fn is_f32_sigmoid(model: &TypedModel, id: usize) -> bool {
    use tract_onnx::tract_core::ops::element_wise::ElementWiseOp;
    use tract_onnx::tract_core::ops::nn::Sigmoid;
    let node = &model.nodes[id];
    node.inputs.len() == 1
        && node.outputs.len() == 1
        && node.outputs[0].fact.datum_type == f32::datum_type()
        && node.op_as::<ElementWiseOp>().is_some_and(|ew| ew.0.downcast_ref::<Sigmoid>().is_some() && ew.1.is_none())
}

/// Folds into the op before it a sigmoid (and, for a [`FastMatVec`], a constant per-row add
/// before the sigmoid) that alone reads that op's output, when tract would run the sigmoid on
/// [`FUSED_SIGMOID_KERNEL`]: [`FastMatVec`] gets [`MvEpi::AddAfter`] and [`MvEpi::Sigmoid`],
/// [`DeconvScatter2x2`] its `sigmoid` flag. Each applies [`sigmoid_fma`] to the value it would
/// have stored. Returns how many nodes it folded.
fn fuse_sigmoids(model: &mut TypedModel) -> Result<usize> {
    if !sigmoid_is_fusable() {
        return Ok(0);
    }
    let sole_reader = |model: &TypedModel, outlet: OutletId| -> Option<usize> {
        let succ = &model.nodes[outlet.node].outputs[outlet.slot].successors;
        (succ.len() == 1 && !model.outputs.contains(&outlet)).then(|| succ[0].node)
    };
    let len_of = |model: &TypedModel, id: usize| model.nodes[id].outputs[0].fact.shape.as_concrete().map(|s| s.iter().product::<usize>());
    let mut folded = 0;
    for id in 0..model.nodes.len() {
        let src = OutletId::new(id, 0);
        if let Some(mv) = model.nodes[id].op_as::<FastMatVec>() {
            let mut mv = mv.clone();
            if mv.epi.iter().any(|e| matches!(e, MvEpi::Sigmoid)) {
                continue;
            }
            let mp = mv.m.div_ceil(8) * 8;
            // A same-shape OwnedBin add of a constant vector, the matvec's output first.
            if let Some(r) = sole_reader(model, src) {
                let node = &model.nodes[r];
                let konst = node.inputs.get(1).and_then(|i| model.outlet_fact(*i).ok()?.konst.clone());
                let cs: Option<Vec<f32>> = konst
                    .filter(|c| c.datum_type() == f32::datum_type() && c.len() == mv.m)
                    .and_then(|c| Some(c.try_as_plain_ram().ok()?.as_slice::<f32>().ok()?.to_vec()));
                if let (true, Some(cs)) = (
                    node.op_as::<OwnedBin>().is_some_and(|op| op.kind == BinKind::Add)
                        && node.inputs.len() == 2
                        && node.inputs[0] == src
                        && len_of(model, r) == Some(mv.m),
                    cs,
                ) {
                    let bits = (0..mp).map(|i| cs.get(i).copied().unwrap_or(0.0).to_bits()).collect();
                    let r_sig = sole_reader(model, OutletId::new(r, 0));
                    if r_sig.is_some_and(|s| is_f32_sigmoid(model, s) && len_of(model, s) == Some(mv.m)) {
                        mv.epi.push(MvEpi::AddAfter(bits));
                        mv.output = model.nodes[r].outputs[0].fact.shape.as_concrete().unwrap().to_vec();
                        model.nodes[id].op = Box::new(mv.clone());
                        absorb_reader(model, src, r)?;
                        folded += 1;
                    }
                }
            }
            if let Some(r) = sole_reader(model, src).filter(|&r| is_f32_sigmoid(model, r) && len_of(model, r) == Some(mv.m)) {
                mv.epi.push(MvEpi::Sigmoid);
                mv.output = model.nodes[r].outputs[0].fact.shape.as_concrete().unwrap().to_vec();
                model.nodes[id].op = Box::new(mv);
                absorb_reader(model, src, r)?;
                folded += 1;
            }
        } else if let Some(ds) = model.nodes[id].op_as::<DeconvScatter2x2>() {
            if ds.sigmoid {
                continue;
            }
            if let Some(r) =
                sole_reader(model, src).filter(|&r| is_f32_sigmoid(model, r) && model.nodes[r].outputs[0].fact.shape.as_concrete() == Some(&ds.output[..]))
            {
                let op = DeconvScatter2x2 { sigmoid: true, ..ds.clone() };
                model.nodes[id].op = Box::new(op);
                absorb_reader(model, src, r)?;
                folded += 1;
            }
        }
    }
    if folded > 0 {
        model.compact()?;
    }
    Ok(folded)
}

/// tract's [`FUSED_SIGMOID_KERNEL`] on eight lanes, the same instructions in the same order:
/// clamp to [-14.5, 14.5] (`vmaxps x, low` then `vminps x, high`), then
/// `x * p(x^2) / q(x^2) + 0.5` with each polynomial a chain of fused multiply-adds. The kernel
/// runs with denormal inputs read as zero (MXCSR DAZ); that changes no result here, which
/// `fused_sigmoid_matches_tract_to_the_bit` checks over every f32 input.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,fma")]
#[inline]
unsafe fn sigmoid_fma(v: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let s = _mm256_set1_ps;
    let x = _mm256_min_ps(_mm256_max_ps(v, s(-14.5)), s(14.5));
    let x2 = _mm256_mul_ps(x, x);
    let mut p = _mm256_fmadd_ps(s(-4.433153405e-18), x2, s(1.169974371e-14));
    p = _mm256_fmadd_ps(p, x2, s(-1.875289645e-11));
    p = _mm256_fmadd_ps(p, x2, s(4.257889523e-8));
    p = _mm256_fmadd_ps(p, x2, s(0.00004811817576));
    p = _mm256_fmadd_ps(p, x2, s(0.008163842030));
    p = _mm256_fmadd_ps(p, x2, s(0.2499999971));
    let num = _mm256_mul_ps(x, p);
    let mut q = _mm256_fmadd_ps(s(3.922935744e-6), x2, s(0.001524872358));
    q = _mm256_fmadd_ps(q, x2, s(0.1159886749));
    q = _mm256_fmadd_ps(q, x2, s(1.0));
    _mm256_add_ps(_mm256_div_ps(num, q), s(0.5))
}

/// [`sigmoid_fma`] on one value (lane 0). Only reached where [`sigmoid_is_fusable`] held.
fn sigmoid_fma_scalar(x: f32) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::*;
        assert!(std::arch::is_x86_feature_detected!("fma"));
        // SAFETY: AVX and FMA are present (checked when the sigmoid was folded, and above).
        unsafe { _mm256_cvtss_f32(sigmoid_fma(_mm256_set1_ps(x))) }
    }
    #[cfg(not(target_arch = "x86_64"))]
    unreachable!("sigmoids are folded only on x86_64 ({x})")
}

/// Folds tract's `IntoShape` nodes that only relabel the output of a [`FastPointwise`] or
/// [`FastMatVec`] (the reshape is its sole reader, and the new shape has natural strides and
/// the same length) into that op: it builds its output in the new shape directly, which is the
/// tensor the reshape returned (same values in the same order), without a node of its own.
/// Returns how many it folded.
fn fold_reshapes_into_producers(model: &mut TypedModel) -> Result<usize> {
    use tract_onnx::tract_core::ops::change_axes::IntoShape;
    let mut folded = 0;
    for id in 0..model.nodes.len() {
        let Some(reshape) = model.nodes[id].op_as::<IntoShape>() else { continue };
        let dims: Vec<usize> = reshape.dims.to_vec();
        if reshape.strides != Tensor::natural_strides(&dims) || reshape.len != dims.iter().product::<usize>() || model.nodes[id].inputs.len() != 1 {
            continue;
        }
        let src = model.nodes[id].inputs[0];
        if src.slot != 0
            || model.nodes[src.node].outputs.len() != 1
            || model.nodes[src.node].outputs[0].successors.len() != 1
            || model.outputs.contains(&src)
        {
            continue;
        }
        let len = |shape: &[usize]| shape.iter().product::<usize>();
        let op: Box<dyn TypedOp> = if let Some(pw) = model.nodes[src.node].op_as::<FastPointwise>() {
            if len(&pw.output) != reshape.len {
                continue;
            }
            Box::new(FastPointwise { output: dims.clone(), ..pw.clone() })
        } else if let Some(mv) = model.nodes[src.node].op_as::<FastMatVec>() {
            if len(&mv.output) != reshape.len {
                continue;
            }
            Box::new(FastMatVec { output: dims.clone(), ..mv.clone() })
        } else {
            continue;
        };
        let fact = model.nodes[id].outputs[0].fact.clone();
        if fact.datum_type != f32::datum_type() || fact.shape.as_concrete() != Some(&dims[..]) || fact.konst.is_some() {
            continue;
        }
        model.nodes[src.node].op = op;
        model.nodes[src.node].outputs[0].fact = fact;
        model.nodes[src.node].outputs[0].successors.clear();
        for inlet in model.nodes[id].outputs[0].successors.clone() {
            model.add_edge(src, inlet)?;
        }
        for o in model.outputs.iter_mut().filter(|o| **o == OutletId::new(id, 0)) {
            *o = src;
        }
        model.nodes[id].inputs.clear();
        model.nodes[id].outputs[0].successors.clear();
        folded += 1;
    }
    if folded > 0 {
        model.compact()?;
    }
    Ok(folded)
}

/// Whether a `DepthWiseConv`'s geometry, as its `info` prints it, has channel-first (CHW or
/// NCHW) input and output.
fn depthwise_is_channel_first(info: &[String]) -> bool {
    let [geometry] = info else { return false };
    let first = |key: &str| {
        geometry.split(key).nth(1).is_some_and(|rest| rest.starts_with("CHW ") || rest.starts_with("NCHW "))
    };
    first("input_shape: ") && first("output_shape: ")
}

/// A depthwise convolution doing tract's sums: each output starts at the channel's bias and adds
/// `k * x` for every kernel tap that lands inside the input (taps in the padding are skipped),
/// taps in raster order (row, then column), each a separate IEEE multiply then add. tract walks
/// output zones and runs the border zones through a generic scalar loop; this copies each
/// channel into a zero-padded plane (for stride 2 split into its even and odd columns, so every
/// tap reads eight consecutive values), then computes eight columns at a time with AVX over
/// every tap, the ones in the padding reading +0.0 (exact under the swap's bias and weight
/// checks, see `dw_tile_k`), several output rows and blocks per tap. Only 3x3 and 5x5 kernels are
/// swapped in. Without AVX2, or for strides above 2, every output takes the scalar rule.
#[derive(Clone, Debug, Hash, PartialEq, Eq)]
struct FastDepthWise {
    output: Vec<usize>,
    c: usize,
    ih: usize,
    iw: usize,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    pt: usize,
    pl: usize,
    oh: usize,
    ow: usize,
    /// The padded plane: `ph` rows of `pw` values (stride 2: `pw` values of one column parity),
    /// input value (iy, ix) at row `iy + pt`, padded column `ix + pl` (stride 2: in the plane
    /// of that column's parity, at half of it). Stride 2 has the even plane, then the odd one.
    ph: usize,
    pw: usize,
    /// The element-wise ops of the nodes that followed this one, folded in by
    /// [`fuse_depthwise_epilogues`], applied to each output before it is stored.
    epi: DwEpi,
    /// The padded planes of every channel for [`FastDepthWise::run_planes`], kept between runs.
    scratch: DwScratch,
}

/// The padded planes [`FastDepthWise::run_planes`] reads, kept between runs so their borders are
/// zeroed once (when made) and each run only writes the input's places. Not part of the op's
/// identity: it hashes to nothing and compares equal.
#[derive(Clone, Default)]
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
struct DwScratch(std::sync::Arc<std::sync::Mutex<Vec<f32>>>);

impl std::fmt::Debug for DwScratch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("DwScratch")
    }
}

impl std::hash::Hash for DwScratch {
    fn hash<H: std::hash::Hasher>(&self, _: &mut H) {}
}

impl PartialEq for DwScratch {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl Eq for DwScratch {}

/// The element-wise ops folded into [`FastDepthWise`], each with the arithmetic of the node it
/// replaces: `first`, then `add`.
#[derive(Clone, Copy, Debug, Default, Hash, PartialEq, Eq)]
struct DwEpi {
    first: DwFirst,
    add: DwAdd,
}

#[derive(Clone, Copy, Debug, Default, Hash, PartialEq, Eq)]
enum DwFirst {
    #[default]
    None,
    /// [`FastByScalar`]'s max by one scalar that is not NaN (bits): `if acc > s { acc } else { s }`,
    /// `vmaxps acc, s`.
    Max(u32),
    /// [`FastHardSwish`]: tract's generic `acc * (acc + 3).clamp(0, 6) * (1 / 6)`.
    HardSwish,
}

/// [`OwnedBin`]'s add of the depthwise's own input `x` at the same index.
#[derive(Clone, Copy, Debug, Default, Hash, PartialEq, Eq)]
enum DwAdd {
    #[default]
    None,
    /// The input was the Add's first operand: `x + acc`.
    InputFirst,
    /// `acc + x`.
    InputSecond,
}

impl DwEpi {
    /// The kernel's compile-time codes for `first` and `add`, and the max's scalar.
    #[cfg(target_arch = "x86_64")]
    fn codes(&self) -> (u8, u8, f32) {
        let (f, s) = match self.first {
            DwFirst::None => (0, 0.0),
            DwFirst::Max(s) => (1, f32::from_bits(s)),
            DwFirst::HardSwish => (2, 0.0),
        };
        let a = match self.add {
            DwAdd::None => 0,
            DwAdd::InputFirst => 1,
            DwAdd::InputSecond => 2,
        };
        (f, a, s)
    }

    /// The folded ops on one output `acc`, whose input value at the same index is `x` (read
    /// only for the add).
    #[inline(always)]
    fn scalar(&self, mut acc: f32, x: impl Fn() -> f32) -> f32 {
        acc = match self.first {
            DwFirst::None => acc,
            DwFirst::Max(s) => {
                let s = f32::from_bits(s);
                if acc > s { acc } else { s }
            }
            DwFirst::HardSwish => hard_swish_scalar(acc),
        };
        match self.add {
            DwAdd::None => acc,
            DwAdd::InputFirst => x() + acc,
            DwAdd::InputSecond => acc + x(),
        }
    }
}

impl FastDepthWise {
    #[allow(clippy::too_many_arguments)]
    fn new(output: Vec<usize>, c: usize, (ih, iw): (usize, usize), (kh, kw): (usize, usize), (sh, sw): (usize, usize), (pt, pl): (usize, usize), (oh, ow): (usize, usize)) -> Self {
        let n8 = ow / 8;
        let ph = (ih + pt).max((oh - 1) * sh + kh);
        // Columns written (the input) and read (blocks of eight from every tap), in plane units.
        let pw = if sw == 1 { (pl + iw).max(8 * n8 + kw - 1) } else { (pl + iw).div_ceil(2).max(8 * n8 + (kw - 1) / 2) };
        FastDepthWise { output, c, ih, iw, kh, kw, sh, sw, pt, pl, oh, ow, ph, pw, epi: DwEpi::default(), scratch: DwScratch::default() }
    }

    /// Whether `channel` takes the AVX path on a host with AVX2 (`avx`).
    fn simd(&self, avx: bool) -> bool {
        avx && self.sw <= 2 && self.ow >= 8
    }

    /// The length of the zero-padded scratch planes the AVX path needs.
    fn pad_len(&self) -> usize {
        self.sw.min(2) * self.ph * self.pw
    }

    /// Writes the channel `x` (ih rows of iw values) into the padded planes at `pad`: value
    /// (iy, ix) at row iy + pt, padded column ix + pl (stride 2: in the plane of its parity, at
    /// half of it). Every such place is inside the `pad_len()` values: rows ih + pt <= ph, and
    /// columns pl + iw <= pw (stride 1) or (pl + iw).div_ceil(2) <= pw (stride 2).
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx,avx2")]
    #[inline]
    unsafe fn fill_padded(&self, x: *const f32, pad: *mut f32) {
        use std::arch::x86_64::*;
        let (iw, pw, pl) = (self.iw, self.pw, self.pl);
        unsafe {
            if self.sw == 1 {
                let n8 = iw / 8;
                let dst0 = pad.add(self.pt * pw + pl);
                if 8 * n8 == iw {
                    // Whole rows of blocks: each row copied with its block loop unrolled.
                    match n8 {
                        2 => return copy_rows::<2>(x, dst0, self.ih, pw),
                        4 => return copy_rows::<4>(x, dst0, self.ih, pw),
                        8 => return copy_rows::<8>(x, dst0, self.ih, pw),
                        16 => return copy_rows::<16>(x, dst0, self.ih, pw),
                        _ => {}
                    }
                }
                for y in 0..self.ih {
                    let (src, dst) = (x.add(y * iw), pad.add((y + self.pt) * pw + pl));
                    for j in 0..n8 {
                        _mm256_storeu_ps(dst.add(8 * j), _mm256_loadu_ps(src.add(8 * j)));
                    }
                    for i in 8 * n8..iw {
                        *dst.add(i) = *src.add(i);
                    }
                }
            } else {
                // Column ix goes to padded column ix + pl: plane (ix + pl) % 2, at (ix + pl) / 2.
                let plane = self.ph * pw;
                let n16 = iw / 16;
                if 16 * n16 == iw {
                    let at = self.pt * pw;
                    let (ev, od) = (pad.add((pl % 2) * plane + at + pl / 2), pad.add(((pl + 1) % 2) * plane + at + pl.div_ceil(2)));
                    match n16 {
                        2 => return deinterleave_rows::<2>(x, ev, od, self.ih, pw),
                        4 => return deinterleave_rows::<4>(x, ev, od, self.ih, pw),
                        8 => return deinterleave_rows::<8>(x, ev, od, self.ih, pw),
                        _ => {}
                    }
                }
                for y in 0..self.ih {
                    let src = x.add(y * iw);
                    let at = (y + self.pt) * pw;
                    let (ev, od) = (pad.add((pl % 2) * plane + at + pl / 2), pad.add(((pl + 1) % 2) * plane + at + pl.div_ceil(2)));
                    deinterleave_avx2(src, ev, od, n16);
                    for i in 16 * n16..iw {
                        *if i % 2 == 0 { ev } else { od }.add(i / 2) = *src.add(i);
                    }
                }
            }
        }
    }

    /// One output by the plain rule, for border columns and tails.
    #[inline]
    fn scalar_out(&self, x: &[f32], k: &[f32], bias: f32, iy0: isize, ky: (usize, usize), ox: usize) -> f32 {
        let ix0 = (ox * self.sw) as isize - self.pl as isize;
        let kx0 = (-ix0).max(0) as usize;
        let kx1 = (self.iw as isize - ix0).clamp(0, self.kw as isize) as usize;
        let mut sum = bias;
        for ky in ky.0..ky.1 {
            let row = (iy0 + ky as isize) as usize * self.iw;
            for kx in kx0..kx1 {
                sum = sum + k[ky * self.kw + kx] * x[row + (ix0 + kx as isize) as usize];
            }
        }
        sum
    }

    /// Outputs `ox0..ow` of every row by the plain rule.
    fn scalar_cols(&self, x: &[f32], k: &[f32], bias: f32, out: &mut [f32], ox0: usize) {
        for oy in 0..self.oh {
            let iy0 = (oy * self.sh) as isize - self.pt as isize;
            let ky = ((-iy0).max(0) as usize, (self.ih as isize - iy0).clamp(0, self.kh as isize) as usize);
            for ox in ox0..self.ow {
                let v = if ky.1 > ky.0 { self.scalar_out(x, k, bias, iy0, ky, ox) } else { bias };
                out[oy * self.ow + ox] = self.epi.scalar(v, || x[oy * self.iw + ox]);
            }
        }
    }

    /// Sets to +0.0 every value of the padded planes (`pad_len()` values) that `fill_padded`
    /// does not write: the rows above and below the input's and, in its rows, the columns left
    /// and right of it, in each plane.
    fn zero_border(&self, pad: &mut [MaybeUninit<f32>]) {
        let (pw, ph, pl, iw) = (self.pw, self.ph, self.pl, self.iw);
        assert!(pad.len() == self.pad_len());
        let zero = MaybeUninit::new(0.0f32);
        let planes = self.sw.min(2);
        for q in 0..planes {
            // The plane columns fill_padded writes, lo..hi: padded columns pl..pl + iw, those of
            // parity q (stride 2) at half of it.
            let (lo, hi) = if planes == 1 {
                (pl, pl + iw)
            } else {
                let c0 = pl + (q + 2 - pl % 2) % 2;
                let n = if c0 < pl + iw { (pl + iw - c0).div_ceil(2) } else { 0 };
                (c0 / 2, c0 / 2 + n)
            };
            for y in 0..ph {
                let row = &mut pad[(q * ph + y) * pw..(q * ph + y + 1) * pw];
                if y < self.pt || y >= self.pt + self.ih || lo >= hi {
                    row.fill(zero);
                } else {
                    row[..lo].fill(zero);
                    row[hi..].fill(zero);
                }
            }
        }
    }

    /// Every channel of `x` (c planes of ih rows of iw values) into `out` on the AVX path: each
    /// channel copied into the padded planes (`fill_padded`), then its tiles. `k` holds c * kh * kw
    /// weights, `b` c biases, `pad` the `pad_len()` padded values with `zero_border` applied
    /// (the same for every channel, so they stay zero). The kernel is picked once for all
    /// channels; outputs past the last whole block of eight take the scalar rule.
    fn run_simd(&self, x: &[f32], k: &[f32], b: &[f32], out: &mut [f32], pad: &mut [MaybeUninit<f32>]) {
        let (plane_i, plane_o, taps) = (self.ih * self.iw, self.oh * self.ow, self.kh * self.kw);
        assert!(self.simd(has_avx()) && pad.len() == self.pad_len());
        assert!(x.len() == self.c * plane_i && k.len() == self.c * taps && b.len() == self.c && out.len() == self.c * plane_o);
        // SAFETY: AVX2 is present (simd); the sizes are checked above, and each channel is
        // written into the padded planes (fill_padded) before its taps read them.
        #[cfg(target_arch = "x86_64")]
        unsafe {
            let (f, a, _) = self.epi.codes();
            let pad = pad.as_mut_ptr().cast::<f32>();
            if !dwa_all(self, x.as_ptr(), k.as_ptr(), b.as_ptr(), out.as_mut_ptr(), pad, 0) {
                dw_all_dispatch(f, a, self, x.as_ptr(), k.as_ptr(), b.as_ptr(), out.as_mut_ptr(), pad);
            }
        }
        let n8 = self.ow / 8;
        if 8 * n8 < self.ow {
            for c in 0..self.c {
                self.scalar_cols(&x[c * plane_i..(c + 1) * plane_i], &k[c * taps..(c + 1) * taps], b[c], &mut out[c * plane_o..(c + 1) * plane_o], 8 * n8);
            }
        }
    }

    /// Every channel through [`dwa_all`] with every channel's padded planes in `pads`: `c *
    /// pad_len()` values, channel `c`'s from `c * pad_len()`, each +0.0 wherever `fill_padded`
    /// does not write (as after `zero_border`; no run writes there, so they can be kept between
    /// runs). Writes every channel's input into its planes first ([`FastDepthWise::fill_all`]),
    /// then runs the tiles. False, doing nothing, without AVX2 or a [`dwa_pick`] kernel.
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    fn run_planes(&self, x: &[f32], k: &[f32], b: &[f32], out: &mut [f32], pads: &mut [f32]) -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            if !self.simd(has_avx()) || dwa_pick(self).is_none() {
                return false;
            }
            let (plane_i, plane_o, taps) = (self.ih * self.iw, self.oh * self.ow, self.kh * self.kw);
            assert!(pads.len() == self.c * self.pad_len());
            assert!(x.len() == self.c * plane_i && k.len() == self.c * taps && b.len() == self.c && out.len() == self.c * plane_o);
            // SAFETY: AVX2 is present (simd); the sizes are checked above, fill_all writes only
            // inside each channel's pad_len() values (see fill_padded), and dwa_all reads each
            // channel's planes after they are written.
            unsafe {
                self.fill_all(x.as_ptr(), pads.as_mut_ptr());
                dwa_all(self, x.as_ptr(), k.as_ptr(), b.as_ptr(), out.as_mut_ptr(), pads.as_mut_ptr(), self.pad_len())
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (x, k, b, out, pads);
            false
        }
    }

    /// [`FastDepthWise::fill_padded`] for every channel of `x` (c planes of ih rows of iw values),
    /// channel `c`'s padded planes at `pads + c * pad_len()`: for whole rows of 2, 4, 8 or 16
    /// blocks of eight (stride 1) or 2, 4 or 8 blocks of sixteen (stride 2) in one assembly loop
    /// over every row of every channel, else channel by channel.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx,avx2")]
    unsafe fn fill_all(&self, x: *const f32, pads: *mut f32) {
        let (ih, iw, pw, pl, len) = (self.ih, self.iw, self.pw, self.pl, self.pad_len());
        let u = if ih % 3 == 0 {
            3
        } else if ih % 2 == 0 {
            2
        } else {
            1
        };
        unsafe {
            let at = self.pt * pw;
            let (d, d2) = if self.sw == 1 {
                (pads.add(at + pl), pads)
            } else {
                // As fill_padded: column ix at padded column ix + pl, plane (ix + pl) % 2, at half.
                let plane = self.ph * pw;
                (pads.add((pl % 2) * plane + at + pl / 2), pads.add(((pl + 1) % 2) * plane + at + pl.div_ceil(2)))
            };
            let f = DwFill { s: x, d, d2, rows: ih / u, chans: self.c, pwb: 4 * pw, cskip: 4 * (len - ih * pw) };
            if ih > 0 && self.c > 0 {
                if self.sw == 1 && iw % 8 == 0 && dwf_copy(iw / 8, u, &f) {
                    return;
                }
                if self.sw == 2 && iw % 16 == 0 && dwf_deint(iw / 16, u, &f) {
                    return;
                }
            }
            for c in 0..self.c {
                self.fill_padded(x.add(c * ih * iw), pads.add(c * len));
            }
        }
    }

    /// The [`DwPlane`] of channel 0 (padded planes at `pad`); `k`, `bias` and `same` change per
    /// channel.
    #[cfg(target_arch = "x86_64")]
    fn plane<'a>(&'a self, pad: *const f32, x: *const f32, k: &'a [f32]) -> DwPlane<'a> {
        DwPlane {
            base: pad,
            k,
            row_step: (self.sh * self.pw) as isize,
            pw: self.pw as isize,
            odd: (self.ph * self.pw) as isize,
            oh: self.oh,
            ow: self.ow,
            n8: self.ow / 8,
            bias: 0.0,
            s: self.epi.codes().2,
            same: x,
            iw: self.iw,
        }
    }
}

/// What [`dwf_copy`] and [`dwf_deint`] read: the input from `s` (every row of every channel back
/// to back), the first padded row of channel 0 at `d` (stride 2: its even-or-odd plane of
/// column 0 at `d`, the other at `d2`), `rows` groups of rows per channel, `chans` channels,
/// `pwb` bytes from one padded row to the next and `cskip` bytes from the end of a channel's
/// rows to the next channel's first.
#[cfg(target_arch = "x86_64")]
struct DwFill {
    s: *const f32,
    d: *mut f32,
    d2: *mut f32,
    rows: usize,
    chans: usize,
    pwb: usize,
    cskip: usize,
}

/// One input row `$srow` of a group (rows of `$n` blocks of eight) to padded row `{d}$drow`.
#[cfg(target_arch = "x86_64")]
macro_rules! dwf_copy_row {
    ($n:literal, $srow:literal, $drow:literal) => {
        concat!(
            ".set dwfb, 0\n",
            ".rept ", $n, "\n",
            "vmovups {t}, ymmword ptr [{s} + ", $srow, "*32*", $n, " + dwfb]\n",
            "vmovups ymmword ptr [{d}", $drow, " + dwfb], {t}\n",
            ".set dwfb, dwfb + 32\n",
            ".endr\n",
        )
    };
}

/// One input row `$srow` of a group (rows of `$n` blocks of sixteen) split into its even values
/// at `{d}$drow` and its odd ones at `{d2}$drow`, as [`deinterleave_avx2`] does.
#[cfg(target_arch = "x86_64")]
macro_rules! dwf_deint_row {
    ($n:literal, $srow:literal, $drow:literal) => {
        concat!(
            ".set dwfb, 0\n",
            ".rept ", $n, "\n",
            "vpermps {a}, {idx}, ymmword ptr [{s} + ", $srow, "*64*", $n, " + 2*dwfb]\n",
            "vpermps {b}, {idx}, ymmword ptr [{s} + ", $srow, "*64*", $n, " + 2*dwfb + 32]\n",
            "vperm2f128 {e}, {a}, {b}, 0x20\n",
            "vperm2f128 {a}, {a}, {b}, 0x31\n",
            "vmovups ymmword ptr [{d}", $drow, " + dwfb], {e}\n",
            "vmovups ymmword ptr [{d2}", $drow, " + dwfb], {a}\n",
            ".set dwfb, dwfb + 32\n",
            ".endr\n",
        )
    };
}

/// `$reg` moved on by `$u` padded rows.
#[cfg(target_arch = "x86_64")]
macro_rules! dwf_down {
    (1, $reg:literal) => { concat!("add ", $reg, ", {pwb}\n") };
    (2, $reg:literal) => { concat!("lea ", $reg, ", [", $reg, " + {pwb}*2]\n") };
    (3, $reg:literal) => { concat!("lea ", $reg, ", [", $reg, " + {pwb}*2]\nadd ", $reg, ", {pwb}\n") };
}

/// The rows of one group of `$u` rows.
#[cfg(target_arch = "x86_64")]
macro_rules! dwf_rows {
    ($row:ident, $n:literal, 1) => { $row!($n, 0, "") };
    ($row:ident, $n:literal, 2) => { concat!($row!($n, 0, ""), $row!($n, 1, " + {pwb}")) };
    ($row:ident, $n:literal, 3) => { concat!($row!($n, 0, ""), $row!($n, 1, " + {pwb}"), $row!($n, 2, " + {pwb}*2")) };
}

/// Stride 1's [`FastDepthWise::fill_all`]: rows of `n8` blocks of eight (2, 4, 8 or 16) copied
/// in groups of `u` rows (1 to 3). False, doing nothing, for any other `n8` or `u`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn dwf_copy(n8: usize, u: usize, f: &DwFill) -> bool {
    macro_rules! go {
        ($n:literal, $u:tt) => {
            std::arch::asm!(
                "3:",
                "mov {r}, {rows}",
                "2:",
                dwf_rows!(dwf_copy_row, $n, $u),
                concat!("add {s}, ", $u, "*32*", $n),
                dwf_down!($u, "{d}"),
                "dec {r}",
                "jnz 2b",
                "add {d}, {cskip}",
                "dec {c}",
                "jnz 3b",
                s = inout(reg) f.s => _,
                d = inout(reg) f.d => _,
                c = inout(reg) f.chans => _,
                r = out(reg) _,
                rows = in(reg) f.rows,
                pwb = in(reg) f.pwb,
                cskip = in(reg) f.cskip,
                t = out(ymm_reg) _,
                options(nostack),
            )
        };
    }
    unsafe {
        match (n8, u) {
            (2, 1) => go!(2, 1),
            (2, 2) => go!(2, 2),
            (2, 3) => go!(2, 3),
            (4, 1) => go!(4, 1),
            (4, 2) => go!(4, 2),
            (4, 3) => go!(4, 3),
            (8, 1) => go!(8, 1),
            (8, 2) => go!(8, 2),
            (8, 3) => go!(8, 3),
            (16, 1) => go!(16, 1),
            (16, 2) => go!(16, 2),
            (16, 3) => go!(16, 3),
            _ => return false,
        }
    }
    true
}

/// Stride 2's [`FastDepthWise::fill_all`]: rows of `n16` blocks of sixteen (2, 4 or 8) split
/// into even and odd planes in groups of `u` rows (1 to 3). False, doing nothing, otherwise.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,avx2")]
unsafe fn dwf_deint(n16: usize, u: usize, f: &DwFill) -> bool {
    use std::arch::x86_64::*;
    let idx = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
    macro_rules! go {
        ($n:literal, $u:tt) => {
            std::arch::asm!(
                "3:",
                "mov {r}, {rows}",
                "2:",
                dwf_rows!(dwf_deint_row, $n, $u),
                concat!("add {s}, ", $u, "*64*", $n),
                dwf_down!($u, "{d}"),
                dwf_down!($u, "{d2}"),
                "dec {r}",
                "jnz 2b",
                "add {d}, {cskip}",
                "add {d2}, {cskip}",
                "dec {c}",
                "jnz 3b",
                s = inout(reg) f.s => _,
                d = inout(reg) f.d => _,
                d2 = inout(reg) f.d2 => _,
                c = inout(reg) f.chans => _,
                r = out(reg) _,
                rows = in(reg) f.rows,
                pwb = in(reg) f.pwb,
                cskip = in(reg) f.cskip,
                idx = in(ymm_reg) idx,
                a = out(ymm_reg) _,
                b = out(ymm_reg) _,
                e = out(ymm_reg) _,
                options(nostack),
            )
        };
    }
    unsafe {
        match (n16, u) {
            (2, 1) => go!(2, 1),
            (2, 2) => go!(2, 2),
            (2, 3) => go!(2, 3),
            (4, 1) => go!(4, 1),
            (4, 2) => go!(4, 2),
            (4, 3) => go!(4, 3),
            (8, 1) => go!(8, 1),
            (8, 2) => go!(8, 2),
            (8, 3) => go!(8, 3),
            _ => return false,
        }
    }
    true
}

/// [`dwa_tap`]'s add: the first tap adds to the bias (`bias + k * x`), the rest to the sum.
#[cfg(target_arch = "x86_64")]
macro_rules! dwa_add {
    (first, $a:ident) => { concat!("vaddps {", stringify!($a), "}, {bv}, {t}\n") };
    (rest, $a:ident) => { concat!("vaddps {", stringify!($a), "}, {", stringify!($a), "}, {t}\n") };
}

/// One tap of [`dwa_plane`]: broadcast its weight (`$ky * $kw + $kx` in `{k}`), then per
/// accumulator `t = k * x` (x at `$q` plus the accumulator's row and block, plus `$col`
/// bytes) and the add.
#[cfg(target_arch = "x86_64")]
macro_rules! dwa_tap {
    ($add:ident, $ky:literal, $kw:literal, ($q:literal $col:literal $kx:literal), [$($a:ident $row:literal $bo:literal $orow:literal),*]) => {
        concat!(
            "vbroadcastss {kv}, dword ptr [{k} + 4*(", $ky, "*", $kw, "+", $kx, ")]\n",
            $("vmulps {t}, {kv}, ymmword ptr [", $q, $row, " + ", $col, " + ", $bo, "]\n", dwa_add!($add, $a),)*
        )
    };
}

/// The taps `$taps` of kernel row `$ky`.
#[cfg(target_arch = "x86_64")]
macro_rules! dwa_kyrow {
    ($ky:literal, $kw:literal, [$($tap:tt),*], $accs:tt) => {
        concat!($(dwa_tap!(rest, $ky, $kw, $tap, $accs),)*)
    };
}

/// Steps `{q}` (and for stride 2 `{qo}`, the odd plane) to the next kernel row.
#[cfg(target_arch = "x86_64")]
macro_rules! dwa_next_row {
    (s1) => { "add {q}, {pwb}\n" };
    (s2) => { "add {q}, {pwb}\nadd {qo}, {pwb}\n" };
}

#[cfg(target_arch = "x86_64")]
macro_rules! dwa_odd {
    (s1) => { "" };
    (s2) => { "lea {qo}, [{q} + {aux}]\n" };
}

/// [`dw_store`]'s folded first op on one accumulator.
#[cfg(target_arch = "x86_64")]
macro_rules! dwa_f {
    (none, $a:ident) => { "" };
    (max, $a:ident) => { concat!("vmaxps {", stringify!($a), "}, {", stringify!($a), "}, {sv}\n") };
    (hs, $a:ident) => {
        concat!(
            "vaddps {t}, {", stringify!($a), "}, {three}\n",
            "vmaxps {t}, {zero}, {t}\n",
            "vminps {t}, {six}, {t}\n",
            "vmulps {", stringify!($a), "}, {", stringify!($a), "}, {t}\n",
            "vmulps {", stringify!($a), "}, {", stringify!($a), "}, {inv6}\n",
        )
    };
}

/// [`dw_store`]'s folded add of the input at the same place (`{aux}`, rows `{owb}` apart).
#[cfg(target_arch = "x86_64")]
macro_rules! dwa_a {
    (none, $a:ident, $orow:literal, $bo:literal) => { "" };
    (first, $a:ident, $orow:literal, $bo:literal) => {
        concat!(
            "vmovups {t}, ymmword ptr [{aux}", $orow, " + ", $bo, "]\n",
            "vaddps {", stringify!($a), "}, {t}, {", stringify!($a), "}\n",
        )
    };
    (second, $a:ident, $orow:literal, $bo:literal) => {
        concat!("vaddps {", stringify!($a), "}, {", stringify!($a), "}, ymmword ptr [{aux}", $orow, " + ", $bo, "]\n")
    };
}

#[cfg(target_arch = "x86_64")]
macro_rules! dwa_epi {
    ($f:ident, $aa:ident, [$($a:ident $row:literal $bo:literal $orow:literal),*]) => {
        concat!($(
            dwa_f!($f, $a),
            dwa_a!($aa, $a, $orow, $bo),
            "vmovups ymmword ptr [{o}", $orow, " + ", $bo, "], {", stringify!($a), "}\n",
        )*)
    };
}

/// From the last row of a row of tiles to the first of the next: `$r - 1` rows of `{owb}`.
#[cfg(target_arch = "x86_64")]
macro_rules! dwa_skip {
    (1, $reg:literal) => { "" };
    (2, $reg:literal) => { concat!("add ", $reg, ", {owb}\n") };
    (3, $reg:literal) => { concat!("lea ", $reg, ", [", $reg, " + {owb}*2]\n") };
}

#[cfg(target_arch = "x86_64")]
macro_rules! dwa_skip_aux {
    (none, $r:tt) => { "" };
    ($other:ident, $r:tt) => { dwa_skip!($r, "{aux}") };
}

#[cfg(target_arch = "x86_64")]
macro_rules! dwa_step_aux {
    (none, $bb:literal) => { "" };
    ($other:ident, $bb:literal) => { concat!("add {aux}, ", $bb, "\n") };
}

/// One assembly block for every tile of `{rc}` rows of tiles: R rows (`$r`) by B blocks of
/// eight (`$bb` = 32 B bytes), the accumulators `$accs` (each with its row and block offsets
/// in the padded planes and the output). Per tile: the bias plus one multiply and one add per
/// tap and output, taps in raster order (`$ky0` the first kernel row after its first tap,
/// `$row` the taps of every later row, `$kys` those rows), then the folded ops and stores.
#[cfg(target_arch = "x86_64")]
macro_rules! dwa_block {
    (@ $s:ident, $kw:literal, $tap0:tt, $ky0:tt, $row:tt, [$($ky:literal),*], $f:ident, $aa:ident, $r:tt, $bb:literal, $accs:tt, [$($a:ident $rw:literal $bo:literal $orow:literal),*], $g:expr) => {{
        let g: &mut DwaArgs = $g;
        std::arch::asm!(
            "3:",
            "lea {end}, [{p} + {rowb}]",
            "2:",
            "mov {q}, {p}",
            dwa_odd!($s),
            dwa_tap!(first, 0, $kw, $tap0, $accs),
            dwa_kyrow!(0, $kw, $ky0, $accs),
            $(dwa_next_row!($s), dwa_kyrow!($ky, $kw, $row, $accs),)*
            dwa_epi!($f, $aa, $accs),
            concat!("add {p}, ", $bb),
            concat!("add {o}, ", $bb),
            dwa_step_aux!($aa, $bb),
            "cmp {p}, {end}",
            "jb 2b",
            "add {p}, {pskip}",
            dwa_skip!($r, "{o}"),
            dwa_skip_aux!($aa, $r),
            "dec {rc}",
            "jnz 3b",
            "/* {qo} {sv} {zero} {six} {three} {inv6} {aux} {rs} {owb} */",
            p = inout(reg) g.p => _,
            o = inout(reg) g.o => _,
            aux = inout(reg) g.aux => _,
            rc = inout(reg) g.rc => _,
            q = out(reg) _,
            qo = out(reg) _,
            end = out(reg) _,
            k = in(reg) g.k,
            rs = in(reg) g.rs,
            pwb = in(reg) g.pwb,
            owb = in(reg) g.owb,
            rowb = in(reg) g.rowb,
            pskip = in(reg) g.pskip,
            bv = in(ymm_reg) _mm256_set1_ps(g.bias),
            sv = in(ymm_reg) _mm256_set1_ps(g.smax),
            zero = in(ymm_reg) _mm256_setzero_ps(),
            six = in(ymm_reg) _mm256_set1_ps(6.0),
            three = in(ymm_reg) _mm256_set1_ps(3.0),
            inv6 = in(ymm_reg) _mm256_set1_ps(1.0 / 6.0),
            kv = out(ymm_reg) _,
            t = out(ymm_reg) _,
            $($a = out(ymm_reg) _,)*
        );
    }};
    ($s:ident, $kw:literal, $tap0:tt, $ky0:tt, $row:tt, $kys:tt, $f:ident, $aa:ident, $r:tt, $bb:literal, $accs:tt, $g:expr) => {
        dwa_block!(@ $s, $kw, $tap0, $ky0, $row, $kys, $f, $aa, $r, $bb, $accs, $accs, $g)
    };
}

/// [`dwa_block`] over every channel in one assembly block, for padded planes already written
/// for every channel ([`DwaRun::stride`]) and no leftover rows: per channel the bias broadcast
/// from `ga.bias` (then moved on), `ga.groups` rows of tiles from `{p}`, then `{p}` moved on by
/// `ga.cskip` to the next channel's planes and `{k}` by its weights; the output (and a folded
/// add's input) follows on from the last row. The same tiles, sums and stores as [`dwa_block`].
#[cfg(target_arch = "x86_64")]
macro_rules! dwa_block_chans {
    (@ $s:ident, $kw:literal, $tap0:tt, $ky0:tt, $row:tt, [$($ky:literal),*], $f:ident, $aa:ident, $r:tt, $bb:literal, $accs:tt, [$($a:ident $rw:literal $bo:literal $orow:literal),*], $g:expr, $ga:expr) => {{
        let g: &mut DwaArgs = $g;
        let ga: &mut DwaChans = $ga;
        std::arch::asm!(
            "4:",
            "mov {end}, qword ptr [{ga}]",
            "vbroadcastss {bv}, dword ptr [{end}]",
            "add qword ptr [{ga}], 4",
            "mov {rc}, qword ptr [{ga} + 24]",
            "3:",
            "lea {end}, [{p} + {rowb}]",
            "2:",
            "mov {q}, {p}",
            dwa_odd!($s),
            dwa_tap!(first, 0, $kw, $tap0, $accs),
            dwa_kyrow!(0, $kw, $ky0, $accs),
            $(dwa_next_row!($s), dwa_kyrow!($ky, $kw, $row, $accs),)*
            dwa_epi!($f, $aa, $accs),
            concat!("add {p}, ", $bb),
            concat!("add {o}, ", $bb),
            dwa_step_aux!($aa, $bb),
            "cmp {p}, {end}",
            "jb 2b",
            "add {p}, qword ptr [{ga} + 8]",
            dwa_skip!($r, "{o}"),
            dwa_skip_aux!($aa, $r),
            "dec {rc}",
            "jnz 3b",
            "add {p}, qword ptr [{ga} + 32]",
            concat!("add {k}, 4*", $kw, "*", $kw),
            "dec qword ptr [{ga} + 16]",
            "jnz 4b",
            "/* {qo} {sv} {zero} {six} {three} {inv6} {aux} {rs} {owb} */",
            p = inout(reg) g.p => _,
            o = inout(reg) g.o => _,
            aux = inout(reg) g.aux => _,
            k = inout(reg) g.k => _,
            ga = in(reg) ga as *mut DwaChans,
            rc = out(reg) _,
            q = out(reg) _,
            qo = out(reg) _,
            end = out(reg) _,
            rs = in(reg) g.rs,
            pwb = in(reg) g.pwb,
            owb = in(reg) g.owb,
            rowb = in(reg) g.rowb,
            bv = out(ymm_reg) _,
            sv = in(ymm_reg) _mm256_set1_ps(g.smax),
            zero = in(ymm_reg) _mm256_setzero_ps(),
            six = in(ymm_reg) _mm256_set1_ps(6.0),
            three = in(ymm_reg) _mm256_set1_ps(3.0),
            inv6 = in(ymm_reg) _mm256_set1_ps(1.0 / 6.0),
            kv = out(ymm_reg) _,
            t = out(ymm_reg) _,
            $($a = out(ymm_reg) _,)*
        );
    }};
    ($s:ident, $kw:literal, $tap0:tt, $ky0:tt, $row:tt, $kys:tt, $f:ident, $aa:ident, $r:tt, $bb:literal, $accs:tt, $g:expr, $ga:expr) => {
        dwa_block_chans!(@ $s, $kw, $tap0, $ky0, $row, $kys, $f, $aa, $r, $bb, $accs, $accs, $g, $ga)
    };
}

/// What [`dwa_block_chans`] reads and moves on per channel, at the byte offsets its assembly
/// uses: the next channel's bias (0), the step from one row of tiles to the next (8), the
/// channels left (16), the rows of tiles per channel (24) and the step from the end of a
/// channel's rows of tiles to the next channel's padded planes (32).
#[cfg(target_arch = "x86_64")]
#[repr(C)]
struct DwaChans {
    bias: *const f32,
    pskip: isize,
    chans: usize,
    groups: usize,
    cskip: isize,
}

/// What one [`dwa_plane`] call reads: `rc` rows of tiles from the padded planes at `p`
/// (`pskip` bytes from the end of one row of tiles to the start of the next), output from `o`.
#[cfg(target_arch = "x86_64")]
struct DwaArgs {
    p: *const f32,
    o: *mut f32,
    /// Stride 2: bytes from the even plane to the odd one; a folded add: the input at the
    /// output's place; else unused.
    aux: isize,
    rc: usize,
    k: *const f32,
    /// Bytes from one output row's padded row to the next (`4 * sh * pw`).
    rs: usize,
    /// Bytes from one padded row to the next.
    pwb: usize,
    /// Bytes from one output row to the next (and, for a folded add, input row).
    owb: usize,
    /// Bytes of one row of tiles (`32 * n8`).
    rowb: usize,
    pskip: isize,
    bias: f32,
    smax: f32,
}

/// Every channel of one [`dwa_all`] call: the op, its tensors, and how its rows split into
/// `groups` rows of tiles of `r` rows and `left` rows after them.
#[cfg(target_arch = "x86_64")]
struct DwaRun<'a> {
    op: &'a FastDepthWise,
    x: *const f32,
    k: *const f32,
    b: *const f32,
    out: *mut f32,
    pad: *mut f32,
    /// 0: one set of padded planes at `pad`, each channel written into it before its tiles;
    /// else channel `c`'s planes, already written, at `pad + c * stride`.
    stride: usize,
    groups: usize,
    left: usize,
    r: usize,
}

/// Channel `c` of `run` into its padded planes, and `g` set to its tiles of R rows.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,avx2")]
#[inline]
unsafe fn dwa_chan(run: &DwaRun, g: &mut DwaArgs, c: usize) {
    let op = run.op;
    unsafe {
        let xc = run.x.add(c * op.ih * op.iw);
        if run.stride == 0 {
            op.fill_padded(xc, run.pad);
            g.p = run.pad;
        } else {
            g.p = run.pad.add(c * run.stride);
        }
        g.o = run.out.add(c * op.oh * op.ow);
        if op.sw == 1 {
            g.aux = xc as isize;
        }
        g.k = run.k.add(c * op.kh * op.kw);
        g.bias = *run.b.add(c);
        g.rc = run.groups;
        g.pskip = (run.r * g.rs) as isize - g.rowb as isize;
    }
}

/// `g` moved from the channel's tiles of R rows to its leftover rows, one at a time.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn dwa_left(run: &DwaRun, g: &mut DwaArgs) {
    let rows = run.groups * run.r;
    g.p = g.p.wrapping_byte_add(rows * g.rs);
    g.o = g.o.wrapping_byte_add(rows * g.owb);
    if run.op.sw == 1 {
        g.aux += (rows * g.owb) as isize;
    }
    g.rc = run.left;
    g.pskip = g.rs as isize - g.rowb as isize;
}

/// The assembly kernels of [`FastDepthWise`] for 3x3 and 5x5 kernels at stride 1 or 2
/// (`kern` 0 to 3) in tiles of 1 row by 8 blocks, 2 by 4 or 3 by 2 (`rb` 0 to 2; leftover
/// rows in tiles of 1 row by as many blocks), with the folded ops' codes `f` and `a`
/// ([`DwEpi::codes`]; no add at stride 2), over every channel of `run`. The same sums as
/// [`dw_tile_k`] and the same folded ops as [`dw_store`]. False, doing nothing, for any other
/// choice.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,avx2")]
unsafe fn dwa_plane(kern: u8, rb: u8, f: u8, a: u8, run: &DwaRun, g: &mut DwaArgs) -> bool {
    use std::arch::x86_64::*;
    macro_rules! chans {
        ($s:ident, @$f:ident $aa:ident $kw:literal, $tap0:tt, $ky0:tt, $row:tt, $kys:tt, $r:tt, $bb:literal, $accs:tt, $bbl:literal, $accsl:tt) => {
            if run.stride != 0 && run.left == 0 && run.groups > 0 && run.op.c > 0 {
                // Every channel in one block: its planes are written, and each channel's
                // output (and input) follows on from the last row of the one before.
                dwa_chan(run, g, 0);
                let mut ga = DwaChans {
                    bias: run.b,
                    pskip: g.pskip,
                    chans: run.op.c,
                    groups: run.groups,
                    cskip: (4 * run.stride) as isize - (run.groups * run.r * g.rs) as isize,
                };
                dwa_block_chans!($s, $kw, $tap0, $ky0, $row, $kys, $f, $aa, $r, $bb, $accs, g, &mut ga);
            } else {
            for c in 0..run.op.c {
                dwa_chan(run, g, c);
                if run.groups > 0 {
                    dwa_block!($s, $kw, $tap0, $ky0, $row, $kys, $f, $aa, $r, $bb, $accs, g);
                }
                if run.left > 0 {
                    dwa_left(run, g);
                    dwa_block!($s, $kw, $tap0, $ky0, $row, $kys, $f, $aa, 1, $bbl, $accsl, g);
                }
            }
            }
        };
    }
    macro_rules! by_fa {
        (s1, $($t:tt)*) => {
            match (f, a) {
                (0, 0) => chans!(s1, @none none $($t)*),
                (1, 0) => chans!(s1, @max none $($t)*),
                (2, 0) => chans!(s1, @hs none $($t)*),
                (0, 1) => chans!(s1, @none first $($t)*),
                (1, 1) => chans!(s1, @max first $($t)*),
                (2, 1) => chans!(s1, @hs first $($t)*),
                (0, 2) => chans!(s1, @none second $($t)*),
                (1, 2) => chans!(s1, @max second $($t)*),
                (2, 2) => chans!(s1, @hs second $($t)*),
                _ => return false,
            }
        };
        (s2, $($t:tt)*) => {
            match (f, a) {
                (0, 0) => chans!(s2, @none none $($t)*),
                (1, 0) => chans!(s2, @max none $($t)*),
                (2, 0) => chans!(s2, @hs none $($t)*),
                _ => return false,
            }
        };
    }
    macro_rules! by_rb {
        ($s:ident, $kw:literal, $tap0:tt, $ky0:tt, $row:tt, $kys:tt) => {
            match rb {
                0 => by_fa!($s, $kw, $tap0, $ky0, $row, $kys, 1, "256",
                    [a0 "" 0 "", a1 "" 32 "", a2 "" 64 "", a3 "" 96 "", a4 "" 128 "", a5 "" 160 "", a6 "" 192 "", a7 "" 224 ""],
                    "256",
                    [a0 "" 0 "", a1 "" 32 "", a2 "" 64 "", a3 "" 96 "", a4 "" 128 "", a5 "" 160 "", a6 "" 192 "", a7 "" 224 ""]),
                1 => by_fa!($s, $kw, $tap0, $ky0, $row, $kys, 2, "128",
                    [a0 "" 0 "", a1 "" 32 "", a2 "" 64 "", a3 "" 96 "",
                     a4 " + {rs}" 0 " + {owb}", a5 " + {rs}" 32 " + {owb}", a6 " + {rs}" 64 " + {owb}", a7 " + {rs}" 96 " + {owb}"],
                    "128", [a0 "" 0 "", a1 "" 32 "", a2 "" 64 "", a3 "" 96 ""]),
                2 => by_fa!($s, $kw, $tap0, $ky0, $row, $kys, 3, "64",
                    [a0 "" 0 "", a1 "" 32 "", a2 " + {rs}" 0 " + {owb}", a3 " + {rs}" 32 " + {owb}",
                     a4 " + {rs}*2" 0 " + {owb}*2", a5 " + {rs}*2" 32 " + {owb}*2"],
                    "64", [a0 "" 0 "", a1 "" 32 ""]),
                _ => return false,
            }
        };
    }
    unsafe {
        match kern {
            0 => by_rb!(s1, 3, ("{q}" 0 0), [("{q}" 4 1), ("{q}" 8 2)], [("{q}" 0 0), ("{q}" 4 1), ("{q}" 8 2)], [1, 2]),
            1 => by_rb!(s2, 3, ("{q}" 0 0), [("{qo}" 0 1), ("{q}" 4 2)], [("{q}" 0 0), ("{qo}" 0 1), ("{q}" 4 2)], [1, 2]),
            2 => by_rb!(
                s1, 5, ("{q}" 0 0),
                [("{q}" 4 1), ("{q}" 8 2), ("{q}" 12 3), ("{q}" 16 4)],
                [("{q}" 0 0), ("{q}" 4 1), ("{q}" 8 2), ("{q}" 12 3), ("{q}" 16 4)],
                [1, 2, 3, 4]
            ),
            3 => by_rb!(
                s2, 5, ("{q}" 0 0),
                [("{qo}" 0 1), ("{q}" 4 2), ("{qo}" 4 3), ("{q}" 8 4)],
                [("{q}" 0 0), ("{qo}" 0 1), ("{q}" 4 2), ("{qo}" 4 3), ("{q}" 8 4)],
                [1, 2, 3, 4]
            ),
            _ => return false,
        }
    }
    true
}

/// [`dwa_plane`]'s kernel for `op` when it has one: 3x3 or 5x5 at stride 1 or 2, whole blocks of
/// eight output columns in pairs, a folded add only at stride 1 with the output the input's
/// shape. `(kern, rb, r)`: the kernel, the tile shape and its rows.
#[cfg(target_arch = "x86_64")]
fn dwa_pick(op: &FastDepthWise) -> Option<(u8, u8, usize)> {
    let kern = match (op.kh, op.kw, op.sw) {
        (3, 3, 1) => 0,
        (3, 3, 2) => 1,
        (5, 5, 1) => 2,
        (5, 5, 2) => 3,
        _ => return None,
    };
    let n8 = op.ow / 8;
    let (f, a, _) = op.epi.codes();
    if n8 == 0 || 8 * n8 != op.ow || f > 2 || a > 2 || (a != 0 && (op.sw != 1 || op.iw != op.ow || op.ih != op.oh)) {
        return None;
    }
    // Tiles of R rows by B blocks (R * B <= 8 accumulators), leftover rows one at a time.
    let (rb, r) = match n8 {
        n if n % 8 == 0 => (0, 1),
        n if n % 4 == 0 => (1, 2),
        n if n % 2 == 0 => (2, 3),
        _ => return None,
    };
    Some((kern, rb, r))
}

/// [`FastDepthWise::run_simd`] through [`dwa_plane`] when it has the kernel ([`dwa_pick`]).
/// `stride` as [`DwaRun::stride`]: 0 for one set of padded planes at `pad`, else every
/// channel's, already written, `stride` values apart. False, doing nothing, without a kernel.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn dwa_all(op: &FastDepthWise, x: *const f32, k: *const f32, b: *const f32, out: *mut f32, pad: *mut f32, stride: usize) -> bool {
    let Some((kern, rb, r)) = dwa_pick(op) else { return false };
    let (f, a, s) = op.epi.codes();
    let n8 = op.ow / 8;
    let run = DwaRun { op, x, k, b, out, pad, stride, groups: op.oh / r, left: op.oh % r, r };
    let mut g = DwaArgs {
        p: pad,
        o: out,
        aux: if op.sw == 2 { (4 * op.ph * op.pw) as isize } else { 0 },
        rc: 0,
        k,
        rs: 4 * op.sh * op.pw,
        pwb: 4 * op.pw,
        owb: 4 * op.ow,
        rowb: 32 * n8,
        pskip: 0,
        bias: 0.0,
        smax: s,
    };
    unsafe { dwa_plane(kern, rb, f, a, &run, &mut g) }
}

/// [`FastDepthWise::run_simd`]'s kernels, the folded ops' codes made constant.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn dw_all_dispatch(f: u8, a: u8, op: &FastDepthWise, x: *const f32, k: *const f32, b: *const f32, out: *mut f32, pad: *mut f32) {
    unsafe {
        match (f, a) {
            (0, 0) => dw_all::<0, 0>(op, x, k, b, out, pad),
            (0, 1) => dw_all::<0, 1>(op, x, k, b, out, pad),
            (0, _) => dw_all::<0, 2>(op, x, k, b, out, pad),
            (1, 0) => dw_all::<1, 0>(op, x, k, b, out, pad),
            (1, 1) => dw_all::<1, 1>(op, x, k, b, out, pad),
            (1, _) => dw_all::<1, 2>(op, x, k, b, out, pad),
            (_, 0) => dw_all::<2, 0>(op, x, k, b, out, pad),
            (_, 1) => dw_all::<2, 1>(op, x, k, b, out, pad),
            (_, _) => dw_all::<2, 2>(op, x, k, b, out, pad),
        }
    }
}

/// [`FastDepthWise::run_simd`]'s intrinsics kernel where [`dwa_all`] has none: the tile shape
/// picked once for every channel ([`dw_channels`]).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,avx2")]
unsafe fn dw_all<const F: u8, const A: u8>(op: &FastDepthWise, x: *const f32, k: *const f32, b: *const f32, out: *mut f32, pad: *mut f32) {
    unsafe {
        macro_rules! by_n8 {
            ($kh:literal, $kw:literal, $s2:literal) => {
                match op.ow / 8 {
                    n if n % 8 == 0 => dw_channels::<1, 8, $kh, $kw, $s2, F, A>(op, x, k, b, out, pad),
                    n if n % 4 == 0 => dw_channels::<2, 4, $kh, $kw, $s2, F, A>(op, x, k, b, out, pad),
                    n if n % 2 == 0 => dw_channels::<4, 2, $kh, $kw, $s2, F, A>(op, x, k, b, out, pad),
                    _ => dw_channels::<8, 1, $kh, $kw, $s2, F, A>(op, x, k, b, out, pad),
                }
            };
        }
        match (op.kh, op.kw, op.sw) {
            (3, 3, 1) => by_n8!(3, 3, false),
            (3, 3, 2) => by_n8!(3, 3, true),
            (5, 5, 1) => by_n8!(5, 5, false),
            (5, 5, 2) => by_n8!(5, 5, true),
            _ => unreachable!("swap_in_fast_depthwise takes only 3x3 and 5x5 kernels, run_simd strides up to 2"),
        }
    }
}

/// Every channel through [`dw_rows_k`]: fill the padded planes, then the tiles.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,avx2")]
unsafe fn dw_channels<const R: usize, const B: usize, const KH: usize, const KW: usize, const S2: bool, const F: u8, const A: u8>(
    op: &FastDepthWise,
    x: *const f32,
    k: *const f32,
    b: *const f32,
    out: *mut f32,
    pad: *mut f32,
) {
    unsafe {
        let (plane_i, plane_o) = (op.ih * op.iw, op.oh * op.ow);
        let mut t = op.plane(pad, x, &[]);
        for c in 0..op.c {
            let xc = x.add(c * plane_i);
            op.fill_padded(xc, pad);
            t.k = std::slice::from_raw_parts(k.add(c * KH * KW), KH * KW);
            t.bias = *b.add(c);
            t.same = xc;
            dw_rows_k::<R, B, KH, KW, S2, F, A>(&t, out.add(c * plane_o));
        }
    }
}

/// What [`dw_rows_k`] reads for one channel: the padded planes, the weights and bias, and the
/// input plane for a folded add.
#[cfg(target_arch = "x86_64")]
struct DwPlane<'a> {
    base: *const f32,
    k: &'a [f32],
    /// Padded values from one output row to the next (`sh * pw`).
    row_step: isize,
    /// Padded values from one input row to the next.
    pw: isize,
    /// Stride 2: from the even plane to the odd one (`ph * pw`).
    odd: isize,
    oh: usize,
    ow: usize,
    n8: usize,
    bias: f32,
    /// The scalar of a folded max ([`DwFirst::Max`]).
    s: f32,
    /// The unpadded input plane, read by a folded add (same-shape planes only).
    same: *const f32,
    iw: usize,
}

/// Tiles of R rows by B blocks, then the leftover rows in tiles of 4, 2 and 1 rows.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
#[inline]
unsafe fn dw_rows_k<const R: usize, const B: usize, const KH: usize, const KW: usize, const S2: bool, const F: u8, const A: u8>(t: &DwPlane, out: *mut f32) {
    unsafe {
        let mut oy = 0;
        while oy + R <= t.oh {
            let mut j = 0;
            while j < t.n8 {
                dw_tile_k::<R, B, KH, KW, S2, F, A>(t, oy, j, out);
                j += B;
            }
            oy += R;
        }
        if R > 4 && oy + 4 <= t.oh {
            let mut j = 0;
            while j < t.n8 {
                dw_tile_k::<4, B, KH, KW, S2, F, A>(t, oy, j, out);
                j += B;
            }
            oy += 4;
        }
        if R > 2 && oy + 2 <= t.oh {
            let mut j = 0;
            while j < t.n8 {
                dw_tile_k::<2, B, KH, KW, S2, F, A>(t, oy, j, out);
                j += B;
            }
            oy += 2;
        }
        if R > 1 && oy < t.oh {
            let mut j = 0;
            while j < t.n8 {
                dw_tile_k::<1, B, KH, KW, S2, F, A>(t, oy, j, out);
                j += B;
            }
        }
    }
}

/// `out[oy + r][8 (j0 + b) + l] = bias + k0 * v0 + k1 * v1 + ...` for R rows from `oy` and B
/// blocks from `j0`, a KH x KW kernel, added left to right with separate multiplies and adds over
/// every tap in raster order, where `v` is the tap's input value, or +0.0 where it falls in the
/// padding. Each tap's column is a constant from the input row's start, with one pointer step per
/// kernel row. The swap only uses this when the bias is not -0.0 and every weight is finite: the
/// running sum then never is -0.0, so adding `k * 0.0` (a zero) leaves it unchanged to the bit,
/// the same as tract skipping that tap.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
#[inline]
#[allow(clippy::needless_range_loop)]
unsafe fn dw_tile_k<const R: usize, const B: usize, const KH: usize, const KW: usize, const S2: bool, const F: u8, const A: u8>(t: &DwPlane, oy: usize, j0: usize, out: *mut f32) {
    use std::arch::x86_64::*;
    unsafe {
        let mut acc = [[_mm256_set1_ps(t.bias); B]; R];
        let mut rows = [t.base; R];
        for (r, p) in rows.iter_mut().enumerate() {
            *p = t.base.offset((oy + r) as isize * t.row_step + 8 * j0 as isize);
        }
        // dw_all only picks this for a KH x KW kernel, and `k` holds a weight per tap.
        let k = t.k.as_ptr();
        for ky in 0..KH {
            for kx in 0..KW {
                let kv = _mm256_broadcast_ss(&*k.add(ky * KW + kx));
                let col = if S2 { (kx % 2) as isize * t.odd + (kx / 2) as isize } else { kx as isize };
                for r in 0..R {
                    let p = rows[r].offset(col);
                    for b in 0..B {
                        acc[r][b] = _mm256_add_ps(acc[r][b], _mm256_mul_ps(kv, _mm256_loadu_ps(p.add(8 * b))));
                    }
                }
            }
            for p in rows.iter_mut() {
                *p = p.offset(t.pw);
            }
        }
        dw_store::<R, B, F, A>(t, oy, j0, &acc, out);
    }
}

/// The folded ops on a tile's sums, then the stores.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
#[inline]
#[allow(clippy::needless_range_loop)]
unsafe fn dw_store<const R: usize, const B: usize, const F: u8, const A: u8>(t: &DwPlane, oy: usize, j0: usize, acc: &[[std::arch::x86_64::__m256; B]; R], out: *mut f32) {
    use std::arch::x86_64::*;
    unsafe {
        for r in 0..R {
            for b in 0..B {
                let mut a = acc[r][b];
                if F == 1 {
                    // vmaxps acc, s, as FastByScalar computes it.
                    a = _mm256_max_ps(a, _mm256_set1_ps(t.s));
                } else if F == 2 {
                    // As hard_swish_avx: min(6, max(0, acc + 3)), then (acc * r) * (1 / 6).
                    let relu6 = _mm256_min_ps(_mm256_set1_ps(6.0), _mm256_max_ps(_mm256_setzero_ps(), _mm256_add_ps(a, _mm256_set1_ps(3.0))));
                    a = _mm256_mul_ps(_mm256_mul_ps(a, relu6), _mm256_set1_ps(1.0 / 6.0));
                }
                let col = 8 * (j0 + b);
                if A != 0 {
                    let v = _mm256_loadu_ps(t.same.add((oy + r) * t.iw + col));
                    a = if A == 1 { _mm256_add_ps(v, a) } else { _mm256_add_ps(a, v) };
                }
                _mm256_storeu_ps(out.add((oy + r) * t.ow + col), a);
            }
        }
    }
}

/// Copies `rows` rows of `8 * N` values from `src` (rows back to back) to `dst` (rows `pw` apart).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
#[inline]
unsafe fn copy_rows<const N: usize>(mut src: *const f32, mut dst: *mut f32, rows: usize, pw: usize) {
    use std::arch::x86_64::*;
    unsafe {
        for _ in 0..rows {
            for j in 0..N {
                _mm256_storeu_ps(dst.add(8 * j), _mm256_loadu_ps(src.add(8 * j)));
            }
            src = src.add(8 * N);
            dst = dst.add(pw);
        }
    }
}

/// [`deinterleave_avx2`] on `rows` rows of `16 * N16` values from `src` (rows back to back), the
/// even values of each to `even` and the odd ones to `odd` (rows `pw` apart in each).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn deinterleave_rows<const N16: usize>(mut src: *const f32, mut even: *mut f32, mut odd: *mut f32, rows: usize, pw: usize) {
    unsafe {
        for _ in 0..rows {
            deinterleave_avx2(src, even, odd, N16);
            src = src.add(16 * N16);
            even = even.add(pw);
            odd = odd.add(pw);
        }
    }
}

/// Splits `16 * n16` values into the even ones and the odd ones, 8 of each per step: each half
/// of 16 is ordered evens then odds within its lanes by one `vpermps` reading memory, then the
/// two halves' evens and odds are paired by `vperm2f128`; four steps per block. Written as
/// assembly because LLVM turns the intrinsics back into separate loads and `vshufps`/`vpermpd`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn deinterleave_avx2(mut src: *const f32, mut even: *mut f32, mut odd: *mut f32, n16: usize) {
    use std::arch::x86_64::*;
    unsafe {
        let idx = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
        macro_rules! step {
            ($d:literal) => {
                concat!(
                    "vpermps {a}, {idx}, ymmword ptr [{s} + 64*", $d, "]\n",
                    "vpermps {b}, {idx}, ymmword ptr [{s} + 64*", $d, " + 32]\n",
                    "vperm2f128 {e}, {a}, {b}, 0x20\n",
                    "vperm2f128 {a}, {a}, {b}, 0x31\n",
                    "vmovups ymmword ptr [{ev} + 32*", $d, "], {e}\n",
                    "vmovups ymmword ptr [{od} + 32*", $d, "], {a}\n",
                )
            };
        }
        let mut left = n16;
        while left >= 4 {
            std::arch::asm!(
                step!(0), step!(1), step!(2), step!(3),
                s = in(reg) src, ev = in(reg) even, od = in(reg) odd, idx = in(ymm_reg) idx,
                a = out(ymm_reg) _, b = out(ymm_reg) _, e = out(ymm_reg) _,
                options(nostack, preserves_flags),
            );
            src = src.add(64);
            even = even.add(32);
            odd = odd.add(32);
            left -= 4;
        }
        while left > 0 {
            std::arch::asm!(
                step!(0),
                s = in(reg) src, ev = in(reg) even, od = in(reg) odd, idx = in(ymm_reg) idx,
                a = out(ymm_reg) _, b = out(ymm_reg) _, e = out(ymm_reg) _,
                options(nostack, preserves_flags),
            );
            src = src.add(16);
            even = even.add(8);
            odd = odd.add(8);
            left -= 1;
        }
    }
}

fn has_avx() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx") && std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

impl Op for FastDepthWise {
    fn name(&self) -> StaticName {
        "FastDepthWise".into()
    }

    op_as_typed_op!();
}

impl EvalOp for FastDepthWise {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let (plane_i, plane_o, taps) = (self.ih * self.iw, self.oh * self.ow, self.kh * self.kw);
        let contiguous = |t: &Tensor| t.strides() == &*Tensor::natural_strides(t.shape()) && t.len() == t.shape().iter().product::<usize>();
        let input_owned;
        let input: &Tensor = if contiguous(&inputs[0]) {
            &inputs[0]
        } else {
            input_owned = inputs[0].to_plain_array_view::<f32>()?.as_standard_layout().into_owned().into_tensor();
            &input_owned
        };
        let xv = input.try_as_plain_ram()?;
        let kv = inputs[1].try_as_plain_ram()?;
        let bv = inputs[2].try_as_plain_ram()?;
        let (x, k, b) = (xv.as_slice::<f32>()?, kv.as_slice::<f32>()?, bv.as_slice::<f32>()?);
        ensure!(x.len() == self.c * plane_i && k.len() == self.c * taps && b.len() == self.c, "FastDepthWise input sizes changed");
        // SAFETY: f32 has no invalid bit patterns, and every output is written below.
        let mut out = unsafe { Tensor::uninitialized::<f32>(&self.output)? };
        {
            let mut ov = out.try_as_plain_ram_mut()?;
            let o = ov.as_slice_mut::<f32>()?;
            let simd = self.simd(has_avx());
            #[cfg(target_arch = "x86_64")]
            if simd && dwa_pick(self).is_some() {
                // Every channel's padded planes, kept between runs: zeroed when made, and no run
                // writes their borders. A run that finds them in use gets fresh ones.
                let need = self.c * self.pad_len();
                let mut held = self.scratch.0.try_lock().ok();
                let mut fresh = Vec::new();
                let pads: &mut Vec<f32> = match held.as_deref_mut() {
                    Some(v) => v,
                    None => &mut fresh,
                };
                if pads.len() != need {
                    *pads = vec![0.0; need];
                }
                if self.run_planes(x, k, b, o, pads) {
                    drop(held);
                    return Ok(tvec!(out.into_tvalue()));
                }
            }
            // The AVX path's padded planes: zero where no channel writes, every channel writing
            // the same places before its taps read them.
            let mut pad: Vec<MaybeUninit<f32>> = Vec::new();
            if simd {
                pad.reserve_exact(self.pad_len());
                // SAFETY: MaybeUninit values need no initialization.
                unsafe { pad.set_len(self.pad_len()) };
                self.zero_border(&mut pad);
            }
            if simd {
                self.run_simd(x, k, b, o, &mut pad);
            } else {
                for c in 0..self.c {
                    self.scalar_cols(&x[c * plane_i..(c + 1) * plane_i], &k[c * taps..(c + 1) * taps], b[c], &mut o[c * plane_o..(c + 1) * plane_o], 0);
                }
            }
        }
        Ok(tvec!(out.into_tvalue()))
    }
}

impl TypedOp for FastDepthWise {
    fn output_facts(&self, _inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        Ok(tvec!(f32::fact(&self.output)))
    }

    as_op!();
}

/// The tract kernel whose arithmetic [`FastSpatialConv`] repeats.
#[cfg(target_arch = "x86_64")]
const SPATIAL_KERNEL: &str = "x86_64_fma_conv_w4_f32";

/// Swaps tract's `DirectSpatialConv` (the dense first conv) for [`FastSpatialConv`], which gives
/// every output the same arithmetic as tract's AVX2+FMA `conv_w4` kernel: the points tract's
/// vector loop reaches are a fused multiply-add chain from the bias, tap by tap, and the rest of
/// each run (and every strided run) a separate multiply then add per tap. Only on a host where
/// tract picks that kernel (AVX2 and FMA, no AVX-512), and only when the conv's patch, rebuilt
/// from the ONNX attributes, prints the same as tract's.
fn swap_in_fast_spatial(proto: &pb::ModelProto, model: &mut TypedModel) -> Result<usize> {
    #[cfg(target_arch = "x86_64")]
    let host_ok = std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
        && !std::arch::is_x86_feature_detected!("avx512f")
        && {
            // And tract's own pick of the kernel, read rather than inferred from the features.
            use tract_onnx::tract_core::tract_linalg::{isa, routines};
            routines::best_for(routines::Func::ConvW4, f32::datum_type(), &isa::native()).is_some_and(|r| r.name() == SPATIAL_KERNEL)
        };
    #[cfg(target_arch = "aarch64")]
    let host_ok = true;
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let host_ok = false;
    if !host_ok {
        return Ok(0);
    }
    swap_in_fast_spatial_ungated(proto, model)
}

/// [`swap_in_fast_spatial`] without its host check (the op itself needs AVX2 and FMA).
fn swap_in_fast_spatial_ungated(proto: &pb::ModelProto, model: &mut TypedModel) -> Result<usize> {
    use tract_onnx::tract_core::ops::cnn::{PaddingSpec, PatchSpec};
    let graph = proto.graph.as_ref().context("model has no graph")?;
    let mut swapped = 0;
    for id in 0..model.nodes.len() {
        if model.nodes[id].op.name() != "DirectSpatialConv" || model.nodes[id].inputs.len() != 3 {
            continue;
        }
        let Some(onnx) = graph.node.iter().find(|n| n.op_type == "Conv" && n.name == model.nodes[id].name) else {
            continue;
        };
        let attr = |name: &str| onnx.attribute.iter().find(|a| a.name == name);
        let ints = |name: &str| attr(name).map(|a| a.ints.clone());
        if attr("auto_pad").is_some_and(|a| !a.s.is_empty() && a.s != b"NOTSET")
            || attr("group").is_some_and(|a| a.i != 1)
            || ints("dilations").is_some_and(|d| d.iter().any(|&v| v != 1))
        {
            continue;
        }
        let (Some(k), strides, pads) = (ints("kernel_shape"), ints("strides").unwrap_or(vec![1, 1]), ints("pads").unwrap_or(vec![0; 4]))
        else {
            continue;
        };
        if k.len() != 2 || strides.len() != 2 || pads.len() != 4 || k.iter().chain(&strides).any(|&v| v < 1) || pads.iter().any(|&v| v < 0) {
            continue;
        }
        let node = &model.nodes[id];
        let input = model.outlet_fact(node.inputs[0])?;
        let kernel = model.outlet_fact(node.inputs[1])?;
        let bias = model.outlet_fact(node.inputs[2])?;
        let output = &node.outputs[0].fact;
        let f32_dt = f32::datum_type();
        if [input.datum_type, kernel.datum_type, bias.datum_type, output.datum_type].iter().any(|dt| *dt != f32_dt)
            || kernel.konst.is_none()
            || bias.konst.is_none()
        {
            continue;
        }
        let (Some(i), Some(o)) = (input.shape.as_concrete(), output.shape.as_concrete()) else { continue };
        if i.len() != 4 || o.len() != 4 || i[0] != 1 || o[0] != 1 {
            continue;
        }
        let (ic, ih, iw, oc) = (i[1], i[2], i[3], o[1]);
        let (kh, kw) = (k[0] as usize, k[1] as usize);
        if oc == 0 || oc % 8 != 0
            || kernel.shape.as_concrete().map(|s| s.iter().product::<usize>()) != Some(oc * ic * kh * kw)
            || bias.shape.as_concrete().map(|s| s.iter().product::<usize>()) != Some(oc)
        {
            continue;
        }
        let p = |i: usize| pads[i] as usize;
        let spec = PatchSpec {
            input_shape: tvec![ih, iw],
            input_inner_stride: 1,
            output_inner_stride: 1,
            kernel_shape: tvec![kh, kw],
            strides: tvec![strides[0] as usize, strides[1] as usize],
            dilations: tvec![1, 1],
            padding: PaddingSpec::Explicit(tvec![p(0), p(1)], tvec![p(2), p(3)]),
        };
        let info = model.nodes[id].op.info()?;
        if info.len() != 1 || info[0] != format!("{spec:?}") {
            continue;
        }
        let patch = spec.into_patch();
        if patch.output_shape[..] != [o[2], o[3]] {
            continue;
        }
        let konst = model.outlet_fact(model.nodes[id].inputs[1])?.konst.clone();
        let Some(k) = konst.as_ref().and_then(|t| Some(t.try_as_plain_ram().ok()?.as_slice::<f32>().ok()?.to_vec())) else {
            continue;
        };
        if let Some(op) = FastSpatialConv::new(&patch, o.to_vec(), ic, oc, (ih, iw), kh * kw) {
            model.nodes[id].op = Box::new(op.with_tables(&k));
            swapped += 1;
        }
    }
    Ok(swapped)
}

/// One run of output points along a line, as tract's `DirectSpatialConv` walks them: where its
/// first input centre and first output point are, its length and steps, and how many leading
/// points tract's vector kernel computes with fused multiply-adds (the rest are scalar).
#[derive(Clone, Debug, Hash, PartialEq, Eq)]
struct SpatialRun {
    zone: usize,
    center: isize,
    out: isize,
    len: usize,
    in_stride: isize,
    out_stride: isize,
    fma_end: usize,
    /// Stride 2 along W with an even centre: read from the split even/odd input.
    fast: bool,
}

/// tract's `DirectSpatialConv`, same zones, runs, tap order and arithmetic per output point (see
/// [`swap_in_fast_spatial`]). Stride-2 runs read a copy of the input split into even and odd
/// elements, so eight points of a tap are one load, and three blocks of eight share each tap;
/// the scalar ends of those runs are done eight lanes at a time with separate multiply and add.
#[derive(Clone, Debug, Hash, PartialEq, Eq)]
struct FastSpatialConv {
    output: Vec<usize>,
    ic: usize,
    oc: usize,
    plane_i: usize,
    plane_o: usize,
    kvol: usize,
    /// Per zone: the kernel index of each valid tap, and each (channel, tap) input offset
    /// relative to the centre, channel-major as tract orders its taps.
    zone_kix: Vec<Vec<usize>>,
    zone_off: Vec<Vec<isize>>,
    /// Per zone: the same offsets into the split input (half of the offset, plus the odd half's
    /// start when it is odd), for runs whose centre is even.
    zone_split: Vec<Vec<isize>>,
    /// Per zone, when its taps come in threes along a row (offsets o, o + 1, o + 2 with o even,
    /// so split offsets s, half + s, s + 1): the s of each three, for [`FastSpatialConv::run_fast8`].
    zone_rows: Vec<Option<Vec<isize>>>,
    half: usize,
    runs: Vec<SpatialRun>,
    /// A [`FastHardSwish`] that alone read the output, folded in by
    /// [`fuse_decoder_elementwise`]: each output goes through [`hard_swish_avx`]'s arithmetic
    /// before it is stored.
    hard_swish: bool,
    /// Per zone, when its rows of three come from three input channels and two or three kernel
    /// rows a constant step apart (row `c * nky + dy` at `rows[c * nky] + dy * step`): that step,
    /// for [`fast8_grid`].
    zone_grid: Vec<Option<isize>>,
    /// Tests only: run rows of three taps through the generic loop of
    /// [`FastSpatialConv::run_fast8`] ([`ROWS_GENERIC`]) or the intrinsics of [`fast8_rows`]
    /// ([`ROWS_INTRINSICS`]) rather than the assembly of [`fast8_grid`] ([`ROWS_ASM`]).
    rows_path: u8,
    /// The constant kernel's weights laid out for the eight-channel paths, built once when the op
    /// is swapped in (see [`FastSpatialConv::tables`]), as f32 bits; empty when not built.
    kb: Vec<u32>,
    kc: Vec<u32>,
    starts: Vec<(usize, usize)>,
    /// The constant kernel for [`FastSpatialConv::compute_amx`], as f32 bits: per zone, per block
    /// of 16 output channels, per tap, the 16 weights. Empty where AMX is not used.
    #[cfg(target_arch = "aarch64")]
    amx_weights: Vec<u32>,
    /// Where each zone starts in `amx_weights`.
    #[cfg(target_arch = "aarch64")]
    amx_starts: Vec<usize>,
    cache: TapCache,
}

/// How many leading points of a run tract's `conv_w4` computes with fused multiply-adds.
fn conv_w4_fma_end(len: usize, in_stride: isize, out_stride: isize) -> usize {
    let mut fma_end = 0;
    if cfg!(target_arch = "aarch64") {
        // arm64simd conv_w4: 16 points while 16 + spare fit, then 4 while 4 + spare fit; strides
        // above 1 read into the next point, so need one spare.
        if out_stride == 1 && (1..=4).contains(&in_stride) {
            let spare = (in_stride > 1) as usize;
            while fma_end + 16 + spare <= len {
                fma_end += 16;
            }
            while fma_end + 4 + spare <= len {
                fma_end += 4;
            }
        }
    } else if out_stride == 1 && (1..=3).contains(&in_stride) {
        // tract's x86 conv_w4 loop bounds: 16 points while 8 + block more fit, then 8 while
        // block fit (block 9 at stride 2, which reads one element further).
        let block = if in_stride == 2 { 9 } else { 8 };
        while fma_end + 8 + block <= len {
            fma_end += 16;
        }
        while fma_end + block <= len {
            fma_end += 8;
        }
    }
    fma_end
}

/// Per group of four output channels: the weights by zone (channel-major) and by tap, kept with
/// the kernel they were made from. Not part of the op's identity.
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
#[derive(Default)]
struct TapCache(std::sync::Mutex<Option<(Vec<f32>, Vec<(Vec<Vec<f32>>, Vec<Vec<f32>>)>)>>);

impl Clone for TapCache {
    fn clone(&self) -> Self {
        TapCache::default()
    }
}
impl std::fmt::Debug for TapCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("TapCache")
    }
}
impl std::hash::Hash for TapCache {
    fn hash<H: std::hash::Hasher>(&self, _: &mut H) {}
}
impl PartialEq for TapCache {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}
impl Eq for TapCache {}

impl FastSpatialConv {
    fn new(patch: &tract_onnx::tract_core::ops::cnn::Patch, output: Vec<usize>, ic: usize, oc: usize, (ih, iw): (usize, usize), kvol: usize) -> Option<FastSpatialConv> {
        if patch.output_shape.len() != 2 || patch.op_strides_times_input_storage_strides.len() != 2 || patch.output_storage_strides.len() != 2 {
            return None;
        }
        let (plane_i, plane_o) = (ih * iw, patch.output_shape[0] * patch.output_shape[1]);
        let in_len = ic * plane_i;
        let half = in_len.div_ceil(2);
        let (mut zone_kix, mut zone_off, mut zone_split, mut runs) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for (z, zone) in patch.zones.iter().enumerate() {
            let ranges = &zone.output_ranges;
            if ranges.len() != 2 || ranges.iter().any(|r| r.is_empty()) || zone.output_shape.len() != 2 {
                return None;
            }
            if zone.values_offsets.iter().any(|(ix, _)| *ix >= kvol) {
                return None;
            }
            zone_kix.push(zone.values_offsets.iter().map(|(ix, _)| *ix).collect::<Vec<_>>());
            let off: Vec<isize> =
                (0..ic).flat_map(|c| zone.values_offsets.iter().map(move |(_, o)| (c * plane_i) as isize + o)).collect();
            zone_split.push(off.iter().map(|&o| (o & 1) * half as isize + (o >> 1)).collect());
            zone_off.push(off);
            let mut push = |center: isize, out: isize, len: usize, in_stride: isize, out_stride: isize| {
                let fma_end = conv_w4_fma_end(len, in_stride, out_stride);
                let fast = out_stride == 1 && in_stride == 2 && center % 2 == 0 && len - fma_end <= 8;
                runs.push(SpatialRun { zone: z, center, out, len, in_stride, out_stride, fma_end, fast });
            };
            let (is, os) = (&patch.op_strides_times_input_storage_strides, &patch.output_storage_strides);
            if zone.valid {
                let x0 = ranges[1].start as isize;
                for y in ranges[0].clone() {
                    push(y as isize * is[0] + x0 * is[1], y as isize * os[0] + x0, ranges[1].len(), is[1], 1);
                }
            } else {
                // ZoneScanner: the inner loop runs along the zone's longest axis (the last one on
                // a tie), the other axis steps from its range start.
                let inner = zone.output_shape.iter().enumerate().max_by_key(|(_, d)| **d).unwrap().0;
                let outer = 1 - inner;
                for c in ranges[outer].clone() {
                    let mut coords = [0usize; 2];
                    coords[inner] = ranges[inner].start;
                    coords[outer] = c;
                    let center = coords[0] as isize * is[0] + coords[1] as isize * is[1];
                    let out = coords[0] as isize * os[0] + coords[1] as isize * os[1];
                    push(center, out, ranges[inner].len(), is[inner], os[inner]);
                }
            }
        }
        // Every read inside the input, every output point written exactly once.
        let mut written = vec![0u8; plane_o];
        for r in &runs {
            let off = &zone_off[r.zone];
            let (lo, hi) = off.iter().fold((isize::MAX, isize::MIN), |(lo, hi), &o| (lo.min(o), hi.max(o)));
            let last = (r.len as isize - 1) * r.in_stride;
            if off.is_empty() || r.center + lo + last.min(0) < 0 || r.center + hi + last.max(0) >= in_len as isize {
                return None;
            }
            for i in 0..r.len as isize {
                let p = r.out + i * r.out_stride;
                if p < 0 || p >= plane_o as isize {
                    return None;
                }
                written[p as usize] += 1;
            }
        }
        if written.iter().any(|&w| w != 1) {
            return None;
        }
        let zone_rows = zone_off
            .iter()
            .map(|off| {
                (off.len() % 3 == 0 && off.chunks(3).all(|t| t[0] % 2 == 0 && t[1] == t[0] + 1 && t[2] == t[0] + 2))
                    .then(|| off.chunks(3).map(|t| t[0] >> 1).collect())
            })
            .collect::<Vec<Option<Vec<isize>>>>();
        let zone_grid = zone_rows
            .iter()
            .map(|rows| {
                let rows = rows.as_ref()?;
                let nky = rows.len() / 3;
                if ic != 3 || !(rows.len() == 6 || rows.len() == 9) {
                    return None;
                }
                let step = rows[1] - rows[0];
                (0..3).all(|c| (0..nky).all(|dy| rows[c * nky + dy] == rows[c * nky] + dy as isize * step)).then_some(step)
            })
            .collect();
        Some(FastSpatialConv {
            output,
            ic,
            oc,
            plane_i,
            plane_o,
            kvol,
            zone_kix,
            zone_off,
            zone_split,
            zone_rows,
            zone_grid,
            half,
            runs,
            hard_swish: false,
            rows_path: ROWS_ASM,
            kb: Vec::new(),
            kc: Vec::new(),
            starts: Vec::new(),
            #[cfg(target_arch = "aarch64")]
            amx_weights: Vec::new(),
            #[cfg(target_arch = "aarch64")]
            amx_starts: Vec::new(),
            cache: TapCache::default(),
        })
    }

    /// Per zone, per group of eight channels: each tap's weight of kernel `k` broadcast to eight
    /// lanes (`kb`, `[tap][channel][lane]`) for run_fast8, and the eight channels' weights side
    /// by side (`kc`, `[tap][channel]`) for run_chan8, with where each zone starts in both.
    fn tables(&self, k: &[f32]) -> (Vec<f32>, Vec<f32>, Vec<(usize, usize)>) {
        let taps: usize = self.zone_kix.iter().map(|kix| self.ic * kix.len()).sum();
        let mut kb = Vec::<f32>::with_capacity(taps * self.oc * 8);
        let mut kc = Vec::<f32>::with_capacity(taps * self.oc);
        let mut starts = Vec::with_capacity(self.zone_kix.len());
        for kix in &self.zone_kix {
            starts.push((kb.len(), kc.len()));
            for g0 in (0..self.oc).step_by(8) {
                for c in 0..self.ic {
                    for &ix in kix {
                        for g in g0..g0 + 8 {
                            let w = k[(g * self.ic + c) * self.kvol + ix];
                            kb.extend_from_slice(&[w; 8]);
                            kc.push(w);
                        }
                    }
                }
            }
        }
        (kb, kc, starts)
    }

    /// Builds the eight-channel tables from the constant kernel `k` once, so `eval` does not.
    fn with_tables(mut self, k: &[f32]) -> Self {
        if self.oc % 8 == 0 && k.len() == self.oc * self.ic * self.kvol {
            let (kb, kc, starts) = self.tables(k);
            self.kb = kb.iter().map(|v| v.to_bits()).collect();
            self.kc = kc.iter().map(|v| v.to_bits()).collect();
            self.starts = starts;
        }
        self
    }
}

impl FastSpatialConv {
    /// A stride-2 run for eight output channels from the split input, with each tap's weight
    /// stored broadcast to eight lanes (`kb`, `[tap][channel][lane]`) so it is a memory operand
    /// of the multiply-add rather than a broadcast per use. Per output point the arithmetic is
    /// tract's: bias, then one fused multiply-add per tap in order for the first `fma_end` points,
    /// a separate multiply and add (`sum + k * x`) for the rest.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn run_fast8(&self, r: &SpatialRun, split: *const f32, kb: *const f32, b: &[f32], out: *mut f32) {
        use std::arch::x86_64::*;
        unsafe {
            let off = &self.zone_split[r.zone];
            let n = off.len();
            let base = split.offset(r.center >> 1);
            let out = out.offset(r.out);
            let po = self.plane_o;
            if let (Some(rows), Some(step), ROWS_ASM) = (&self.zone_rows[r.zone], self.zone_grid[r.zone], self.rows_path) {
                let at = (base, self.half, kb, b.as_ptr(), out, po, r.fma_end, r.len);
                match (rows.len(), self.hard_swish) {
                    (9, false) => fast8_grid::<3, false>(rows.as_ptr(), step, at),
                    (9, true) => fast8_grid::<3, true>(rows.as_ptr(), step, at),
                    (6, false) => fast8_grid::<2, false>(rows.as_ptr(), step, at),
                    _ => fast8_grid::<2, true>(rows.as_ptr(), step, at),
                }
                return;
            }
            let mut bias = [_mm256_setzero_ps(); 8];
            for c in 0..8 {
                bias[c] = _mm256_set1_ps(b[c]);
            }
            let mut i = 0usize;
            if let (Some(rows), false) = (&self.zone_rows[r.zone], self.rows_path == ROWS_GENERIC) {
                // Rows of three taps, unrolled for the counts the model's zones have.
                let at = (base, self.half, kb, b.as_ptr(), out, po, r.fma_end, r.len);
                let done = match (rows.len(), self.hard_swish) {
                    (9, false) => {
                        fast8_rows::<9, false>(rows.as_ptr(), at);
                        true
                    }
                    (9, true) => {
                        fast8_rows::<9, true>(rows.as_ptr(), at);
                        true
                    }
                    (6, false) => {
                        fast8_rows::<6, false>(rows.as_ptr(), at);
                        true
                    }
                    (6, true) => {
                        fast8_rows::<6, true>(rows.as_ptr(), at);
                        true
                    }
                    _ => false,
                };
                if done {
                    return;
                }
            }
            if let Some(rows) = &self.zone_rows[r.zone] {
                let half = self.half;
                while i + 8 <= r.fma_end {
                    let mut a = bias;
                    let mut kp = kb;
                    for &s in rows {
                        let p = base.offset(s + i as isize);
                        let x0 = _mm256_loadu_ps(p);
                        let x1 = _mm256_loadu_ps(p.add(half));
                        let x2 = _mm256_loadu_ps(p.add(1));
                        for c in 0..8 {
                            a[c] = _mm256_fmadd_ps(x0, _mm256_loadu_ps(kp.add(8 * c)), a[c]);
                        }
                        for c in 0..8 {
                            a[c] = _mm256_fmadd_ps(x1, _mm256_loadu_ps(kp.add(64 + 8 * c)), a[c]);
                        }
                        for c in 0..8 {
                            a[c] = _mm256_fmadd_ps(x2, _mm256_loadu_ps(kp.add(128 + 8 * c)), a[c]);
                        }
                        kp = kp.add(192);
                    }
                    if self.hard_swish {
                        for v in a.iter_mut() {
                            *v = hard_swish_v(*v);
                        }
                    }
                    for c in 0..8 {
                        _mm256_storeu_ps(out.add(c * po + i), a[c]);
                    }
                    i += 8;
                }
            }
            while i + 8 <= r.fma_end {
                let mut a = bias;
                let mut kp = kb;
                let mut t = 0;
                while t + 3 <= n {
                    let x0 = _mm256_loadu_ps(base.offset(*off.get_unchecked(t) + i as isize));
                    let x1 = _mm256_loadu_ps(base.offset(*off.get_unchecked(t + 1) + i as isize));
                    let x2 = _mm256_loadu_ps(base.offset(*off.get_unchecked(t + 2) + i as isize));
                    for c in 0..8 {
                        a[c] = _mm256_fmadd_ps(x0, _mm256_loadu_ps(kp.add(8 * c)), a[c]);
                    }
                    for c in 0..8 {
                        a[c] = _mm256_fmadd_ps(x1, _mm256_loadu_ps(kp.add(64 + 8 * c)), a[c]);
                    }
                    for c in 0..8 {
                        a[c] = _mm256_fmadd_ps(x2, _mm256_loadu_ps(kp.add(128 + 8 * c)), a[c]);
                    }
                    kp = kp.add(192);
                    t += 3;
                }
                while t < n {
                    let x = _mm256_loadu_ps(base.offset(*off.get_unchecked(t) + i as isize));
                    for c in 0..8 {
                        a[c] = _mm256_fmadd_ps(x, _mm256_loadu_ps(kp.add(8 * c)), a[c]);
                    }
                    kp = kp.add(64);
                    t += 1;
                }
                if self.hard_swish {
                    for v in a.iter_mut() {
                        *v = hard_swish_v(*v);
                    }
                }
                for c in 0..8 {
                    _mm256_storeu_ps(out.add(c * po + i), a[c]);
                }
                i += 8;
            }
            if i < r.len {
                let lanes = (r.len - i) as i32;
                let mask = _mm256_cmpgt_epi32(_mm256_set1_epi32(lanes), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
                let mut a = bias;
                for t in 0..n {
                    let x = _mm256_maskload_ps(base.offset(*off.get_unchecked(t) + i as isize), mask);
                    let kp = kb.add(64 * t);
                    for c in 0..8 {
                        a[c] = _mm256_add_ps(a[c], _mm256_mul_ps(_mm256_loadu_ps(kp.add(8 * c)), x));
                    }
                }
                if self.hard_swish {
                    for v in a.iter_mut() {
                        *v = hard_swish_v(*v);
                    }
                }
                for c in 0..8 {
                    _mm256_maskstore_ps(out.add(c * po + i), mask, a[c]);
                }
            }
        }
    }

    /// Any run for eight output channels, one output point at a time with the eight channels in
    /// the lanes (`kc`, `[tap][channel]`): per channel the bias, then each tap of the zone in
    /// order, `fma(x, k, sum)` for the first `fma_end` points of the run, else `sum + k * x`, as
    /// tract computes it.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn run_chan8(&self, r: &SpatialRun, x: &[f32], kc: &[f32], b: &[f32], out: *mut f32) {
        use std::arch::x86_64::*;
        unsafe {
            let off = &self.zone_off[r.zone];
            let n = off.len();
            debug_assert!(kc.len() >= 8 * n && b.len() >= 8);
            let bias = _mm256_loadu_ps(b.as_ptr());
            let po = self.plane_o;
            let mut lanes = [0f32; 8];
            for i in 0..r.len {
                let at = x.as_ptr().offset(r.center + i as isize * r.in_stride);
                let mut a = bias;
                if i < r.fma_end {
                    for t in 0..n {
                        let v = _mm256_broadcast_ss(&*at.offset(*off.get_unchecked(t)));
                        a = _mm256_fmadd_ps(v, _mm256_loadu_ps(kc.as_ptr().add(8 * t)), a);
                    }
                } else {
                    for t in 0..n {
                        let v = _mm256_broadcast_ss(&*at.offset(*off.get_unchecked(t)));
                        a = _mm256_add_ps(a, _mm256_mul_ps(_mm256_loadu_ps(kc.as_ptr().add(8 * t)), v));
                    }
                }
                if self.hard_swish {
                    a = hard_swish_v(a);
                }
                _mm256_storeu_ps(lanes.as_mut_ptr(), a);
                let p = out.offset(r.out + i as isize * r.out_stride);
                for (c, v) in lanes.iter().enumerate() {
                    *p.add(c * po) = *v;
                }
            }
        }
    }
}

/// [`FastSpatialConv::run_fast8`] for a run whose taps come in `N` rows of three, the rows
/// unrolled: fused multiply-adds while 8 points fit before `fma_end`, then the masked tail of at
/// most 8 points with a separate multiply and add per tap. `at` is the split input at the run's
/// centre, the split's half length, the run's `kb` weights, the eight biases, the output at the
/// run's first point, the output plane size, `fma_end` and the run's length. Per point and
/// channel the same sum as run_fast8: the bias, then each tap in row order (even, odd, next
/// even), then the hard swish of [`hard_swish_v`] when `HS`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fast8_rows<const N: usize, const HS: bool>(
    rows: *const isize,
    (base, half, kb, b, out, po, end, len): (*const f32, usize, *const f32, *const f32, *mut f32, usize, usize, usize),
) {
    use std::arch::x86_64::*;
    // Expands `$body` once for each row t < N (N is at most 9), with `$t` the row's index.
    macro_rules! each_row {
        ($t:ident => $body:block) => {
            each_row!(@ $t $body; 0 1 2 3 4 5 6 7 8)
        };
        (@ $t:ident $body:block; $($k:literal)*) => {
            $( if $k < N { let $t: usize = $k; $body } )*
        };
    }
    unsafe {
        assert!(N <= 9);
        let rows: [isize; N] = std::ptr::read(rows as *const [isize; N]);
        let mut i = 0usize;
        while i + 8 <= end {
            let p = base.add(i);
            let q = p.add(half);
            let mut a = [_mm256_setzero_ps(); 8];
            for c in 0..8 {
                a[c] = _mm256_broadcast_ss(&*b.add(c));
            }
            each_row!(t => {
                let s = rows[t];
                let kp = kb.add(192 * t);
                let x0 = _mm256_loadu_ps(p.offset(s));
                let x1 = _mm256_loadu_ps(q.offset(s));
                let x2 = _mm256_loadu_ps(p.offset(s + 1));
                for c in 0..8 {
                    a[c] = _mm256_fmadd_ps(x0, _mm256_loadu_ps(kp.add(8 * c)), a[c]);
                }
                for c in 0..8 {
                    a[c] = _mm256_fmadd_ps(x1, _mm256_loadu_ps(kp.add(64 + 8 * c)), a[c]);
                }
                for c in 0..8 {
                    a[c] = _mm256_fmadd_ps(x2, _mm256_loadu_ps(kp.add(128 + 8 * c)), a[c]);
                }
            });
            if HS {
                for v in a.iter_mut() {
                    *v = hard_swish_v(*v);
                }
            }
            let o = out.add(i);
            for c in 0..8 {
                _mm256_storeu_ps(o.add(c * po), a[c]);
            }
            i += 8;
        }
        if i < len {
            let mask = _mm256_cmpgt_epi32(_mm256_set1_epi32((len - i) as i32), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
            let p = base.add(i);
            let q = p.add(half);
            let mut a = [_mm256_setzero_ps(); 8];
            for c in 0..8 {
                a[c] = _mm256_broadcast_ss(&*b.add(c));
            }
            each_row!(t => {
                let s = rows[t];
                let kp = kb.add(192 * t);
                let xs = [
                    _mm256_maskload_ps(p.offset(s), mask),
                    _mm256_maskload_ps(q.offset(s), mask),
                    _mm256_maskload_ps(p.offset(s + 1), mask),
                ];
                for (j, x) in xs.into_iter().enumerate() {
                    for c in 0..8 {
                        a[c] = _mm256_add_ps(a[c], _mm256_mul_ps(_mm256_loadu_ps(kp.add(64 * j + 8 * c)), x));
                    }
                }
            });
            if HS {
                for v in a.iter_mut() {
                    *v = hard_swish_v(*v);
                }
            }
            let o = out.add(i);
            for c in 0..8 {
                _mm256_maskstore_ps(o.add(c * po), mask, a[c]);
            }
        }
    }
}

/// [`FastSpatialConv::rows_path`]: the assembly of [`fast8_grid`] (the default), the
/// intrinsics of [`fast8_rows`], or the generic loop of [`FastSpatialConv::run_fast8`].
const ROWS_ASM: u8 = 0;
#[cfg(all(test, target_arch = "x86_64"))]
const ROWS_INTRINSICS: u8 = 1;
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
const ROWS_GENERIC: u8 = 2;

/// One tap's eight channels for [`fast8_grid`], the weights at `{kb}` plus `$off` bytes (one
/// vector per channel): `fma` adds `x * w` to each accumulator fused, `muladd` multiplies into
/// `{t}` and then adds (`acc + x * w`, the accumulator first).
#[cfg(target_arch = "x86_64")]
macro_rules! sg_taps8 {
    (fma, $off:expr) => {
        concat!(
            "vfmadd231ps {a0}, {x}, ymmword ptr [{kb} + ", $off, "]\n",
            "vfmadd231ps {a1}, {x}, ymmword ptr [{kb} + ", $off, " + 32]\n",
            "vfmadd231ps {a2}, {x}, ymmword ptr [{kb} + ", $off, " + 64]\n",
            "vfmadd231ps {a3}, {x}, ymmword ptr [{kb} + ", $off, " + 96]\n",
            "vfmadd231ps {a4}, {x}, ymmword ptr [{kb} + ", $off, " + 128]\n",
            "vfmadd231ps {a5}, {x}, ymmword ptr [{kb} + ", $off, " + 160]\n",
            "vfmadd231ps {a6}, {x}, ymmword ptr [{kb} + ", $off, " + 192]\n",
            "vfmadd231ps {a7}, {x}, ymmword ptr [{kb} + ", $off, " + 224]\n",
        )
    };
    (muladd, $off:expr) => {
        concat!(
            "vmulps {t}, {x}, ymmword ptr [{kb} + ", $off, "]\n",
            "vaddps {a0}, {a0}, {t}\n",
            "vmulps {t}, {x}, ymmword ptr [{kb} + ", $off, " + 32]\n",
            "vaddps {a1}, {a1}, {t}\n",
            "vmulps {t}, {x}, ymmword ptr [{kb} + ", $off, " + 64]\n",
            "vaddps {a2}, {a2}, {t}\n",
            "vmulps {t}, {x}, ymmword ptr [{kb} + ", $off, " + 96]\n",
            "vaddps {a3}, {a3}, {t}\n",
            "vmulps {t}, {x}, ymmword ptr [{kb} + ", $off, " + 128]\n",
            "vaddps {a4}, {a4}, {t}\n",
            "vmulps {t}, {x}, ymmword ptr [{kb} + ", $off, " + 160]\n",
            "vaddps {a5}, {a5}, {t}\n",
            "vmulps {t}, {x}, ymmword ptr [{kb} + ", $off, " + 192]\n",
            "vaddps {a6}, {a6}, {t}\n",
            "vmulps {t}, {x}, ymmword ptr [{kb} + ", $off, " + 224]\n",
            "vaddps {a7}, {a7}, {t}\n",
        )
    };
}

/// Loads `{x}` from `[$addr]`: whole (`fma`) or the lanes of `{mask}` (`muladd`, the tail).
#[cfg(target_arch = "x86_64")]
macro_rules! sg_load {
    (fma, $addr:expr) => {
        concat!("vmovups {x}, ymmword ptr [", $addr, "]\n")
    };
    (muladd, $addr:expr) => {
        concat!("vmaskmovps {x}, {mask}, ymmword ptr [", $addr, "]\n")
    };
}

/// Row of three taps number `$t` (weights at `768 * $t` bytes): the even element at `$e$ev`,
/// the odd one at `$e + $od`, the next even one 4 bytes after the first.
#[cfg(target_arch = "x86_64")]
macro_rules! sg_row {
    ($how:ident, $e:literal, $ev:literal, $od:literal, $t:literal) => {
        concat!(
            sg_load!($how, concat!($e, $ev)),
            sg_taps8!($how, concat!("768*", $t)),
            sg_load!($how, concat!($e, " + ", $od)),
            sg_taps8!($how, concat!("768*", $t, " + 256")),
            sg_load!($how, concat!($e, $ev, " + 4")),
            sg_taps8!($how, concat!("768*", $t, " + 512")),
        )
    };
}

/// Every row of three, channel by channel (`{e0}`, `{e1}`, `{e2}`), kernel row by kernel row
/// (`{rb}` bytes apart in the split input; `{rh}`, `{rbh}`, `{rb2h}` the odd half's start plus
/// zero, one and two of them).
#[cfg(target_arch = "x86_64")]
macro_rules! sg_rows {
    ($how:ident, 3) => {
        concat!(
            sg_row!($how, "{e0}", "", "{rh}", "0"),
            sg_row!($how, "{e0}", " + {rb}", "{rbh}", "1"),
            sg_row!($how, "{e0}", " + {rb}*2", "{rb2h}", "2"),
            sg_row!($how, "{e1}", "", "{rh}", "3"),
            sg_row!($how, "{e1}", " + {rb}", "{rbh}", "4"),
            sg_row!($how, "{e1}", " + {rb}*2", "{rb2h}", "5"),
            sg_row!($how, "{e2}", "", "{rh}", "6"),
            sg_row!($how, "{e2}", " + {rb}", "{rbh}", "7"),
            sg_row!($how, "{e2}", " + {rb}*2", "{rb2h}", "8"),
        )
    };
    ($how:ident, 2) => {
        concat!(
            sg_row!($how, "{e0}", "", "{rh}", "0"),
            sg_row!($how, "{e0}", " + {rb}", "{rbh}", "1"),
            sg_row!($how, "{e1}", "", "{rh}", "2"),
            sg_row!($how, "{e1}", " + {rb}", "{rbh}", "3"),
            sg_row!($how, "{e2}", "", "{rh}", "4"),
            sg_row!($how, "{e2}", " + {rb}", "{rbh}", "5"),
        )
    };
}

/// [`hard_swish_v`] on every accumulator: `acc * min(6, max(0, acc + 3)) * (1 / 6)`, the
/// operands in its order.
#[cfg(target_arch = "x86_64")]
macro_rules! sg_hs {
    (true) => {
        concat!(
            sg_hs!(@ "{a0}"), sg_hs!(@ "{a1}"), sg_hs!(@ "{a2}"), sg_hs!(@ "{a3}"),
            sg_hs!(@ "{a4}"), sg_hs!(@ "{a5}"), sg_hs!(@ "{a6}"), sg_hs!(@ "{a7}"),
        )
    };
    (false) => {
        ""
    };
    (@ $a:literal) => {
        concat!(
            "vaddps {t}, ", $a, ", {three}\n",
            "vmaxps {t}, {zero}, {t}\n",
            "vminps {t}, {six}, {t}\n",
            "vmulps ", $a, ", ", $a, ", {t}\n",
            "vmulps ", $a, ", ", $a, ", {inv6}\n",
        )
    };
}

/// The eight biases broadcast into the accumulators.
#[cfg(target_arch = "x86_64")]
macro_rules! sg_bias {
    () => {
        concat!(
            "vbroadcastss {a0}, dword ptr [{bias}]\n",
            "vbroadcastss {a1}, dword ptr [{bias} + 4]\n",
            "vbroadcastss {a2}, dword ptr [{bias} + 8]\n",
            "vbroadcastss {a3}, dword ptr [{bias} + 12]\n",
            "vbroadcastss {a4}, dword ptr [{bias} + 16]\n",
            "vbroadcastss {a5}, dword ptr [{bias} + 20]\n",
            "vbroadcastss {a6}, dword ptr [{bias} + 24]\n",
            "vbroadcastss {a7}, dword ptr [{bias} + 28]\n",
        )
    };
}

/// The eight channels' vectors stored `{po}` bytes apart from `{out}`: whole (`fma`) or the
/// lanes of `{mask}` (`muladd`).
#[cfg(target_arch = "x86_64")]
macro_rules! sg_store {
    (fma) => {
        sg_store!(@ "vmovups ymmword ptr [", "], ")
    };
    (muladd) => {
        sg_store!(@ "vmaskmovps ymmword ptr [", "], {mask}, ")
    };
    (@ $op:literal, $mid:literal) => {
        concat!(
            $op, "{out}", $mid, "{a0}\n",
            $op, "{out} + {po}", $mid, "{a1}\n",
            $op, "{out} + {po}*2", $mid, "{a2}\n",
            "lea {tmp}, [{out} + {po}*2]\n",
            $op, "{tmp} + {po}", $mid, "{a3}\n",
            $op, "{tmp} + {po}*2", $mid, "{a4}\n",
            "lea {tmp}, [{tmp} + {po}*2]\n",
            $op, "{tmp} + {po}", $mid, "{a5}\n",
            $op, "{tmp} + {po}*2", $mid, "{a6}\n",
            "lea {tmp}, [{tmp} + {po}*2]\n",
            $op, "{tmp} + {po}", $mid, "{a7}\n",
        )
    };
}

/// One assembly block of [`fast8_grid`]: `main` loops over the `{cnt}` blocks of eight points
/// with fused multiply-adds; `tail` does the last block under `{mask}` with a multiply and an
/// add per tap.
#[cfg(target_arch = "x86_64")]
macro_rules! sg_asm {
    (main, $nky:tt, $hs:tt, $g:expr) => {{
        let g: &mut SgArgs = $g;
        std::arch::asm!(
            "2:",
            sg_bias!(),
            sg_rows!(fma, $nky),
            sg_hs!($hs),
            sg_store!(fma),
            "add {e0}, 32",
            "add {e1}, 32",
            "add {e2}, 32",
            "add {out}, 32",
            "dec {cnt}",
            "jnz 2b",
            "/* {rb2h} {three} {zero} {six} {inv6} {t} */",
            e0 = inout(reg) g.e[0],
            e1 = inout(reg) g.e[1],
            e2 = inout(reg) g.e[2],
            out = inout(reg) g.out,
            cnt = inout(reg) g.cnt => _,
            rb = in(reg) g.rb,
            rh = in(reg) g.rh,
            rbh = in(reg) g.rh + g.rb,
            rb2h = in(reg) g.rh + 2 * g.rb,
            po = in(reg) g.po,
            kb = in(reg) g.kb,
            bias = in(reg) g.bias,
            tmp = out(reg) _,
            three = in(ymm_reg) _mm256_set1_ps(3.0),
            zero = in(ymm_reg) _mm256_setzero_ps(),
            six = in(ymm_reg) _mm256_set1_ps(6.0),
            inv6 = in(ymm_reg) _mm256_set1_ps(1.0 / 6.0),
            x = out(ymm_reg) _,
            t = out(ymm_reg) _,
            a0 = out(ymm_reg) _,
            a1 = out(ymm_reg) _,
            a2 = out(ymm_reg) _,
            a3 = out(ymm_reg) _,
            a4 = out(ymm_reg) _,
            a5 = out(ymm_reg) _,
            a6 = out(ymm_reg) _,
            a7 = out(ymm_reg) _,
            options(nostack),
        );
    }};
    (tail, $nky:tt, $hs:tt, $g:expr, $mask:expr) => {{
        let g: &mut SgArgs = $g;
        std::arch::asm!(
            sg_bias!(),
            sg_rows!(muladd, $nky),
            sg_hs!($hs),
            sg_store!(muladd),
            "/* {rb2h} {three} {zero} {six} {inv6} {t} */",
            e0 = in(reg) g.e[0],
            e1 = in(reg) g.e[1],
            e2 = in(reg) g.e[2],
            out = in(reg) g.out,
            rb = in(reg) g.rb,
            rh = in(reg) g.rh,
            rbh = in(reg) g.rh + g.rb,
            rb2h = in(reg) g.rh + 2 * g.rb,
            po = in(reg) g.po,
            kb = in(reg) g.kb,
            bias = in(reg) g.bias,
            tmp = out(reg) _,
            mask = in(ymm_reg) $mask,
            three = in(ymm_reg) _mm256_set1_ps(3.0),
            zero = in(ymm_reg) _mm256_setzero_ps(),
            six = in(ymm_reg) _mm256_set1_ps(6.0),
            inv6 = in(ymm_reg) _mm256_set1_ps(1.0 / 6.0),
            x = out(ymm_reg) _,
            t = out(ymm_reg) _,
            a0 = out(ymm_reg) _,
            a1 = out(ymm_reg) _,
            a2 = out(ymm_reg) _,
            a3 = out(ymm_reg) _,
            a4 = out(ymm_reg) _,
            a5 = out(ymm_reg) _,
            a6 = out(ymm_reg) _,
            a7 = out(ymm_reg) _,
            options(nostack),
        );
    }};
}

/// What [`fast8_grid`]'s assembly reads: per input channel the split input at the run's point
/// (even half), the steps in bytes, the output, the weights and biases.
#[cfg(target_arch = "x86_64")]
struct SgArgs {
    e: [*const f32; 3],
    out: *mut f32,
    cnt: usize,
    rb: isize,
    rh: isize,
    po: usize,
    kb: *const f32,
    bias: *const f32,
}

/// [`fast8_rows`] in assembly for a zone whose rows of three come from three input channels
/// and `NKY` kernel rows `step` apart (see [`FastSpatialConv::zone_grid`]): the same loads,
/// operations and operand order per point and channel (bias, then each row's even, odd and
/// next even tap fused while 8 points fit before `fma_end`, then the masked tail with a
/// multiply and an add per tap, then the hard swish when `HS`), with every address a register
/// plus a scaled register so the loop has no address arithmetic but four pointer steps.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fast8_grid<const NKY: usize, const HS: bool>(
    rows: *const isize,
    step: isize,
    (base, half, kb, b, out, po, end, len): (*const f32, usize, *const f32, *const f32, *mut f32, usize, usize, usize),
) {
    use std::arch::x86_64::*;
    unsafe {
        let mut g = SgArgs {
            e: [base.offset(*rows), base.offset(*rows.add(NKY)), base.offset(*rows.add(2 * NKY))],
            out,
            cnt: end / 8,
            rb: 4 * step,
            rh: 4 * half as isize,
            po: 4 * po,
            kb,
            bias: b,
        };
        if g.cnt > 0 {
            match (NKY, HS) {
                (3, false) => sg_asm!(main, 3, false, &mut g),
                (3, true) => sg_asm!(main, 3, true, &mut g),
                (2, false) => sg_asm!(main, 2, false, &mut g),
                _ => sg_asm!(main, 2, true, &mut g),
            }
        }
        let i = end / 8 * 8;
        if i < len {
            let mask = _mm256_cmpgt_epi32(_mm256_set1_epi32((len - i) as i32), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
            let mask = _mm256_castsi256_ps(mask);
            match (NKY, HS) {
                (3, false) => sg_asm!(tail, 3, false, &mut g, mask),
                (3, true) => sg_asm!(tail, 3, true, &mut g, mask),
                (2, false) => sg_asm!(tail, 2, false, &mut g, mask),
                _ => sg_asm!(tail, 2, true, &mut g, mask),
            }
        }
    }
}

impl Op for FastSpatialConv {
    fn name(&self) -> StaticName {
        "FastSpatialConv".into()
    }

    op_as_typed_op!();
}

impl EvalOp for FastSpatialConv {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let kv = inputs[1].try_as_plain_ram()?;
        let bv = inputs[2].try_as_plain_ram()?;
        let (k, b) = (kv.as_slice::<f32>()?, bv.as_slice::<f32>()?);
        // A borrowed model input (contiguous by construction) is read where it lies.
        if let Some(borrowed) = inputs[0].storage_as::<BorrowedInput>() {
            ensure!(inputs[0].datum_type() == f32::datum_type(), "FastSpatialConv input is not f32");
            return Ok(tvec!(borrowed.read(|x| self.compute(x, k, b))?.into_tvalue()));
        }
        let contiguous = |t: &Tensor| t.strides() == &*Tensor::natural_strides(t.shape()) && t.len() == t.shape().iter().product::<usize>();
        let input_owned;
        let input: &Tensor = if contiguous(&inputs[0]) {
            &inputs[0]
        } else {
            input_owned = inputs[0].to_plain_array_view::<f32>()?.as_standard_layout().into_owned().into_tensor();
            &input_owned
        };
        let xv = input.try_as_plain_ram()?;
        Ok(tvec!(self.compute(xv.as_slice::<f32>()?, k, b)?.into_tvalue()))
    }
}

impl FastSpatialConv {
    /// The swap is x86-only (AVX2 and FMA) and arm64-only (NEON).
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    fn compute(&self, _x: &[f32], _k: &[f32], _b: &[f32]) -> TractResult<Tensor> {
        bail!("FastSpatialConv is only swapped in on x86")
    }

    /// The convolution of `x` (the contiguous input), kernel `k` and bias `b`.
    #[cfg(target_arch = "x86_64")]
    fn compute(&self, x: &[f32], k: &[f32], b: &[f32]) -> TractResult<Tensor> {
        let in_len = self.ic * self.plane_i;
        ensure!(x.len() == in_len && k.len() == self.oc * self.ic * self.kvol && b.len() == self.oc, "FastSpatialConv input sizes changed");
        // SAFETY: f32 has no invalid bit patterns; every output point is written by one run
        // (checked when the op was built), every split element below.
        let mut out = unsafe { Tensor::uninitialized::<f32>(&self.output)? };
        let mut split_t = unsafe { Tensor::uninitialized::<f32>(&[2 * self.half])? };
        {
            let mut sv = split_t.try_as_plain_ram_mut()?;
            let split = sv.as_slice_mut::<f32>()?;
            let (even, odd) = split.split_at_mut(self.half);
            let n16 = in_len / 16;
            #[cfg(target_arch = "x86_64")]
            // SAFETY: the swap checked AVX2; n16 * 16 elements in, n16 * 8 out of each half.
            unsafe {
                deinterleave_avx2(x.as_ptr(), even.as_mut_ptr(), odd.as_mut_ptr(), n16)
            };
            for j in n16 * 16..in_len {
                if j % 2 == 0 { even[j / 2] = x[j] } else { odd[j / 2] = x[j] }
            }
            // The odd half is one shorter when the input length is odd; pad it so nothing in
            // the split buffer is left unwritten.
            if in_len % 2 == 1 {
                odd[self.half - 1] = 0.0;
            }
        }
        // The swap takes only output channel counts that are multiples of eight.
        ensure!(self.oc % 8 == 0, "FastSpatialConv needs whole groups of eight output channels");
        {
            let sv = split_t.try_as_plain_ram()?;
            let split = sv.as_slice::<f32>()?;
            let mut ov = out.try_as_plain_ram_mut()?;
            let o = ov.as_slice_mut::<f32>()?;
            // The weight tables, built at swap time from the constant kernel (or here if not).
            let built;
            let (kb, kc, starts): (&[f32], &[f32], &[(usize, usize)]) = if self.kb.is_empty() {
                built = self.tables(k);
                (&built.0, &built.1, &built.2)
            } else {
                // SAFETY: u32 and f32 have the same size and alignment; these are f32 bits.
                unsafe {
                    (
                        std::slice::from_raw_parts(self.kb.as_ptr() as *const f32, self.kb.len()),
                        std::slice::from_raw_parts(self.kc.as_ptr() as *const f32, self.kc.len()),
                        &self.starts,
                    )
                }
            };
            for g0 in (0..self.oc).step_by(8) {
                let bias = &b[g0..g0 + 8];
                let group_out = o[g0 * self.plane_o..(g0 + 8) * self.plane_o].as_mut_ptr();
                for r in &self.runs {
                    let n = self.zone_off[r.zone].len();
                    let (sb, sc) = starts[r.zone];
                    if r.fast {
                        // SAFETY: the swap checked AVX2 and FMA; the reads of this run stay in
                        // the input (checked at build), so in the split halves, its weights are
                        // this zone's and group's n taps of kb, and its writes are this group's
                        // points of the run.
                        unsafe { self.run_fast8(r, split.as_ptr(), kb.as_ptr().add(sb + g0 * n * 8), bias, group_out) };
                    } else {
                        // SAFETY: as above, reading x itself and n taps of kc.
                        unsafe { self.run_chan8(r, x, &kc[sc + g0 * n..sc + (g0 + 8) * n], bias, group_out) };
                    }
                }
            }
            drop(ov);
            Ok(out)
        }
    }
}


impl FastSpatialConv {
    /// One run for a group of four output channels, exactly as tract computes it, with the four
    /// channels as the lanes of one vector: per point and tap a fused multiply-add (first
    /// `fma_end` points) or a separate multiply then add.
    #[cfg(target_arch = "aarch64")]
    fn run_exact_neon(&self, r: &SpatialRun, x: &[f32], by_tap: &[f32], b: &[f32], out: &mut [f32]) {
        use std::arch::aarch64::*;
        let off = &self.zone_off[r.zone];
        for i in 0..r.len {
            let base = r.center + i as isize * r.in_stride;
            let fused = i < r.fma_end;
            // SAFETY: by_tap holds 4 weights per tap; every input read was checked inside the
            // input when the op was built; b has four values.
            let sum = unsafe {
                let mut sum = vld1q_f32(b.as_ptr());
                for (t, &o) in off.iter().enumerate() {
                    let v = vdupq_n_f32(*x.get_unchecked((base + o) as usize));
                    let k = vld1q_f32(by_tap.as_ptr().add(4 * t));
                    sum = if fused { vfmaq_f32(sum, v, k) } else { vaddq_f32(sum, vmulq_f32(k, v)) };
                }
                sum
            };
            let mut lanes = [0f32; 4];
            // SAFETY: lanes holds four values.
            unsafe { vst1q_f32(lanes.as_mut_ptr(), sum) };
            let p = (r.out + i as isize * r.out_stride) as usize;
            for (g, v) in lanes.iter().enumerate() {
                out[g * self.plane_o + p] = *v;
            }
        }
    }

    /// The arm64 convolution of `x` (the contiguous input), kernel `k` and bias `b`: the taps
    /// arranged per group of four output channels are kept between calls (see [`TapCache`]).
    #[cfg(target_arch = "aarch64")]
    fn compute(&self, x: &[f32], k: &[f32], b: &[f32]) -> TractResult<Tensor> {
        let in_len = self.ic * self.plane_i;
        ensure!(x.len() == in_len && k.len() == self.oc * self.ic * self.kvol && b.len() == self.oc, "FastSpatialConv input sizes changed");
        if !self.amx_starts.is_empty() {
            return self.compute_amx(x, b);
        }
        ensure!(self.oc % 4 == 0, "FastSpatialConv needs whole groups of four output channels");
        // SAFETY: f32 has no invalid bit patterns; every output point is written by one run
        // (checked when the op was built), every split element below.
        let mut out = unsafe { Tensor::uninitialized::<f32>(&self.output)? };
        let mut split_t = unsafe { Tensor::uninitialized::<f32>(&[2 * self.half])? };
        {
            let mut sv = split_t.try_as_plain_ram_mut()?;
            let split = sv.as_slice_mut::<f32>()?;
            let (even, odd) = split.split_at_mut(self.half);
            let n8 = in_len / 8;
            // SAFETY: n8 * 8 elements in, n8 * 4 out of each half.
            unsafe { deinterleave_neon(x.as_ptr(), even.as_mut_ptr(), odd.as_mut_ptr(), n8) };
            for j in n8 * 8..in_len {
                if j % 2 == 0 { even[j / 2] = x[j] } else { odd[j / 2] = x[j] }
            }
            // The odd half is one shorter when the input length is odd; pad it so nothing in
            // the split buffer is left unwritten.
            if in_len % 2 == 1 {
                odd[self.half - 1] = 0.0;
            }
        }
        {
            let sv = split_t.try_as_plain_ram()?;
            let split = sv.as_slice::<f32>()?;
            let mut ov = out.try_as_plain_ram_mut()?;
            let o = ov.as_slice_mut::<f32>()?;
            // The weights are a constant of the model: arrange them once, on the first frame,
            // and reuse them if the same weights arrive again.
            let mut cache = self.cache.0.lock().unwrap();
            if cache.as_ref().is_none_or(|(src, _)| src[..] != *k) {
                let mut groups = Vec::new();
                for g0 in (0..self.oc).step_by(4) {
                    let mut taps: Vec<Vec<f32>> = Vec::with_capacity(self.zone_kix.len());
                    for kix in &self.zone_kix {
                        let mut t = Vec::with_capacity(4 * self.ic * kix.len());
                        for g in g0..g0 + 4 {
                            for c in 0..self.ic {
                                let kb = (g * self.ic + c) * self.kvol;
                                t.extend(kix.iter().map(|&ix| k[kb + ix]));
                            }
                        }
                        taps.push(t);
                    }
                    let by_tap: Vec<Vec<f32>> = taps
                        .iter()
                        .map(|t| {
                            let n = t.len() / 4;
                            (0..n).flat_map(|i| (0..4).map(move |g| t[g * n + i])).collect()
                        })
                        .collect();
                    groups.push((taps, by_tap));
                }
                *cache = Some((k.to_vec(), groups));
            }
            let groups = &cache.as_ref().unwrap().1;
            for (g0, (taps, by_tap)) in (0..self.oc).step_by(4).zip(groups) {
                let bias = &b[g0..g0 + 4];
                let group_out = &mut o[g0 * self.plane_o..(g0 + 4) * self.plane_o];
                for r in &self.runs {
                    if r.fast {
                        // SAFETY: the reads of this run stay in the input (checked at build), so
                        // in the split halves, and its writes are this group's points of the run.
                        unsafe { self.run_fast_neon(r, split.as_ptr(), &taps[r.zone], &by_tap[r.zone], bias, group_out.as_mut_ptr()) };
                        continue;
                    }
                    self.run_exact_neon(r, x, &by_tap[r.zone], bias, group_out);
                }
            }
        }
        Ok(out)
    }
}


impl FastSpatialConv {
    /// The arm64 form of `run_fast`: the first `fma_end` points as tract's NEON `conv_w4` does
    /// them, a fused multiply-add chain from the bias tap by tap (16 then 4 points a pass), and
    /// the rest of the run as its scalar loop, `sum + k * x` per tap, four lanes at a time.
    /// `by_tap` holds the four channels' weights side by side, `by_tap[4 * t + g]`.
    #[cfg(target_arch = "aarch64")]
    unsafe fn run_fast_neon(&self, r: &SpatialRun, split: *const f32, taps: &[f32], by_tap: &[f32], b: &[f32], out: *mut f32) {
        use std::arch::aarch64::*;
        unsafe {
            let off = &self.zone_split[r.zone];
            let n = off.len();
            let base = split.offset(r.center >> 1);
            let out = out.offset(r.out);
            let po = self.plane_o;
            let kt = by_tap.as_ptr();
            let bias = [vdupq_n_f32(b[0]), vdupq_n_f32(b[1]), vdupq_n_f32(b[2]), vdupq_n_f32(b[3])];
            let mut i = 0usize;
            while i + 16 <= r.fma_end {
                let mut acc = [bias; 4];
                for t in 0..n {
                    let p = base.offset(*off.get_unchecked(t) + i as isize);
                    let k = vld1q_f32(kt.add(4 * t));
                    for (v, row) in acc.iter_mut().enumerate() {
                        let x = vld1q_f32(p.add(4 * v));
                        row[0] = vfmaq_laneq_f32::<0>(row[0], x, k);
                        row[1] = vfmaq_laneq_f32::<1>(row[1], x, k);
                        row[2] = vfmaq_laneq_f32::<2>(row[2], x, k);
                        row[3] = vfmaq_laneq_f32::<3>(row[3], x, k);
                    }
                }
                for (v, row) in acc.iter().enumerate() {
                    for (g, a) in row.iter().enumerate() {
                        vst1q_f32(out.add(g * po + i + 4 * v), *a);
                    }
                }
                i += 16;
            }
            while i + 4 <= r.fma_end {
                let mut row = bias;
                for t in 0..n {
                    let x = vld1q_f32(base.offset(*off.get_unchecked(t) + i as isize));
                    let k = vld1q_f32(kt.add(4 * t));
                    row[0] = vfmaq_laneq_f32::<0>(row[0], x, k);
                    row[1] = vfmaq_laneq_f32::<1>(row[1], x, k);
                    row[2] = vfmaq_laneq_f32::<2>(row[2], x, k);
                    row[3] = vfmaq_laneq_f32::<3>(row[3], x, k);
                }
                for (g, a) in row.iter().enumerate() {
                    vst1q_f32(out.add(g * po + i), *a);
                }
                i += 4;
            }
            while i < r.len {
                let rem = (r.len - i).min(4);
                let mut row = bias;
                for t in 0..n {
                    let p = base.offset(*off.get_unchecked(t) + i as isize);
                    // Lanes past `rem` are never stored; read them too when they stay inside the
                    // split buffer, so the common case is one load.
                    let x = if (p.offset_from(split) as usize) + 4 <= 2 * self.half {
                        vld1q_f32(p)
                    } else {
                        let mut lanes = [0f32; 4];
                        for (l, v) in lanes.iter_mut().enumerate().take(rem) {
                            *v = *p.add(l);
                        }
                        vld1q_f32(lanes.as_ptr())
                    };
                    for (g, a) in row.iter_mut().enumerate() {
                        *a = vaddq_f32(*a, vmulq_f32(vdupq_n_f32(*taps.get_unchecked(g * n + t)), x));
                    }
                }
                for (g, a) in row.iter().enumerate() {
                    let mut lanes = [0f32; 4];
                    vst1q_f32(lanes.as_mut_ptr(), *a);
                    for (l, v) in lanes.iter().enumerate().take(rem) {
                        *out.add(g * po + i + l) = *v;
                    }
                }
                i += rem;
            }
        }
    }
}

/// Lets every [`FastSpatialConv`] run on AMX where tract itself runs a matmul of the model there
/// (see [`FastSpatialConv::compute_amx`]). Returns how many can.
#[cfg(target_arch = "aarch64")]
fn use_amx_in_fast_spatial(model: &mut TypedModel) -> Result<usize> {
    if !tract_uses_amx(model) {
        return Ok(0);
    }
    let mut swapped = 0;
    for id in 0..model.nodes.len() {
        let Some(op) = model.nodes[id].op_as::<FastSpatialConv>() else { continue };
        let konst = |slot: usize| -> Option<Vec<f32>> {
            let t = model.outlet_fact(*model.nodes[id].inputs.get(slot)?).ok()?.konst.clone()?;
            Some(t.try_as_plain_ram().ok()?.as_slice::<f32>().ok()?.to_vec())
        };
        let (Some(k), Some(b)) = (konst(1), konst(2)) else { continue };
        if let Some(op) = op.clone().with_amx(&k, &b) {
            model.nodes[id].op = Box::new(op);
            swapped += 1;
        }
    }
    Ok(swapped)
}

#[cfg(target_arch = "aarch64")]
impl FastSpatialConv {
    /// Lays out the weights for [`FastSpatialConv::compute_amx`], when its tiles fit this
    /// convolution: whole blocks of 16 channels, and per run either no fused point or at least 16
    /// next to each other in the split input. No bias may be -0.0, as a tile starts from
    /// `0.0 + bias`.
    fn with_amx(mut self, k: &[f32], b: &[f32]) -> Option<Self> {
        let runs_fit = self.runs.iter().all(|r| r.fma_end == 0 || (r.fast && r.fma_end >= 16));
        if !runs_fit
            || !self.oc.is_multiple_of(16)
            || self.hard_swish
            || k.len() != self.oc * self.ic * self.kvol
            || b.len() != self.oc
            || b.iter().any(|b| b.to_bits() == (-0.0f32).to_bits())
        {
            return None;
        }
        self.amx_weights.clear();
        self.amx_starts.clear();
        for kix in &self.zone_kix {
            self.amx_starts.push(self.amx_weights.len());
            for c0 in (0..self.oc).step_by(16) {
                for c in 0..self.ic {
                    for &ix in kix {
                        self.amx_weights.extend((c0..c0 + 16).map(|g| k[(g * self.ic + c) * self.kvol + ix].to_bits()));
                    }
                }
            }
        }
        Some(self)
    }

    /// `compute` with the fused points of each run on AMX, in tiles of up to 64 points by 16
    /// output channels: from the bias, one fused multiply-add per tap in tract's order. The other
    /// points take tract's separate multiply and add, 16 channels at a time.
    fn compute_amx(&self, x: &[f32], b: &[f32]) -> TractResult<Tensor> {
        let in_len = self.ic * self.plane_i;
        ensure!(x.len() == in_len && b.len() == self.oc && self.oc.is_multiple_of(16), "FastSpatialConv input sizes changed");
        assert!(self.output.iter().product::<usize>() == self.oc * self.plane_o && self.amx_starts.len() == self.zone_off.len());
        // SAFETY: f32 has no invalid bit patterns; every output point is written by one run
        // (checked when the op was built), every split element just below.
        let mut out = unsafe { Tensor::uninitialized::<f32>(&self.output)? };
        // Three values of padding let the last points of a run be loaded as one vector.
        let mut split_t = unsafe { Tensor::uninitialized::<f32>(&[2 * self.half + 3])? };
        {
            let mut sv = split_t.try_as_plain_ram_mut()?;
            let split = sv.as_slice_mut::<f32>()?;
            split[2 * self.half - 1..].fill(0.0);
            let (even, odd) = split.split_at_mut(self.half);
            let n8 = in_len / 8;
            // SAFETY: n8 * 8 elements in, n8 * 4 out of each half.
            unsafe { deinterleave_neon(x.as_ptr(), even.as_mut_ptr(), odd.as_mut_ptr(), n8) };
            for j in n8 * 8..in_len {
                if j % 2 == 0 { even[j / 2] = x[j] } else { odd[j / 2] = x[j] }
            }
        }
        {
            let sv = split_t.try_as_plain_ram()?;
            let split = sv.as_slice::<f32>()?;
            let mut ov = out.try_as_plain_ram_mut()?;
            let o = ov.as_slice_mut::<f32>()?.as_mut_ptr();
            // SAFETY: with_amx made the weights only where tract runs AMX itself. The reads of
            // every run stay in the input and its writes in the output (checked at build), so
            // those of the fast runs in the split halves. Nothing between set and clr returns
            // or unwinds.
            unsafe {
                amx::set();
                for c0 in (0..self.oc).step_by(16) {
                    let (bias, o) = (b.as_ptr().add(c0), o.add(c0 * self.plane_o));
                    // Y7 holds the biases throughout.
                    amx::op::<{ amx::LDY }>(bias as u64 | 7 << 56);
                    for r in &self.runs {
                        let taps = self.zone_off[r.zone].len();
                        let w = self.amx_weights.as_ptr().cast::<f32>().add(self.amx_starts[r.zone] + c0 * taps);
                        let o = o.offset(r.out);
                        if !r.fast {
                            for i in 0..r.len as isize {
                                let from = x.as_ptr().offset(r.center + i * r.in_stride);
                                self.points16::<1>(from, &self.zone_off[r.zone], w, bias, o.offset(i * r.out_stride));
                            }
                            continue;
                        }
                        let (from, off) = (split.as_ptr().offset(r.center >> 1), &self.zone_split[r.zone]);
                        let mut i = 0;
                        while i < r.fma_end {
                            // Blocks of 16 points; the last one ends at the last fused point, over
                            // points the one before it may have written, with the same values.
                            let at: [usize; 4] = std::array::from_fn(|v| (i + 16 * v).min(r.fma_end - 16));
                            let tiles = (r.fma_end - i).div_ceil(16).min(4);
                            self.tile16(from, off, w, at, tiles, o);
                            i += 64;
                        }
                        let mut i = r.fma_end;
                        while i < r.len {
                            let (from, o) = (from.add(i), o.add(i));
                            i += match r.len - i {
                                1 => self.points16::<1>(from, off, w, bias, o),
                                2 => self.points16::<2>(from, off, w, bias, o),
                                3 => self.points16::<3>(from, off, w, bias, o),
                                _ => self.points16::<4>(from, off, w, bias, o),
                            };
                        }
                    }
                }
                amx::clr();
            }
        }
        Ok(out)
    }

    /// 16 output channels of the 16 points from each of `at[..tiles]`, the biases in Y7. All four
    /// places are read, so those past `tiles` must be readable too.
    #[inline(always)]
    unsafe fn tile16(&self, from: *const f32, off: &[isize], w: *const f32, at: [usize; 4], tiles: usize, out: *mut f32) {
        unsafe {
            for v in 0..4u64 {
                amx::op::<{ amx::FMA32 }>(amx::SKIP_X | amx::SKIP_Z | (v << 20) | (7 * 64));
            }
            // Added to a tap's address: the block's place and its X register.
            let place: [u64; 4] = std::array::from_fn(|v| (4 * at[v]) as u64 | (v as u64) << 56);
            // Operands kept in registers, where the compiler would build them again for every tap.
            let fmas: [u64; 4] = std::hint::black_box(std::array::from_fn(|v| (v as u64) << 20 | (v as u64) << 16));
            let mut w = w as u64;
            for &o in off {
                amx::op::<{ amx::LDY }>(w);
                w += 64;
                let p = from.offset(o) as u64;
                for place in place {
                    amx::op::<{ amx::LDX }>(p + place);
                }
                for f in fmas {
                    amx::fma32(f);
                }
            }
            for (v, at) in at.iter().enumerate().take(tiles) {
                store_tile(out.add(*at), self.plane_o, v, 16, false);
            }
        }
    }

    /// 16 output channels of the `P` points (at most 4) from `from`, each tap a separate multiply
    /// then add. More than one point reads four values per tap. Returns `P`.
    #[inline(always)]
    unsafe fn points16<const P: usize>(&self, from: *const f32, off: &[isize], w: *const f32, bias: *const f32, out: *mut f32) -> usize {
        use std::arch::aarch64::*;
        unsafe {
            let four = |p: *const f32| [vld1q_f32(p), vld1q_f32(p.add(4)), vld1q_f32(p.add(8)), vld1q_f32(p.add(12))];
            let mut acc = [four(bias); P];
            for (t, &o) in off.iter().enumerate() {
                let k = four(w.add(16 * t));
                let x = if P == 1 { vld1q_dup_f32(from.offset(o)) } else { vld1q_f32(from.offset(o)) };
                for (p, acc) in acc.iter_mut().enumerate() {
                    for (a, k) in acc.iter_mut().zip(k) {
                        let product = match p {
                            0 => vmulq_laneq_f32::<0>(k, x),
                            1 => vmulq_laneq_f32::<1>(k, x),
                            2 => vmulq_laneq_f32::<2>(k, x),
                            _ => vmulq_laneq_f32::<3>(k, x),
                        };
                        *a = vaddq_f32(*a, product);
                    }
                }
            }
            for (p, acc) in acc.iter().enumerate() {
                let mut to = out.add(p);
                for a in acc {
                    vst1q_lane_f32::<0>(to, *a);
                    vst1q_lane_f32::<1>(to.add(self.plane_o), *a);
                    vst1q_lane_f32::<2>(to.add(2 * self.plane_o), *a);
                    vst1q_lane_f32::<3>(to.add(3 * self.plane_o), *a);
                    to = to.wrapping_add(4 * self.plane_o);
                }
            }
        }
        P
    }
}

/// Splits `8 * n8` values into the even ones and the odd ones, 16 and then 4 of each per step.
#[cfg(target_arch = "aarch64")]
unsafe fn deinterleave_neon(src: *const f32, even: *mut f32, odd: *mut f32, n8: usize) {
    use std::arch::aarch64::*;
    unsafe {
        for j in 0..n8 / 4 {
            let v: [float32x4x2_t; 4] = std::array::from_fn(|i| vld2q_f32(src.add(32 * j + 8 * i)));
            let (e, o) = (even.add(16 * j), odd.add(16 * j));
            for (i, v) in v.iter().enumerate() {
                vst1q_f32(e.add(4 * i), v.0);
            }
            for (i, v) in v.iter().enumerate() {
                vst1q_f32(o.add(4 * i), v.1);
            }
        }
        for j in n8 / 4 * 4..n8 {
            let v = vld2q_f32(src.add(8 * j));
            vst1q_f32(even.add(4 * j), v.0);
            vst1q_f32(odd.add(4 * j), v.1);
        }
    }
}

impl TypedOp for FastSpatialConv {
    fn output_facts(&self, _inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        Ok(tvec!(f32::fact(&self.output)))
    }

    as_op!();
}

/// The tract kernels whose arithmetic [`FastPointwise`] reproduces: each clears its accumulators
/// to +0.0, adds `a * b` for k = 0, 1, .. with one fused multiply-add per step, then applies the
/// fused ops in order as `op(value, acc)` (`vaddps acc, value, acc`, `vmaxps acc, value, acc`) and
/// `acc + c` for a fused add of a matrix.
const POINTWISE_KERNELS: [&str; 4] = ["fma_mmm_f32_8x8", "fma_mmm_f32_16x6", "fma_mmm_f32_24x4", "fma_mmm_f32_40x2"];

/// Swaps tract's f32 matmuls of the 1x1 convolutions (`OptMatMulPack` of the activation, then
/// `OptMatMul` against packed constant weights) for [`FastPointwise`], which reads the activation
/// unpacked. Only where tract picked one of [`POINTWISE_KERNELS`], whose sums it repeats to the
/// bit, and only for the shapes and fused ops checked below. Returns how many it swapped.
fn swap_in_fast_pointwise(model: &mut TypedModel) -> Result<usize> {
    #[cfg(target_arch = "x86_64")]
    let host_ok = std::arch::is_x86_feature_detected!("avx") && std::arch::is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let host_ok = false;
    if !host_ok {
        return Ok(0);
    }
    use tract_onnx::tract_core::ops::matmul::optimized::{MatMulOperand, OptMatMul, ProtoFusedSpec};
    use tract_onnx::tract_core::tract_linalg::mmm::OutputStoreSpec;
    use tract_onnx::tract_core::tract_linalg::BinOp;
    let f32_dt = f32::datum_type();
    let mut swapped = 0;
    for id in 0..model.nodes.len() {
        let Some(op) = model.nodes[id].op_as::<OptMatMul>() else { continue };
        if op.mmm.len() != 1 || !POINTWISE_KERNELS.contains(&op.mmm[0].name()) || !op.trivial_path || op.c_fact.datum_type != f32_dt {
            continue;
        }
        let (Some(c_shape), Some(cm), Some(cn)) = (op.c_fact.shape.as_concrete(), op.c_m_axis, op.c_n_axis) else { continue };
        // Output (m, n) at n * m_len + m: the n axis before the m axis, every other axis 1.
        if cn >= cm || c_shape.iter().enumerate().any(|(i, &d)| i != cm && i != cn && d != 1) {
            continue;
        }
        let (m, n) = (c_shape[cm], c_shape[cn]);
        let ops = &op.micro_ops;
        if ops.len() < 2 || m == 0 || n == 0 {
            continue;
        }
        let ProtoFusedSpec::AddMatMul { geo, a: MatMulOperand::Input(act), b: MatMulOperand::Const(w), .. } = &ops[0] else { continue };
        let Some(k) = geo.k.as_i64().map(|k| k as usize) else { continue };
        if k == 0 || w.k() != k || w.mn() != n {
            continue;
        }
        let ProtoFusedSpec::Store(oss) = &ops[ops.len() - 1] else { continue };
        if oss.len() != 1 || !matches!(oss[0], OutputStoreSpec::View { m_axis: Some(a), n_axis: Some(b), .. } if a == cm && b == cn) {
            continue;
        }
        let node = &model.nodes[id];
        let konst = |slot: usize| -> Option<Vec<f32>> {
            let fact = model.outlet_fact(*node.inputs.get(slot)?).ok()?;
            let t = fact.konst.as_ref()?;
            if t.datum_type() != f32_dt {
                return None;
            }
            Some(t.try_as_plain_ram().ok()?.as_slice::<f32>().ok()?.to_vec())
        };
        let mut epi = Vec::new();
        for o in &ops[1..ops.len() - 1] {
            let e = match o {
                // A constant that is not NaN, so `value + acc` and `acc + value` agree to the bit.
                ProtoFusedSpec::BinPerCol(v, BinOp::Add, _) => konst(*v)
                    .filter(|b| b.len() == n && !b.iter().any(|v| v.is_nan()))
                    .map(|b| PwEpi::AddPerCol(b.iter().map(|v| v.to_bits()).collect())),
                ProtoFusedSpec::BinScalar(v, BinOp::Max) => konst(*v).filter(|s| s.len() == 1).map(|s| PwEpi::Max(s[0].to_bits())),
                ProtoFusedSpec::BinScalar(v, BinOp::Min) => konst(*v).filter(|s| s.len() == 1).map(|s| PwEpi::Min(s[0].to_bits())),
                ProtoFusedSpec::AddUnicast(OutputStoreSpec::View { m_axis: Some(ma), n_axis: Some(na), .. }, v, _) => {
                    let fact = node.inputs.get(*v).and_then(|o| model.outlet_fact(*o).ok());
                    match fact.and_then(|f| (f.datum_type == f32_dt).then_some(f.shape.as_concrete()?.to_vec())) {
                        Some(s) if *ma != *na
                            && s.get(*ma) == Some(&m)
                            && s.get(*na) == Some(&n)
                            && s.iter().enumerate().all(|(i, &d)| i == *ma || i == *na || d == 1) =>
                        {
                            Some(PwEpi::AddUnicast { slot: *v, m_axis: *ma, n_axis: *na })
                        }
                        _ => None,
                    }
                }
                _ => None,
            };
            match e {
                Some(e) => epi.push(e),
                None => break,
            }
        }
        if epi.len() != ops.len() - 2 {
            continue;
        }
        // The activation's pack: its input holds K rows of the m values, natural layout.
        let pack_outlet = node.inputs[*act];
        let pack = &model.nodes[pack_outlet.node];
        if pack.op.name() != "OptMatMulPack" || pack.inputs.len() != 1 || pack.outputs[0].successors.len() != 1 {
            continue;
        }
        let info = pack.op.info()?.join(" ");
        let axis = |key: &str| info.split(key).nth(1).and_then(|s| s.split(|c: char| !c.is_ascii_digit()).next()?.parse::<usize>().ok());
        let (Some(kax), Some(mnax)) = (axis("k axis: "), axis("mn axis: ")) else { continue };
        let mut src = pack.inputs[0];
        let src_fact = model.outlet_fact(src)?;
        let Some(s) = src_fact.shape.as_concrete() else { continue };
        if src_fact.datum_type != f32_dt
            || kax >= mnax
            || s.get(kax) != Some(&k)
            || s.get(mnax) != Some(&m)
            || s.iter().enumerate().any(|(i, &d)| i != kax && i != mnax && d != 1)
        {
            continue;
        }
        // A reshape that only feeds the pack keeps the values in the same order, so read its
        // input instead: tract's reshape copies its input when the input feeds another node too.
        while model.nodes[src.node].op.name() == "IntoShape"
            && model.nodes[src.node].inputs.len() == 1
            && model.nodes[src.node].outputs[0].successors.len() == 1
        {
            let before = model.nodes[src.node].inputs[0];
            let f = model.outlet_fact(before)?;
            if f.datum_type != f32_dt || f.shape.as_concrete().map(|s| s.iter().product::<usize>()) != Some(k * m) {
                break;
            }
            src = before;
        }
        let mut weights = Vec::with_capacity(n * k);
        let mut row = vec![0.0f32; k];
        let mut ok = true;
        for j in 0..n {
            if w.extract_at_mn_f32(j, &mut row).is_err() {
                ok = false;
                break;
            }
            weights.extend(row.iter().map(|v| v.to_bits()));
        }
        if !ok {
            continue;
        }
        // A HardSwish that alone reads the result runs in the same pass, where tract runs its
        // generic f32 kernel (hosts without AVX-512).
        #[cfg(target_arch = "x86_64")]
        let generic_hardswish = !std::arch::is_x86_feature_detected!("avx512f")
            && tract_onnx::tract_core::tract_linalg::routines::Func::Hardswish.ew_f32().is_ok_and(|k| k.name() == "generic_hardswish_f32_4n");
        #[cfg(not(target_arch = "x86_64"))]
        let generic_hardswish = false;
        let mut hardswish = None;
        if generic_hardswish && node.outputs[0].successors.len() == 1 && !model.outputs.contains(&OutletId::new(id, 0)) {
            let next = &model.nodes[node.outputs[0].successors[0].node];
            let out = &next.outputs;
            if next.op.name() == "HardSwish"
                && next.inputs.len() == 1
                && out.len() == 1
                && out[0].fact.datum_type == f32_dt
                && out[0].fact.shape.as_concrete() == Some(c_shape)
            {
                hardswish = Some(next.id);
                epi.push(PwEpi::HardSwish);
            }
        }
        let act = *act;
        let fast = FastPointwise::new(c_shape.to_vec(), act, k, m, n, weights, epi);
        model.nodes[id].op = Box::new(fast);
        model.add_edge(src, InletId::new(id, act))?;
        if let Some(hs) = hardswish {
            for inlet in model.nodes[hs].outputs[0].successors.clone() {
                model.add_edge(OutletId::new(id, 0), inlet)?;
            }
            for o in model.outputs.iter_mut().filter(|o| **o == OutletId::new(hs, 0)) {
                *o = OutletId::new(id, 0);
            }
        }
        swapped += 1;
    }
    if swapped > 0 {
        // The packs now feed nothing; drop them from the graph.
        model.compact()?;
    }
    Ok(swapped)
}

/// One k row of [`pw_channels`]: broadcast the weight at `[$w]`, then one `vfmadd231ps acc, w,
/// x` per accumulator, x read at `$row` plus the accumulator's byte offset.
#[cfg(target_arch = "x86_64")]
macro_rules! pwc_row {
    ($w:expr, $row:expr, [$($a:ident $o:literal),*]) => {
        concat!(
            "vbroadcastss {wb}, dword ptr [", $w, "]\n",
            $("vfmadd231ps {", stringify!($a), "}, {wb}, ymmword ptr [", $row, " + ", $o, "]\n",)*
        )
    };
}

/// Rows 1 to 7 of an eight-row block of x from `{b}` (rows `{s}` bytes apart), weights from
/// `[$w + 4]` on.
#[cfg(target_arch = "x86_64")]
macro_rules! pwc_rows1_7 {
    ($w:literal, $accs:tt) => {
        concat!(
            pwc_row!(concat!($w, " + 4"), "{b} + {s}", $accs),
            pwc_row!(concat!($w, " + 8"), "{b} + {s}*2", $accs),
            pwc_row!(concat!($w, " + 12"), "{b} + {s3}", $accs),
            pwc_row!(concat!($w, " + 16"), "{b} + {s}*4", $accs),
            pwc_row!(concat!($w, " + 20"), "{b} + {s5}", $accs),
            pwc_row!(concat!($w, " + 24"), "{b} + {s3}*2", $accs),
            pwc_row!(concat!($w, " + 28"), "{b} + {s7}", $accs),
        )
    };
}

/// The first k step of a channel: `x * w` (`mul`, where [`FastPointwise::first_mul`] allows
/// it) or `fma(x, w, +0.0)` (`fma0`).
#[cfg(target_arch = "x86_64")]
macro_rules! pwc_first {
    (mul, $w:literal, [$($a:ident $o:literal),*]) => {
        concat!(
            "vbroadcastss {wb}, dword ptr [", $w, "]\n",
            $("vmulps {", stringify!($a), "}, {wb}, ymmword ptr [{b} + ", $o, "]\n",)*
        )
    };
    (fma0, $w:literal, [$($a:ident $o:literal),*]) => {
        concat!(
            $("vxorps {", stringify!($a), "}, {", stringify!($a), "}, {", stringify!($a), "}\n",)*
            pwc_row!($w, "{b}", [$($a $o),*]),
        )
    };
}

/// The fused ops after the k loop for a compiled pattern ([`FastPointwise::pattern`]), the bias read at
/// `[$bias]`: none; `bias + acc`; then `vmaxps(s, acc)`; or `acc + c` (`c` at `{aux}` bytes
/// from the output); or [`hardswish_avx`] (3.0 at `{aux}`, 1/6 at `{aux} + 32`).
#[cfg(target_arch = "x86_64")]
macro_rules! pwc_epi {
    (none, $bias:literal, [$($a:ident $o:literal),*]) => { "" };
    (bias, $bias:literal, [$($a:ident $o:literal),*]) => {
        concat!(
            "vbroadcastss {wb}, dword ptr [", $bias, "]\n",
            $("vaddps {", stringify!($a), "}, {wb}, {", stringify!($a), "}\n",)*
        )
    };
    (max, $bias:literal, [$($a:ident $o:literal),*]) => {
        concat!(
            pwc_epi!(bias, $bias, [$($a $o),*]),
            $("vmaxps {", stringify!($a), "}, {sm}, {", stringify!($a), "}\n",)*
        )
    };
    (maxw, $bias:literal, [$($a:ident $o:literal),*]) => {
        concat!(
            pwc_epi!(bias, $bias, [$($a $o),*]),
            "vbroadcastss {wb}, dword ptr [{aux}]\n",
            $("vmaxps {", stringify!($a), "}, {wb}, {", stringify!($a), "}\n",)*
        )
    };
    (uni, $bias:literal, [$($a:ident $o:literal),*]) => {
        concat!(
            pwc_epi!(bias, $bias, [$($a $o),*]),
            $("vaddps {", stringify!($a), "}, {", stringify!($a), "}, ymmword ptr [{out} + {aux} + ", $o, "]\n",)*
        )
    };
    (hs, $bias:literal, [$($a:ident $o:literal),*]) => {
        concat!(
            pwc_epi!(bias, $bias, [$($a $o),*]),
            $(
                "vaddps {wb}, {", stringify!($a), "}, ymmword ptr [{aux}]\n",
                "vmaxps {wb}, {zero}, {wb}\n",
                "vminps {wb}, {six}, {wb}\n",
                "vmulps {", stringify!($a), "}, {", stringify!($a), "}, {wb}\n",
                "vmulps {", stringify!($a), "}, {", stringify!($a), "}, ymmword ptr [{aux} + 32]\n",
            )*
        )
    };
}

#[cfg(target_arch = "x86_64")]
macro_rules! pwc_store {
    ([$($a:ident $o:literal),*]) => {
        concat!($("vmovups ymmword ptr [{out} + ", $o, "], {", stringify!($a), "}\n",)*)
    };
}

/// Every channel of one [`PwTile`] in one assembly block: per channel the k steps (the first
/// as `$first`, then one fused multiply-add per k in order, eight rows per block), the fused
/// ops `$epi`, the stores. `NB` blocks of eight k rows: unrolled for `NB` up to 4 (`.rept`),
/// else a loop over the blocks after the first.
#[cfg(target_arch = "x86_64")]
macro_rules! pwc_asm {
    (unrolled $nb:literal, $t:expr, $first:ident, $epi:ident, [$($a:ident $o:literal),*], {$note:literal; $($consts:tt)*}) => {{
        let t: &PwTile = $t;
        let (sb, s3, s5, s7) = (t.sb, 3 * t.sb, 5 * t.sb, 7 * t.sb);
        {
            std::arch::asm!(
                "2:",
                "mov {b}, {xb}",
                ".set pwcblk, 0",
                pwc_first!($first, "{we} + {ix}", [$($a $o),*]),
                pwc_rows1_7!("{we} + {ix} + pwcblk", [$($a $o),*]),
                ".rept {nb1}",
                ".set pwcblk, pwcblk + 32",
                "lea {b}, [{b} + {s}*8]",
                pwc_row!("{we} + {ix} + pwcblk", "{b}", [$($a $o),*]),
                pwc_rows1_7!("{we} + {ix} + pwcblk", [$($a $o),*]),
                ".endr",
                pwc_epi!($epi, "{we} + {ix} + {kb}", [$($a $o),*]),
                pwc_store!([$($a $o),*]),
                "add {out}, {s}",
                "add {ix}, {cs}",
                "jnz 2b",
                "/* {aux} {kb} */",
                $note,
                nb1 = const $nb - 1,
                kb = const 32 * $nb,
                cs = const 32 * $nb + 4,
                b = out(reg) _,
                xb = in(reg) t.xb,
                we = in(reg) t.we,
                ix = inout(reg) t.ix => _,
                out = inout(reg) t.out => _,
                aux = in(reg) t.aux,
                s = in(reg) sb,
                s3 = in(reg) s3,
                s5 = in(reg) s5,
                s7 = in(reg) s7,
                $($consts)*
                wb = out(ymm_reg) _,
                $($a = out(ymm_reg) _,)*
                options(nostack),
            );
        }
    }};
    (looped $nb:expr, $t:expr, $first:ident, $epi:ident, [$($a:ident $o:literal),*], {$note:literal; $($consts:tt)*}) => {{
        let t: &PwTile = $t;
        let (sb, s3, s5, s7) = (t.sb, 3 * t.sb, 5 * t.sb, 7 * t.sb);
        {
            std::arch::asm!(
                "2:",
                "mov {b}, {xb}",
                "lea {wp}, [{we} + {ix}]",
                pwc_first!($first, "{wp}", [$($a $o),*]),
                pwc_rows1_7!("{wp}", [$($a $o),*]),
                "mov {c}, {nb1}",
                "3:",
                "add {wp}, 32",
                "lea {b}, [{b} + {s}*8]",
                pwc_row!("{wp}", "{b}", [$($a $o),*]),
                pwc_rows1_7!("{wp}", [$($a $o),*]),
                "dec {c}",
                "jnz 3b",
                pwc_epi!($epi, "{wp} + 32", [$($a $o),*]),
                pwc_store!([$($a $o),*]),
                "add {out}, {s}",
                "lea {ix}, [{wp} + 36]",
                "sub {ix}, {we}",
                "jnz 2b",
                "/* {aux} */",
                $note,
                nb1 = in(reg) $nb - 1,
                b = out(reg) _,
                wp = out(reg) _,
                c = out(reg) _,
                xb = in(reg) t.xb,
                we = in(reg) t.we,
                ix = inout(reg) t.ix => _,
                out = inout(reg) t.out => _,
                aux = in(reg) t.aux,
                s = in(reg) sb,
                s3 = in(reg) s3,
                s5 = in(reg) s5,
                s7 = in(reg) s7,
                $($consts)*
                wb = out(ymm_reg) _,
                $($a = out(ymm_reg) _,)*
                options(nostack),
            );
        }
    }};
}

/// One call of [`pw_channels`]: channels `j0..j1` of the vectors from `m0`.
#[cfg(target_arch = "x86_64")]
struct PwTile {
    /// `x + m0`.
    xb: *const f32,
    /// `out + j0 * m + m0`.
    out: *mut f32,
    /// Pattern [`PW_BIAS_UNI`]: bytes from `out` to the added matrix at the same place;
    /// [`PW_BIAS_HS`]: [`PW_HS_CONST`].
    aux: isize,
    /// [`FastPointwise::packed`] at channel `j1`.
    we: *const u32,
    /// `-(j1 - j0) * (k + 1) * 4`: from `we` back to channel `j0`, in bytes.
    ix: isize,
    /// `4 * m`: bytes from one k row (or channel) to the next.
    sb: usize,
    /// The scalar of [`PW_BIAS_MAX`].
    smax: f32,
}

/// 3.0 and 1/6, eight of each, for [`pwc_epi`]'s hard swish.
#[cfg(target_arch = "x86_64")]
#[repr(align(32))]
struct PwHsConst([f32; 16]);
#[cfg(target_arch = "x86_64")]
static PW_HS_CONST: PwHsConst = PwHsConst([3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, HARDSWISH_INV6, HARDSWISH_INV6, HARDSWISH_INV6, HARDSWISH_INV6, HARDSWISH_INV6, HARDSWISH_INV6, HARDSWISH_INV6, HARDSWISH_INV6]);

/// [`FastPointwise::tiles`]' sums for V (15, 12, 6 or 3) vectors and a run of channels, NB
/// blocks of eight k rows, pattern P (not [`PW_GENERIC`]; not [`PW_BIAS_HS`] when V is 15), the
/// first k step a multiply (`MUL`) or not.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,fma")]
unsafe fn pw_channels<const V: usize, const P: u8, const MUL: bool>(nb: usize, t: &PwTile) {
    use std::arch::x86_64::*;
    // `$epi15` is the epilogue with fifteen accumulators: they and the weight leave no register
    // for the epilogue constants, so the max scalar is broadcast from `{aux}` (`maxw`), and
    // there is no hard swish (`never`).
    macro_rules! by_v {
        ($how:ident $nb:expr, $first:ident, $epi:ident, never) => {{
            if V == 15 {
                unreachable!("no fifteen-vector hard swish");
            }
            by_v!(@ $how $nb, $first, $epi)
        }};
        ($how:ident $nb:expr, $first:ident, $epi:ident, $epi15:ident) => {{
            if V == 15 {
                pwc_asm!($how $nb, t, $first, $epi15, [a0 0, a1 32, a2 64, a3 96, a4 128, a5 160, a6 192, a7 224, a8 256, a9 288, a10 320, a11 352, a12 384, a13 416, a14 448], {"";})
            } else {
                by_v!(@ $how $nb, $first, $epi)
            }
        }};
        (@ $how:ident $nb:expr, $first:ident, $epi:ident) => {{
            let (sm, zero, six) = (_mm256_set1_ps(t.smax), _mm256_setzero_ps(), _mm256_set1_ps(6.0));
            if V == 12 {
                pwc_asm!($how $nb, t, $first, $epi, [a0 0, a1 32, a2 64, a3 96, a4 128, a5 160, a6 192, a7 224, a8 256, a9 288, a10 320, a11 352], {"/* {sm} {zero} {six} */"; sm = in(ymm_reg) sm, zero = in(ymm_reg) zero, six = in(ymm_reg) six,})
            } else if V == 6 {
                pwc_asm!($how $nb, t, $first, $epi, [a0 0, a1 32, a2 64, a3 96, a4 128, a5 160], {"/* {sm} {zero} {six} */"; sm = in(ymm_reg) sm, zero = in(ymm_reg) zero, six = in(ymm_reg) six,})
            } else {
                pwc_asm!($how $nb, t, $first, $epi, [a0 0, a1 32, a2 64], {"/* {sm} {zero} {six} */"; sm = in(ymm_reg) sm, zero = in(ymm_reg) zero, six = in(ymm_reg) six,})
            }
        }};
    }
    macro_rules! by_nb {
        ($first:ident, $epi:ident, $epi15:ident) => {
            match nb {
                1 => by_v!(unrolled 1, $first, $epi, $epi15),
                2 => by_v!(unrolled 2, $first, $epi, $epi15),
                3 => by_v!(unrolled 3, $first, $epi, $epi15),
                4 => by_v!(unrolled 4, $first, $epi, $epi15),
                _ => by_v!(looped nb, $first, $epi, $epi15),
            }
        };
    }
    unsafe {
        match (P, MUL) {
            (PW_BIAS, true) => by_nb!(mul, bias, bias),
            (PW_BIAS, false) => by_nb!(fma0, bias, bias),
            (PW_BIAS_MAX, true) => by_nb!(mul, max, maxw),
            (PW_BIAS_MAX, false) => by_nb!(fma0, max, maxw),
            (PW_BIAS_UNI, true) => by_nb!(mul, uni, uni),
            (PW_BIAS_UNI, false) => by_nb!(fma0, uni, uni),
            (PW_BIAS_HS, true) => by_nb!(mul, hs, never),
            (PW_BIAS_HS, false) => by_nb!(fma0, hs, never),
            _ => by_nb!(fma0, none, none),
        }
    }
}

/// One of the ops tract fuses after the matmul, applied in order to every accumulator.
#[derive(Clone, Debug, Hash, PartialEq, Eq)]
enum PwEpi {
    /// `bias[n] + acc` (bits).
    AddPerCol(Vec<u32>),
    /// `vmaxps(value, acc)`: `value` if `value > acc`, else `acc`.
    Max(u32),
    /// `vminps(value, acc)`: `value` if `value < acc`, else `acc`.
    Min(u32),
    /// `acc + c[m, n]`, `c` the op's input `slot`, read at `m_axis` and `n_axis`.
    AddUnicast { slot: usize, m_axis: usize, n_axis: usize },
    /// tract's generic f32 HardSwish node that followed the matmul:
    /// `acc * (acc + 3).clamp(0, 6) * (1 / 6)`, multiplied left to right.
    HardSwish,
}

const HARDSWISH_INV6: f32 = 1.0 / 6.0;

#[inline(always)]
fn hardswish_like(x: f32) -> f32 {
    let relu6 = (x + 3.0).clamp(0.0, 6.0);
    x * relu6 * HARDSWISH_INV6
}

/// A 1x1 convolution as tract's matmul computes it (see [`POINTWISE_KERNELS`]), reading the
/// activation `x[k][m]` straight from its natural layout instead of a packed copy. Each output
/// `(n, m)` starts at +0.0 and takes one fused multiply-add `x[k][m] * w[n][k]` per k in order,
/// then the fused ops in order. Twelve vectors of eight m values share each weight broadcast.
#[derive(Clone, Debug, Hash, PartialEq, Eq)]
struct FastPointwise {
    output: Vec<usize>,
    /// The input slot of the activation; the other inputs are the matmul's own.
    act: usize,
    k: usize,
    m: usize,
    n: usize,
    /// `w[n][k]`, as bits.
    weights: Vec<u32>,
    epi: Vec<PwEpi>,
    /// Per channel: its first k step may be the plain multiply `x * w` instead of
    /// `fma(x, w, +0.0)`. They differ only where the product is an exact -0.0 (the multiply
    /// keeps it, the fused one gives +0.0); that zero's sign survives the later steps only as
    /// the sign of a zero sum, and the bias add that comes first in the epilogue erases it
    /// unless the bias is -0.0. So: the epilogue starts with a bias add, this channel's bias
    /// is not -0.0, and no weight of the channel is NaN (so which NaN a step returns never
    /// depends on the operand order).
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    first_mul: Vec<bool>,
    /// Per channel its k weights, then its bias (+0.0 without one), as bits: what
    /// [`pw_channels`] reads.
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    packed: Vec<u32>,
    /// The channels in runs `(j0, j1, mul)` that take the same first k step in [`pw_channels`]
    /// (`mul`: the plain multiply).
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    runs: Vec<(usize, usize, bool)>,
}

/// [`FastPointwise::pattern`]s with compiled epilogues; `PW_GENERIC` reads `epi`.
#[cfg(target_arch = "x86_64")]
const PW_GENERIC: u8 = 0;
#[cfg(target_arch = "x86_64")]
const PW_NONE: u8 = 1;
#[cfg(target_arch = "x86_64")]
const PW_BIAS: u8 = 2;
#[cfg(target_arch = "x86_64")]
const PW_BIAS_MAX: u8 = 3;
#[cfg(target_arch = "x86_64")]
const PW_BIAS_UNI: u8 = 4;
#[cfg(target_arch = "x86_64")]
const PW_BIAS_HS: u8 = 5;

#[inline(always)]
fn vmax_like(value: f32, acc: f32) -> f32 {
    if value > acc { value } else { acc }
}

#[inline(always)]
fn vmin_like(value: f32, acc: f32) -> f32 {
    if value < acc { value } else { acc }
}

impl FastPointwise {
    fn new(output: Vec<usize>, act: usize, k: usize, m: usize, n: usize, weights: Vec<u32>, epi: Vec<PwEpi>) -> FastPointwise {
        let first_mul = (0..n)
            .map(|j| match epi.first() {
                Some(PwEpi::AddPerCol(b)) => {
                    b[j] != (-0.0f32).to_bits() && weights[j * k..(j + 1) * k].iter().all(|w| !f32::from_bits(*w).is_nan())
                }
                _ => false,
            })
            .collect::<Vec<bool>>();
        let bias = match epi.first() {
            Some(PwEpi::AddPerCol(b)) => Some(b),
            _ => None,
        };
        let mut packed = Vec::with_capacity(n * (k + 1));
        for j in 0..n {
            packed.extend_from_slice(&weights[j * k..(j + 1) * k]);
            packed.push(bias.map_or(0, |b| b[j]));
        }
        // Which first step tiles() takes for channel j under a compiled pattern (see its `mul`).
        let mul = |j: usize| bias.is_some() && first_mul[j];
        let mut runs: Vec<(usize, usize, bool)> = Vec::new();
        for j in 0..n {
            match runs.last_mut() {
                Some(r) if r.2 == mul(j) => r.1 = j + 1,
                _ => runs.push((j, j + 1, mul(j))),
            }
        }
        FastPointwise { output, act, k, m, n, weights, epi, first_mul, packed, runs }
    }

    fn w(&self) -> &[f32] {
        // SAFETY: u32 and f32 have the same size and alignment, and every bit pattern is an f32.
        unsafe { std::slice::from_raw_parts(self.weights.as_ptr() as *const f32, self.weights.len()) }
    }

    /// The fused ops on one output value of channel `j` at `i`.
    #[inline(always)]
    fn epi_scalar(&self, mut acc: f32, j: usize, i: usize, uni: &[&[f32]]) -> f32 {
        let mut u = 0;
        for e in &self.epi {
            acc = match e {
                PwEpi::AddPerCol(b) => f32::from_bits(b[j]) + acc,
                PwEpi::Max(s) => vmax_like(f32::from_bits(*s), acc),
                PwEpi::Min(s) => vmin_like(f32::from_bits(*s), acc),
                PwEpi::AddUnicast { .. } => {
                    u += 1;
                    acc + uni[u - 1][j * self.m + i]
                }
                PwEpi::HardSwish => hardswish_like(acc),
            };
        }
        acc
    }

    /// Outputs `m0..m1` of every channel, one value at a time.
    fn run_scalar(&self, x: &[f32], out: &mut [f32], uni: &[&[f32]], m0: usize, m1: usize) {
        let w = self.w();
        for j in 0..self.n {
            for i in m0..m1 {
                let mut acc = 0.0f32;
                for kk in 0..self.k {
                    acc = x[kk * self.m + i].mul_add(w[j * self.k + kk], acc);
                }
                out[j * self.m + i] = self.epi_scalar(acc, j, i, uni);
            }
        }
    }

    /// Which fused ops follow the matmul, for [`pw_channels`]' compiled epilogues.
    #[cfg(target_arch = "x86_64")]
    fn pattern(&self) -> u8 {
        match &self.epi[..] {
            [] => PW_NONE,
            [PwEpi::AddPerCol(_)] => PW_BIAS,
            [PwEpi::AddPerCol(_), PwEpi::Max(_)] => PW_BIAS_MAX,
            [PwEpi::AddPerCol(_), PwEpi::AddUnicast { .. }] => PW_BIAS_UNI,
            [PwEpi::AddPerCol(_), PwEpi::HardSwish] => PW_BIAS_HS,
            _ => PW_GENERIC,
        }
    }

    /// `V` vectors of eight outputs from `m0`, for every channel in turn: `fma(x, w, +0.0)` for
    /// the first k step, then one fused multiply-add per step in k order, then the fused ops read
    /// from `epi`. For what [`FastPointwise::channels`] does not take: vectors left over after the
    /// blocks of 96 m values, K not a multiple of 8, or fused ops without a compiled pattern.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx,fma")]
    #[inline]
    unsafe fn tiles<const V: usize>(&self, x: *const f32, out: *mut f32, uni: &[&[f32]], m0: usize) {
        use std::arch::x86_64::*;
        unsafe {
            let (k, m) = (self.k, self.m);
            let w0 = self.w().as_ptr();
            let zero = _mm256_setzero_ps();
            for j in 0..self.n {
                // Opaque to the optimizer, so the activation loads stay in the k loop instead
                // of being hoisted out of the channel loop into stack copies.
                let mut xb = x.add(m0);
                std::arch::asm!("/* {0} */", inout(reg) xb, options(nomem, nostack, preserves_flags));
                let w = w0.add(j * k);
                let mut acc = [zero; V];
                let wb = _mm256_broadcast_ss(&*w);
                for v in 0..V {
                    acc[v] = _mm256_fmadd_ps(_mm256_loadu_ps(xb.add(8 * v)), wb, zero);
                }
                let mut xp = xb.add(m);
                let mut wp = w.add(1);
                for _ in 1..k {
                    let wb = _mm256_broadcast_ss(&*wp);
                    for v in 0..V {
                        acc[v] = _mm256_fmadd_ps(_mm256_loadu_ps(xp.add(8 * v)), wb, acc[v]);
                    }
                    xp = xp.add(m);
                    wp = wp.add(1);
                }
                self.epi_avx::<V>(&mut acc, uni, j, m0);
                let o = out.add(j * m + m0);
                for (v, a) in acc.iter().enumerate() {
                    _mm256_storeu_ps(o.add(8 * v), *a);
                }
            }
        }
    }

    /// [`FastPointwise::tiles`] for `V` (15, 12, 6 or 3) vectors from `m0` and compiled pattern `pat`,
    /// K a multiple of 8: each run of channels through [`pw_channels`].
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx,fma")]
    unsafe fn channels<const V: usize>(&self, x: *const f32, out: *mut f32, uni: &[&[f32]], m0: usize, pat: u8) {
        unsafe {
            let (k, m) = (self.k, self.m);
            let nb = k / 8;
            let smax = match self.epi.get(1) {
                Some(PwEpi::Max(s)) => f32::from_bits(*s),
                _ => 0.0,
            };
            for &(j0, j1, mul) in &self.runs {
                let o = out.add(j0 * m + m0);
                let aux = match pat {
                    PW_BIAS_UNI => (uni.get_unchecked(0).as_ptr().add(j0 * m + m0) as isize).wrapping_sub(o as isize),
                    PW_BIAS_HS => PW_HS_CONST.0.as_ptr() as isize,
                    PW_BIAS_MAX => &smax as *const f32 as isize,
                    _ => 0,
                };
                let t = PwTile {
                    xb: x.add(m0),
                    out: o,
                    aux,
                    we: self.packed.as_ptr().add(j1 * (k + 1)),
                    ix: -(((j1 - j0) * (k + 1) * 4) as isize),
                    sb: 4 * m,
                    smax,
                };
                match (pat, mul) {
                    (PW_BIAS, true) => pw_channels::<V, PW_BIAS, true>(nb, &t),
                    (PW_BIAS, false) => pw_channels::<V, PW_BIAS, false>(nb, &t),
                    (PW_BIAS_MAX, true) => pw_channels::<V, PW_BIAS_MAX, true>(nb, &t),
                    (PW_BIAS_MAX, false) => pw_channels::<V, PW_BIAS_MAX, false>(nb, &t),
                    (PW_BIAS_UNI, true) => pw_channels::<V, PW_BIAS_UNI, true>(nb, &t),
                    (PW_BIAS_UNI, false) => pw_channels::<V, PW_BIAS_UNI, false>(nb, &t),
                    (PW_BIAS_HS, true) => pw_channels::<V, PW_BIAS_HS, true>(nb, &t),
                    (PW_BIAS_HS, false) => pw_channels::<V, PW_BIAS_HS, false>(nb, &t),
                    _ => pw_channels::<V, PW_NONE, false>(nb, &t),
                }
            }
        }
    }

    /// The fused ops of `epi`, in order, on `V` vectors of channel `j` from `m0`.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx,fma")]
    #[inline]
    unsafe fn epi_avx<const V: usize>(&self, acc: &mut [std::arch::x86_64::__m256; V], uni: &[&[f32]], j: usize, m0: usize) {
        use std::arch::x86_64::*;
        unsafe {
            let mut u = 0;
            for e in &self.epi {
                match e {
                    PwEpi::AddPerCol(b) => {
                        let bv = _mm256_set1_ps(f32::from_bits(*b.get_unchecked(j)));
                        for a in acc.iter_mut() {
                            *a = _mm256_add_ps(bv, *a);
                        }
                    }
                    PwEpi::Max(s) => {
                        let sv = _mm256_set1_ps(f32::from_bits(*s));
                        for a in acc.iter_mut() {
                            *a = _mm256_max_ps(sv, *a);
                        }
                    }
                    PwEpi::Min(s) => {
                        let sv = _mm256_set1_ps(f32::from_bits(*s));
                        for a in acc.iter_mut() {
                            *a = _mm256_min_ps(sv, *a);
                        }
                    }
                    PwEpi::AddUnicast { .. } => {
                        let c = uni.get_unchecked(u).as_ptr().add(j * self.m + m0);
                        u += 1;
                        for (v, a) in acc.iter_mut().enumerate() {
                            *a = _mm256_add_ps(*a, _mm256_loadu_ps(c.add(8 * v)));
                        }
                    }
                    PwEpi::HardSwish => hardswish_avx(acc),
                }
            }
        }
    }

    /// Every output: blocks of 120 m values (96 with a hard swish), all channels per block (the
    /// block's activations stay in cache), then the vectors left over (in blocks of 96, 48 and 24
    /// where the assembly applies), then the last m values one at a time.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx,fma")]
    unsafe fn run_avx(&self, x: &[f32], out: &mut [f32], uni: &[&[f32]]) {
        unsafe {
            let (xp, op) = (x.as_ptr(), out.as_mut_ptr());
            let pat = self.pattern();
            // The whole channel loop in assembly (pw_channels) where it applies.
            let by_asm = pat != PW_GENERIC && self.k >= 8 && self.k % 8 == 0;
            let mut m0 = 0;
            if by_asm && pat != PW_BIAS_HS {
                // Blocks of 120 (one weight broadcast per fifteen multiply-adds), then what is
                // left in blocks of 96, 48 and 24.
                while m0 + 120 <= self.m {
                    self.channels::<15>(xp, op, uni, m0, pat);
                    m0 += 120;
                }
            }
            while m0 + 96 <= self.m {
                if by_asm {
                    self.channels::<12>(xp, op, uni, m0, pat);
                } else {
                    self.tiles::<12>(xp, op, uni, m0);
                }
                m0 += 96;
            }
            if by_asm && m0 + 48 <= self.m {
                self.channels::<6>(xp, op, uni, m0, pat);
                m0 += 48;
            }
            if by_asm && m0 + 24 <= self.m {
                self.channels::<3>(xp, op, uni, m0, pat);
                m0 += 24;
            }
            let left = (self.m - m0) / 8;
            match left {
                0 => {}
                6 if by_asm => self.channels::<6>(xp, op, uni, m0, pat),
                1 => self.tiles::<1>(xp, op, uni, m0),
                2 => self.tiles::<2>(xp, op, uni, m0),
                3 => self.tiles::<3>(xp, op, uni, m0),
                4 => self.tiles::<4>(xp, op, uni, m0),
                5 => self.tiles::<5>(xp, op, uni, m0),
                6 => self.tiles::<6>(xp, op, uni, m0),
                7 => self.tiles::<7>(xp, op, uni, m0),
                8 => self.tiles::<8>(xp, op, uni, m0),
                9 => self.tiles::<9>(xp, op, uni, m0),
                10 => self.tiles::<10>(xp, op, uni, m0),
                _ => self.tiles::<11>(xp, op, uni, m0),
            }
            m0 += 8 * left;
            if m0 < self.m {
                self.run_scalar(x, out, uni, m0, self.m);
            }
        }
    }
}

/// tract's generic f32 HardSwish on accumulators, as [`hardswish_like`]: f32::clamp(0, 6)
/// keeps NaN and -0.0, which max(0, t) and min(6, t) in vmaxps/vminps operand order do too
/// (they return t on NaN and on equal zeros).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
#[inline]
fn hardswish_avx<const V: usize>(acc: &mut [std::arch::x86_64::__m256; V]) {
    use std::arch::x86_64::*;
    let (three, zero, six, inv6) = (_mm256_set1_ps(3.0), _mm256_setzero_ps(), _mm256_set1_ps(6.0), _mm256_set1_ps(HARDSWISH_INV6));
    for a in acc.iter_mut() {
        let relu6 = _mm256_min_ps(six, _mm256_max_ps(zero, _mm256_add_ps(*a, three)));
        *a = _mm256_mul_ps(_mm256_mul_ps(*a, relu6), inv6);
    }
}

impl Op for FastPointwise {
    fn name(&self) -> StaticName {
        "FastPointwise".into()
    }

    op_as_typed_op!();
}

impl EvalOp for FastPointwise {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let contiguous = |t: &Tensor| t.strides() == &*Tensor::natural_strides(t.shape()) && t.len() == t.shape().iter().product::<usize>();
        let act_owned;
        let act: &Tensor = if contiguous(&inputs[self.act]) {
            &inputs[self.act]
        } else {
            act_owned = inputs[self.act].to_plain_array_view::<f32>()?.as_standard_layout().into_owned().into_tensor();
            &act_owned
        };
        let xv = act.try_as_plain_ram()?;
        let x = xv.as_slice::<f32>()?;
        ensure!(x.len() == self.k * self.m, "FastPointwise input size changed");
        // Each added matrix as [n][m]: borrowed when the tensor already is, else gathered.
        let mut gathered: Vec<Vec<f32>> = Vec::new();
        let mut direct: Vec<Option<usize>> = Vec::new();
        for e in &self.epi {
            if let PwEpi::AddUnicast { slot, m_axis, n_axis } = e {
                let t = &inputs[*slot];
                let view = t.to_plain_array_view::<f32>()?;
                ensure!(view.shape()[*m_axis] == self.m && view.shape()[*n_axis] == self.n && view.len() == self.m * self.n, "FastPointwise added matrix changed");
                let st = view.strides();
                if contiguous(t) && st[*m_axis] == 1 && st[*n_axis] == self.m as isize {
                    direct.push(Some(*slot));
                } else {
                    let mut g = vec![0.0f32; self.m * self.n];
                    for (ix, v) in view.indexed_iter() {
                        g[ix[*n_axis] * self.m + ix[*m_axis]] = *v;
                    }
                    direct.push(None);
                    gathered.push(g);
                }
            }
        }
        let views: Vec<_> = direct.iter().filter_map(|d| d.map(|s| inputs[s].try_as_plain_ram())).collect::<TractResult<_>>()?;
        let mut uni: Vec<&[f32]> = Vec::with_capacity(direct.len());
        let (mut vi, mut gi) = (0, 0);
        for d in &direct {
            if d.is_some() {
                uni.push(views[vi].as_slice::<f32>()?);
                vi += 1;
            } else {
                uni.push(&gathered[gi]);
                gi += 1;
            }
        }
        // SAFETY: f32 has no invalid bit patterns, and every output is written below.
        let mut out = unsafe { Tensor::uninitialized::<f32>(&self.output)? };
        {
            let mut ov = out.try_as_plain_ram_mut()?;
            let o = ov.as_slice_mut::<f32>()?;
            #[cfg(target_arch = "x86_64")]
            // SAFETY: the swap checked AVX and FMA; every read and write is inside x, the
            // weights, the added matrices and the output (sizes checked above).
            unsafe {
                self.run_avx(x, o, &uni)
            };
            #[cfg(not(target_arch = "x86_64"))]
            self.run_scalar(x, o, &uni, 0, self.m);
        }
        Ok(tvec!(out.into_tvalue()))
    }
}

impl TypedOp for FastPointwise {
    fn output_facts(&self, _inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        Ok(tvec!(f32::fact(&self.output)))
    }

    as_op!();
}

/// The tract kernel whose arithmetic [`FastMatVec`] reproduces: accumulators cleared to +0.0
/// (`vzeroall`), one fused multiply-add per k in order, then the fused ops in order: a per-row
/// add as `bias + acc`, a scalar max or min as `op(s, acc)`, an added matrix as `acc + c`.
const MATVEC_KERNEL: &str = "fma_mmm_f32_64x1";

/// Swaps tract's f32 matrix-vector products against constant weights (the squeeze-and-excite
/// 1x1 convolutions on a pooled vector: `OptMatMulPack` of the vector, then `OptMatMul` on
/// [`MATVEC_KERNEL`]) for [`FastMatVec`], which reads the vector unpacked. Returns how many.
fn swap_in_fast_matvec(model: &mut TypedModel) -> Result<usize> {
    #[cfg(target_arch = "x86_64")]
    let host_ok = std::arch::is_x86_feature_detected!("avx") && std::arch::is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let host_ok = false;
    if !host_ok {
        return Ok(0);
    }
    use tract_onnx::tract_core::ops::matmul::optimized::{MatMulOperand, OptMatMul, ProtoFusedSpec};
    use tract_onnx::tract_core::tract_linalg::mmm::OutputStoreSpec;
    use tract_onnx::tract_core::tract_linalg::BinOp;
    let f32_dt = f32::datum_type();
    let mut swapped = 0;
    for id in 0..model.nodes.len() {
        let Some(op) = model.nodes[id].op_as::<OptMatMul>() else { continue };
        if op.mmm.len() != 1 || op.mmm[0].name() != MATVEC_KERNEL || !op.trivial_path || op.c_fact.datum_type != f32_dt {
            continue;
        }
        let (Some(c_shape), Some(cm)) = (op.c_fact.shape.as_concrete(), op.c_m_axis) else { continue };
        // The m outputs contiguous: every other axis of the output is 1.
        if c_shape.iter().enumerate().any(|(i, &d)| i != cm && d != 1) {
            continue;
        }
        let m = c_shape[cm];
        let ops = &op.micro_ops;
        if ops.len() < 2 || m == 0 {
            continue;
        }
        let ProtoFusedSpec::AddMatMul { geo, a: MatMulOperand::Const(w), b: MatMulOperand::Input(vin), .. } = &ops[0] else { continue };
        let Some(k) = geo.k.as_i64().map(|k| k as usize) else { continue };
        if k == 0 || w.k() != k || w.mn() != m {
            continue;
        }
        let ProtoFusedSpec::Store(oss) = &ops[ops.len() - 1] else { continue };
        if oss.len() != 1 || !matches!(oss[0], OutputStoreSpec::View { m_axis: Some(a), .. } if a == cm) {
            continue;
        }
        let node = &model.nodes[id];
        let konst = |slot: usize| -> Option<Vec<f32>> {
            let fact = model.outlet_fact(*node.inputs.get(slot)?).ok()?;
            let t = fact.konst.as_ref()?;
            if t.datum_type() != f32_dt {
                return None;
            }
            Some(t.try_as_plain_ram().ok()?.as_slice::<f32>().ok()?.to_vec())
        };
        // Lengths rounded up to whole vectors of eight, padded with zeros.
        let mp = m.div_ceil(8) * 8;
        let pad = |v: Vec<f32>| -> Vec<u32> { (0..mp).map(|i| v.get(i).copied().unwrap_or(0.0).to_bits()).collect() };
        let mut epi = Vec::new();
        for o in &ops[1..ops.len() - 1] {
            let e = match o {
                ProtoFusedSpec::BinPerRow(v, BinOp::Add, _) => konst(*v).filter(|b| b.len() == m).map(|b| MvEpi::AddPerRow(pad(b))),
                ProtoFusedSpec::BinScalar(v, BinOp::Max) => konst(*v).filter(|s| s.len() == 1).map(|s| MvEpi::Max(s[0].to_bits())),
                ProtoFusedSpec::BinScalar(v, BinOp::Min) => konst(*v).filter(|s| s.len() == 1).map(|s| MvEpi::Min(s[0].to_bits())),
                ProtoFusedSpec::AddUnicast(OutputStoreSpec::View { m_axis: Some(ma), .. }, v, _) => {
                    let fact = node.inputs.get(*v).and_then(|o| model.outlet_fact(*o).ok());
                    match fact.and_then(|f| (f.datum_type == f32_dt).then_some(f.shape.as_concrete()?.to_vec())) {
                        Some(s) if s.get(*ma) == Some(&m) && s.iter().enumerate().all(|(i, &d)| i == *ma || d == 1) => {
                            Some(MvEpi::AddUnicast(*v))
                        }
                        _ => None,
                    }
                }
                _ => None,
            };
            match e {
                Some(e) => epi.push(e),
                None => break,
            }
        }
        if epi.len() != ops.len() - 2 {
            continue;
        }
        // The vector's pack: its input holds the k values (n = 1), every other axis 1.
        let pack_outlet = node.inputs[*vin];
        let pack = &model.nodes[pack_outlet.node];
        if pack.op.name() != "OptMatMulPack" || pack.inputs.len() != 1 || pack.outputs[0].successors.len() != 1 {
            continue;
        }
        let info = pack.op.info()?.join(" ");
        let axis = |key: &str| info.split(key).nth(1).and_then(|s| s.split(|c: char| !c.is_ascii_digit()).next()?.parse::<usize>().ok());
        let (Some(kax), Some(mnax)) = (axis("k axis: "), axis("mn axis: ")) else { continue };
        let mut src = pack.inputs[0];
        let src_fact = model.outlet_fact(src)?;
        let Some(s) = src_fact.shape.as_concrete() else { continue };
        if src_fact.datum_type != f32_dt
            || kax == mnax
            || s.get(kax) != Some(&k)
            || s.get(mnax) != Some(&1)
            || s.iter().enumerate().any(|(i, &d)| i != kax && d != 1)
        {
            continue;
        }
        // A reshape that only feeds the pack keeps the k values in order: read its input.
        while model.nodes[src.node].op.name() == "IntoShape"
            && model.nodes[src.node].inputs.len() == 1
            && model.nodes[src.node].outputs[0].successors.len() == 1
        {
            let before = model.nodes[src.node].inputs[0];
            let f = model.outlet_fact(before)?;
            if f.datum_type != f32_dt || f.shape.as_concrete().map(|s| s.iter().product::<usize>()) != Some(k) {
                break;
            }
            src = before;
        }
        // Weights as [k][mp]: row i's k values in column i.
        let mut weights = vec![0u32; k * mp];
        let mut row = vec![0.0f32; k];
        let mut ok = true;
        for i in 0..m {
            if w.extract_at_mn_f32(i, &mut row).is_err() {
                ok = false;
                break;
            }
            for (kk, v) in row.iter().enumerate() {
                weights[kk * mp + i] = v.to_bits();
            }
        }
        if !ok {
            continue;
        }
        let fast = FastMatVec { output: c_shape.to_vec(), vin: *vin, k, m, weights, epi };
        let vin = *vin;
        model.nodes[id].op = Box::new(fast);
        model.add_edge(src, InletId::new(id, vin))?;
        swapped += 1;
    }
    if swapped > 0 {
        // The packs (and reshapes before them) now feed nothing; drop them from the graph.
        model.compact()?;
    }
    Ok(swapped)
}

/// One of the ops tract fuses after a [`FastMatVec`] product, in order.
#[derive(Clone, Debug, Hash, PartialEq, Eq)]
enum MvEpi {
    /// `bias[i] + acc` (bits, padded to whole vectors).
    AddPerRow(Vec<u32>),
    /// `max(s, acc)` as `vmaxps acc, s, acc` (bits).
    Max(u32),
    /// `min(s, acc)` as `vminps acc, s, acc` (bits).
    Min(u32),
    /// `acc + c[i]`, c the input in this slot.
    AddUnicast(usize),
    /// `acc + c[i]` for a constant c (bits, padded to whole vectors): a folded [`OwnedBin`] add.
    AddAfter(Vec<u32>),
    /// [`sigmoid_fma`]: a folded sigmoid (see [`fuse_sigmoids`]).
    Sigmoid,
}

/// A product of m x k constant weights and a k-vector (slot `vin`), then the fused ops: the
/// arithmetic of [`MATVEC_KERNEL`] (see there), eight rows per vector.
#[derive(Clone, Debug, Hash, PartialEq, Eq)]
struct FastMatVec {
    output: Vec<usize>,
    vin: usize,
    k: usize,
    m: usize,
    /// [k][m rounded up to 8] (bits), zero padded.
    weights: Vec<u32>,
    epi: Vec<MvEpi>,
}

impl FastMatVec {
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx,fma")]
    unsafe fn run_avx(&self, x: &[f32], out: &mut [f32], uni: &[&[f32]]) {
        use std::arch::x86_64::*;
        unsafe {
            let mp = self.m.div_ceil(8) * 8;
            let w = self.weights.as_ptr() as *const f32;
            debug_assert!(x.len() == self.k && out.len() == self.m && self.weights.len() == self.k * mp);
            for i0 in (0..self.m).step_by(8) {
                let lanes = (self.m - i0).min(8);
                let mut acc = _mm256_setzero_ps();
                for (kk, xv) in x.iter().enumerate() {
                    acc = _mm256_fmadd_ps(_mm256_loadu_ps(w.add(kk * mp + i0)), _mm256_set1_ps(*xv), acc);
                }
                let mut u = 0;
                for e in &self.epi {
                    acc = match e {
                        MvEpi::AddPerRow(b) => _mm256_add_ps(_mm256_loadu_ps((b.as_ptr() as *const f32).add(i0)), acc),
                        MvEpi::Max(s) => _mm256_max_ps(_mm256_set1_ps(f32::from_bits(*s)), acc),
                        MvEpi::Min(s) => _mm256_min_ps(_mm256_set1_ps(f32::from_bits(*s)), acc),
                        MvEpi::AddUnicast(_) => {
                            let mut c = [0.0f32; 8];
                            c[..lanes].copy_from_slice(&uni[u][i0..i0 + lanes]);
                            u += 1;
                            _mm256_add_ps(acc, _mm256_loadu_ps(c.as_ptr()))
                        }
                        MvEpi::AddAfter(c) => _mm256_add_ps(acc, _mm256_loadu_ps((c.as_ptr() as *const f32).add(i0))),
                        MvEpi::Sigmoid => sigmoid_fma(acc),
                    };
                }
                let mut lanes_out = [0.0f32; 8];
                _mm256_storeu_ps(lanes_out.as_mut_ptr(), acc);
                out[i0..i0 + lanes].copy_from_slice(&lanes_out[..lanes]);
            }
        }
    }
}

impl Op for FastMatVec {
    fn name(&self) -> StaticName {
        "FastMatVec".into()
    }

    op_as_typed_op!();
}

impl EvalOp for FastMatVec {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        // Every input read here has one axis that is not 1, so its storage is in order.
        let xv = inputs[self.vin].try_as_plain_ram()?;
        let x = xv.as_slice::<f32>()?;
        ensure!(x.len() == self.k, "FastMatVec input size changed");
        let views: Vec<_> = self
            .epi
            .iter()
            .filter_map(|e| if let MvEpi::AddUnicast(slot) = e { Some(inputs[*slot].try_as_plain_ram()) } else { None })
            .collect::<TractResult<_>>()?;
        let uni: Vec<&[f32]> = views.iter().map(|v| v.as_slice::<f32>()).collect::<TractResult<_>>()?;
        ensure!(uni.iter().all(|u| u.len() == self.m), "FastMatVec added vector changed");
        // SAFETY: f32 has no invalid bit patterns, and every output is written below.
        let mut out = unsafe { Tensor::uninitialized::<f32>(&self.output)? };
        {
            let mut ov = out.try_as_plain_ram_mut()?;
            let o = ov.as_slice_mut::<f32>()?;
            #[cfg(target_arch = "x86_64")]
            // SAFETY: the swap checked AVX and FMA; reads stay in x, the weights and the added
            // vectors, writes in the m outputs.
            unsafe {
                self.run_avx(x, o, &uni)
            };
            // Never swapped in off x86-64.
            #[cfg(not(target_arch = "x86_64"))]
            {
                let _ = (o, &uni);
                ensure!(cfg!(target_arch = "x86_64"), "FastMatVec is x86-only");
            }
        }
        Ok(tvec!(out.into_tvalue()))
    }
}

impl TypedOp for FastMatVec {
    fn output_facts(&self, _inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        Ok(tvec!(f32::fact(&self.output)))
    }

    as_op!();
}

/// The core `Resize` equivalent to an ONNX Resize node, when it is a plain linear one.
fn linear_resize(node: &pb::NodeProto) -> Option<Resize> {
    let attr = |name: &str| node.attribute.iter().find(|a| a.name == name);
    let text = |name: &str| attr(name).map(|a| String::from_utf8_lossy(&a.s).into_owned());
    let int = |name: &str| attr(name).map_or(0, |a| a.i);
    if text("mode").as_deref() != Some("linear") || int("antialias") != 0 || int("exclude_outside") != 0 {
        return None;
    }
    let coord = text("coordinate_transformation_mode").unwrap_or_else(|| "half_pixel".into());
    if coord == "tf_crop_and_resize" {
        return None;
    }
    Some(Resize {
        coord_transformer: CoordTransformer::parse(&coord).ok()?,
        interpolator: Interpolator::Linear,
        nearest: Nearest::Floor,
        optional_scales_input: None,
        optional_sizes_input: Some(1),
    })
}

/// The non-zero taps of one resampled axis, in tract's order: output `x` reads
/// `index[start[x]..start[x + 1]]`, weights kept as bits so the op can derive `Eq`.
#[derive(Clone, Debug, Hash, PartialEq, Eq)]
struct Taps {
    start: Vec<usize>,
    index: Vec<usize>,
    weight_bits: Vec<u32>,
    /// For an exact 2x upsample whose outputs `2k + 1` and `2k + 2` read inputs `k` and `k + 1`
    /// with the same weights for every `k`: those weights (odd pair, then even pair), as bits.
    doubling: Option<[u32; 4]>,
}

impl Taps {
    /// The plan tract's own eval makes for this axis, or `None` when tract skips the axis.
    fn plan(op: &Resize, len_in: usize, len_out: usize) -> Result<Option<Taps>> {
        let scale = len_out as f32 / len_in as f32;
        if len_in == len_out && scale == 1.0 {
            return Ok(None);
        }
        let plan = op.plan_axis(scale, len_in, len_out);
        ensure!(!plan.extrapolated.contains(&true), "Resize plan reads outside its input");
        let mut taps = Taps { start: vec![0], index: Vec::new(), weight_bits: Vec::new(), doubling: None };
        for x in 0..len_out {
            for k in 0..plan.window {
                let w = plan.weights[x * plan.window + k];
                if w != 0.0 {
                    taps.index.push(plan.indices[x * plan.window + k]);
                    taps.weight_bits.push(w.to_bits());
                }
            }
            taps.start.push(taps.index.len());
        }
        taps.doubling = taps.doubling(len_in, len_out);
        Ok(Some(taps))
    }

    /// `(index, weight)` of both taps of every output, when each output has exactly two (as
    /// linear upsampling has): the eval loops then read them without the per-output range.
    fn pairs(&self) -> Option<impl Iterator<Item = ((usize, f32), (usize, f32))> + '_> {
        (self.index.len() == 2 * (self.start.len() - 1)).then(|| {
            let w = |b: &u32| f32::from_bits(*b);
            self.index
                .chunks_exact(2)
                .zip(self.weight_bits.chunks_exact(2))
                .map(move |(i, b)| ((i[0], w(&b[0])), (i[1], w(&b[1]))))
        })
    }

    fn doubling(&self, len_in: usize, len_out: usize) -> Option<[u32; 4]> {
        if len_out != 2 * len_in || len_in < 2 || self.pairs().is_none() {
            return None;
        }
        let bits = |x: usize| [self.weight_bits[2 * x], self.weight_bits[2 * x + 1]];
        let (odd, even) = (bits(1), bits(2));
        let fits = (0..len_in - 1).all(|k| {
            let at = |x: usize, w: [u32; 2]| self.index[2 * x..2 * x + 2] == [k, k + 1] && bits(x) == w;
            at(2 * k + 1, odd) && at(2 * k + 2, even)
        });
        fits.then_some([odd[0], odd[1], even[0], even[1]])
    }

    /// `[near, far]` for an exact 2x upsample where outputs `2k` and `2k + 1` are both `near` times
    /// input `k` plus `far` times its neighbour before or after, the neighbour of an end being the
    /// end itself.
    #[cfg(target_arch = "aarch64")]
    fn mirrored(&self, len_in: usize) -> Option<[f32; 2]> {
        let [o0, o1, e0, e1] = self.doubling?;
        let bits = |x: usize| {
            let ((i0, w0), (i1, w1)) = self.pair(x);
            (i0, w0.to_bits(), i1, w1.to_bits())
        };
        let last = len_in - 1;
        let fits = o0 == e1 && o1 == e0 && bits(0) == (0, e0, 0, e1) && bits(2 * last + 1) == (last, o0, last, o1);
        fits.then_some([f32::from_bits(o0), f32::from_bits(o1)])
    }

    /// Both taps of output `x`, for taps where [`Taps::pairs`] is `Some`.
    fn pair(&self, x: usize) -> ((usize, f32), (usize, f32)) {
        let w = |k: usize| f32::from_bits(self.weight_bits[k]);
        ((self.index[2 * x], w(2 * x)), (self.index[2 * x + 1], w(2 * x + 1)))
    }

    fn of(&self, x: usize) -> impl Iterator<Item = (usize, f32)> + '_ {
        let range = self.start[x]..self.start[x + 1];
        self.index[range.clone()].iter().copied().zip(self.weight_bits[range].iter().map(|b| f32::from_bits(*b)))
    }
}

/// tract's `Resize` on the last two axes of an f32 tensor (H and W of NCHW or CHW), with the plan
/// worked out once; the leading axes keep their length.
/// tract resamples H into a full intermediate tensor, then W, each output starting at 0.0 and
/// adding `w * s` per non-zero tap in tap order; this does the same sums one H-resampled row at a
/// time, so the result is the same to the bit, without the input copy and zeroed buffers.
#[derive(Clone, Debug, Hash, PartialEq, Eq)]
struct FastResize {
    input: Vec<usize>,
    /// Index of the H axis; W follows it, and every axis after W (the channels of a
    /// channel-last tensor) stays as it is.
    axis: usize,
    output: (usize, usize),
    h: Option<Taps>,
    w: Option<Taps>,
}

impl FastResize {
    /// The resized axes are H and W, next to each other: the last two (CHW), or the two before a
    /// last axis that keeps its size (HWC). tract resamples H then W either way, so each output
    /// holds the same sums. `None` for any other shape change.
    fn new(op: &Resize, input: &[usize], output: &[usize]) -> Result<Option<FastResize>> {
        let r = input.len();
        if r < 2 || output.len() != r {
            return Ok(None);
        }
        let channel_last = r >= 3 && input[r - 1] == output[r - 1] && input[r - 3..r - 1] != output[r - 3..r - 1];
        let axis = if channel_last { r - 3 } else { r - 2 };
        if input[..axis] != output[..axis] || input[axis + 2..] != output[axis + 2..] {
            return Ok(None);
        }
        let h = Taps::plan(op, input[axis], output[axis])?;
        let w = Taps::plan(op, input[axis + 1], output[axis + 1])?;
        Ok(Some(FastResize { input: input.to_vec(), axis, output: (output[axis], output[axis + 1]), h, w }))
    }

    fn output_shape(&self) -> TVec<usize> {
        let mut shape: TVec<usize> = self.input[..].into();
        shape[self.axis] = self.output.0;
        shape[self.axis + 1] = self.output.1;
        shape
    }
}

impl Op for FastResize {
    fn name(&self) -> StaticName {
        "FastResize".into()
    }

    op_as_typed_op!();
}

impl EvalOp for FastResize {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let (h_in, w_in) = (self.input[self.axis], self.input[self.axis + 1]);
        let (h_out, w_out) = self.output;
        // Values per W position: 1 for CHW, the channel count for HWC.
        let inner: usize = self.input[self.axis + 2..].iter().product();
        let (w_in, w_out_n) = (w_in * inner, w_out * inner);
        ensure!(inputs[0].shape() == &self.input[..], "FastResize input shape changed");
        let view = inputs[0].try_as_plain_ram()?;
        let src = view.as_slice::<f32>()?;
        let mut out = unsafe { Tensor::uninitialized::<f32>(&self.output_shape())? };
        let mut out_view = out.try_as_plain_ram_mut()?;
        let dst = out_view.as_slice_mut::<f32>()?;
        let mut row = vec![0f32; w_in];
        let avx = has_avx();
        #[cfg(target_arch = "x86_64")]
        if let (true, Some(ht), Some(wt)) = (avx && inner == 1 && w_in >= 9, &self.h, &self.w) {
            if let (true, Some(weights)) = (ht.pairs().is_some(), wt.doubling) {
                // The decoder's case: two taps per output row, exact 2x along W. One AVX pass
                // per row, with each row's taps and the W edges looked up once per eval.
                let rows: Vec<RowTaps> = (0..h_out)
                    .map(|y| {
                        let ((i0, w0), (i1, w1)) = ht.pair(y);
                        assert!(i0 < h_in && i1 < h_in);
                        (i0 * w_in, w0, i1 * w_in, w1)
                    })
                    .collect();
                let edge = |x: usize| {
                    let ((i0, w0), (i1, w1)) = wt.pair(x);
                    assert!(i0 < w_in && i1 < w_in);
                    (i0, w0, i1, w1)
                };
                assert!(w_out == 2 * w_in && src.len() % (h_in * w_in) == 0 && dst.len() == src.len() / (h_in * w_in) * h_out * w_out);
                let planes = src.len() / (h_in * w_in);
                let [o0, o1, e0, e1] = weights;
                // The edge outputs are the 2x pass's own formulas on a row clamped at its ends
                // (half-pixel): out[0] is an even output reading line[0] twice, out[w_out - 1]
                // an odd one reading line[w_in - 1] twice. Then every output is one lane of
                // [`resize_2x_dup`].
                let bits = |(i0, w0, i1, w1): (usize, f32, usize, f32)| (i0, w0.to_bits(), i1, w1.to_bits());
                if w_in % 8 == 0
                    && bits(edge(0)) == (0, e0, 0, e1)
                    && bits(edge(w_out - 1)) == (w_in - 1, o0, w_in - 1, o1)
                {
                    let w = weights.map(f32::from_bits);
                    let mut dup = vec![0f32; 2 * w_in + 2];
                    let (s, d, t) = (src.as_ptr(), dst.as_mut_ptr(), dup.as_mut_ptr());
                    // SAFETY: AVX and AVX2 checked above (has_avx); the asserts bound every row
                    // offset, the buffers hold `planes` whole planes in and out, and `dup` holds
                    // 2 * w_in + 2 values.
                    unsafe {
                        match w_in / 8 {
                            2 => resize_2x_dup::<2>(s, d, planes, h_in * w_in, 2, &rows, w, t),
                            4 => resize_2x_dup::<4>(s, d, planes, h_in * w_in, 4, &rows, w, t),
                            8 => resize_2x_dup::<8>(s, d, planes, h_in * w_in, 8, &rows, w, t),
                            b => resize_2x_dup::<0>(s, d, planes, h_in * w_in, b, &rows, w, t),
                        }
                    };
                    drop(out_view);
                    return Ok(tvec!(out.into_tvalue()));
                }
                // SAFETY: AVX checked above; the asserts bound every row offset and edge index,
                // and the buffers hold `planes` whole planes in and out.
                unsafe {
                    resize_2x_avx(
                        src.as_ptr(),
                        dst.as_mut_ptr(),
                        src.len() / (h_in * w_in),
                        h_in * w_in,
                        w_in,
                        &rows,
                        weights.map(f32::from_bits),
                        [edge(0), edge(w_out - 1)],
                        row.as_mut_ptr(),
                    )
                };
                drop(out_view);
                return Ok(tvec!(out.into_tvalue()));
            }
        }
        #[cfg(target_arch = "aarch64")]
        if let (Some(ht), Some(wt)) = (&self.h, &self.w) {
            let n_w = w_in / inner;
            let shapes_fit = w_in > 0
                && if inner == 1 { w_in.is_multiple_of(4) } else { inner.is_multiple_of(8) && n_w.is_multiple_of(2) };
            if let (true, Some([p, q])) = (shapes_fit, ht.mirrored(h_in).filter(|w| w[0] > 0.5 && wt.mirrored(n_w) == Some(*w))) {
                let (from, to) = (h_in * w_in, h_out * w_out_n);
                assert!(h_out == 2 * h_in && w_out_n == 2 * w_in);
                assert!(src.len() % from == 0 && dst.len() == src.len() / from * to);
                for (plane, out_plane) in src.chunks_exact(from).zip(dst.chunks_exact_mut(to)) {
                    for i in 0..h_in {
                        let at = |r: usize| plane[r * w_in..][..w_in].as_ptr();
                        let rows = [at(i.saturating_sub(1)), at(i), at((i + 1).min(h_in - 1))];
                        let d = out_plane[2 * i * w_out_n..][..2 * w_out_n].as_mut_ptr();
                        // SAFETY: NEON is always there on aarch64; each row holds w_in values,
                        // the two output rows 2 * w_in each, and the shapes were checked above.
                        unsafe {
                            if inner == 1 {
                                double_rows_chw_neon(rows, d, w_in, p, q)
                            } else {
                                double_rows_hwc_neon(rows, d, n_w, inner, p, q)
                            }
                        };
                    }
                }
                return Ok(tvec!(out.into_tvalue()));
            }
        }
        // The two edge outputs of an exact 2x W pass, looked up once rather than per row.
        let edges: Vec<(usize, (usize, f32), (usize, f32))> = match &self.w {
            Some(taps) if inner == 1 && taps.doubling.is_some() => {
                [0, w_out - 1].iter().map(|&x| { let (a, b) = taps.pair(x); (x, a, b) }).collect()
            }
            _ => Vec::new(),
        };
        for (plane, out_plane) in src.chunks_exact(h_in * w_in).zip(dst.chunks_exact_mut(h_out * w_out_n)) {
            for (y, out_row) in out_plane.chunks_exact_mut(w_out_n).enumerate() {
                let line: &[f32] = match &self.h {
                    None => &plane[y * w_in..][..w_in],
                    Some(taps) => {
                        match taps.pairs().is_some().then(|| taps.pair(y)) {
                            // The same two additions as the loop below, in one pass.
                            Some(((i0, w0), (i1, w1))) => {
                                let (a, b) = (&plane[i0 * w_in..][..w_in], &plane[i1 * w_in..][..w_in]);
                                blend_rows(a, b, w0, w1, &mut row, avx);
                            }
                            None => {
                                row.fill(0.0);
                                for (i, w) in taps.of(y) {
                                    for (d, s) in row.iter_mut().zip(&plane[i * w_in..][..w_in]) {
                                        *d += w * s;
                                    }
                                }
                            }
                        }
                        &row
                    }
                };
                match &self.w {
                    None => out_row.copy_from_slice(line),
                    Some(taps) if inner > 1 && taps.pairs().is_some() => {
                        // Channel last, two taps per output: each W position is a run of `inner`
                        // values, all of them the same two additions as the generic loop below,
                        // done over whole contiguous runs so they vectorize.
                        for (out_px, ((i0, w0), (i1, w1))) in out_row.chunks_exact_mut(inner).zip(taps.pairs().unwrap()) {
                            let (a, b) = (&line[i0 * inner..][..inner], &line[i1 * inner..][..inner]);
                            for ((d, a), b) in out_px.iter_mut().zip(a).zip(b) {
                                *d = (0.0 + w0 * a) + w1 * b;
                            }
                        }
                    }
                    Some(taps) if inner > 1 => {
                        // Channel last: each W position is a run of `inner` values, every one
                        // the same sum over its taps as below.
                        for (x, out_px) in out_row.chunks_exact_mut(inner).enumerate() {
                            for (ch, d) in out_px.iter_mut().enumerate() {
                                let mut acc = 0.0f32;
                                for (i, w) in taps.of(x) {
                                    acc += w * line[i * inner + ch];
                                }
                                *d = acc;
                            }
                        }
                    }
                    Some(taps) if taps.doubling.is_some() => {
                        // Exact 2x: outputs 1..2n-1 come in pairs, both reading inputs k and k+1
                        // with fixed weights, so the loop runs over neighbouring input pairs.
                        let weights = taps.doubling.unwrap().map(f32::from_bits);
                        let last = w_out - 1;
                        for &(x, (i0, w0), (i1, w1)) in &edges {
                            out_row[x] = (0.0 + w0 * line[i0]) + w1 * line[i1];
                        }
                        double_row(line, weights, &mut out_row[1..last], avx);
                    }
                    Some(taps) if taps.pairs().is_some() => {
                        for (d, ((i0, w0), (i1, w1))) in out_row.iter_mut().zip(taps.pairs().unwrap()) {
                            *d = (0.0 + w0 * line[i0]) + w1 * line[i1];
                        }
                    }
                    Some(taps) => {
                        for (x, d) in out_row.iter_mut().enumerate() {
                            let mut acc = 0.0f32;
                            for (i, w) in taps.of(x) {
                                acc += w * line[i];
                            }
                            *d = acc;
                        }
                    }
                }
            }
        }
        drop(out_view);
        Ok(tvec!(out.into_tvalue()))
    }
}

/// Two output rows of an exact 2x [`FastResize`] in both directions, from the input row they sit on
/// and the rows before and after it. Every output is `(0.0 + w0 * a) + w1 * b` with one near and
/// one far weight, so each value's two products are worked out once and shared by both outputs
/// that read them. The 0.0 only turns a sum of two negative zeros into a positive one, which
/// adding it to the near product does as well, whichever of the two comes first. The W pass can
/// leave it out: no value of the H pass is a negative zero, and a near weight above one half
/// rounds none of them to zero.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn double_h_neon(
    [a, b, c]: [*const f32; 3],
    at: usize,
    p: std::arch::aarch64::float32x4_t,
    q: std::arch::aarch64::float32x4_t,
) -> [std::arch::aarch64::float32x4_t; 2] {
    use std::arch::aarch64::*;
    unsafe {
        let near = vaddq_f32(vdupq_n_f32(0.0), vmulq_f32(p, vld1q_f32(b.add(at))));
        [
            vaddq_f32(vmulq_f32(q, vld1q_f32(a.add(at))), near),
            vaddq_f32(near, vmulq_f32(q, vld1q_f32(c.add(at)))),
        ]
    }
}

/// [`double_h_neon`] and then the W pass, for rows of `w` single values (a multiple of 4).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn double_rows_chw_neon(rows: [*const f32; 3], out: *mut f32, w: usize, p: f32, q: f32) {
    use std::arch::aarch64::*;
    unsafe {
        let (vp, vq) = (vdupq_n_f32(p), vdupq_n_f32(q));
        let line = |k: usize| {
            let l = double_h_neon(rows, k, vp, vq);
            (l.map(|x| vmulq_f32(vp, x)), l.map(|x| vmulq_f32(vq, x)))
        };
        let put = |k: usize, even: [float32x4_t; 2], near: [float32x4_t; 2], after: [float32x4_t; 2]| {
            vst2q_f32(out.add(2 * k), float32x4x2_t(even[0], vaddq_f32(near[0], after[0])));
            vst2q_f32(out.add(2 * k + 2 * w), float32x4x2_t(even[1], vaddq_f32(near[1], after[1])));
        };
        // Stores the outputs of inputs `k..k + 4` and works out those of the next four as far as
        // they go: their even outputs, near and far products. No far product outlives the next.
        let step = |k: usize, (even, near, far): ([float32x4_t; 2], [float32x4_t; 2], [float32x4_t; 2])| {
            let (near1, far1) = line(k + 4);
            put(k, even, near, [vextq_f32::<1>(far[0], far1[0]), vextq_f32::<1>(far[1], far1[1])]);
            let even1 = [
                vaddq_f32(vextq_f32::<3>(far[0], far1[0]), near1[0]),
                vaddq_f32(vextq_f32::<3>(far[1], far1[1]), near1[1]),
            ];
            (even1, near1, far1)
        };
        let (near, far) = line(0);
        let first = |far| vextq_f32::<3>(vdupq_laneq_f32::<0>(far), far);
        let mut carried = ([vaddq_f32(first(far[0]), near[0]), vaddq_f32(first(far[1]), near[1])], near, far);
        let mut k = 0;
        // Two steps a turn, so the carried values change registers without copies.
        while k + 8 < w {
            carried = step(k + 4, step(k, carried));
            k += 8;
        }
        if k + 4 < w {
            carried = step(k, carried);
            k += 4;
        }
        let (even, near, far) = carried;
        let last = |far| vextq_f32::<1>(far, vdupq_laneq_f32::<3>(far));
        put(k, even, near, [last(far[0]), last(far[1])]);
    }
}

/// [`double_h_neon`] and then the W pass, for rows of `w` positions (an even count) of `inner`
/// channels (a multiple of 8), eight channels at a time.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn double_rows_hwc_neon(rows: [*const f32; 3], out: *mut f32, w: usize, inner: usize, p: f32, q: f32) {
    use std::arch::aarch64::*;
    unsafe {
        let (vp, vq) = (vdupq_n_f32(p), vdupq_n_f32(q));
        let row = 2 * w * inner;
        for c in (0..inner).step_by(8) {
            // Near and far products of one position: channels 0..4 and 4..8 of the upper output
            // row, then of the lower one.
            let line = |k: usize| {
                let l = double_h_neon(rows, k * inner + c, vp, vq);
                let h = double_h_neon(rows, k * inner + c + 4, vp, vq);
                let x = [l[0], h[0], l[1], h[1]];
                (x.map(|x| vmulq_f32(vp, x)), x.map(|x| vmulq_f32(vq, x)))
            };
            let put = |x: usize, a: [float32x4_t; 4], b: [float32x4_t; 4]| {
                let d = out.add(x * inner + c);
                let (d0, d1) = (vaddq_f32(a[0], b[0]), vaddq_f32(a[1], b[1]));
                let (d2, d3) = (vaddq_f32(a[2], b[2]), vaddq_f32(a[3], b[3]));
                vst1q_f32(d, d0);
                vst1q_f32(d.add(4), d1);
                vst1q_f32(d.add(row), d2);
                vst1q_f32(d.add(row + 4), d3);
            };
            let (mut near, mut far) = line(0);
            put(0, far, near);
            let mut k = 1;
            // Two positions a turn, so the carried products change registers without copies.
            while k + 1 < w {
                let (near1, far1) = line(k);
                put(2 * k - 1, near, far1);
                put(2 * k, far, near1);
                (near, far) = line(k + 1);
                put(2 * k + 1, near1, far);
                put(2 * k + 2, far1, near);
                k += 2;
            }
            let (near1, far1) = line(k);
            put(2 * k - 1, near, far1);
            put(2 * k, far, near1);
            put(2 * k + 1, near1, far1);
        }
    }
}

/// `d = (0.0 + w0 * a) + w1 * b` for each element, the H pass of [`FastResize`]: separate multiply
/// and add in that order, eight lanes at a time when AVX is there.
fn blend_rows(a: &[f32], b: &[f32], w0: f32, w1: f32, d: &mut [f32], avx: bool) {
    let n = d.len();
    assert!(a.len() == n && b.len() == n);
    #[cfg(target_arch = "x86_64")]
    if avx && n >= 8 {
        // SAFETY: AVX checked by the caller; every access is within the n-long slices.
        unsafe { blend_rows_avx(a.as_ptr(), b.as_ptr(), w0, w1, d.as_mut_ptr(), n) };
        return;
    }
    let _ = avx;
    for ((d, a), b) in d.iter_mut().zip(a).zip(b) {
        *d = (0.0 + w0 * a) + w1 * b;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn blend_rows_avx(a: *const f32, b: *const f32, w0: f32, w1: f32, d: *mut f32, n: usize) {
    use std::arch::x86_64::*;
    let (zero, v0, v1) = (_mm256_setzero_ps(), _mm256_set1_ps(w0), _mm256_set1_ps(w1));
    let at = |i: usize| {
        let x = _mm256_add_ps(zero, _mm256_mul_ps(v0, _mm256_loadu_ps(a.add(i))));
        _mm256_storeu_ps(d.add(i), _mm256_add_ps(x, _mm256_mul_ps(v1, _mm256_loadu_ps(b.add(i)))));
    };
    let mut i = 0;
    while i + 8 <= n {
        at(i);
        i += 8;
    }
    if i < n {
        // One overlapping vector for the tail: it rewrites the same values.
        at(n - 8);
    }
}

/// The interior of an exact 2x W pass of [`FastResize`]: for each neighbouring input pair
/// `t = line[k], line[k + 1]`, `out[2k] = (0.0 + o0 * t0) + o1 * t1` and
/// `out[2k + 1] = (0.0 + e0 * t0) + e1 * t1`, with `weights = [o0, o1, e0, e1]`.
fn double_row(line: &[f32], weights: [f32; 4], out: &mut [f32], avx: bool) {
    let n = line.len() - 1;
    assert!(out.len() == 2 * n);
    #[cfg(target_arch = "x86_64")]
    if avx && n >= 8 {
        // SAFETY: AVX checked by the caller; reads line[..n + 1] and writes out[..2n].
        unsafe { double_row_avx(line.as_ptr(), weights, out.as_mut_ptr(), n) };
        return;
    }
    let _ = avx;
    let [o0, o1, e0, e1] = weights;
    for (o, t) in out.chunks_exact_mut(2).zip(line.windows(2)) {
        o[0] = (0.0 + o0 * t[0]) + o1 * t[1];
        o[1] = (0.0 + e0 * t[0]) + e1 * t[1];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn double_row_avx(line: *const f32, [o0, o1, e0, e1]: [f32; 4], out: *mut f32, n: usize) {
    use std::arch::x86_64::*;
    let zero = _mm256_setzero_ps();
    let (vo0, vo1, ve0, ve1) = (_mm256_set1_ps(o0), _mm256_set1_ps(o1), _mm256_set1_ps(e0), _mm256_set1_ps(e1));
    let at = |k: usize| {
        let t0 = _mm256_loadu_ps(line.add(k));
        let t1 = _mm256_loadu_ps(line.add(k + 1));
        let odd = _mm256_add_ps(_mm256_add_ps(zero, _mm256_mul_ps(vo0, t0)), _mm256_mul_ps(vo1, t1));
        let even = _mm256_add_ps(_mm256_add_ps(zero, _mm256_mul_ps(ve0, t0)), _mm256_mul_ps(ve1, t1));
        // [o0 e0 o1 e1 | o4 e4 o5 e5] and [o2 e2 o3 e3 | o6 e6 o7 e7].
        let lo = _mm256_unpacklo_ps(odd, even);
        let hi = _mm256_unpackhi_ps(odd, even);
        _mm256_storeu_ps(out.add(2 * k), _mm256_permute2f128_ps::<0x20>(lo, hi));
        _mm256_storeu_ps(out.add(2 * k + 8), _mm256_permute2f128_ps::<0x31>(lo, hi));
    };
    let mut k = 0;
    while k + 8 <= n {
        at(k);
        k += 8;
    }
    if k < n {
        // One overlapping block for the tail: it rewrites the same values.
        at(n - 8);
    }
}

/// Input offset and weight of both taps of one output row: `(i0 * w_in, w0, i1 * w_in, w1)`.
#[cfg(target_arch = "x86_64")]
type RowTaps = (usize, f32, usize, f32);

/// [`FastResize`] for two taps per output row and an exact 2x W pass: per output row, the H
/// blend `(0.0 + w0 * a) + w1 * b` into `row`, then the 2x W pass of [`double_row`] and the two
/// edge outputs, each `(0.0 + w0 * line[i0]) + w1 * line[i1]`. The same operations as the
/// general eval, eight lanes at a time. Needs `w_in >= 9`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
#[allow(clippy::too_many_arguments)]
unsafe fn resize_2x_avx(
    src: *const f32,
    dst: *mut f32,
    planes: usize,
    plane_in: usize,
    w_in: usize,
    rows: &[RowTaps],
    [o0, o1, e0, e1]: [f32; 4],
    edges: [(usize, f32, usize, f32); 2],
    row: *mut f32,
) {
    use std::arch::x86_64::*;
    let zero = _mm256_setzero_ps();
    let (vo0, vo1, ve0, ve1) = (_mm256_set1_ps(o0), _mm256_set1_ps(o1), _mm256_set1_ps(e0), _mm256_set1_ps(e1));
    let w_out = 2 * w_in;
    let n = w_in - 1;
    let mut out = dst;
    for p in 0..planes {
        let plane = src.add(p * plane_in);
        for &(a0, w0, a1, w1) in rows {
            let (a, b) = (plane.add(a0), plane.add(a1));
            let (v0, v1) = (_mm256_set1_ps(w0), _mm256_set1_ps(w1));
            let blend = |i: usize| {
                let x = _mm256_add_ps(zero, _mm256_mul_ps(v0, _mm256_loadu_ps(a.add(i))));
                _mm256_storeu_ps(row.add(i), _mm256_add_ps(x, _mm256_mul_ps(v1, _mm256_loadu_ps(b.add(i)))));
            };
            let mut i = 0;
            while i + 8 <= w_in {
                blend(i);
                i += 8;
            }
            if i < w_in {
                blend(w_in - 8);
            }
            let inner = out.add(1);
            let double = |k: usize| {
                let t0 = _mm256_loadu_ps(row.add(k));
                let t1 = _mm256_loadu_ps(row.add(k + 1));
                let odd = _mm256_add_ps(_mm256_add_ps(zero, _mm256_mul_ps(vo0, t0)), _mm256_mul_ps(vo1, t1));
                let even = _mm256_add_ps(_mm256_add_ps(zero, _mm256_mul_ps(ve0, t0)), _mm256_mul_ps(ve1, t1));
                let lo = _mm256_unpacklo_ps(odd, even);
                let hi = _mm256_unpackhi_ps(odd, even);
                _mm256_storeu_ps(inner.add(2 * k), _mm256_permute2f128_ps::<0x20>(lo, hi));
                _mm256_storeu_ps(inner.add(2 * k + 8), _mm256_permute2f128_ps::<0x31>(lo, hi));
            };
            let mut k = 0;
            while k + 8 <= n {
                double(k);
                k += 8;
            }
            if k < n {
                double(n - 8);
            }
            for (x, (i0, w0, i1, w1)) in [(0, edges[0]), (w_out - 1, edges[1])] {
                *out.add(x) = (0.0 + w0 * *row.add(i0)) + w1 * *row.add(i1);
            }
            out = out.add(w_out);
        }
    }
}

/// [`resize_2x_avx`] for `w_in = 8 * blocks` when the two edge outputs are the 2x pass's
/// formulas on the row clamped at its ends: `out[0] = (0.0 + e0 * r[0]) + e1 * r[0]` and
/// `out[w_out - 1] = (0.0 + o0 * r[w_in - 1]) + o1 * r[w_in - 1]`. Each H-blended row `r` (same
/// operations as [`resize_2x_avx`]) is written duplicated to `dup`, `dup[q] = r[(q - 1) / 2]`
/// with `r[-1] = r[0]` and `r[w_in] = r[w_in - 1]`, so output `p` is
/// `(0.0 + wa[p] * dup[p]) + wb[p] * dup[p + 2]` with `wa = [e0, o0, ..]`, `wb = [e1, o1, ..]`:
/// the edges and every interior output, each with its own weights, eight to a vector in place.
/// `B` is `blocks` when it is a constant (fully unrolled rows), or 0 for any other count.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn resize_2x_dup<const B: usize>(
    src: *const f32,
    dst: *mut f32,
    planes: usize,
    plane_in: usize,
    blocks: usize,
    rows: &[RowTaps],
    [o0, o1, e0, e1]: [f32; 4],
    dup: *mut f32,
) {
    use std::arch::x86_64::*;
    let blocks = if B > 0 { B } else { blocks };
    let zero = _mm256_setzero_ps();
    let wa = _mm256_setr_ps(e0, o0, e0, o0, e0, o0, e0, o0);
    let wb = _mm256_setr_ps(e1, o1, e1, o1, e1, o1, e1, o1);
    let lo = _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3);
    let hi = _mm256_setr_epi32(4, 4, 5, 5, 6, 6, 7, 7);
    let (w_in, w_out) = (8 * blocks, 16 * blocks);
    let mut out = dst;
    for p in 0..planes {
        let plane = src.add(p * plane_in);
        for &(a0, w0, a1, w1) in rows {
            let (a, b) = (plane.add(a0), plane.add(a1));
            let (v0, v1) = (_mm256_set1_ps(w0), _mm256_set1_ps(w1));
            for m in 0..blocks {
                let x = _mm256_add_ps(zero, _mm256_mul_ps(v0, _mm256_loadu_ps(a.add(8 * m))));
                let r = _mm256_add_ps(x, _mm256_mul_ps(v1, _mm256_loadu_ps(b.add(8 * m))));
                if m == 0 {
                    _mm_store_ss(dup, _mm256_castps256_ps128(r));
                }
                _mm256_storeu_ps(dup.add(1 + 16 * m), _mm256_permutevar8x32_ps(r, lo));
                _mm256_storeu_ps(dup.add(9 + 16 * m), _mm256_permutevar8x32_ps(r, hi));
            }
            *dup.add(2 * w_in + 1) = *dup.add(2 * w_in);
            for q in 0..w_out / 8 {
                let x = _mm256_add_ps(zero, _mm256_mul_ps(wa, _mm256_loadu_ps(dup.add(8 * q))));
                _mm256_storeu_ps(out.add(8 * q), _mm256_add_ps(x, _mm256_mul_ps(wb, _mm256_loadu_ps(dup.add(8 * q + 2)))));
            }
            out = out.add(w_out);
        }
    }
}

impl TypedOp for FastResize {
    as_op!();

    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        Ok(tvec!(inputs[0].datum_type.fact(self.output_shape())))
    }
}

/// Replaces each `DeconvSum` that ends a 2x2, stride-2 NCHW `ConvTranspose` (no padding,
/// dilation, adjustment or groups: each output pixel gets exactly one tap) with
/// [`DeconvScatter2x2`]. tract's own eval zero-fills the output, then writes `gemm + bias` into
/// each pixel; the replacement writes the same sums into an uninitialized tensor.
fn swap_in_deconv_scatter(model: &mut TypedModel) -> Result<usize> {
    let mut swaps = 0;
    for id in model.eval_order()? {
        let node = &model.nodes[id];
        if node.op.name() != "DeconvSum" || node.inputs.len() != 2 {
            continue;
        }
        // DeconvSum is private to tract-core: its Debug output is the way to read its geometry.
        let debug = format!("{:?}", node.op);
        let expected = [
            "data_format: NCHW,",
            "kernel_shape: [2, 2],",
            "strides: Some([2, 2]),",
            "adjustments: [0, 0],",
            "group: 1 }",
        ];
        let no_dilation = debug.contains("dilations: Some([1, 1]),") || debug.contains("dilations: None,");
        let no_padding = debug.contains("padding: Explicit([0, 0], [0, 0]),") || debug.contains("padding: Valid,");
        if !no_padding || !no_dilation || !expected.iter().all(|e| debug.contains(e)) {
            continue;
        }
        let (gemm, bias) = (model.outlet_fact(node.inputs[0])?, model.outlet_fact(node.inputs[1])?);
        let out = &node.outputs[0].fact;
        let (Some(g), Some(b), Some(o)) = (gemm.shape.as_concrete(), bias.shape.as_concrete(), out.shape.as_concrete()) else {
            continue;
        };
        let f32s = gemm.datum_type == f32::datum_type() && bias.datum_type == f32::datum_type() && out.datum_type == f32::datum_type();
        if !f32s || o.len() != 4 || g.len() != 3 || b.len() != 4 || o[2] % 2 != 0 || o[3] % 2 != 0 {
            continue;
        }
        let (n, c, ih, iw) = (o[0], o[1], o[2] / 2, o[3] / 2);
        let bias_ok = b[0] == 1 && b[2] == 1 && b[3] == 1 && (b[1] == 1 || b[1] == c);
        if g != [n, c * 4, ih * iw] || !bias_ok {
            continue;
        }
        let op = DeconvScatter2x2 { output: o.to_vec(), bias_per_channel: b[1] == c && c != 1, sigmoid: false };
        let mut patch = TypedModelPatch::default();
        let taps = patch.taps(model, &node.inputs)?;
        let wire = patch.wire_node(&node.name, op, &taps)?;
        patch.shunt_outside(model, id.into(), wire[0])?;
        patch.apply(model)?;
        swaps += 1;
    }
    Ok(swaps)
}

/// tract's non-overlapping `DeconvSum` for a 2x2 kernel at stride 2 in NCHW: the gemm is
/// `N, C * 4, H * W` with taps in `ky * 2 + kx` order, and output pixel `(2y + ky, 2x + kx)` of
/// channel `c` is `gemm[n][c * 4 + ky * 2 + kx][y * W + x] + bias[c]`, one addition per pixel.
#[derive(Clone, Debug, Hash, PartialEq, Eq)]
struct DeconvScatter2x2 {
    output: Vec<usize>,
    bias_per_channel: bool,
    /// A sigmoid that alone read the output, folded in by [`fuse_sigmoids`]: each value goes
    /// through [`sigmoid_fma`] before it is stored.
    sigmoid: bool,
}

impl Op for DeconvScatter2x2 {
    fn name(&self) -> StaticName {
        "DeconvScatter2x2".into()
    }

    op_as_typed_op!();
}

impl EvalOp for DeconvScatter2x2 {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let (n, c, oh, ow) = (self.output[0], self.output[1], self.output[2], self.output[3]);
        let (ih, iw) = (oh / 2, ow / 2);
        let plane = ih * iw;
        let contiguous = |t: &Tensor| t.strides() == &*Tensor::natural_strides(t.shape()) && t.len() == t.shape().iter().product::<usize>();
        let gemm_owned;
        let gemm: &Tensor = if contiguous(&inputs[0]) {
            &inputs[0]
        } else {
            gemm_owned = inputs[0].to_plain_array_view::<f32>()?.as_standard_layout().into_owned().into_tensor();
            &gemm_owned
        };
        let gv = gemm.try_as_plain_ram()?;
        let bv = inputs[1].try_as_plain_ram()?;
        let (g, b) = (gv.as_slice::<f32>()?, bv.as_slice::<f32>()?);
        ensure!(g.len() == n * c * 4 * plane, "DeconvScatter2x2 gemm size changed");
        ensure!(b.len() == if self.bias_per_channel { c } else { 1 }, "DeconvScatter2x2 bias size changed");
        // SAFETY: f32 has no invalid bit patterns, and every output is written below.
        let mut out = unsafe { Tensor::uninitialized::<f32>(&self.output)? };
        {
            let mut ov = out.try_as_plain_ram_mut()?;
            let o = ov.as_slice_mut::<f32>()?;
            let avx = has_avx();
            for (nc, (g, o)) in g.chunks_exact(4 * plane).zip(o.chunks_exact_mut(oh * ow)).enumerate() {
                let bias = if self.bias_per_channel { b[nc % c] } else { b[0] };
                for (oy, row) in o.chunks_exact_mut(ow).enumerate() {
                    let (iy, ky) = (oy / 2, oy % 2);
                    let even = &g[2 * ky * plane + iy * iw..][..iw];
                    let odd = &g[(2 * ky + 1) * plane + iy * iw..][..iw];
                    #[cfg_attr(not(target_arch = "x86_64"), allow(unused_mut))]
                    let mut done = 0;
                    #[cfg(target_arch = "x86_64")]
                    if self.sigmoid {
                        // SAFETY: AVX and FMA checked when the sigmoid was folded; reads
                        // even/odd[..iw] and writes row[..2 * iw].
                        done = unsafe { scatter_pairs_sigmoid(even.as_ptr(), odd.as_ptr(), bias, row.as_mut_ptr(), iw) };
                    } else if avx {
                        // SAFETY: AVX checked; reads even/odd[..iw] and writes row[..2 * iw].
                        done = unsafe { scatter_pairs_avx(even.as_ptr(), odd.as_ptr(), bias, row.as_mut_ptr(), iw) };
                    }
                    let _ = avx;
                    for ((pair, &e), &d) in row[2 * done..].chunks_exact_mut(2).zip(&even[done..]).zip(&odd[done..]) {
                        pair[0] = e + bias;
                        pair[1] = d + bias;
                        if self.sigmoid {
                            pair[0] = sigmoid_fma_scalar(pair[0]);
                            pair[1] = sigmoid_fma_scalar(pair[1]);
                        }
                    }
                }
            }
        }
        Ok(tvec!(out.into_tvalue()))
    }
}

/// `row[2x] = even[x] + bias`, `row[2x + 1] = odd[x] + bias` for the first `8 * (n / 8)` values
/// of `x`, eight at a time; returns how many it did.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn scatter_pairs_avx(even: *const f32, odd: *const f32, bias: f32, row: *mut f32, n: usize) -> usize {
    use std::arch::x86_64::*;
    let b = _mm256_set1_ps(bias);
    let mut x = 0;
    while x + 8 <= n {
        let e = _mm256_add_ps(_mm256_loadu_ps(even.add(x)), b);
        let o = _mm256_add_ps(_mm256_loadu_ps(odd.add(x)), b);
        let lo = _mm256_unpacklo_ps(e, o);
        let hi = _mm256_unpackhi_ps(e, o);
        _mm256_storeu_ps(row.add(2 * x), _mm256_permute2f128_ps::<0x20>(lo, hi));
        _mm256_storeu_ps(row.add(2 * x + 8), _mm256_permute2f128_ps::<0x31>(lo, hi));
        x += 8;
    }
    x
}

/// [`scatter_pairs_avx`] with [`sigmoid_fma`] applied to each sum before it is stored.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,fma")]
unsafe fn scatter_pairs_sigmoid(even: *const f32, odd: *const f32, bias: f32, row: *mut f32, n: usize) -> usize {
    use std::arch::x86_64::*;
    let b = _mm256_set1_ps(bias);
    let mut x = 0;
    while x + 8 <= n {
        let e = sigmoid_fma(_mm256_add_ps(_mm256_loadu_ps(even.add(x)), b));
        let o = sigmoid_fma(_mm256_add_ps(_mm256_loadu_ps(odd.add(x)), b));
        let lo = _mm256_unpacklo_ps(e, o);
        let hi = _mm256_unpackhi_ps(e, o);
        _mm256_storeu_ps(row.add(2 * x), _mm256_permute2f128_ps::<0x20>(lo, hi));
        _mm256_storeu_ps(row.add(2 * x + 8), _mm256_permute2f128_ps::<0x31>(lo, hi));
        x += 8;
    }
    x
}

impl TypedOp for DeconvScatter2x2 {
    as_op!();

    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        Ok(tvec!(inputs[0].datum_type.fact(&self.output)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segmentation_size_keeps_aspect_on_a_16_pixel_grid() {
        // Source: the build request's lever list, 128, 192 and 256 on the long side, for a
        // 720p frame.
        assert_eq!(segmentation_size(1280, 720, 256), (256, 144));
        assert_eq!(segmentation_size(1280, 720, 192), (192, 112));
        assert_eq!(segmentation_size(1280, 720, 128), (128, 80));
        assert_eq!(segmentation_size(720, 1280, 256), (144, 256));
    }

    #[test]
    fn downscale_averages_each_footprint() {
        // A 4x2 frame downscaled to 2x1: each output pixel averages a 2x2 footprint. Only red
        // varies: the left footprint holds 255, 51, 102 and 0, mean 102 = 0.4 of 255; the
        // right one 0, 0, 0 and 204, mean 51 = 0.2.
        let red = [[255u8, 51, 0, 0], [102, 0, 0, 204]];
        let rgba: Vec<u8> = red.iter().flatten().flat_map(|&r| [r, 0, 0, 255]).collect();
        let frame = Frame::new(4, 2, rgba).unwrap();
        let out = downscale_planar(&frame, 2, 1);
        let expected = [0.4, 0.2, 0.0, 0.0, 0.0, 0.0];
        assert!(out.iter().zip(expected).all(|(a, b)| (a - b).abs() < 1e-6), "{out:?}");
    }

    /// FastResize gives tract's own Resize result to the bit, for the decoder's 2x upsamples and
    /// for odd sizes, on values of both signs that include negative zeros.
    #[test]
    fn fast_resize_matches_tract_to_the_bit() {
        let op = linear_resize(&pb::NodeProto {
            attribute: vec![pb::AttributeProto { name: "mode".into(), s: b"linear".to_vec(), ..Default::default() }],
            ..Default::default()
        })
        .unwrap();
        for &(c, hi, wi, ho, wo) in &[
            (5, 9, 16, 18, 32),
            (3, 18, 32, 36, 64),
            (2, 5, 9, 9, 17),
            (2, 4, 7, 4, 13),
            (1, 6, 8, 11, 8),
            (2, 8, 8, 16, 16),
            (2, 9, 9, 18, 18),
            (2, 13, 17, 26, 34),
            (2, 16, 25, 32, 50),
            (2, 32, 32, 64, 64),
            (1, 36, 64, 72, 128),
            (1, 33, 63, 66, 126),
            (1, 7, 15, 14, 30),
            (1, 5, 23, 11, 46),
        ] {
            let mut seed = 0x9e3779b9u32;
            let values: Vec<f32> = (0..c * hi * wi)
                .map(|k| {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    if k % 11 == 0 { -0.0 } else { (seed as f32 / u32::MAX as f32 - 0.5) * 7.0 }
                })
                .collect();
            let input = tract_ndarray::Array4::from_shape_vec((1, c, hi, wi), values).unwrap().into_tensor();
            let sizes = tract_ndarray::arr1(&[1i64, c as i64, ho as i64, wo as i64]).into_tensor();
            let expected = op.eval(&EvalContext::out_of_plan(), tvec!(input.clone().into(), sizes.into())).unwrap();
            let fast = FastResize::new(&op, &[1, c, hi, wi], &[1, c, ho, wo]).unwrap().unwrap();
            let got = fast.eval(&EvalContext::out_of_plan(), tvec!(input.clone().into())).unwrap();
            let bits = |t: &Tensor| {
                t.try_as_plain_ram().unwrap().as_slice::<f32>().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            };
            assert_eq!(got[0].shape(), expected[0].shape());
            assert_eq!(bits(&got[0]), bits(&expected[0]), "{c}x{hi}x{wi} to {ho}x{wo}");
            // The same values channel last (HWC), as tract lays them out on arm64.
            let hwc = input.into_shape(&[c, hi, wi]).unwrap().permute_axes(&[1, 2, 0]).unwrap();
            let sizes = tract_ndarray::arr1(&[ho as i64, wo as i64, c as i64]).into_tensor();
            let expected = op.eval(&EvalContext::out_of_plan(), tvec!(hwc.clone().into(), sizes.into())).unwrap();
            let fast = FastResize::new(&op, &[hi, wi, c], &[ho, wo, c]).unwrap().unwrap();
            assert_eq!(fast.axis, 0);
            let got = fast.eval(&EvalContext::out_of_plan(), tvec!(hwc.into())).unwrap();
            assert_eq!(got[0].shape(), expected[0].shape());
            assert_eq!(bits(&got[0]), bits(&expected[0]), "HWC {hi}x{wi}x{c} to {ho}x{wo}");
        }
    }

    /// FastResize's in-place 2x path (resize_2x_dup: the edge outputs as lanes of the 2x pass,
    /// rows unrolled for 16, 32 and 64 wide inputs, a loop for other multiples of 8) gives
    /// tract's own Resize to the bit, on values that include negative zeros, infinities and
    /// values that overflow when weighted.
    #[test]
    fn fast_resize_2x_dup_matches_tract_to_the_bit() {
        let op = linear_resize(&pb::NodeProto {
            attribute: vec![pb::AttributeProto { name: "mode".into(), s: b"linear".to_vec(), ..Default::default() }],
            ..Default::default()
        })
        .unwrap();
        for &(c, hi, wi) in &[(3, 9, 16), (2, 18, 32), (1, 36, 64), (2, 4, 8), (2, 5, 24), (1, 3, 40), (1, 2, 128), (1, 1, 16)] {
            let mut seed = 0x2545f491u32;
            let values: Vec<f32> = (0..c * hi * wi)
                .map(|k| {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    match k % 13 {
                        0 => -0.0,
                        5 => f32::INFINITY,
                        9 => f32::MAX,
                        _ => (seed as f32 / u32::MAX as f32 - 0.5) * 7.0,
                    }
                })
                .collect();
            let (ho, wo) = (2 * hi, 2 * wi);
            let input = tract_ndarray::Array4::from_shape_vec((1, c, hi, wi), values).unwrap().into_tensor();
            let sizes = tract_ndarray::arr1(&[1i64, c as i64, ho as i64, wo as i64]).into_tensor();
            let expected = op.eval(&EvalContext::out_of_plan(), tvec!(input.clone().into(), sizes.into())).unwrap();
            let fast = FastResize::new(&op, &[1, c, hi, wi], &[1, c, ho, wo]).unwrap().unwrap();
            let got = fast.eval(&EvalContext::out_of_plan(), tvec!(input.into())).unwrap();
            let bits = |t: &Tensor| t.try_as_plain_ram().unwrap().as_slice::<f32>().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&got[0]), bits(&expected[0]), "{c}x{hi}x{wi} to {ho}x{wo}");
        }
    }

    /// The NEON 2x path gives tract's own Resize to the bit, channel first and channel last, on
    /// values that include negative zeros, subnormals, infinities and values that overflow.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn double_rows_neon_matches_tract_to_the_bit() {
        let op = linear_resize(&pb::NodeProto {
            attribute: vec![pb::AttributeProto { name: "mode".into(), s: b"linear".to_vec(), ..Default::default() }],
            ..Default::default()
        })
        .unwrap();
        let shapes: &[(usize, [usize; 3])] = &[
            (1, [3, 9, 16]),
            (1, [2, 2, 4]),
            (1, [1, 7, 12]),
            (0, [36, 64, 16]),
            (0, [18, 32, 24]),
            (0, [3, 2, 8]),
            (0, [2, 6, 40]),
        ];
        for &(axis, shape) in shapes {
            for zeros in [false, true] {
                let mut seed = 0x2545f491u32;
                let values: Vec<f32> = (0..shape.iter().product::<usize>())
                    .map(|k| {
                        seed ^= seed << 13;
                        seed ^= seed >> 17;
                        seed ^= seed << 5;
                        match seed % 97 {
                            _ if zeros && !seed.is_multiple_of(3) => -0.0,
                            0 if k % 2 == 0 => f32::INFINITY,
                            5 => f32::MAX,
                            7..=20 => f32::from_bits(0x8000_0000 | (seed >> 24)),
                            21..=40 => -0.0,
                            _ => (seed as f32 / u32::MAX as f32 - 0.5) * 7.0,
                        }
                    })
                    .collect();
                let mut to = shape;
                to[axis] *= 2;
                to[axis + 1] *= 2;
                let input = Tensor::from_shape(&shape, &values).unwrap();
                let sizes = tract_ndarray::arr1(&to.map(|d| d as i64)).into_tensor();
                let expected = op.eval(&EvalContext::out_of_plan(), tvec!(input.clone().into(), sizes.into())).unwrap();
                let fast = FastResize::new(&op, &shape, &to).unwrap().unwrap();
                assert_eq!(fast.axis, axis);
                assert_eq!(fast.h.as_ref().unwrap().mirrored(shape[axis]), Some([0.75, 0.25]));
                assert_eq!(fast.w.as_ref().unwrap().mirrored(shape[axis + 1]), Some([0.75, 0.25]));
                let got = fast.eval(&EvalContext::out_of_plan(), tvec!(input.into())).unwrap();
                assert_eq!(got[0].shape(), expected[0].shape());
                let values = |t: &Tensor| t.try_as_plain_ram().unwrap().as_slice::<f32>().unwrap().to_vec();
                for (i, (g, e)) in values(&got[0]).iter().zip(values(&expected[0])).enumerate() {
                    assert!(g.to_bits() == e.to_bits() || (g.is_nan() && e.is_nan()), "{shape:?} at {i}: {g} for {e}");
                }
            }
        }
    }

    /// The unrolled AVX2 even/odd split gives each value to the right half, for every block count
    /// around its four-step unroll.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn deinterleave_avx2_matches_scalar_to_the_bit() {
        if !has_avx() {
            return;
        }
        for n16 in 0..11 {
            let x: Vec<f32> = (0..16 * n16 + 16).map(|i| i as f32 * 1.5 - 7.0).collect();
            let (mut even, mut odd) = (vec![f32::NAN; 8 * n16 + 8], vec![f32::NAN; 8 * n16 + 8]);
            // SAFETY: AVX2 checked; 16 * n16 values in, 8 * n16 out of each half.
            unsafe { deinterleave_avx2(x.as_ptr(), even.as_mut_ptr(), odd.as_mut_ptr(), n16) };
            for j in 0..8 * n16 {
                assert_eq!((even[j].to_bits(), odd[j].to_bits()), (x[2 * j].to_bits(), x[2 * j + 1].to_bits()), "n16 {n16} at {j}");
            }
            assert!(even[8 * n16].is_nan() && odd[8 * n16].is_nan(), "n16 {n16} wrote past its end");
        }
    }

    /// The depthwise layout check reads tract's own description of each conv.
    #[test]
    fn depthwise_layout_is_read_from_tract() {
        let geometry = |i: &str, o: &str| vec![format!("Concrete(ConcretePoolGeometry {{ input_shape: {i} (strides: 1), patch: input: 2,2, output_shape: {o} (strides: 1) }})")];
        assert!(depthwise_is_channel_first(&geometry("CHW 16,72,128", "CHW 16,36,64")));
        assert!(depthwise_is_channel_first(&geometry("NCHW 1,16,72,128", "NCHW 1,16,72,128")));
        assert!(!depthwise_is_channel_first(&geometry("HWC 72,128,16", "HWC 36,64,16")));
        assert!(!depthwise_is_channel_first(&geometry("NHWC 1,72,128,16", "NHWC 1,36,64,16")));
        assert!(!depthwise_is_channel_first(&[]));
    }

    /// Every decoder Resize of the shipped model is swapped for FastResize at the bench's size.
    #[test]
    fn shipped_model_runs_fast_resize() {
        let proto = onnx_loader().proto_model_for_path(Path::new("assets/selfie_segmentation_landscape.onnx")).unwrap();
        let mut sized = proto.clone();
        retarget_decoder(&mut sized, native_input_size(&proto).unwrap(), (256, 144)).unwrap();
        let mut model = onnx_loader()
            .model_for_proto_model(&sized)
            .unwrap()
            .with_input_fact(0, f32::fact([1, 3, 144, 256]).into())
            .unwrap()
            .into_optimized()
            .unwrap();
        assert_eq!(swap_in_fast_resize(&sized, &mut model).unwrap(), 3);
        assert!(model.nodes.iter().all(|n| n.op.name() != "Resize"));
        assert_eq!(swap_in_fast_depthwise(&sized, &mut model).unwrap(), if cfg!(target_arch = "x86_64") { 11 } else { 0 });
        swap_in_fast_spatial(&sized, &mut model).unwrap();
        let owned = swap_in_owned_bin(&mut model).unwrap();
        eprintln!("owned bin swaps: {owned}; left: {:?}", model.nodes.iter().map(|n| n.op.name().to_string()).filter(|n| n.contains("Unicast")).collect::<Vec<_>>());
        assert!(owned > 0);
        for n in &model.nodes {
            if let Some(fast) = n.op_as::<FastResize>() {
                assert!(fast.h.as_ref().unwrap().doubling.is_some() && fast.w.as_ref().unwrap().doubling.is_some());
            }
        }
    }
    #[test]
    fn owned_bin_matches_tract_to_the_bit() {
        use tract_onnx::tract_core::ops::binary::BinMiniOp;
        let mut seed = 0x9e3779b97f4a7c15u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let shape = [3usize, 7, 11];
        let n: usize = shape.iter().product();
        let specials = [-0.0f32, 0.0, f32::MIN_POSITIVE / 4.0, -f32::MIN_POSITIVE / 3.0, f32::INFINITY, 1e30, -1e30];
        let mut gen = |n: usize| -> Tensor {
            let v: Vec<f32> = (0..n)
                .map(|i| {
                    let r = next();
                    if i % 9 == 0 { specials[(r % specials.len() as u64) as usize] } else { (r as i32) as f32 / 3.0e8 }
                })
                .collect();
            tract_ndarray::ArrayD::from_shape_vec(shape.to_vec(), v).unwrap().into_tensor()
        };
        for kind in [BinKind::Add, BinKind::Mul] {
            let op = OwnedBin { kind, shape: shape.to_vec() };
            // 0: both owned, 1: a shared, 2: b shared, 3: both shared.
            for mode in 0..4 {
                let (a, b) = (gen(n), gen(n));
                let expect = match kind {
                    BinKind::Add => tract_onnx::tract_core::ops::math::Add.eval(a.clone().into_tvalue(), b.clone().into_tvalue(), f32::datum_type()),
                    BinKind::Mul => tract_onnx::tract_core::ops::math::Mul.eval(a.clone().into_tvalue(), b.clone().into_tvalue(), f32::datum_type()),
                }
                .unwrap();
                let (a, b) = (a.into_tvalue(), b.into_tvalue());
                let keep_a = (mode & 1 == 1).then(|| a.clone());
                let keep_b = (mode & 2 == 2).then(|| b.clone());
                let got = op.eval(&EvalContext::out_of_plan(), tvec!(a, b)).unwrap().remove(0);
                let bits = |t: &Tensor| t.try_as_plain_ram().unwrap().as_slice::<f32>().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&got), bits(&expect), "{kind:?} mode {mode}");
                drop((keep_a, keep_b));
            }
        }
    }
    /// FastHardSwish against tract's HardSwish op as this host runs it (AVX-512 natively, the
    /// generic kernel under valgrind) and against the generic formula, to the bit; and the
    /// shipped model's 11 hard swishes swapped where tract picks the generic kernel.
    #[test]
    fn fast_hard_swish_matches_tract_to_the_bit() {
        let mut seed = 0x9e3779b97f4a7c15u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let specials = [
            -0.0f32, 0.0, 3.0, -3.0, 6.0, -6.0, 1.0, -1.0, 1e30, -1e30, 65504.0, -65504.0, f32::INFINITY, f32::NEG_INFINITY,
            f32::NAN, -f32::NAN, f32::MIN_POSITIVE / 4.0, -f32::MIN_POSITIVE / 3.0, f32::MAX, f32::MIN,
            f32::from_bits(3.0f32.to_bits() + 1), f32::from_bits(3.0f32.to_bits() - 1),
            f32::from_bits((-3.0f32).to_bits() + 1), f32::from_bits((-3.0f32).to_bits() - 1),
        ];
        let bits = |t: &Tensor| t.try_as_plain_ram().unwrap().as_slice::<f32>().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        for len in [0usize, 1, 7, 8, 31, 32, 33, 1000, 4099] {
            for case in 0..3 {
                let v: Vec<f32> = (0..len)
                    .map(|i| {
                        let r = next();
                        match case {
                            0 if i % 5 == 0 => specials[(r % specials.len() as u64) as usize],
                            0 => (r as i32) as f32 / 2.0e8,
                            1 => (r as i32) as f32 / 1.0e9 * 4.0 - 1.0,
                            _ => f32::from_bits(r as u32),
                        }
                    })
                    .collect();
                let expect: Vec<u32> = v.iter().map(|x| hard_swish_scalar(*x).to_bits()).collect();
                let input = tract_ndarray::Array1::from_vec(v).into_tensor();
                let by_tract = tract_onnx::tract_core::ops::nn::hard_swish()
                    .eval(&EvalContext::out_of_plan(), tvec!(input.clone().into_tvalue()))
                    .unwrap()
                    .remove(0);
                let keep = input.clone().into_tvalue();
                let shared = FastHardSwish.eval(&EvalContext::out_of_plan(), tvec!(keep.clone())).unwrap().remove(0);
                let owned = FastHardSwish.eval(&EvalContext::out_of_plan(), tvec!(input.into_tvalue())).unwrap().remove(0);
                let nan_free = |b: &[u32]| b.iter().map(|b| if f32::from_bits(*b).is_nan() { 0x7fc0_0000 } else { *b }).collect::<Vec<_>>();
                assert_eq!(bits(&owned), expect, "len {len} case {case} vs formula");
                assert_eq!(bits(&shared), expect, "len {len} case {case} shared");
                if case == 2 {
                    // Random bit patterns include signalling NaNs, whose payload tract's
                    // AVX-512 kernel may quiet from another operand; compare NaN as NaN there.
                    assert_eq!(nan_free(&bits(&owned)), nan_free(&bits(&by_tract)), "len {len} case {case} vs tract");
                } else {
                    assert_eq!(bits(&owned), bits(&by_tract), "len {len} case {case} vs tract");
                }
                drop(keep);
            }
        }

        let proto = onnx_loader().proto_model_for_path(Path::new("assets/selfie_segmentation_landscape.onnx")).unwrap();
        let mut sized = proto.clone();
        retarget_decoder(&mut sized, native_input_size(&proto).unwrap(), (256, 144)).unwrap();
        let mut model = onnx_loader()
            .model_for_proto_model(&sized)
            .unwrap()
            .with_input_fact(0, f32::fact([1, 3, 144, 256]).into())
            .unwrap()
            .into_optimized()
            .unwrap();
        let outlets: Vec<OutletId> =
            model.nodes.iter().filter(|n| n.op.name() == "HardSwish").map(|n| OutletId::new(n.id, 0)).collect();
        assert_eq!(outlets.len(), 11);
        model.select_output_outlets(&outlets).unwrap();
        let mut fast = model.clone();
        let swapped = swap_in_fast_hard_swish(&mut fast).unwrap();
        use tract_onnx::tract_core::tract_linalg::routines::Func;
        if !has_avx() || Func::Hardswish.ew_f32().unwrap().name() != "generic_hardswish_f32_4n" {
            assert_eq!(swapped, 0);
            return;
        }
        assert_eq!(swapped, 11);
        let (tract_plan, fast_plan) = (model.into_runnable().unwrap(), fast.into_runnable().unwrap());
        let v: Vec<f32> = (0..3 * 144 * 256).map(|_| (next() % 1000) as f32 / 999.0).collect();
        let input = tract_ndarray::Array4::from_shape_vec((1, 3, 144, 256), v).unwrap().into_tensor();
        let a = tract_plan.run(tvec!(input.clone().into())).unwrap();
        let b = fast_plan.run(tvec!(input.into())).unwrap();
        for (i, (a, b)) in a.iter().zip(&b).enumerate() {
            assert!(bits(a) == bits(b), "hard swish {i} differs");
        }
    }
    /// FastMean against tract's Reduce<Mean> to the bit: the shipped model's 10 means, and
    /// odd shapes with signed zeros, large values and lengths off the 8- and 32-float steps.
    #[test]
    fn fast_mean_matches_tract_to_the_bit() {
        use tract_onnx::tract_core::ops::nn::{Reduce, Reducer};
        let mut seed = 0x9e3779b97f4a7c15u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let bits = |t: &Tensor| t.try_as_plain_ram().unwrap().as_slice::<f32>().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        for n in [0usize, 1, 7, 8, 9, 31, 32, 33, 100, 1001] {
            let xs: Vec<f32> = (0..n).map(|i| if i % 7 == 0 { -0.0 } else { (next() as i32) as f32 / 1.0e5 }).collect();
            let want = tract_ndarray::ArrayView1::from(&xs[..]).sum().to_bits();
            assert_eq!(unrolled_sum(&xs).to_bits(), want, "scalar, {n} floats");
            #[cfg(target_arch = "x86_64")]
            if has_avx() {
                // SAFETY: AVX is present.
                assert_eq!(unsafe { unrolled_sum_avx(&xs) }.to_bits(), want, "avx, {n} floats");
            }
        }
        let cases: [(&[usize], &[usize]); 5] =
            [(&[1, 5, 7, 9], &[2, 3]), (&[2, 3, 4, 5], &[1, 2, 3]), (&[1, 16, 9, 16], &[2, 3]), (&[1, 3, 1, 2], &[2, 3]), (&[1, 4, 33, 1], &[2, 3])];
        for (shape, axes) in cases {
            for case in 0..3 {
                let n: usize = shape.iter().product();
                let v: Vec<f32> = (0..n)
                    .map(|i| {
                        let r = next();
                        match case {
                            0 => (r % 1000) as f32 / 999.0,
                            1 => if i % 5 == 0 { -0.0 } else { (r as i32) as f32 / 1.0e4 },
                            _ => f32::from_bits((r as u32 & 0x807f_ffff) | 0x3000_0000 | ((r >> 40) as u32 & 0x0f80_0000)),
                        }
                    })
                    .collect();
                let input = tract_ndarray::ArrayD::from_shape_vec(shape.to_vec(), v).unwrap().into_tensor();
                let tract_op = Reduce::new(axes.iter().copied().collect(), Reducer::Mean);
                let mut model = TypedModel::default();
                let src = model.add_source("x", f32::fact(shape)).unwrap();
                let out = model.wire_node("mean", tract_op.clone(), &[src]).unwrap();
                model.select_output_outlets(&out).unwrap();
                let mut fast = model.clone();
                assert_eq!(swap_in_fast_mean(&mut fast).unwrap(), 1, "{shape:?} {axes:?}");
                let want = tract_op.eval(&EvalContext::out_of_plan(), tvec!(input.clone().into_tvalue())).unwrap().remove(0);
                let got = fast.into_runnable().unwrap().run(tvec!(input.into())).unwrap().remove(0);
                assert_eq!(got.shape(), want.shape());
                assert_eq!(bits(&got), bits(&want), "{shape:?} {axes:?} case {case}");
            }
        }

        let proto = onnx_loader().proto_model_for_path(Path::new("assets/selfie_segmentation_landscape.onnx")).unwrap();
        let mut sized = proto.clone();
        retarget_decoder(&mut sized, native_input_size(&proto).unwrap(), (256, 144)).unwrap();
        let mut model = onnx_loader()
            .model_for_proto_model(&sized)
            .unwrap()
            .with_input_fact(0, f32::fact([1, 3, 144, 256]).into())
            .unwrap()
            .into_optimized()
            .unwrap();
        let outlets: Vec<OutletId> = model
            .nodes
            .iter()
            .filter(|n| n.op_as::<Reduce>().is_some_and(|r| r.reducer == Reducer::Mean))
            .map(|n| OutletId::new(n.id, 0))
            .collect();
        assert_eq!(outlets.len(), 10);
        model.select_output_outlets(&outlets).unwrap();
        let mut fast = model.clone();
        // On arm64 (checked under qemu) only 4 of the 10 reach FastMean's trailing-axes form;
        // the rest stay tract's.
        let swapped = swap_in_fast_mean(&mut fast).unwrap();
        if cfg!(target_arch = "x86_64") {
            assert_eq!(swapped, 10);
        } else {
            assert!(swapped > 0);
        }
        let (tract_plan, fast_plan) = (model.into_runnable().unwrap(), fast.into_runnable().unwrap());
        for case in 0..2 {
            let v: Vec<f32> = (0..3 * 144 * 256)
                .map(|_| if case == 0 { (next() % 1000) as f32 / 999.0 } else { (next() as i32) as f32 / 2.0e8 })
                .collect();
            let input = tract_ndarray::Array4::from_shape_vec((1, 3, 144, 256), v).unwrap().into_tensor();
            let a = tract_plan.run(tvec!(input.clone().into())).unwrap();
            let b = fast_plan.run(tvec!(input.into())).unwrap();
            for (i, (a, b)) in a.iter().zip(&b).enumerate() {
                assert_eq!(a.shape(), b.shape());
                assert!(bits(a) == bits(b), "case {case}, mean {i} differs");
            }
        }
    }
    /// FastByScalar against tract's OptBinByScalar to the bit: small models whose multiply and
    /// max tract optimizes into it (long and short blocks, NaN, signed zeros), and the shipped
    /// model's by-scalar ops.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn fast_by_scalar_matches_tract_to_the_bit() {
        use tract_onnx::tract_core::ops::binary::OptBinByScalar;
        use tract_onnx::tract_core::ops::math;
        let mut seed = 0x9e3779b97f4a7c15u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let specials = [0.0f32, -0.0, f32::NAN, -f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.0, -1.0, f32::MIN_POSITIVE / 2.0];
        let bits = |t: &Tensor| t.try_as_plain_ram().unwrap().as_slice::<f32>().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        let mut gen = |n: usize| -> Vec<f32> {
            (0..n)
                .map(|i| {
                    let r = next();
                    if i % 3 == 0 { specials[(r % specials.len() as u64) as usize] } else { (r as i32) as f32 / 3.0e8 }
                })
                .collect()
        };
        let mut swapped_any = 0;
        for (a_shape, b_shape) in [([1usize, 16, 9, 16], [1usize, 16, 1, 1]), ([1, 32, 2, 3], [1, 32, 1, 1]), ([1, 8, 5, 7], [1, 1, 1, 1]), ([1, 4, 1, 37], [1, 4, 1, 1])] {
            for max in [false, true] {
                let mut model = TypedModel::default();
                let a = model.add_source("a", f32::fact(a_shape)).unwrap();
                let b = model.add_source("b", f32::fact(b_shape)).unwrap();
                let op = if max { math::max() } else { math::mul() };
                let out = model.wire_node("op", op, &[a, b]).unwrap();
                model.select_output_outlets(&out).unwrap();
                let model = model.into_optimized().unwrap();
                if !model.nodes.iter().any(|n| n.op_as::<OptBinByScalar>().is_some()) {
                    continue;
                }
                let mut fast = model.clone();
                let swapped = swap_in_fast_by_scalar(&mut fast).unwrap();
                if swapped == 0 {
                    continue;
                }
                swapped_any += swapped;
                let (tract_plan, fast_plan) = (model.into_runnable().unwrap(), fast.into_runnable().unwrap());
                for _ in 0..3 {
                    let av = tract_ndarray::ArrayD::from_shape_vec(a_shape.to_vec(), gen(a_shape.iter().product())).unwrap().into_tensor();
                    let bv = tract_ndarray::ArrayD::from_shape_vec(b_shape.to_vec(), gen(b_shape.iter().product())).unwrap().into_tensor();
                    let want = tract_plan.run(tvec!(av.clone().into(), bv.clone().into())).unwrap();
                    let got = fast_plan.run(tvec!(av.into(), bv.into())).unwrap();
                    assert_eq!(bits(&got[0]), bits(&want[0]), "{a_shape:?} by {b_shape:?} max {max}");
                }
            }
        }
        assert!(swapped_any > 0);

        let proto = onnx_loader().proto_model_for_path(Path::new("assets/selfie_segmentation_landscape.onnx")).unwrap();
        let mut sized = proto.clone();
        retarget_decoder(&mut sized, native_input_size(&proto).unwrap(), (256, 144)).unwrap();
        let mut model = onnx_loader()
            .model_for_proto_model(&sized)
            .unwrap()
            .with_input_fact(0, f32::fact([1, 3, 144, 256]).into())
            .unwrap()
            .into_optimized()
            .unwrap();
        let outlets: Vec<OutletId> =
            model.nodes.iter().filter(|n| n.op_as::<OptBinByScalar>().is_some()).map(|n| OutletId::new(n.id, 0)).collect();
        assert!(!outlets.is_empty());
        model.select_output_outlets(&outlets).unwrap();
        let mut fast = model.clone();
        assert_eq!(swap_in_fast_by_scalar(&mut fast).unwrap(), outlets.len());
        let (tract_plan, fast_plan) = (model.into_runnable().unwrap(), fast.into_runnable().unwrap());
        for case in 0..2 {
            let v: Vec<f32> = (0..3 * 144 * 256)
                .map(|_| if case == 0 { (next() % 1000) as f32 / 999.0 } else { (next() as i32) as f32 / 2.0e8 })
                .collect();
            let input = tract_ndarray::Array4::from_shape_vec((1, 3, 144, 256), v).unwrap().into_tensor();
            let a = tract_plan.run(tvec!(input.clone().into())).unwrap();
            let b = fast_plan.run(tvec!(input.into())).unwrap();
            for (i, (a, b)) in a.iter().zip(&b).enumerate() {
                assert!(bits(a) == bits(b), "case {case}, by-scalar op {i} differs");
            }
        }
    }
    /// FastDepthWise's AVX path (padded planes, tiles of rows and blocks) gives every output the
    /// bits of its scalar rule, which is tract's (bias, then `k * x` per in-bounds tap in raster
    /// order), over geometries beyond the shipped model's: odd widths with scalar tails,
    /// asymmetric and odd padding, strides 1 and 2 in either axis, 3x3 and 5x5 kernels (the
    /// ones swapped in), and every folded epilogue.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn fast_depthwise_tiles_match_scalar_to_the_bit() {
        if !has_avx() {
            return;
        }
        let mut seed = 0x9e3779b97f4a7c15u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let geoms = [
            // (ih, iw, kh, kw, sh, sw, pt, pl, pb, pr)
            (9, 16, 5, 5, 1, 1, 2, 2, 2, 2),
            (18, 32, 5, 5, 2, 2, 1, 1, 2, 2),
            (72, 128, 3, 3, 2, 2, 0, 0, 1, 1),
            (36, 64, 3, 3, 1, 1, 1, 1, 1, 1),
            (7, 21, 3, 3, 1, 1, 1, 1, 1, 1),
            (11, 37, 5, 5, 2, 2, 2, 1, 1, 0),
            (13, 40, 3, 3, 1, 2, 0, 3, 2, 1),
            (5, 9, 3, 3, 2, 1, 1, 0, 0, 2),
            (11, 37, 5, 5, 1, 2, 2, 1, 1, 2),
            (9, 40, 3, 3, 2, 1, 1, 1, 1, 1),
            (19, 24, 5, 5, 2, 2, 2, 2, 2, 2),
            (13, 16, 3, 3, 1, 1, 1, 1, 1, 1),
            (15, 8, 3, 3, 1, 1, 1, 1, 1, 1),
            (7, 24, 5, 5, 1, 1, 2, 2, 2, 2),
            (14, 32, 3, 3, 2, 2, 1, 1, 1, 1),
            (15, 16, 3, 3, 1, 1, 1, 1, 1, 1),
            (21, 16, 5, 5, 1, 1, 2, 2, 2, 2),
            (18, 32, 3, 3, 1, 1, 1, 1, 1, 1),
            (19, 32, 5, 5, 1, 1, 2, 2, 2, 2),
            (35, 64, 3, 3, 2, 2, 0, 0, 1, 1),
            (37, 64, 5, 5, 2, 2, 1, 1, 2, 2),
            (6, 128, 3, 3, 1, 1, 1, 1, 1, 1),
            (5, 96, 3, 3, 1, 1, 1, 1, 1, 1),
        ];
        let epis = [
            DwEpi::default(),
            DwEpi { first: DwFirst::Max(0.0f32.to_bits()), add: DwAdd::None },
            DwEpi { first: DwFirst::HardSwish, add: DwAdd::None },
            DwEpi { first: DwFirst::Max((-0.25f32).to_bits()), add: DwAdd::InputFirst },
            DwEpi { first: DwFirst::HardSwish, add: DwAdd::InputSecond },
        ];
        for &(ih, iw, kh, kw, sh, sw, pt, pl, pb, pr) in &geoms {
            let (oh, ow) = ((ih + pt + pb - kh) / sh + 1, (iw + pl + pr - kw) / sw + 1);
            let c = 3;
            for (e, &epi) in epis.iter().enumerate() {
                if epi.add != DwAdd::None && (oh, ow) != (ih, iw) {
                    continue;
                }
                let mut op = FastDepthWise::new(vec![1, c, oh, ow], c, (ih, iw), (kh, kw), (sh, sw), (pt, pl), (oh, ow));
                op.epi = epi;
                assert!(op.simd(true) == (ow >= 8));
                let x: Vec<f32> = (0..c * ih * iw)
                    .map(|i| match next() % 8 {
                        0 => 0.0,
                        1 if i % 3 == 0 => -0.0,
                        _ => (next() as i32) as f32 / 2.0e8,
                    })
                    .collect();
                // Finite weights, some zero or negative; biases never -0.0.
                let k: Vec<f32> = (0..c * kh * kw).map(|i| if i % 5 == 0 { 0.0 } else { (next() as i32) as f32 / 1.0e9 }).collect();
                let b = [0.0f32, 1.5, -2.25];
                let (pi, po, taps) = (ih * iw, oh * ow, kh * kw);
                let (mut fast, mut slow) = (vec![f32::NAN; c * po], vec![f32::NAN; c * po]);
                for ch in 0..c {
                    let (xc, kc) = (&x[ch * pi..(ch + 1) * pi], &k[ch * taps..(ch + 1) * taps]);
                    op.scalar_cols(xc, kc, b[ch], &mut slow[ch * po..(ch + 1) * po], 0);
                }
                if !op.simd(true) {
                    continue;
                }
                // The padded planes start as NaN: every value the tiles read must be zeroed by
                // zero_border or written by fill_padded.
                let mut pad = vec![MaybeUninit::new(f32::NAN); op.pad_len()];
                op.zero_border(&mut pad);
                // All channels at once, as eval runs them.
                op.run_simd(&x, &k, &b, &mut fast, &mut pad);
                let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
                assert!(bits(&fast) == bits(&slow), "geometry {:?}, epilogue {e} differs", (ih, iw, kh, kw, sh, sw, pt, pl, pb, pr));
            }
        }
    }

    /// FastDepthWise::run_planes (every channel's padded planes written in one pass, then the
    /// assembly tiles over every channel in one block) matches the scalar rule to the bit, run
    /// twice on the same planes with different inputs (as eval keeps them between runs); the
    /// planes start as NaN except where zero_border zeroes them, so every value the tiles read
    /// must be a zeroed border or written by this run.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn fast_depthwise_shared_planes_match_scalar_to_the_bit() {
        if !has_avx() {
            return;
        }
        let mut seed = 0x51f15e3779b97f4au64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let geoms = [
            // (ih, iw, kh, kw, sh, sw, pt, pl, pb, pr)
            (9, 16, 5, 5, 1, 1, 2, 2, 2, 2),
            (18, 32, 5, 5, 2, 2, 1, 1, 2, 2),
            (72, 128, 3, 3, 2, 2, 0, 0, 1, 1),
            (36, 64, 3, 3, 2, 2, 0, 0, 1, 1),
            (18, 32, 3, 3, 1, 1, 1, 1, 1, 1),
            (36, 64, 3, 3, 1, 1, 1, 1, 1, 1),
            (72, 128, 3, 3, 1, 1, 1, 1, 1, 1),
            (13, 16, 3, 3, 1, 1, 1, 1, 1, 1),
            (14, 32, 3, 3, 2, 2, 1, 1, 1, 1),
            (35, 64, 3, 3, 2, 2, 0, 0, 1, 1),
            (20, 64, 3, 3, 2, 2, 0, 0, 1, 1),
            (19, 32, 5, 5, 1, 1, 2, 2, 2, 2),
            (10, 128, 3, 3, 1, 1, 1, 1, 1, 1),
            (4, 32, 3, 3, 1, 1, 1, 1, 1, 1),
            (5, 96, 3, 3, 1, 1, 1, 1, 1, 1),
            (8, 256, 3, 3, 2, 2, 1, 1, 1, 1),
            (11, 40, 5, 5, 2, 2, 2, 2, 2, 2),
            (7, 21, 3, 3, 1, 1, 1, 1, 1, 1),
            (11, 37, 5, 3, 2, 2, 2, 1, 1, 0),
        ];
        let epis = [
            DwEpi::default(),
            DwEpi { first: DwFirst::Max(0.0f32.to_bits()), add: DwAdd::None },
            DwEpi { first: DwFirst::HardSwish, add: DwAdd::None },
            DwEpi { first: DwFirst::Max((-0.25f32).to_bits()), add: DwAdd::InputFirst },
            DwEpi { first: DwFirst::HardSwish, add: DwAdd::InputSecond },
        ];
        let mut ran = 0;
        for &(ih, iw, kh, kw, sh, sw, pt, pl, pb, pr) in &geoms {
            let (oh, ow) = ((ih + pt + pb - kh) / sh + 1, (iw + pl + pr - kw) / sw + 1);
            let c = 5;
            for (e, &epi) in epis.iter().enumerate() {
                if epi.add != DwAdd::None && (oh, ow) != (ih, iw) {
                    continue;
                }
                let mut op = FastDepthWise::new(vec![1, c, oh, ow], c, (ih, iw), (kh, kw), (sh, sw), (pt, pl), (oh, ow));
                op.epi = epi;
                let len = op.pad_len();
                let mut pads = vec![f32::NAN; c * len];
                if op.simd(true) {
                    for plane in pads.chunks_mut(len) {
                        // SAFETY: f32 and MaybeUninit<f32> have the same layout, and zero_border
                        // only writes initialized values.
                        let plane = unsafe { std::slice::from_raw_parts_mut(plane.as_mut_ptr().cast::<MaybeUninit<f32>>(), len) };
                        op.zero_border(plane);
                    }
                }
                for run in 0..2 {
                    let x: Vec<f32> = (0..c * ih * iw)
                        .map(|i| match next() % 8 {
                            0 => 0.0,
                            1 if i % 3 == 0 => -0.0,
                            _ => (next() as i32) as f32 / 2.0e8,
                        })
                        .collect();
                    let k: Vec<f32> = (0..c * kh * kw).map(|i| if i % 5 == 0 { 0.0 } else { (next() as i32) as f32 / 1.0e9 }).collect();
                    let b = [0.0f32, 1.5, -2.25, 3.0e-3, -7.0];
                    let (pi, po, taps) = (ih * iw, oh * ow, kh * kw);
                    let (mut fast, mut slow) = (vec![f32::NAN; c * po], vec![f32::NAN; c * po]);
                    for ch in 0..c {
                        let (xc, kc) = (&x[ch * pi..(ch + 1) * pi], &k[ch * taps..(ch + 1) * taps]);
                        op.scalar_cols(xc, kc, b[ch], &mut slow[ch * po..(ch + 1) * po], 0);
                    }
                    if !op.run_planes(&x, &k, &b, &mut fast, &mut pads) {
                        assert!(dwa_pick(&op).is_none() || !op.simd(true));
                        continue;
                    }
                    ran += 1;
                    let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
                    assert!(bits(&fast) == bits(&slow), "geometry {:?}, epilogue {e}, run {run} differs", (ih, iw, kh, kw, sh, sw, pt, pl, pb, pr));
                }
            }
        }
        assert!(ran > 60, "only {ran} runs took run_planes");
    }

    /// Every depthwise convolution of the shipped model, run by tract and by FastDepthWise on the
    /// same inputs, matches to the bit; the inputs include zeros, -0.0 and large values. The swap
    /// is x86-only (see swap_in_fast_depthwise).
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn fast_depthwise_matches_tract_to_the_bit() {
        let proto = onnx_loader().proto_model_for_path(Path::new("assets/selfie_segmentation_landscape.onnx")).unwrap();
        let mut sized = proto.clone();
        retarget_decoder(&mut sized, native_input_size(&proto).unwrap(), (256, 144)).unwrap();
        let mut model = onnx_loader()
            .model_for_proto_model(&sized)
            .unwrap()
            .with_input_fact(0, f32::fact([1, 3, 144, 256]).into())
            .unwrap()
            .into_optimized()
            .unwrap();
        let outlets: Vec<OutletId> =
            model.nodes.iter().filter(|n| n.op.name() == "DepthWiseConv").map(|n| OutletId::new(n.id, 0)).collect();
        assert_eq!(outlets.len(), 11);
        model.select_output_outlets(&outlets).unwrap();
        let mut fast = model.clone();
        assert_eq!(swap_in_fast_depthwise(&sized, &mut fast).unwrap(), 11);
        assert!(fast.nodes.iter().all(|n| n.op.name() != "DepthWiseConv"));
        let (tract_plan, fast_plan) = (model.into_runnable().unwrap(), fast.into_runnable().unwrap());
        let mut seed = 0x2545f4914f6cdd1du64;
        let n = 3 * 144 * 256;
        for case in 0..4 {
            let v: Vec<f32> = (0..n)
                .map(|i| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    match case {
                        0 => 0.0,
                        1 => (seed % 1000) as f32 / 999.0,
                        2 => if i % 7 == 0 { -0.0 } else { (seed as i32) as f32 / 2.0e9 },
                        _ => (seed as i32) as f32 / 2.0e5,
                    }
                })
                .collect();
            let input = tract_ndarray::Array4::from_shape_vec((1, 3, 144, 256), v).unwrap().into_tensor();
            let a = tract_plan.run(tvec!(input.clone().into())).unwrap();
            let b = fast_plan.run(tvec!(input.into())).unwrap();
            for (i, (a, b)) in a.iter().zip(&b).enumerate() {
                assert_eq!(a.shape(), b.shape());
                let bits = |t: &Tensor| t.try_as_plain_ram().unwrap().as_slice::<f32>().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                assert!(bits(a) == bits(b), "case {case}, depthwise {i} differs");
            }
        }
    }

    // is_x86_feature_detected! does not exist on other targets, and the swap it tests is x86-only.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn fast_spatial_matches_tract_to_the_bit() {
        let proto = onnx_loader().proto_model_for_path(Path::new("assets/selfie_segmentation_landscape.onnx")).unwrap();
        let mut sized = proto.clone();
        retarget_decoder(&mut sized, native_input_size(&proto).unwrap(), (256, 144)).unwrap();
        let mut model = onnx_loader()
            .model_for_proto_model(&sized)
            .unwrap()
            .with_input_fact(0, f32::fact([1, 3, 144, 256]).into())
            .unwrap()
            .into_optimized()
            .unwrap();
        let outlets: Vec<OutletId> =
            model.nodes.iter().filter(|n| n.op.name() == "DirectSpatialConv").map(|n| OutletId::new(n.id, 0)).collect();
        assert_eq!(outlets.len(), 1);
        model.select_output_outlets(&outlets).unwrap();
        let mut fast = model.clone();
        let swapped = swap_in_fast_spatial(&sized, &mut fast).unwrap();
        if !(std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma"))
            || std::arch::is_x86_feature_detected!("avx512f")
        {
            assert_eq!(swapped, 0);
            return;
        }
        assert_eq!(swapped, 1);
        let op = fast.nodes.iter().find_map(|n| n.op_as::<FastSpatialConv>()).unwrap();
        assert!(op.runs.iter().any(|r| r.fast) && op.runs.iter().any(|r| !r.fast));
        // The eight-channel paths (run_fast8 with rows of three taps, run_chan8) are the ones run.
        assert!(op.oc % 8 == 0 && op.runs.iter().any(|r| r.fast && op.zone_rows[r.zone].is_some()));
        // Its weight tables were built when it was swapped in; eval uses them as they are.
        assert!(!op.kb.is_empty() && op.kc.len() * 8 == op.kb.len() && op.starts.len() == op.zone_kix.len());
        let (tract_plan, fast_plan) = (model.into_runnable().unwrap(), fast.into_runnable().unwrap());
        let mut seed = 0x2545f4914f6cdd1du64;
        let n = 3 * 144 * 256;
        for case in 0..5 {
            let v: Vec<f32> = (0..n)
                .map(|i| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    match case {
                        0 => 0.0,
                        1 => (seed % 1000) as f32 / 999.0,
                        2 => if i % 7 == 0 { -0.0 } else { (seed as i32) as f32 / 2.0e9 },
                        3 => (seed as i32) as f32 / 2.0e5,
                        _ => f32::from_bits((seed as u32 & 0x807f_ffff) | 0x3c00_0000 | ((seed >> 40) as u32 & 0x0f80_0000)),
                    }
                })
                .collect();
            let input = tract_ndarray::Array4::from_shape_vec((1, 3, 144, 256), v).unwrap().into_tensor();
            let a = tract_plan.run(tvec!(input.clone().into())).unwrap();
            let b = fast_plan.run(tvec!(input.into())).unwrap();
            let bits = |t: &Tensor| t.try_as_plain_ram().unwrap().as_slice::<f32>().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(a[0].shape(), b[0].shape());
            let (a, b) = (bits(&a[0]), bits(&b[0]));
            let first = a.iter().zip(&b).position(|(a, b)| a != b);
            assert!(first.is_none(), "case {case}: first conv differs at {first:?}");
        }
    }

    /// Every 1x1-convolution matmul tract runs on one of the kernels FastPointwise mirrors, run
    /// by tract and by FastPointwise on the same inputs, matches to the bit. Natively (AVX-512)
    /// only the layers tract gives its AVX2+FMA 40x2 kernel are swapped; under valgrind (AVX2+FMA)
    /// all the spatial ones.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn fast_pointwise_matches_tract_to_the_bit() {
        use tract_onnx::tract_core::ops::matmul::optimized::OptMatMul;
        let proto = onnx_loader().proto_model_for_path(Path::new("assets/selfie_segmentation_landscape.onnx")).unwrap();
        let mut sized = proto.clone();
        retarget_decoder(&mut sized, native_input_size(&proto).unwrap(), (256, 144)).unwrap();
        let mut model = onnx_loader()
            .model_for_proto_model(&sized)
            .unwrap()
            .with_input_fact(0, f32::fact([1, 3, 144, 256]).into())
            .unwrap()
            .into_optimized()
            .unwrap();
        let names: Vec<String> = model
            .nodes
            .iter()
            .filter(|n| n.op_as::<OptMatMul>().is_some_and(|op| op.mmm.len() == 1 && POINTWISE_KERNELS.contains(&op.mmm[0].name())))
            .map(|n| n.name.clone())
            .collect();
        // A matmul whose only reader is a HardSwish is checked through that HardSwish, which
        // FastPointwise takes in on hosts without AVX-512.
        let outlets: Vec<OutletId> = model
            .nodes
            .iter()
            .filter(|n| names.contains(&n.name))
            .map(|n| match &n.outputs[0].successors[..] {
                [s] if model.nodes[s.node].op.name() == "HardSwish" => OutletId::new(s.node, 0),
                _ => OutletId::new(n.id, 0),
            })
            .collect();
        let hardswish_after = outlets.iter().filter(|o| model.nodes[o.node].op.name() == "HardSwish").count();
        if !(std::arch::is_x86_feature_detected!("avx") && std::arch::is_x86_feature_detected!("fma")) {
            assert_eq!(swap_in_fast_pointwise(&mut model.clone()).unwrap(), 0);
            return;
        }
        assert!(!outlets.is_empty());
        model.select_output_outlets(&outlets).unwrap();
        let mut fast = model.clone();
        let swapped = swap_in_fast_pointwise(&mut fast).unwrap();
        eprintln!("pointwise swaps: {swapped} of {}", outlets.len());
        assert_eq!(swapped, outlets.len());
        let packs = |m: &TypedModel| m.nodes.iter().filter(|n| n.op.name() == "OptMatMulPack").count();
        assert_eq!(packs(&fast) + swapped, packs(&model), "every swapped matmul's pack is gone");
        let hardswishes = |m: &TypedModel| m.nodes.iter().filter(|n| n.op.name() == "HardSwish").count();
        let folded = if std::arch::is_x86_feature_detected!("avx512f") { 0 } else { hardswish_after };
        eprintln!("hardswish folded: {folded}");
        assert_eq!(hardswishes(&fast) + folded, hardswishes(&model));
        let (tract_plan, fast_plan) = (model.into_runnable().unwrap(), fast.into_runnable().unwrap());
        let mut seed = 0x2545f4914f6cdd1du64;
        let n = 3 * 144 * 256;
        for case in 0..5 {
            let v: Vec<f32> = (0..n)
                .map(|i| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    match case {
                        0 => 0.0,
                        1 => (seed % 1000) as f32 / 999.0,
                        2 => if i % 7 == 0 { -0.0 } else { (seed as i32) as f32 / 2.0e9 },
                        3 => (seed as i32) as f32 / 2.0e5,
                        _ => f32::from_bits((seed as u32 & 0x807f_ffff) | 0x3c00_0000 | ((seed >> 40) as u32 & 0x0f80_0000)),
                    }
                })
                .collect();
            let input = tract_ndarray::Array4::from_shape_vec((1, 3, 144, 256), v).unwrap().into_tensor();
            let a = tract_plan.run(tvec!(input.clone().into())).unwrap();
            let b = fast_plan.run(tvec!(input.into())).unwrap();
            for (i, (a, b)) in a.iter().zip(&b).enumerate() {
                assert_eq!(a.shape(), b.shape());
                let bits = |t: &Tensor| t.try_as_plain_ram().unwrap().as_slice::<f32>().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                let (a, b) = (bits(a), bits(b));
                let first = a.iter().zip(&b).position(|(a, b)| a != b);
                assert!(first.is_none(), "case {case}: pointwise {i} ({}) differs at {first:?}", names[i]);
            }
        }
    }
    /// FastPointwise's vector paths (the assembly channel loop for K a multiple of 8 with the
    /// plain first-step multiply and compiled epilogues, 15-, 12-, 6- and 3-vector blocks; the
    /// generic tiles of every width with the epilogue read from `epi`; the scalar tail) against
    /// its scalar reference, which states tract's sums
    /// (accumulator +0.0, one fused multiply-add per k in order, then the fused ops), to the
    /// bit: on products that are exact zeros of either sign, biases of +0.0 and -0.0, channels
    /// whose weights are all zero or hold a NaN, infinities, and NaNs (one per output).
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn fast_pointwise_kernels_match_scalar_to_the_bit() {
        if !(std::arch::is_x86_feature_detected!("avx") && std::arch::is_x86_feature_detected!("fma")) {
            return;
        }
        let mut seed = 0x853c49e6748fea9bu64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let bits = |t: &Tensor| t.try_as_plain_ram().unwrap().as_slice::<f32>().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        let mut checked = 0;
        for &(k, m, n) in &[(16usize, 96 * 2 + 48 + 24 + 5, 5usize), (24, 144, 4), (8, 96, 3), (32, 192 + 48, 3), (13, 200, 3), (1, 50, 2), (128, 96 + 48, 2), (9, 7, 2), (16, 120 + 48 + 24 + 3, 4), (40, 120 * 3 + 96, 3)] {
            for pattern in 0..8 {
                // x: values, exact zeros of either sign, an infinity now and then, and a NaN in
                // one k row for a few pixels.
                let nan_row = next() as usize % k;
                let x: Vec<f32> = (0..k * m)
                    .map(|i| {
                        let r = next();
                        match r % 23 {
                            0..=3 => 0.0,
                            4..=6 => -0.0,
                            7 => f32::INFINITY,
                            8 if i / m == nan_row && (i % m) % 5 == 0 => f32::NAN,
                            _ => ((r >> 16) as i32) as f32 / 1.0e8,
                        }
                    })
                    .collect();
                let mut weights = Vec::with_capacity(n * k);
                for j in 0..n {
                    for _kk in 0..k {
                        let r = next();
                        let w = match (j, r % 7) {
                            (0, _) => 0.0,
                            (1, 0) => -0.0,
                            (_, 1) => 0.0,
                            (_, 2) => -0.0,
                            _ => ((r >> 20) as i32) as f32 / 3.0e8,
                        };
                        weights.push(w.to_bits());
                    }
                }
                if pattern == 7 {
                    weights[(n - 1) * k + k / 2] = f32::NAN.to_bits();
                }
                let bias: Vec<u32> = (0..n).map(|j| [-0.0f32, 0.0, 1.5, -2.25, 0.125][j % 5].to_bits()).collect();
                let uni: Vec<f32> = (0..n * m).map(|i| if i % 9 == 0 { -0.0 } else { ((next() >> 24) as i32) as f32 / 1.0e7 }).collect();
                let slot = 1;
                let epi = match pattern {
                    0 => vec![],
                    1 => vec![PwEpi::AddPerCol(bias.clone())],
                    2 => vec![PwEpi::AddPerCol(bias.clone()), PwEpi::Max(0.0f32.to_bits())],
                    3 => vec![PwEpi::AddPerCol(bias.clone()), PwEpi::AddUnicast { slot, m_axis: 1, n_axis: 0 }],
                    4 => vec![PwEpi::AddPerCol(bias.clone()), PwEpi::HardSwish],
                    5 => vec![PwEpi::HardSwish],
                    6 => vec![PwEpi::AddPerCol(bias.clone()), PwEpi::Min(6.0f32.to_bits()), PwEpi::Max((-0.0f32).to_bits())],
                    _ => vec![PwEpi::AddPerCol(bias.clone()), PwEpi::Max(0.0f32.to_bits())],
                };
                let has_uni = pattern == 3;
                let op = FastPointwise::new(vec![n, m], 0, k, m, n, weights, epi);
                let xt = tract_ndarray::Array2::from_shape_vec((k, m), x.clone()).unwrap().into_tensor();
                let mut inputs = tvec!(xt.into_tvalue());
                if has_uni {
                    inputs.push(tract_ndarray::Array2::from_shape_vec((n, m), uni.clone()).unwrap().into_tensor().into_tvalue());
                }
                let got = op.eval(&EvalContext::out_of_plan(), inputs).unwrap().remove(0);
                let mut expect = vec![0.0f32; n * m];
                let u: Vec<&[f32]> = if has_uni { vec![&uni[..]] } else { vec![] };
                op.run_scalar(&x, &mut expect, &u, 0, m);
                let (a, b) = (bits(&got), expect.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
                let first = a.iter().zip(&b).position(|(a, b)| a != b);
                assert!(first.is_none(), "k {k} m {m} n {n} pattern {pattern}: differs at {first:?}: {:?}", first.map(|i| (f32::from_bits(a[i]), f32::from_bits(b[i]))));
                checked += 1;
            }
        }
        assert_eq!(checked, 80);
    }

    /// Every matrix-vector product tract runs on MATVEC_KERNEL (the squeeze-and-excite 1x1
    /// convolutions), run by tract and by FastMatVec on the same inputs, matches to the bit.
    /// Natively (AVX-512) tract picks another kernel and nothing is swapped; under valgrind
    /// (AVX2+FMA) all of them are.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn fast_matvec_matches_tract_to_the_bit() {
        use tract_onnx::tract_core::ops::matmul::optimized::OptMatMul;
        let proto = onnx_loader().proto_model_for_path(Path::new("assets/selfie_segmentation_landscape.onnx")).unwrap();
        let mut sized = proto.clone();
        retarget_decoder(&mut sized, native_input_size(&proto).unwrap(), (256, 144)).unwrap();
        let mut model = onnx_loader()
            .model_for_proto_model(&sized)
            .unwrap()
            .with_input_fact(0, f32::fact([1, 3, 144, 256]).into())
            .unwrap()
            .into_optimized()
            .unwrap();
        let outlets: Vec<OutletId> = model
            .nodes
            .iter()
            .filter(|n| n.op_as::<OptMatMul>().is_some_and(|op| op.mmm.len() == 1 && op.mmm[0].name() == MATVEC_KERNEL))
            .map(|n| OutletId::new(n.id, 0))
            .collect();
        let names: Vec<String> = outlets.iter().map(|o| model.nodes[o.node].name.clone()).collect();
        if outlets.is_empty() {
            assert_eq!(swap_in_fast_matvec(&mut model).unwrap(), 0);
            return;
        }
        model.select_output_outlets(&outlets).unwrap();
        // Drop what no selected output needs, so the pack counts below compare like with like.
        model.compact().unwrap();
        let mut fast = model.clone();
        let swapped = swap_in_fast_matvec(&mut fast).unwrap();
        eprintln!("matvec swaps: {swapped} of {}", outlets.len());
        assert_eq!(swapped, outlets.len());
        let packs = |m: &TypedModel| m.nodes.iter().filter(|n| n.op.name() == "OptMatMulPack").count();
        assert_eq!(packs(&fast) + swapped, packs(&model), "every swapped product's pack is gone");
        let (tract_plan, fast_plan) = (model.into_runnable().unwrap(), fast.into_runnable().unwrap());
        let mut seed = 0x2545f4914f6cdd1du64;
        let n = 3 * 144 * 256;
        for case in 0..5 {
            let v: Vec<f32> = (0..n)
                .map(|i| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    match case {
                        0 => 0.0,
                        1 => (seed % 1000) as f32 / 999.0,
                        2 => if i % 7 == 0 { -0.0 } else { (seed as i32) as f32 / 2.0e9 },
                        3 => (seed as i32) as f32 / 2.0e5,
                        _ => f32::from_bits((seed as u32 & 0x807f_ffff) | 0x3c00_0000 | ((seed >> 40) as u32 & 0x0f80_0000)),
                    }
                })
                .collect();
            let input = tract_ndarray::Array4::from_shape_vec((1, 3, 144, 256), v).unwrap().into_tensor();
            let a = tract_plan.run(tvec!(input.clone().into())).unwrap();
            let b = fast_plan.run(tvec!(input.into())).unwrap();
            for (i, (a, b)) in a.iter().zip(&b).enumerate() {
                assert_eq!(a.shape(), b.shape());
                let bits = |t: &Tensor| t.try_as_plain_ram().unwrap().as_slice::<f32>().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                let (a, b) = (bits(a), bits(b));
                let first = a.iter().zip(&b).position(|(a, b)| a != b);
                assert!(first.is_none(), "case {case}: matvec {i} ({}) differs at {first:?}", names[i]);
            }
        }
    }
    /// FastPointwise's fused HardSwish (vector and scalar ends) against tract's HardSwish op on
    /// values around its kinks and on specials: a 1-deep matmul by 1.0 passes each value through.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn fast_pointwise_hardswish_matches_tract_to_the_bit() {
        if !(std::arch::is_x86_feature_detected!("avx") && std::arch::is_x86_feature_detected!("fma")) {
            return;
        }
        let mut vals = vec![
            f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.0, 0.0, 3.0, -3.0, 6.0, -6.0, 3.0000002, -2.9999998, -3.0000002,
            2.9999998, 1e-40, -1e-40, 1e30, -1e30, 0.5, -0.5, 1.0 / 3.0, -1.0 / 3.0,
        ];
        let mut seed = 0x9e3779b97f4a7c15u64;
        while vals.len() < 8 * 13 + 5 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            vals.push((seed as i32) as f32 / 3.0e8);
        }
        let m = vals.len();
        let op = FastPointwise::new(vec![1, m], 0, 1, m, 1, vec![1.0f32.to_bits()], vec![PwEpi::HardSwish]);
        let x = tract_ndarray::Array2::from_shape_vec((1, m), vals.clone()).unwrap().into_tensor();
        let got = op.eval(&EvalContext::out_of_plan(), tvec!(x.into_tvalue())).unwrap().remove(0);
        // The accumulator is fma(x, 1, +0.0): x, with -0.0 turned to +0.0.
        let acc: Vec<f32> = vals.iter().map(|v| v.mul_add(1.0, 0.0)).collect();
        let acc = tract_ndarray::Array2::from_shape_vec((1, m), acc).unwrap().into_tensor();
        let hs = tract_onnx::tract_core::ops::nn::hard_swish();
        let expect = hs.eval(&EvalContext::out_of_plan(), tvec!(acc.into_tvalue())).unwrap().remove(0);
        let bits = |t: &Tensor| t.try_as_plain_ram().unwrap().as_slice::<f32>().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&got), bits(&expect));
    }

    /// DeconvScatter2x2 gives tract's DeconvSum result to the bit, through a whole stride-2 2x2
    /// ConvTranspose, for one and several output channels, odd widths, and biases and inputs
    /// that include negative zeros; the shipped model swaps its one final upsample.
    #[test]
    fn deconv_scatter_matches_tract_to_the_bit() {
        use tract_onnx::tract_core::ops::cnn::{Deconv, KernelFormat, PaddingSpec, PoolSpec};
        use tract_onnx::tract_core::ops::nn::DataFormat;
        for &(i, o, h, w, ref bias) in &[
            (16usize, 1usize, 9usize, 16usize, vec![0.2734375f32]),
            (16, 1, 7, 13, vec![-0.0]),
            (4, 1, 3, 24, vec![0.0]),
            (3, 2, 5, 13, vec![0.5, -0.0]),
            (5, 3, 4, 8, vec![-1.25, 0.0, 3.5]),
            (2, 2, 6, 31, vec![-0.0, -0.0]),
        ] {
            let mut seed = 0x2545f491u32;
            let mut next = |k: usize| {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                if k % 7 == 0 { -0.0 } else { (seed as f32 / u32::MAX as f32 - 0.5) * 5.0 }
            };
            let x: Vec<f32> = (0..i * h * w).map(&mut next).collect();
            let k: Vec<f32> = (1..=o * i * 4).map(&mut next).collect();
            let pool_spec = PoolSpec::new(DataFormat::NCHW, tvec![2, 2], PaddingSpec::Valid, None, Some(tvec![2, 2]), i, o);
            let mut model = TypedModel::default();
            let src = model.add_source("x", f32::fact([1, i, h, w])).unwrap();
            let kernel = model.add_const("kernel", Tensor::from_shape(&[o, i, 2, 2], &k).unwrap()).unwrap();
            let b = model.add_const("bias", tensor1(bias)).unwrap();
            let out = model.wire_node("deconv", Deconv::new(pool_spec, KernelFormat::OIHW, tvec![0, 0], 1), &[src, kernel, b]).unwrap();
            model.select_output_outlets(&out).unwrap();
            let model = model.into_optimized().unwrap();
            let mut swapped = model.clone();
            assert_eq!(swap_in_deconv_scatter(&mut swapped).unwrap(), 1, "{i} {o} {h} {w}");
            assert!(swapped.nodes.iter().all(|n| n.op.name() != "DeconvSum"));
            let input = tract_ndarray::Array4::from_shape_vec((1, i, h, w), x).unwrap().into_tensor();
            let run = |m: TypedModel| m.into_runnable().unwrap().run(tvec!(input.clone().into())).unwrap();
            let (expected, got) = (run(model), run(swapped));
            let bits = |t: &Tensor| {
                t.try_as_plain_ram().unwrap().as_slice::<f32>().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            };
            assert_eq!(got[0].shape(), expected[0].shape());
            assert_eq!(bits(&got[0]), bits(&expected[0]), "{i} {o} {h} {w}");
        }
        let proto = onnx_loader().proto_model_for_path(Path::new("assets/selfie_segmentation_landscape.onnx")).unwrap();
        let mut sized = proto.clone();
        retarget_decoder(&mut sized, native_input_size(&proto).unwrap(), (256, 144)).unwrap();
        let mut model = onnx_loader()
            .model_for_proto_model(&sized)
            .unwrap()
            .with_input_fact(0, f32::fact([1, 3, 144, 256]).into())
            .unwrap()
            .into_optimized()
            .unwrap();
        assert_eq!(swap_in_deconv_scatter(&mut model).unwrap(), 1);
    }

    /// A model input borrowed in place gives the same mask, to the bit, as the copied input;
    /// where the first conv is FastSpatialConv it is read where it lies. A borrowed tensor
    /// copies itself for any other reader, and one kept past its run can no longer be read.
    #[test]
    fn borrowed_input_matches_tract_to_the_bit() {
        let values: Vec<f32> = (0..24).map(|i| if i % 5 == 0 { -0.0 } else { i as f32 * 0.37 - 3.0 }).collect();
        let escaped = BorrowedInput::with_tensor(&values, &[2, 3, 4], |t| {
            let bits: Vec<u32> = t.try_as_plain_ram().unwrap().as_slice::<f32>().unwrap().iter().map(|v| v.to_bits()).collect();
            assert_eq!(bits, values.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
            BorrowedInput::with_tensor(&values, &[24], |u| u)
        });
        assert!(escaped.try_as_plain_ram().is_err(), "revoked after its run");

        let mut seg = SelfieSegmenter::load(Path::new("assets/selfie_segmentation_landscape.onnx")).unwrap();
        let (w, h) = (256, 144);
        let borrows = seg.plan_and_borrow(w, h).unwrap().1;
        #[cfg(target_arch = "x86_64")]
        assert_eq!(
            borrows,
            std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") && !std::arch::is_x86_feature_detected!("avx512f")
        );
        eprintln!("model input borrowed in place: {borrows}");
        let mut seed = 0x2545f4914f6cdd1du64;
        for case in 0..3 {
            let v: Vec<f32> = (0..3 * w * h)
                .map(|i| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    match case {
                        0 => (seed % 1000) as f32 / 999.0,
                        1 => if i % 7 == 0 { -0.0 } else { (seed as i32) as f32 / 2.0e9 },
                        _ => (seed as i32) as f32 / 2.0e5,
                    }
                })
                .collect();
            let a = seg.segment(&v, w, h).unwrap();
            let b = seg.segment_borrowed(&v, w, h).unwrap();
            let bits = |m: &Mask| m.data.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert!(bits(&a) == bits(&b), "case {case}: borrowed input changes the mask");
        }
    }

    /// The depthwise convs with the element-wise ops after them folded in give tract's values to
    /// the bit, read at the last folded op of each chain.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn fused_depthwise_epilogues_match_tract_to_the_bit() {
        use tract_onnx::tract_core::tract_linalg::routines::Func;
        let proto = onnx_loader().proto_model_for_path(Path::new("assets/selfie_segmentation_landscape.onnx")).unwrap();
        let mut sized = proto.clone();
        retarget_decoder(&mut sized, native_input_size(&proto).unwrap(), (256, 144)).unwrap();
        let tract_model = onnx_loader()
            .model_for_proto_model(&sized)
            .unwrap()
            .with_input_fact(0, f32::fact([1, 3, 144, 256]).into())
            .unwrap()
            .into_optimized()
            .unwrap();
        let mut fast = tract_model.clone();
        swap_in_fast_resize(&sized, &mut fast).unwrap();
        swap_in_fast_depthwise(&sized, &mut fast).unwrap();
        swap_in_fast_spatial(&sized, &mut fast).unwrap();
        swap_in_owned_bin(&mut fast).unwrap();
        swap_in_fast_pointwise(&mut fast).unwrap();
        swap_in_fast_hard_swish(&mut fast).unwrap();
        swap_in_fast_mean(&mut fast).unwrap();
        swap_in_fast_by_scalar(&mut fast).unwrap();
        swap_in_deconv_scatter(&mut fast).unwrap();
        // The end of each chain: the node after the depthwise, or the add after that.
        let mut names = Vec::new();
        for n in fast.nodes.iter().filter(|n| n.op_as::<FastDepthWise>().is_some()) {
            let next = &fast.nodes[n.outputs[0].successors[0].node];
            let end = match &next.outputs[0].successors[..] {
                [s] if fast.nodes[s.node].op_as::<OwnedBin>().is_some() => &fast.nodes[s.node],
                _ => next,
            };
            names.push(end.name.clone());
        }
        assert_eq!(names.len(), 11);
        let outlets = |m: &TypedModel| names.iter().map(|name| OutletId::new(m.node_by_name(name).unwrap().id, 0)).collect::<Vec<_>>();
        let mut tract_model = tract_model;
        let o = outlets(&tract_model);
        tract_model.select_output_outlets(&o).unwrap();
        let o = outlets(&fast);
        fast.select_output_outlets(&o).unwrap();
        let generic_hardswish = has_avx() && Func::Hardswish.ew_f32().unwrap().name() == "generic_hardswish_f32_4n";
        let folded = fuse_depthwise_epilogues(&mut fast).unwrap();
        eprintln!("folded {folded} (generic hard swish: {generic_hardswish})");
        assert_eq!(folded, if generic_hardswish { 14 } else { 9 });
        assert!(fast.nodes.iter().filter_map(|n| n.op_as::<FastDepthWise>()).filter(|d| d.epi != DwEpi::default()).count() == if generic_hardswish { 11 } else { 6 });
        let (tract_plan, fast_plan) = (tract_model.into_runnable().unwrap(), fast.into_runnable().unwrap());
        let mut seed = 0x6a09e667f3bcc909u64;
        let n = 3 * 144 * 256;
        for case in 0..5 {
            let v: Vec<f32> = (0..n)
                .map(|i| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    match case {
                        0 => 0.0,
                        1 => (seed % 1000) as f32 / 999.0,
                        2 => if i % 7 == 0 { -0.0 } else { (seed as i32) as f32 / 2.0e9 },
                        3 => (seed as i32) as f32 / 2.0e5,
                        _ => (seed as i32) as f32 / 2.0e7,
                    }
                })
                .collect();
            let input = tract_ndarray::Array4::from_shape_vec((1, 3, 144, 256), v).unwrap().into_tensor();
            let a = tract_plan.run(tvec!(input.clone().into())).unwrap();
            let b = fast_plan.run(tvec!(input.into())).unwrap();
            assert_eq!(a.len(), b.len());
            for (i, (a, b)) in a.iter().zip(&b).enumerate() {
                assert_eq!(a.shape(), b.shape());
                let bits = |t: &Tensor| t.to_plain_array_view::<f32>().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                assert!(bits(a) == bits(b), "case {case}, chain {i} ({}) differs", names[i]);
            }
        }
    }

    /// [`sigmoid_fma`] gives tract's [`FUSED_SIGMOID_KERNEL`] to the bit over every f32 input
    /// (every 4099th under valgrind), and the model with sigmoids folded into [`FastMatVec`] and
    /// [`DeconvScatter2x2`] and reshapes folded into their producers gives the same output and the
    /// same value at every folded sigmoid as the model without those folds.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn fused_sigmoid_matches_tract_to_the_bit() {
        use tract_onnx::tract_core::ops::change_axes::IntoShape;
        use tract_onnx::tract_core::tract_linalg::{isa, routines};
        let bits = |t: &Tensor| t.try_as_plain_ram().unwrap().as_slice::<f32>().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        if std::arch::is_x86_feature_detected!("avx") && std::arch::is_x86_feature_detected!("fma") {
            let step: u64 = if crate::usage::valgrind::running() { 4099 } else { 1 };
            let r = routines::declared().into_iter().find(|r| r.func == routines::Func::Sigmoid && r.name() == FUSED_SIGMOID_KERNEL).unwrap();
            assert!(r.isa.satisfied_by(isa::native()));
            let routines::RoutineFactory::F32(make) = r.factory else { panic!("{FUSED_SIGMOID_KERNEL} is not f32") };
            let kernel = make();
            let mut buf = vec![0f32; 1 << 16];
            let mut mine = vec![0f32; 1 << 16];
            let mut b: u64 = 0;
            while b < 1 << 32 {
                let mut n = 0;
                while n < buf.len() && b < 1 << 32 {
                    buf[n] = f32::from_bits(b as u32);
                    n += 1;
                    b += step;
                }
                for (m, x) in mine[..n].chunks_mut(8).zip(buf[..n].chunks(8)) {
                    let mut lanes = [0f32; 8];
                    lanes[..x.len()].copy_from_slice(x);
                    // SAFETY: AVX and FMA checked above.
                    let v = unsafe { std::arch::x86_64::_mm256_loadu_ps(lanes.as_ptr()) };
                    unsafe { std::arch::x86_64::_mm256_storeu_ps(lanes.as_mut_ptr(), sigmoid_fma(v)) };
                    m.copy_from_slice(&lanes[..x.len()]);
                }
                for (i, x) in buf[..n].iter().enumerate() {
                    assert_eq!(sigmoid_fma_scalar(*x).to_bits(), mine[i].to_bits(), "scalar sigmoid({x:e})");
                }
                kernel.run(&mut buf[..n]).unwrap();
                for i in 0..n {
                    assert_eq!(buf[i].to_bits(), mine[i].to_bits(), "sigmoid of bits {:#x}", b - step * (n - i) as u64);
                }
            }
            eprintln!("sigmoid_fma checked against {FUSED_SIGMOID_KERNEL} (step {step})");
        }

        let proto = onnx_loader().proto_model_for_path(Path::new("assets/selfie_segmentation_landscape.onnx")).unwrap();
        let mut sized = proto.clone();
        retarget_decoder(&mut sized, native_input_size(&proto).unwrap(), (256, 144)).unwrap();
        let mut fast = onnx_loader().model_for_proto_model(&sized).unwrap().with_input_fact(0, f32::fact([1, 3, 144, 256]).into()).unwrap().into_optimized().unwrap();
        swap_in_fast_resize(&sized, &mut fast).unwrap();
        swap_in_fast_depthwise(&sized, &mut fast).unwrap();
        swap_in_fast_spatial(&sized, &mut fast).unwrap();
        swap_in_owned_bin(&mut fast).unwrap();
        swap_in_fast_pointwise(&mut fast).unwrap();
        swap_in_fast_matvec(&mut fast).unwrap();
        swap_in_fast_hard_swish(&mut fast).unwrap();
        swap_in_fast_mean(&mut fast).unwrap();
        swap_in_fast_by_scalar(&mut fast).unwrap();
        swap_in_deconv_scatter(&mut fast).unwrap();
        fuse_depthwise_epilogues(&mut fast).unwrap();
        fuse_decoder_elementwise(&mut fast).unwrap();
        // Every sigmoid's value is an output too, so the folded model must give each of them.
        let sigmoids: Vec<OutletId> = fast.nodes.iter().filter(|n| is_f32_sigmoid(&fast, n.id)).map(|n| OutletId::new(n.id, 0)).collect();
        assert_eq!(sigmoids.len(), 11);
        let mut outputs = fast.output_outlets().unwrap().to_vec();
        outputs.extend(&sigmoids);
        fast.select_output_outlets(&outputs).unwrap();
        let reshapes = fast.nodes.iter().filter(|n| n.op_as::<IntoShape>().is_some()).count();
        let mut folded = fast.clone();
        let folded_reshapes = fold_reshapes_into_producers(&mut folded).unwrap();
        let fused = fuse_sigmoids(&mut folded).unwrap();
        let folded_reshapes = folded_reshapes + fold_reshapes_into_producers(&mut folded).unwrap();
        eprintln!("reshapes folded {folded_reshapes} of {reshapes}, sigmoids and adds fused {fused}");
        assert!(folded_reshapes > 0);
        if sigmoid_is_fusable() {
            // Ten sigmoids after a matvec (five of them after an add), the last after the deconv.
            assert_eq!(fused, 16);
            assert!(!folded.nodes.iter().any(|n| is_f32_sigmoid(&folded, n.id)));
            assert!(folded.nodes.iter().any(|n| n.op_as::<DeconvScatter2x2>().is_some_and(|d| d.sigmoid)));
            let first = folded.output_outlets().unwrap()[..1].to_vec();
            assert!(output_is_unit_sigmoid(&folded.clone().with_output_outlets(&first).unwrap()).unwrap());
        } else {
            assert_eq!(fused, 0);
        }
        let plans = [fast.into_runnable().unwrap(), folded.into_runnable().unwrap()];
        let mut seed = 0x452821e638d01377u64;
        for case in 0..4 {
            let v: Vec<f32> = (0..3 * 144 * 256)
                .map(|i| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    match case {
                        0 => (seed % 1000) as f32 / 999.0,
                        1 => if i % 7 == 0 { -0.0 } else { (seed as i32) as f32 / 2.0e9 },
                        2 => (seed as i32) as f32 / 2.0e5,
                        _ => 0.0,
                    }
                })
                .collect();
            let input = tract_ndarray::Array4::from_shape_vec((1, 3, 144, 256), v).unwrap().into_tensor();
            let out: Vec<Vec<Vec<u32>>> = plans.iter().map(|p| p.run(tvec!(input.clone().into())).unwrap().iter().map(|t| bits(t)).collect()).collect();
            assert_eq!(out[0].len(), 12);
            for (j, (a, b)) in out[0].iter().zip(&out[1]).enumerate() {
                assert!(a == b, "case {case}: output {j} differs");
            }
        }
    }

    /// AddScaled and MeanOfSum give the values of the ops they replace to the bit, on their own
    /// over odd shapes and in the whole model.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn decoder_folds_match_tract_to_the_bit() {
        if !has_avx() {
            return;
        }
        let mut seed = 0x243f6a8885a308d3u64;
        let mut values = |n: usize| -> Vec<f32> {
            (0..n)
                .map(|i| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    match i % 13 {
                        0 => -0.0,
                        1 => 0.0,
                        _ => (seed as i32) as f32 / 2.0e8,
                    }
                })
                .collect()
        };
        let bits = |t: &TValue| t.to_plain_array_view::<f32>().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        let tensor = |shape: &[usize], v: Vec<f32>| tract_ndarray::ArrayD::from_shape_vec(shape, v).unwrap().into_tensor();
        let ctx = EvalContext::out_of_plan();
        for shape in [vec![24, 18, 32], vec![16, 36, 64], vec![1, 16, 72, 128], vec![5, 3, 4], vec![7, 1, 9], vec![3, 2, 37], vec![4, 1, 1]] {
            let n: usize = shape.iter().product();
            let mut sshape = shape.clone();
            let lead = if shape[0] == 1 { 2 } else { 1 };
            for d in &mut sshape[lead..] {
                *d = 1;
            }
            let (p, x, s) = (tensor(&shape, values(n)), tensor(&shape, values(n)), tensor(&sshape, values(sshape.iter().product())));
            for scaled_first in [false, true] {
                let op = AddScaled { scaled_first, shape: shape.clone() };
                let want = op.unfused(p.clone().into(), x.clone().into(), s.clone().into()).unwrap();
                // Owned p, owned x, and both shared.
                let got = op.eval(&ctx, tvec!(p.clone().into(), x.clone().into(), s.clone().into())).unwrap();
                assert_eq!(bits(&got[0]), bits(&want[0]), "{shape:?} {scaled_first}");
                let p_shared: TValue = p.clone().into();
                let got = op.eval(&ctx, tvec!(p_shared.clone(), x.clone().into(), s.clone().into())).unwrap();
                assert_eq!(bits(&got[0]), bits(&want[0]), "{shape:?} {scaled_first} x owned");
                let x_shared: TValue = x.clone().into();
                let got = op.eval(&ctx, tvec!(p_shared.clone(), x_shared.clone(), s.clone().into())).unwrap();
                assert_eq!(bits(&got[0]), bits(&want[0]), "{shape:?} {scaled_first} shared");
            }
            let rank = shape.len();
            if rank >= 3 {
                let axis = rank - 2;
                let rows: usize = shape[..axis].iter().product();
                let row: usize = shape[axis..].iter().product();
                let output: Vec<usize> = shape.iter().enumerate().map(|(i, &d)| if i >= axis { 1 } else { d }).collect();
                let mean = FastMean { rows, row, output };
                let op = MeanOfSum { mean: mean.clone(), shape: shape.clone() };
                let sum = OwnedBin { kind: BinKind::Add, shape: shape.clone() }.eval(&ctx, tvec!(p.clone().into(), x.clone().into())).unwrap();
                let want = mean.eval(&ctx, sum).unwrap();
                let got = op.eval(&ctx, tvec!(p.clone().into(), x.clone().into())).unwrap();
                assert_eq!(bits(&got[0]), bits(&want[0]), "mean {shape:?}");
            }
        }

        // The whole model: tract's own, the swapped ops without the folds, and with them.
        let proto = onnx_loader().proto_model_for_path(Path::new("assets/selfie_segmentation_landscape.onnx")).unwrap();
        let mut sized = proto.clone();
        retarget_decoder(&mut sized, native_input_size(&proto).unwrap(), (256, 144)).unwrap();
        let tract_model = onnx_loader().model_for_proto_model(&sized).unwrap().with_input_fact(0, f32::fact([1, 3, 144, 256]).into()).unwrap().into_optimized().unwrap();
        let mut fast = tract_model.clone();
        swap_in_fast_resize(&sized, &mut fast).unwrap();
        swap_in_fast_depthwise(&sized, &mut fast).unwrap();
        swap_in_fast_spatial(&sized, &mut fast).unwrap();
        swap_in_owned_bin(&mut fast).unwrap();
        swap_in_fast_pointwise(&mut fast).unwrap();
        swap_in_fast_matvec(&mut fast).unwrap();
        swap_in_fast_hard_swish(&mut fast).unwrap();
        swap_in_fast_mean(&mut fast).unwrap();
        swap_in_fast_by_scalar(&mut fast).unwrap();
        swap_in_deconv_scatter(&mut fast).unwrap();
        fuse_depthwise_epilogues(&mut fast).unwrap();
        let mut folded = fast.clone();
        let hs_after_spatial = folded.nodes.iter().any(|n| n.op_as::<FastSpatialConv>().is_some()) && folded.nodes.iter().any(|n| n.op_as::<FastHardSwish>().is_some());
        assert_eq!(fuse_decoder_elementwise(&mut folded).unwrap(), 6 + hs_after_spatial as usize);
        assert_eq!(folded.nodes.iter().filter_map(|n| n.op_as::<FastSpatialConv>()).filter(|c| c.hard_swish).count(), hs_after_spatial as usize);
        eprintln!("hard swish folded into the first conv: {hs_after_spatial}");
        assert_eq!(folded.nodes.iter().filter(|n| n.op_as::<AddScaled>().is_some()).count(), 3);
        assert_eq!(folded.nodes.iter().filter(|n| n.op_as::<MeanOfSum>().is_some()).count(), 3);
        let plans = [tract_model.into_runnable().unwrap(), fast.into_runnable().unwrap(), folded.into_runnable().unwrap()];
        let mut seed = 0x13198a2e03707344u64;
        for case in 0..4 {
            let v: Vec<f32> = (0..3 * 144 * 256)
                .map(|i| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    match case {
                        0 => (seed % 1000) as f32 / 999.0,
                        1 => if i % 7 == 0 { -0.0 } else { (seed as i32) as f32 / 2.0e9 },
                        2 => (seed as i32) as f32 / 2.0e5,
                        _ => 0.0,
                    }
                })
                .collect();
            let input = tract_ndarray::Array4::from_shape_vec((1, 3, 144, 256), v).unwrap().into_tensor();
            let out: Vec<Vec<u32>> = plans.iter().map(|p| bits(&p.run(tvec!(input.clone().into())).unwrap()[0])).collect();
            assert!(out[0] == out[2], "case {case}: folds differ from tract");
            assert!(out[1] == out[2], "case {case}: folds differ from the unfolded swaps");
        }
    }

    /// Every f32 sigmoid kernel in UNIT_SIGMOID_KERNELS that runs here returns NaN or a value in
    /// [0, 1] for every one of the 2^32 inputs (a sample of them under valgrind, which runs the
    /// same instructions), so run_model's clamp would leave its output unchanged; and the model
    /// output is copied unclamped only where tract picks one of them.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn unit_sigmoid_kernels_stay_in_the_unit_interval() {
        use tract_onnx::tract_core::tract_linalg::{isa, routines};
        let step: u64 = if crate::usage::valgrind::running() { 4099 } else { 1 };
        let mut checked = Vec::new();
        for r in routines::declared() {
            let routines::RoutineFactory::F32(make) = r.factory else { continue };
            if r.func != routines::Func::Sigmoid || !r.isa.satisfied_by(isa::native()) || !UNIT_SIGMOID_KERNELS.contains(&r.name()) {
                continue;
            }
            let kernel = make();
            let mut buf = vec![0f32; 1 << 16];
            let mut bits: u64 = 0;
            while bits < 1 << 32 {
                let mut n = 0;
                while n < buf.len() && bits < 1 << 32 {
                    buf[n] = f32::from_bits(bits as u32);
                    n += 1;
                    bits += step;
                }
                let first = bits - step * n as u64;
                kernel.run(&mut buf[..n]).unwrap();
                for (k, v) in buf[..n].iter().enumerate() {
                    assert!(v.is_nan() || (v.clamp(0.0, 1.0).to_bits() == v.to_bits()), "{}: sigmoid({:e}) = {v:e}", r.name(), f32::from_bits((first + k as u64 * step) as u32));
                }
            }
            checked.push(r.name());
        }
        eprintln!("checked {checked:?} (step {step})");
        let picked = tract_onnx::tract_core::tract_linalg::routines::Func::Sigmoid.ew_f32().unwrap().name();
        assert!(!UNIT_SIGMOID_KERNELS.contains(&picked) || checked.contains(&picked), "{picked} not checked here");
        let mut seg = SelfieSegmenter::load(Path::new("assets/selfie_segmentation_landscape.onnx")).unwrap();
        seg.plan(256, 144).unwrap();
        assert_eq!(seg.unit_output[&(256, 144)], UNIT_SIGMOID_KERNELS.contains(&picked));
    }

    /// FastSpatialConv's rows-of-three paths (the assembly of fast8_grid and the intrinsics of
    /// fast8_rows, each with its masked tail) give the generic run_fast8 loop's values to the bit, with and without the folded hard swish (run
    /// whenever AVX2 and FMA are there; the generic loop is checked against tract itself in
    /// fast_spatial_matches_tract_to_the_bit, under valgrind).
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn fast_spatial_rows_match_generic_to_the_bit() {
        if !(std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")) {
            return;
        }
        let proto = onnx_loader().proto_model_for_path(Path::new("assets/selfie_segmentation_landscape.onnx")).unwrap();
        let mut sized = proto.clone();
        retarget_decoder(&mut sized, native_input_size(&proto).unwrap(), (256, 144)).unwrap();
        let mut model = onnx_loader().model_for_proto_model(&sized).unwrap().with_input_fact(0, f32::fact([1, 3, 144, 256]).into()).unwrap().into_optimized().unwrap();
        assert_eq!(swap_in_fast_spatial_ungated(&sized, &mut model).unwrap(), 1);
        let node = model.nodes.iter().find(|n| n.op_as::<FastSpatialConv>().is_some()).unwrap();
        let conv = node.op_as::<FastSpatialConv>().unwrap().clone();
        // Both unrolled row counts are run, each with a masked tail.
        let counts: Vec<usize> = conv.runs.iter().filter(|r| r.fast).filter_map(|r| conv.zone_rows[r.zone].as_ref().map(|x| x.len())).collect();
        assert!(counts.contains(&9) && counts.contains(&6));
        // Both run through fast8_grid's assembly by default.
        assert!(conv.runs.iter().filter(|r| r.fast && conv.zone_rows[r.zone].is_some()).all(|r| conv.zone_grid[r.zone].is_some()));
        assert!(conv.runs.iter().any(|r| r.fast && conv.zone_rows[r.zone].is_some() && r.len > r.fma_end));
        let konst = |i: usize| model.outlet_fact(node.inputs[i]).unwrap().konst.clone().unwrap();
        let (k, b) = ((*konst(1)).clone(), (*konst(2)).clone());
        let mut seed = 0x9e3779b97f4a7c15u64;
        let ctx = EvalContext::out_of_plan();
        let bits = |t: &TValue| t.to_plain_array_view::<f32>().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        for case in 0..4 {
            let v: Vec<f32> = (0..3 * 144 * 256)
                .map(|i| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    match case {
                        0 => (seed % 1000) as f32 / 999.0,
                        1 => if i % 7 == 0 { -0.0 } else { (seed as i32) as f32 / 2.0e8 },
                        2 => (seed as i32) as f32 / 2.0e5,
                        _ => f32::from_bits((seed as u32 & 0x807f_ffff) | 0x3c00_0000 | ((seed >> 40) as u32 & 0x0f80_0000)),
                    }
                })
                .collect();
            let input = tract_ndarray::Array4::from_shape_vec((1, 3, 144, 256), v).unwrap().into_tensor();
            let inputs = || tvec!(input.clone().into_tvalue(), k.clone().into_tvalue(), b.clone().into_tvalue());
            for hs in [false, true] {
                let mut fast = conv.clone();
                fast.hard_swish = hs;
                let mut generic = fast.clone();
                generic.rows_path = ROWS_GENERIC;
                let mut intrinsics = fast.clone();
                intrinsics.rows_path = ROWS_INTRINSICS;
                let (got, want) = (fast.eval(&ctx, inputs()).unwrap(), generic.eval(&ctx, inputs()).unwrap());
                let unrolled = intrinsics.eval(&ctx, inputs()).unwrap();
                assert!(bits(&unrolled[0]) == bits(&want[0]), "case {case}, hard swish {hs}: unrolled rows differ");
                assert!(bits(&got[0]) == bits(&want[0]), "case {case}, hard swish {hs}: assembly rows differ");
            }
        }
    }

    /// The first conv with the hard swish after it folded in gives the conv's values put through
    /// FastHardSwish, to the bit, on every path the conv has (run whenever AVX2 and FMA are
    /// there, whether or not tract would pick the kernel FastSpatialConv mirrors).
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn fast_spatial_hard_swish_matches_to_the_bit() {
        if !(std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")) {
            return;
        }
        let proto = onnx_loader().proto_model_for_path(Path::new("assets/selfie_segmentation_landscape.onnx")).unwrap();
        let mut sized = proto.clone();
        retarget_decoder(&mut sized, native_input_size(&proto).unwrap(), (256, 144)).unwrap();
        let mut model = onnx_loader().model_for_proto_model(&sized).unwrap().with_input_fact(0, f32::fact([1, 3, 144, 256]).into()).unwrap().into_optimized().unwrap();
        assert_eq!(swap_in_fast_spatial_ungated(&sized, &mut model).unwrap(), 1);
        let node = model.nodes.iter().find(|n| n.op_as::<FastSpatialConv>().is_some()).unwrap();
        let conv = node.op_as::<FastSpatialConv>().unwrap().clone();
        let konst = |i: usize| model.outlet_fact(node.inputs[i]).unwrap().konst.clone().unwrap();
        let (k, b) = ((*konst(1)).clone(), (*konst(2)).clone());
        assert_eq!((k.shape()[1], b.shape()[1]), (16, 16));
        let mut fused = conv.clone();
        fused.hard_swish = true;
        // Also run_fast8's intrinsics and generic loops over the rows of three taps, in place of
        // the assembly of fast8_grid.
        let mut intrinsics = conv.clone();
        intrinsics.rows_path = ROWS_INTRINSICS;
        let mut intrinsics_fused = intrinsics.clone();
        intrinsics_fused.hard_swish = true;
        let mut generic = conv.clone();
        generic.rows_path = ROWS_GENERIC;
        let mut generic_fused = generic.clone();
        generic_fused.hard_swish = true;
        let mut seed = 0x2545f4914f6cdd1du64;
        let ctx = EvalContext::out_of_plan();
        let bits = |t: &TValue| t.to_plain_array_view::<f32>().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        for case in 0..4 {
            let v: Vec<f32> = (0..3 * 144 * 256)
                .map(|i| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    match case {
                        0 => (seed % 1000) as f32 / 999.0,
                        1 => if i % 7 == 0 { -0.0 } else { (seed as i32) as f32 / 2.0e8 },
                        2 => (seed as i32) as f32 / 2.0e5,
                        _ => 0.0,
                    }
                })
                .collect();
            let input = tract_ndarray::Array4::from_shape_vec((1, 3, 144, 256), v).unwrap().into_tensor();
            let inputs = || tvec!(input.clone().into_tvalue(), k.clone().into_tvalue(), b.clone().into_tvalue());
            for (plain, fused) in [(&conv, &fused), (&intrinsics, &intrinsics_fused), (&generic, &generic_fused)] {
                let want = FastHardSwish.eval(&ctx, plain.eval(&ctx, inputs()).unwrap()).unwrap();
                let got = fused.eval(&ctx, inputs()).unwrap();
                assert!(bits(&got[0]) == bits(&want[0]), "case {case}, rows path {}: folded hard swish differs", plain.rows_path);
            }
        }
    }
    #[test]
    fn suffix_bin_matches_tract_to_the_bit() {
        use tract_onnx::tract_core::ops::binary::BinMiniOp;
        let specials = [-0.0f32, 0.0, f32::MIN_POSITIVE / 4.0, f32::INFINITY, 1e30, -1e30];
        let gen = |shape: &[usize], step: f32| -> Tensor {
            let v: Vec<f32> = (0..shape.iter().product())
                .map(|i: usize| if i % 9 == 0 { specials[i / 9 % specials.len()] } else { i as f32 * step - 1.7 })
                .collect();
            tract_ndarray::ArrayD::from_shape_vec(shape.to_vec(), v).unwrap().into_tensor()
        };
        let bits = |t: &Tensor| t.try_as_plain_ram().unwrap().as_slice::<f32>().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        let sa = [3usize, 7, 11];
        for sb in [[1usize, 1, 11], [1, 7, 11], [1, 1, 1]] {
            let (a, b) = (gen(&sa, 0.013), gen(&sb, 0.37));
            let eval = |op: &dyn BinMiniOp| op.eval(a.clone().into_tvalue(), b.clone().into_tvalue(), f32::datum_type()).unwrap();
            for (kind, expect) in [
                (BinKind::Add, eval(&tract_onnx::tract_core::ops::math::Add)),
                (BinKind::Mul, eval(&tract_onnx::tract_core::ops::math::Mul)),
            ] {
                let op = SuffixBin { kind, a: sa.to_vec(), b: sb.to_vec() };
                for shared in [false, true] {
                    let input = a.clone().into_tvalue();
                    let keep = shared.then(|| input.clone());
                    let got = op.eval(&EvalContext::out_of_plan(), tvec!(input, b.clone().into_tvalue())).unwrap().remove(0);
                    assert_eq!(bits(&got), bits(&expect), "{kind:?} {sb:?} shared {shared}");
                    assert!(keep.is_none_or(|k| bits(&k) == bits(&a)), "a shared input was written to");
                }
            }
        }
    }

    /// The AMX transpose moves every bit pattern where it belongs, NaNs, infinities and negative
    /// zeros too, and writes nothing between the rows.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn amx_transpose_moves_every_bit() {
        let proto = onnx_loader().proto_model_for_path(Path::new("assets/selfie_segmentation_landscape.onnx")).unwrap();
        let mut sized = proto.clone();
        retarget_decoder(&mut sized, native_input_size(&proto).unwrap(), (256, 144)).unwrap();
        let model = onnx_loader().model_for_proto_model(&sized).unwrap().with_input_fact(0, f32::fact([1, 3, 144, 256]).into()).unwrap().into_optimized().unwrap();
        if !tract_uses_amx(&model) {
            return;
        }
        for k in [16usize, 24, 40, 72, 128] {
            let mut seed = 0x9e3779b9u32;
            let src: Vec<f32> = (0..16 * k)
                .map(|i| {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    match i % 11 {
                        0 => -0.0,
                        1 => f32::INFINITY,
                        2 => f32::NAN,
                        3 => f32::from_bits(seed & 0xffff),
                        _ => (seed as i32) as f32 / 1.0e8,
                    }
                })
                .collect();
            let mut dst = vec![7.5f32; 32 * k];
            // SAFETY: tract runs AMX here; the lengths are the ones transpose16 asks for.
            unsafe {
                amx::set();
                transpose16(src.as_ptr(), k, dst.as_mut_ptr());
                amx::clr();
            }
            for (c, row) in dst.as_chunks::<32>().0.iter().enumerate() {
                for (p, v) in row.iter().enumerate() {
                    let want = if p < 16 { src[p * k + c] } else { 7.5 };
                    assert_eq!(v.to_bits(), want.to_bits(), "k {k}: row {c} at {p}");
                }
            }
            // 32 rows at once: these and the same ones in reverse order.
            let both: Vec<f32> = src.iter().chain(src.iter().rev()).copied().collect();
            let mut room = vec![7.5f32; 32 * k + 32];
            let start = room.as_ptr().align_offset(amx::PAIR_ALIGN);
            let dst = &mut room[start..][..32 * k];
            // SAFETY: as above, for transpose32, and dst is aligned.
            unsafe {
                amx::set();
                transpose32(both.as_ptr(), k, dst.as_mut_ptr());
                amx::clr();
            }
            for (c, row) in dst.as_chunks::<32>().0.iter().enumerate() {
                for (p, v) in row.iter().enumerate() {
                    assert_eq!(v.to_bits(), both[p * k + c].to_bits(), "32 rows, k {k}: row {c} at {p}");
                }
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn amx_pointwise_matches_tract_to_the_bit() {
        let proto = onnx_loader().proto_model_for_path(Path::new("assets/selfie_segmentation_landscape.onnx")).unwrap();
        for (w, h) in [(256usize, 144usize), (192, 112), (128, 80), (144, 256)] {
            let mut sized = proto.clone();
            retarget_decoder(&mut sized, native_input_size(&proto).unwrap(), (w, h)).unwrap();
            let mut model = onnx_loader()
                .model_for_proto_model(&sized)
                .unwrap()
                .with_input_fact(0, f32::fact([1, 3, h, w]).into())
                .unwrap()
                .into_optimized()
                .unwrap();
            let on_amx = model.nodes.iter().any(|n| n.op.info().unwrap().join(" ").contains("apple_amx_mmm_f32"));
            let outlets: Vec<OutletId> = model.nodes.iter().filter(|n| n.op.name() == "OptMatMul").map(|n| OutletId::new(n.id, 0)).collect();
            model.select_output_outlets(&outlets).unwrap();
            let mut fast = model.clone();
            let swapped = swap_in_amx_pointwise(&mut fast).unwrap();
            eprintln!("{w}x{h}: {swapped} of {} matmuls swapped", outlets.len());
            assert!((swapped > 0) == on_amx && ((w, h) != (256, 144) || !on_amx || swapped >= 20), "{w}x{h}: {swapped} swapped");
            let (tract_plan, fast_plan) = (model.into_runnable().unwrap(), fast.into_runnable().unwrap());
            let mut seed = 0x2545f4914f6cdd1du64;
            for case in 0..5 {
                let v: Vec<f32> = (0..3 * h * w)
                    .map(|i| {
                        seed ^= seed << 13;
                        seed ^= seed >> 7;
                        seed ^= seed << 17;
                        match case {
                            0 => 0.0,
                            1 => (seed % 1000) as f32 / 999.0,
                            2 => if i % 7 == 0 { -0.0 } else { (seed as i32) as f32 / 2.0e9 },
                            3 => (i % w) as f32 / w as f32,
                            _ => (seed as i32) as f32 / 2.0e7,
                        }
                    })
                    .collect();
                let input = tract_ndarray::Array4::from_shape_vec((1, 3, h, w), v).unwrap().into_tensor();
                let a = tract_plan.run(tvec!(input.clone().into())).unwrap();
                let b = fast_plan.run(tvec!(input.into())).unwrap();
                for (i, (a, b)) in a.iter().zip(&b).enumerate() {
                    assert_eq!(a.shape(), b.shape());
                    let bits = |t: &Tensor| t.try_as_plain_ram().unwrap().as_slice::<f32>().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                    let (a, b) = (bits(a), bits(b));
                    let first = a.iter().zip(&b).position(|(a, b)| a != b);
                    assert!(first.is_none(), "{w}x{h} case {case}, matmul {i} differs first at {first:?}: {:?} {:?}", first.map(|f| f32::from_bits(a[f])), first.map(|f| f32::from_bits(b[f])));
                }
            }
        }
    }

    /// The first conv on AMX and on NEON gives tract's own to the bit, at sizes whose rows end in
    /// different places of the tiles. tract lowers it another way at some small sizes.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn fast_spatial_amx_matches_tract_to_the_bit() {
        let proto = onnx_loader().proto_model_for_path(Path::new("assets/selfie_segmentation_landscape.onnx")).unwrap();
        for (w, h) in [(256usize, 144usize), (192, 112), (128, 80), (144, 256), (320, 176), (208, 256)] {
            let mut sized = proto.clone();
            retarget_decoder(&mut sized, native_input_size(&proto).unwrap(), (w, h)).unwrap();
            let model = onnx_loader()
                .model_for_proto_model(&sized)
                .unwrap()
                .with_input_fact(0, f32::fact([1, 3, h, w]).into())
                .unwrap()
                .into_optimized()
                .unwrap();
            let Some(conv) = model.nodes.iter().find(|n| n.op.name() == "DirectSpatialConv").map(|n| n.id) else {
                assert!((w, h) != (256, 144), "tract runs the first conv another way");
                continue;
            };
            let on_amx = model.nodes.iter().any(|n| n.op.info().unwrap().join(" ").contains("apple_amx_mmm_f32"));
            let mut fast = model.clone();
            assert_eq!(swap_in_fast_spatial(&sized, &mut fast).unwrap(), 1);
            let mut amx = fast.clone();
            let swapped = use_amx_in_fast_spatial(&mut amx).unwrap();
            eprintln!("{w}x{h}: {swapped} first conv on AMX");
            assert!(swapped == on_amx as usize, "{w}x{h}");
            let plans = [model, fast, amx].map(|mut m| {
                m.select_output_outlets(&[OutletId::new(conv, 0)]).unwrap();
                m.into_runnable().unwrap()
            });
            let mut seed = 0x2545f4914f6cdd1du64;
            for case in 0..5 {
                let v: Vec<f32> = (0..3 * h * w)
                    .map(|i| {
                        seed ^= seed << 13;
                        seed ^= seed >> 7;
                        seed ^= seed << 17;
                        match case {
                            0 => 0.0,
                            1 => (seed % 1000) as f32 / 999.0,
                            2 => if i % 7 == 0 { -0.0 } else { (seed as i32) as f32 / 2.0e9 },
                            3 => (seed as i32) as f32 / 2.0e5,
                            _ => f32::from_bits((seed as u32 & 0x807f_ffff) | 0x3c00_0000 | ((seed >> 40) as u32 & 0x0f80_0000)),
                        }
                    })
                    .collect();
                let input = tract_ndarray::Array4::from_shape_vec((1, 3, h, w), v).unwrap().into_tensor();
                let [want, neon, amx] = [0, 1, 2].map(|i: usize| {
                    let out = plans[i].run(tvec!(input.clone().into())).unwrap().remove(0);
                    out.to_plain_array_view::<f32>().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                });
                for (name, got) in [("NEON", neon), ("AMX", amx)] {
                    assert_eq!(got.len(), want.len());
                    let first = want.iter().zip(&got).position(|(a, b)| a != b);
                    assert!(first.is_none(), "{w}x{h} case {case}: {name} differs first at {first:?}");
                }
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn fast_depthwise_hwc_matches_tract_to_the_bit() {
        let proto = onnx_loader().proto_model_for_path(Path::new("assets/selfie_segmentation_landscape.onnx")).unwrap();
        let mut sized = proto.clone();
        retarget_decoder(&mut sized, native_input_size(&proto).unwrap(), (256, 144)).unwrap();
        let mut model = onnx_loader()
            .model_for_proto_model(&sized)
            .unwrap()
            .with_input_fact(0, f32::fact([1, 3, 144, 256]).into())
            .unwrap()
            .into_optimized()
            .unwrap();
        let outlets: Vec<OutletId> = model
            .nodes
            .iter()
            .filter(|n| n.op.name() == "DepthWiseConv" && depthwise_is_channel_last(&n.op.info().unwrap()))
            .map(|n| OutletId::new(n.id, 0))
            .collect();
        assert!(!outlets.is_empty());
        model.select_output_outlets(&outlets).unwrap();
        let mut fast = model.clone();
        assert_eq!(swap_in_fast_depthwise_hwc(&sized, &mut fast).unwrap(), outlets.len());
        let mut amx = fast.clone();
        let (on_amx, moved) = (tract_uses_amx(&amx), use_amx_in_depthwise_hwc(&mut amx).unwrap());
        eprintln!("{moved} of {} depthwise convs on AMX", outlets.len());
        assert_eq!(moved, if on_amx { outlets.len() } else { 0 });
        let amx_plan = amx.into_runnable().unwrap();
        let (tract_plan, fast_plan) = (model.into_runnable().unwrap(), fast.into_runnable().unwrap());
        let mut seed = 0x2545f4914f6cdd1du64;
        let n = 3 * 144 * 256;
        for case in 0..4 {
            let v: Vec<f32> = (0..n)
                .map(|i| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    match case {
                        0 => 0.0,
                        1 => (seed % 1000) as f32 / 999.0,
                        2 => if i % 7 == 0 { -0.0 } else { (seed as i32) as f32 / 2.0e9 },
                        _ => (seed as i32) as f32 / 2.0e5,
                    }
                })
                .collect();
            let input = tract_ndarray::Array4::from_shape_vec((1, 3, 144, 256), v).unwrap().into_tensor();
            let a = tract_plan.run(tvec!(input.clone().into())).unwrap();
            let b = fast_plan.run(tvec!(input.clone().into())).unwrap();
            let c = amx_plan.run(tvec!(input.into())).unwrap();
            for (i, (a, b)) in a.iter().zip(&b).enumerate() {
                assert_eq!(a.shape(), b.shape());
                let bits = |t: &Tensor| t.try_as_plain_ram().unwrap().as_slice::<f32>().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                assert!(bits(a) == bits(b), "case {case}, depthwise {i} differs");
                assert!(bits(a) == bits(&c[i]), "case {case}, depthwise {i} differs on AMX");
            }
        }
    }

    /// The element-wise passes written for arm64 give the values of tract's ops to the bit, with
    /// inputs owned and shared.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn arm64_elementwise_passes_match_tract_to_the_bit() {
        use tract_onnx::tract_core::ops::binary::BinMiniOp;
        use tract_onnx::tract_core::ops::math::{Add, Mul};
        use tract_onnx::tract_core::ops::nn::{Reduce, Reducer};
        let mut seed = 0x9e3779b9u32;
        let mut tensor = |shape: &[usize]| -> Tensor {
            let v: Vec<f32> = (0..shape.iter().product())
                .map(|_: usize| {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    match seed % 5 {
                        0 => -0.0,
                        1 => 0.0,
                        _ => (seed as i32) as f32 / 3.0e8,
                    }
                })
                .collect();
            Tensor::from_shape(shape, &v).unwrap()
        };
        let bits = |t: &Tensor| t.try_as_plain_ram().unwrap().as_slice::<f32>().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        let ctx = EvalContext::out_of_plan();
        let dt = f32::datum_type();
        for shape in [[36usize, 64, 16], [9, 16, 96], [9, 16, 128], [3, 5, 32]] {
            let (x, s) = (tensor(&shape), tensor(&[1, 1, shape[2]]));
            for kind in [BinKind::Add, BinKind::Mul] {
                let args = || (x.clone().into_tvalue(), s.clone().into_tvalue());
                let (a, b) = args();
                let want = if kind == BinKind::Add { Add.eval(a, b, dt) } else { Mul.eval(a, b, dt) }.unwrap();
                let op = SuffixBin { kind, a: shape.to_vec(), b: vec![1, 1, shape[2]] };
                let shared = x.clone().into_tvalue();
                for (name, a) in [("owned", x.clone().into_tvalue()), ("shared", shared.clone())] {
                    let got = op.eval(&ctx, tvec!(a, s.clone().into_tvalue())).unwrap();
                    assert!(bits(&got[0]) == bits(&want), "{kind:?} {shape:?} {name}");
                }
                assert!(bits(&shared) == bits(&x), "a shared input was written to");
            }
            let reduce = Reduce::new(tvec![0, 1], Reducer::Mean);
            let want = reduce.eval(&ctx, tvec!(x.clone().into_tvalue())).unwrap();
            let op = LeadingMean { rows: shape[0] * shape[1], inner: shape[2], output: vec![1, 1, shape[2]] };
            let got = op.eval(&ctx, tvec!(x.clone().into_tvalue())).unwrap();
            assert_eq!(got[0].shape(), want[0].shape());
            assert!(bits(&got[0]) == bits(&want[0]), "mean {shape:?}");
        }
        for shape in [[16usize, 72, 128], [24, 18, 32], [5, 3, 4], [3, 7, 5]] {
            let (a, b) = (tensor(&shape), tensor(&shape));
            let mean = FastMean { rows: shape[0], row: shape[1] * shape[2], output: vec![shape[0], 1, 1] };
            let sum = Add.eval(a.clone().into_tvalue(), b.clone().into_tvalue(), dt).unwrap();
            let want = Reduce::new(tvec![1, 2], Reducer::Mean).eval(&ctx, tvec!(sum.into_tvalue())).unwrap();
            let got = MeanOfSum { mean, shape: shape.to_vec() }.eval(&ctx, tvec!(a.into_tvalue(), b.into_tvalue())).unwrap();
            assert!(bits(&got[0]) == bits(&want[0]), "mean of a sum {shape:?}");
        }
        // The AMX pass, only where the model's own graph would use it.
        let proto = onnx_loader().proto_model_for_path(Path::new("assets/selfie_segmentation_landscape.onnx")).unwrap();
        let mut sized = proto.clone();
        retarget_decoder(&mut sized, native_input_size(&proto).unwrap(), (256, 144)).unwrap();
        let mut model = onnx_loader().model_for_proto_model(&sized).unwrap().with_input_fact(0, f32::fact([1, 3, 144, 256]).into()).unwrap().into_optimized().unwrap();
        if !tract_uses_amx(&model) {
            return;
        }
        swap_in_owned_bin(&mut model).unwrap();
        assert_eq!(swap_in_amx_add_scaled(&mut model).unwrap(), 3);
        for (shape, scales) in [([16usize, 72, 128], [16usize, 1, 1]), ([24, 18, 32], [24, 1, 1]), ([2, 4, 64], [2, 4, 1])] {
            let (p, x, s) = (tensor(&shape), tensor(&shape), tensor(&scales));
            let v = |t: &Tensor| t.clone().into_tvalue();
            let want = Add.eval(v(&p), Mul.eval(v(&x), v(&s), dt).unwrap().into_tvalue(), dt).unwrap();
            let op = AmxAddScaled { shape: shape.to_vec() };
            let (ps, xs) = (v(&p), v(&x));
            for (name, p, x) in [("p owned", v(&p), xs.clone()), ("x owned", ps.clone(), v(&x)), ("shared", ps.clone(), xs.clone())] {
                let got = op.eval(&ctx, tvec!(p, x, v(&s))).unwrap();
                let first = bits(&got[0]).iter().zip(&bits(&want)).position(|(a, b)| a != b);
                assert!(first.is_none(), "scaled add {shape:?} {name}: differs first at {first:?}");
            }
            assert!(bits(&ps) == bits(&p) && bits(&xs) == bits(&x), "a shared input was written to");
        }
    }

    /// The plan as built, every swap in it, gives the output of tract's own model to the bit.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn whole_plan_matches_tract_to_the_bit() {
        let proto = onnx_loader().proto_model_for_path(Path::new("assets/selfie_segmentation_landscape.onnx")).unwrap();
        let mut sized = proto.clone();
        retarget_decoder(&mut sized, native_input_size(&proto).unwrap(), (256, 144)).unwrap();
        let model = onnx_loader().model_for_proto_model(&sized).unwrap().with_input_fact(0, f32::fact([1, 3, 144, 256]).into()).unwrap().into_optimized().unwrap();
        let on_amx = tract_uses_amx(&model);
        let tract_plan = model.into_runnable().unwrap();
        let mut seg = SelfieSegmenter::load(Path::new("assets/selfie_segmentation_landscape.onnx")).unwrap();
        let plan = seg.plan(256, 144).unwrap().clone();
        let nodes = &plan.model().nodes;
        let tails: Vec<AmxTail> =
            nodes.iter().filter_map(|n| n.op_as::<FastDepthWiseHwc>().map(|op| op.tail).or(n.op_as::<AmxDepthWiseChw>().map(|op| op.tail))).collect();
        let count = |f: fn(&AmxTail) -> bool| tails.iter().filter(|t| f(t)).count();
        assert_eq!((count(|t| t.max.is_some()), count(|t| t.residual)), if on_amx { (6, 3) } else { (0, 0) });
        assert_eq!(plan.model().nodes.iter().filter(|n| n.op_as::<FastHardSwish>().is_some()).count(), 11);
        let mut seed = 0x9e3779b9u32;
        for case in 0..4 {
            let v: Vec<f32> = (0..3 * 144 * 256)
                .map(|i| {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    match case {
                        0 => 0.0,
                        1 => (seed % 256) as f32 / 255.0,
                        2 => (i % 256) as f32 / 255.0,
                        _ => ((i / 256 % 144) as f32 / 143.0 + (seed % 16) as f32 / 255.0).min(1.0),
                    }
                })
                .collect();
            let x = Tensor::from_shape(&[1, 3, 144, 256], &v).unwrap();
            let run = |p: &Plan| p.run(tvec!(x.clone().into_tvalue())).unwrap()[0].to_plain_array_view::<f32>().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            let (want, got) = (run(&tract_plan), run(&plan));
            let first = want.iter().zip(&got).position(|(a, b)| a != b);
            assert!(want.len() == got.len() && first.is_none(), "case {case}: differs first at {first:?}");
        }
    }

    /// The channel-first depthwise convs on AMX give tract's own to the bit.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn amx_depthwise_chw_matches_tract_to_the_bit() {
        let proto = onnx_loader().proto_model_for_path(Path::new("assets/selfie_segmentation_landscape.onnx")).unwrap();
        for (w, h) in [(256usize, 144usize), (320, 176), (208, 144), (144, 256)] {
            let mut sized = proto.clone();
            retarget_decoder(&mut sized, native_input_size(&proto).unwrap(), (w, h)).unwrap();
            let model = onnx_loader()
                .model_for_proto_model(&sized)
                .unwrap()
                .with_input_fact(0, f32::fact([1, 3, h, w]).into())
                .unwrap()
                .into_optimized()
                .unwrap();
            let on_amx = tract_uses_amx(&model);
            let mut fast = model.clone();
            let swapped = swap_in_amx_depthwise_chw(&sized, &mut fast).unwrap();
            eprintln!("{w}x{h}: {swapped} channel-first depthwise convs on AMX");
            assert!((w, h) != (256, 144) || (swapped > 0) == on_amx);
            let outlets: Vec<OutletId> = fast.nodes.iter().filter(|n| n.op.name() == "AmxDepthWiseChw").map(|n| OutletId::new(n.id, 0)).collect();
            if outlets.is_empty() {
                continue;
            }
            // The convs alone, on inputs of their own.
            for outlet in outlets {
                let inputs = &model.nodes[outlet.node].inputs;
                let shape = model.outlet_fact(inputs[0]).unwrap().shape.as_concrete().unwrap().to_vec();
                let konst = |i: usize| model.outlet_fact(inputs[i]).unwrap().konst.clone().unwrap().into_tvalue();
                let mut seed = 0x2545f491u32;
                for case in 0..5 {
                    let v: Vec<f32> = (0..shape.iter().product::<usize>())
                        .map(|i| {
                            seed ^= seed << 13;
                            seed ^= seed >> 17;
                            seed ^= seed << 5;
                            match case {
                                0 => 0.0,
                                1 => -0.0,
                                2 => if i % 7 == 0 { -0.0 } else { (seed as i32) as f32 / 2.0e8 },
                                3 => (seed as i32) as f32 / 2.0e5,
                                _ => f32::from_bits((seed & 0x807f_ffff) | 0x3c00_0000 | (seed.rotate_left(9) & 0x0f80_0000)),
                            }
                        })
                        .collect();
                    let x = Tensor::from_shape(&shape, &v).unwrap();
                    let run = |m: &TypedModel| {
                        let out = m.nodes[outlet.node].op.eval(&EvalContext::out_of_plan(), tvec!(x.clone().into(), konst(1), konst(2))).unwrap().remove(0);
                        assert_eq!(out.shape(), &shape[..]);
                        out.to_plain_array_view::<f32>().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                    };
                    let (want, got) = (run(&model), run(&fast));
                    let first = want.iter().zip(&got).position(|(a, b)| a != b);
                    assert!(first.is_none(), "{shape:?} case {case}: differs first at {first:?}");
                    // And with a max, then an add of the input, done in the tiles.
                    for residual in [false, true] {
                        let mut op = fast.nodes[outlet.node].op_as::<AmxDepthWiseChw>().unwrap().clone();
                        op.tail = AmxTail { max: Some(0), residual };
                        let mut got = vec![f32::NAN; v.len()];
                        op.run(&v, &mut got);
                        let want = want.iter().zip(&v).map(|(w, x)| {
                            let m = f32::from_bits(*w).max(0.0);
                            if residual { m + x } else { m }
                        });
                        let first = want.zip(&got).position(|(a, b)| a.to_bits() != b.to_bits());
                        assert!(first.is_none(), "{shape:?} case {case}, residual {residual}: differs first at {first:?}");
                    }
                }
            }
        }
    }

    /// Every AMX depthwise tile (3 and 5 wide, stride 1 and 2) against the NEON op, on channel
    /// counts that end inside a block and on widths that end inside a tile or have none.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn depthwise_hwc_amx_matches_neon_to_the_bit() {
        let proto = onnx_loader().proto_model_for_path(Path::new("assets/selfie_segmentation_landscape.onnx")).unwrap();
        let mut sized = proto.clone();
        retarget_decoder(&mut sized, native_input_size(&proto).unwrap(), (256, 144)).unwrap();
        let model = onnx_loader()
            .model_for_proto_model(&sized)
            .unwrap()
            .with_input_fact(0, f32::fact([1, 3, 144, 256]).into())
            .unwrap()
            .into_optimized()
            .unwrap();
        if !tract_uses_amx(&model) {
            return;
        }
        let mut seed = 0x9e3779b9u32;
        let mut values = |n: usize| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    if seed.is_multiple_of(11) { 0.0 } else { (seed as f32 / u32::MAX as f32 - 0.5) * 7.0 }
                })
                .collect()
        };
        for (kh, kw, s, pad) in [(3, 3, 1, 1), (5, 5, 1, 2), (3, 3, 2, 1), (5, 5, 2, 2), (3, 3, 2, 0), (5, 3, 1, 1)] {
            for c in [16, 24, 40, 64, 100] {
                for (ih, iw) in [(9, 16), (6, 5), (11, 33), (7, 7)] {
                    let (oh, ow) = ((ih + 2 * pad - kh) / s + 1, (iw + 2 * pad - kw) / s + 1);
                    let mut op = FastDepthWiseHwc { output: vec![oh, ow, c], c, ih, iw, kh, kw, sh: s, sw: s, pt: pad, pl: pad, oh, ow, amx: false, tail: AmxTail::default() };
                    assert!(op.fits_amx());
                    let (x, k, b) = (values(ih * iw * c), values(kh * kw * c), values(c));
                    let (mut neon, mut amx) = (vec![0f32; oh * ow * c], vec![f32::NAN; oh * ow * c]);
                    op.run(&x, &k, &b, &mut neon);
                    op.amx = true;
                    op.run(&x, &k, &b, &mut amx);
                    let first = neon.iter().zip(&amx).position(|(a, b)| a.to_bits() != b.to_bits());
                    assert!(first.is_none(), "{kh}x{kw} stride {s} pad {pad}, {ih}x{iw}x{c}: differs first at {first:?}");
                    // And with a max, then an add of the input, done in the tiles.
                    for residual in [false, true] {
                        if residual && (oh, ow) != (ih, iw) {
                            continue;
                        }
                        op.tail = AmxTail { max: Some(0.25f32.to_bits()), residual };
                        op.run(&x, &k, &b, &mut amx);
                        let want = neon.iter().enumerate().map(|(i, v)| if residual { v.max(0.25) + x[i] } else { v.max(0.25) });
                        let first = want.zip(&amx).position(|(a, b)| a.to_bits() != b.to_bits());
                        assert!(first.is_none(), "{kh}x{kw} stride {s} pad {pad}, {ih}x{iw}x{c}, residual {residual}: differs first at {first:?}");
                    }
                }
            }
        }
    }
}

