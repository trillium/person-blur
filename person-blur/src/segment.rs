//! Person segmentation: a small public model run on the CPU with tract, a pure-Rust ONNX
//! runtime, on a downscaled copy of the frame.

use std::collections::HashMap;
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

/// MediaPipe Selfie Segmentation (landscape), Apache-2.0, loaded from its ONNX export.
///
/// The export bakes the decoder's three upsampling targets in as constants for its native
/// 256x144 input. To run it at other sizes the loader rewrites each target to the size of the
/// encoder level it rejoins, computed for the requested input; the weights are untouched.
pub struct SelfieSegmenter {
    proto: pb::ModelProto,
    native: (usize, usize),
    plans: HashMap<(usize, usize), Plan>,
}

impl SelfieSegmenter {
    pub fn load(path: &Path) -> Result<SelfieSegmenter> {
        let proto = onnx_loader()
            .proto_model_for_path(path)
            .with_context(|| format!("reading segmentation model {}", path.display()))?;
        let native = native_input_size(&proto)?;
        Ok(SelfieSegmenter { proto, native, plans: HashMap::new() })
    }

    fn plan(&mut self, width: usize, height: usize) -> Result<&Plan> {
        if !self.plans.contains_key(&(width, height)) {
            let mut proto = self.proto.clone();
            retarget_decoder(&mut proto, self.native, (width, height))?;
            let mut model = onnx_loader()
                .model_for_proto_model(&proto)?
                .with_input_fact(0, f32::fact([1, 3, height, width]).into())?
                .into_optimized()?;
            swap_in_fast_resize(&proto, &mut model)?;
            swap_in_fast_depthwise(&proto, &mut model)?;
            swap_in_fast_spatial(&proto, &mut model)?;
            swap_in_owned_bin(&mut model)?;
            swap_in_fast_pointwise(&mut model)?;
            let plan = model.into_runnable()?;
            self.plans.insert((width, height), plan);
        }
        Ok(&self.plans[&(width, height)])
    }
}

impl Segmenter for SelfieSegmenter {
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
}

impl SelfieSegmenter {
    fn run_model(&mut self, input: Tensor, width: usize, height: usize) -> Result<Mask> {
        let outputs = self.plan(width, height)?.run(tvec!(input.into()))?;
        let alphas = outputs[0].to_plain_array_view::<f32>()?;
        ensure!(alphas.len() == width * height, "model returned {} values for {width}x{height}", alphas.len());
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
        // tract drops the batch axis of 1, so the decoder's tensors arrive as CHW.
        let r = i.len();
        if input.datum_type != f32::datum_type() || r < 2 || o.len() != r || i[..r - 2] != o[..r - 2] {
            continue;
        }
        let fast = FastResize::new(&op, i, (o[r - 2], o[r - 1]))?;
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
                for ((o, x), y) in ov.as_slice_mut::<f32>()?.iter_mut().zip(av.as_slice::<f32>()?).zip(bv.as_slice::<f32>()?) {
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

/// Swaps tract's f32 depthwise convolutions (`DepthWiseConv`, NCHW or CHW with leading axes of
/// 1) for [`FastDepthWise`], taking the geometry from the ONNX Conv of the same name. Returns how
/// many it swapped.
fn swap_in_fast_depthwise(proto: &pb::ModelProto, model: &mut TypedModel) -> Result<usize> {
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
        let (kh, kw, sh, sw) = (k[0] as usize, k[1] as usize, strides[0] as usize, strides[1] as usize);
        let (pt, pl, pb, pr) = (pads[0] as usize, pads[1] as usize, pads[2] as usize, pads[3] as usize);
        if ih + pt + pb < kh || iw + pl + pr < kw || kh * kw > MAX_DW_TAPS {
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
        // only when the bias is never -0.0 and no weight is infinite or NaN (see dw_row_avx).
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

const MAX_DW_TAPS: usize = 64;

/// A depthwise convolution doing tract's sums: each output starts at the channel's bias and adds
/// `k * x` for every kernel tap that lands inside the input (taps in the padding are skipped),
/// taps in raster order (row, then column), each a separate IEEE multiply then add. tract walks
/// output zones and runs the border zones through a generic scalar loop; this works per output
/// row, skips the kernel rows that fall outside the input once per row, and computes eight
/// columns at a time with AVX, the edge columns with masked loads that read the padding as +0.0
/// (exact under the swap's bias and weight checks, see `dw_row_avx`). For stride 2 the input rows
/// are first split into even and odd columns, so every tap reads eight consecutive values.
/// Without AVX2 every output takes the scalar rule.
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
    /// Per tap (raster order): where output (row 0, column 0) reads it, relative to the input
    /// plane (stride 1) or to the split plane (stride 2: even halves of all rows, then odd
    /// halves, both `iw.div_ceil(2)` long); output row `oy` adds `oy * sh - pt` rows.
    tap_off: Vec<isize>,
    /// Blocks of eight output columns `j_lo..j_hi` have every tap inside its row; the others use
    /// `masks[(j * kw + kx) * 8..][..8]`, -1 for lanes inside the row and 0 for padding.
    j_lo: usize,
    j_hi: usize,
    masks: Vec<i32>,
}

impl FastDepthWise {
    #[allow(clippy::too_many_arguments)]
    fn new(output: Vec<usize>, c: usize, (ih, iw): (usize, usize), (kh, kw): (usize, usize), (sh, sw): (usize, usize), (pt, pl): (usize, usize), (oh, ow): (usize, usize)) -> Self {
        let (we, wo) = (iw.div_ceil(2), iw / 2);
        let n8 = ow / 8;
        let (mut kx_start, mut kx_phase, mut masks, mut lens) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let row_len = if sw == 1 { iw } else { we } as isize;
        let (mut j_lo, mut j_hi) = (0isize, n8 as isize);
        for kx in 0..kw {
            let d = kx as isize - pl as isize;
            let (start, phase, len) = if sw == 1 {
                (d, 0, iw as isize)
            } else if d.rem_euclid(2) == 0 {
                (d.div_euclid(2), 0, we as isize)
            } else {
                (d.div_euclid(2), 1, wo as isize)
            };
            kx_start.push(start);
            kx_phase.push(phase);
            j_lo = j_lo.max(((-start).max(0) + 7) / 8);
            j_hi = j_hi.min((len - 8 - start).div_euclid(8) + 1);
            lens.push(len);
        }
        for j in 0..n8 as isize {
            for kx in 0..kw {
                for l in 0..8 {
                    let i = kx_start[kx] + 8 * j + l;
                    masks.push(if i >= 0 && i < lens[kx] { -1 } else { 0 });
                }
            }
        }
        let j_lo = j_lo.min(n8 as isize) as usize;
        let j_hi = (j_hi.max(j_lo as isize)) as usize;
        let mut tap_off = Vec::new();
        for ky in 0..kh as isize {
            for kx in 0..kw {
                tap_off.push(kx_phase[kx] as isize * (ih * we) as isize + ky * row_len + kx_start[kx]);
            }
        }
        FastDepthWise { output, c, ih, iw, kh, kw, sh, sw, pt, pl, oh, ow, tap_off, j_lo, j_hi, masks }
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

    fn channel(&self, x: &[f32], k: &[f32], bias: f32, out: &mut [f32], phases: &mut [f32], simd: bool) {
        let (we, wo) = (self.iw.div_ceil(2), self.iw / 2);
        if self.sw == 2 && simd {
            let (even, odd) = phases.split_at_mut(self.ih * we);
            for y in 0..self.ih {
                let row = &x[y * self.iw..(y + 1) * self.iw];
                let (er, or) = (&mut even[y * we..(y + 1) * we], &mut odd[y * we..y * we + wo]);
                let n16 = self.iw / 16;
                // SAFETY: AVX2 is present (simd); 16 * n16 <= iw values are read, 8 * n16 <= wo <= we
                // written to each half.
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    deinterleave_avx2(row.as_ptr(), er.as_mut_ptr(), or.as_mut_ptr(), n16)
                };
                for i in 16 * n16..self.iw {
                    if i % 2 == 0 { er[i / 2] = row[i] } else { or[i / 2] = row[i] }
                }
            }
        }
        let (plane, row_len) = if self.sw == 1 { (x.as_ptr(), self.iw) } else { (phases.as_ptr(), we) };
        for oy in 0..self.oh {
            let iy0 = (oy * self.sh) as isize - self.pt as isize;
            let ky = ((-iy0).max(0) as usize, (self.ih as isize - iy0).clamp(0, self.kh as isize) as usize);
            let out_row = &mut out[oy * self.ow..(oy + 1) * self.ow];
            let n8 = if simd { self.ow / 8 } else { 0 };
            if n8 > 0 && ky.1 > ky.0 {
                let taps = ky.0 * self.kw..ky.1 * self.kw;
                let row = DwRow {
                    // Row oy's base; with the offsets of kernel rows inside the input it lands
                    // inside the plane.
                    base: plane.wrapping_offset(iy0 * row_len as isize),
                    off: &self.tap_off[taps.clone()],
                    k: &k[taps],
                    kw: self.kw,
                    masks: &self.masks,
                    bias,
                };
                // SAFETY: AVX is present (simd); out_row holds ow >= 8 * n8 values; every read
                // is of a lane inside its row (blocks j_lo..j_hi) or masked to one (the others).
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    let out = out_row.as_mut_ptr();
                    dw_blocks::<true>(&row, 0, self.j_lo, out);
                    dw_blocks::<false>(&row, self.j_lo, self.j_hi, out);
                    dw_blocks::<true>(&row, self.j_hi, n8, out);
                }
            } else if n8 > 0 {
                out_row[..8 * n8].fill(bias);
            }
            for ox in 8 * n8..self.ow {
                out_row[ox] = self.scalar_out(x, k, bias, iy0, ky, ox);
            }
        }
    }
}

/// The inputs for one output row: the row's base in the input plane, and for each tap whose
/// kernel row lands inside the input, its offset from that base and its weight.
struct DwRow<'a> {
    base: *const f32,
    off: &'a [isize],
    k: &'a [f32],
    kw: usize,
    masks: &'a [i32],
    bias: f32,
}

/// Output blocks `j0..j1` (eight columns each) of one row, four blocks at a time, then one.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn dw_blocks<const MASKED: bool>(r: &DwRow, j0: usize, j1: usize, out: *mut f32) {
    let mut j = j0;
    unsafe {
        if MASKED {
            while j + 2 <= j1 {
                dw_chunk::<2, MASKED>(r, j, out);
                j += 2;
            }
        }
        while j + 4 <= j1 {
            dw_chunk::<4, MASKED>(r, j, out);
            j += 4;
        }
        while j < j1 {
            dw_chunk::<1, MASKED>(r, j, out);
            j += 1;
        }
    }
}

/// `out[8j + l] = bias + k0 * v0 + k1 * v1 + ...` for B blocks from `j0`, added left to right with
/// separate multiplies and adds, where `v` is the tap's input value, or +0.0 where it falls in
/// the padding (MASKED blocks). The swap only uses this when the bias is not -0.0 and every
/// weight is finite: the running sum then never is -0.0, so adding `k * 0.0` (a zero) leaves it
/// unchanged to the bit, the same as tract skipping that tap.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
#[inline]
unsafe fn dw_chunk<const B: usize, const MASKED: bool>(r: &DwRow, j0: usize, out: *mut f32) {
    use std::arch::x86_64::*;
    unsafe {
        let mut acc = [_mm256_set1_ps(r.bias); B];
        if MASKED {
            // masks for block j0 + b, kernel column kx: m0[(b * kw + kx) * 8..]
            let m0 = r.masks.as_ptr().add(j0 * r.kw * 8);
            for (offs, ks) in r.off.chunks_exact(r.kw).zip(r.k.chunks_exact(r.kw)) {
                for kx in 0..r.kw {
                    let kv = _mm256_set1_ps(ks[kx]);
                    let p = r.base.wrapping_offset(offs[kx] + 8 * j0 as isize);
                    for (b, a) in acc.iter_mut().enumerate() {
                        let m = _mm256_loadu_si256(m0.add((b * r.kw + kx) * 8).cast());
                        // Masked lanes are not read (they give +0.0), so the pointer may point
                        // outside the plane for them.
                        let v = _mm256_maskload_ps(p.wrapping_add(8 * b), m);
                        *a = _mm256_add_ps(*a, _mm256_mul_ps(kv, v));
                    }
                }
            }
        } else {
            for (&off, &k) in r.off.iter().zip(r.k) {
                let kv = _mm256_set1_ps(k);
                let p = r.base.wrapping_offset(off + 8 * j0 as isize);
                for (b, a) in acc.iter_mut().enumerate() {
                    *a = _mm256_add_ps(*a, _mm256_mul_ps(kv, _mm256_loadu_ps(p.add(8 * b))));
                }
            }
        }
        for (b, a) in acc.iter().enumerate() {
            _mm256_storeu_ps(out.add(8 * (j0 + b)), *a);
        }
    }
}

/// Splits `16 * n16` values into the even ones and the odd ones, 8 of each per step.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn deinterleave_avx2(src: *const f32, even: *mut f32, odd: *mut f32, n16: usize) {
    use std::arch::x86_64::*;
    unsafe {
        for j in 0..n16 {
            let a = _mm256_loadu_ps(src.add(16 * j));
            let b = _mm256_loadu_ps(src.add(16 * j + 8));
            // [a0 a2 b0 b2 | a4 a6 b4 b6] then reorder the 64-bit pairs to a0 a2 a4 a6 b0 b2 b4 b6.
            let e = _mm256_shuffle_ps::<0b10_00_10_00>(a, b);
            let o = _mm256_shuffle_ps::<0b11_01_11_01>(a, b);
            let e = _mm256_castpd_ps(_mm256_permute4x64_pd::<0b11_01_10_00>(_mm256_castps_pd(e)));
            let o = _mm256_castpd_ps(_mm256_permute4x64_pd::<0b11_01_10_00>(_mm256_castps_pd(o)));
            _mm256_storeu_ps(even.add(8 * j), e);
            _mm256_storeu_ps(odd.add(8 * j), o);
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
            let mut phases = if self.sw == 2 { vec![0.0f32; 2 * self.ih * self.iw.div_ceil(2)] } else { Vec::new() };
            let avx = has_avx();
            for c in 0..self.c {
                self.channel(
                    &x[c * plane_i..(c + 1) * plane_i],
                    &k[c * taps..(c + 1) * taps],
                    b[c],
                    &mut o[c * plane_o..(c + 1) * plane_o],
                    &mut phases,
                    avx,
                );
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
        && !std::arch::is_x86_feature_detected!("avx512f");
    #[cfg(not(target_arch = "x86_64"))]
    let host_ok = false;
    if !host_ok {
        return Ok(0);
    }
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
        if oc == 0 || oc % 4 != 0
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
        if let Some(op) = FastSpatialConv::new(&patch, o.to_vec(), ic, oc, (ih, iw), kh * kw) {
            model.nodes[id].op = Box::new(op);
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
    half: usize,
    runs: Vec<SpatialRun>,
}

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
                // tract's conv_w4 loop bounds: 16 points while 8 + block more fit, then 8 while
                // block fit (block 9 at stride 2, which reads one element further).
                let mut fma_end = 0;
                if out_stride == 1 && (1..=3).contains(&in_stride) {
                    let block = if in_stride == 2 { 9 } else { 8 };
                    while fma_end + 8 + block <= len {
                        fma_end += 16;
                    }
                    while fma_end + block <= len {
                        fma_end += 8;
                    }
                }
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
        Some(FastSpatialConv { output, ic, oc, plane_i, plane_o, kvol, zone_kix, zone_off, zone_split, half, runs })
    }

    /// One run for a group of four output channels, exactly as tract computes it, scalar.
    fn run_exact(&self, r: &SpatialRun, x: &[f32], taps: &[f32], b: &[f32], out: &mut [f32]) {
        let off = &self.zone_off[r.zone];
        let n = off.len();
        for i in 0..r.len {
            for g in 0..4 {
                let mut sum = b[g];
                for (t, &o) in off.iter().enumerate() {
                    let v = x[(r.center + o + i as isize * r.in_stride) as usize];
                    let k = taps[g * n + t];
                    sum = if i < r.fma_end { v.mul_add(k, sum) } else { sum + k * v };
                }
                out[g * self.plane_o + (r.out + i as isize * r.out_stride) as usize] = sum;
            }
        }
    }

    /// A stride-2 run for four output channels from the split input: fused multiply-add chains
    /// for the first `fma_end` points, then separate multiply and add for the rest (at most 8).
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn run_fast(&self, r: &SpatialRun, split: *const f32, taps: &[f32], b: &[f32], out: *mut f32) {
        use std::arch::x86_64::*;
        unsafe {
            let off = &self.zone_split[r.zone];
            let n = off.len();
            let base = split.offset(r.center >> 1);
            let out = out.offset(r.out);
            let po = self.plane_o;
            let bias = [_mm256_set1_ps(b[0]), _mm256_set1_ps(b[1]), _mm256_set1_ps(b[2]), _mm256_set1_ps(b[3])];
            let mut i = 0usize;
            while i + 24 <= r.fma_end {
                let mut a = [[bias[0]; 3], [bias[1]; 3], [bias[2]; 3], [bias[3]; 3]];
                for t in 0..n {
                    let p = base.offset(*off.get_unchecked(t) + i as isize);
                    let xs = [_mm256_loadu_ps(p), _mm256_loadu_ps(p.add(8)), _mm256_loadu_ps(p.add(16))];
                    for g in 0..4 {
                        let k = _mm256_set1_ps(*taps.get_unchecked(g * n + t));
                        for j in 0..3 {
                            a[g][j] = _mm256_fmadd_ps(xs[j], k, a[g][j]);
                        }
                    }
                }
                for g in 0..4 {
                    for j in 0..3 {
                        _mm256_storeu_ps(out.add(g * po + i + 8 * j), a[g][j]);
                    }
                }
                i += 24;
            }
            while i + 8 <= r.fma_end {
                let mut a = bias;
                for t in 0..n {
                    let x = _mm256_loadu_ps(base.offset(*off.get_unchecked(t) + i as isize));
                    for g in 0..4 {
                        a[g] = _mm256_fmadd_ps(x, _mm256_set1_ps(*taps.get_unchecked(g * n + t)), a[g]);
                    }
                }
                for g in 0..4 {
                    _mm256_storeu_ps(out.add(g * po + i), a[g]);
                }
                i += 8;
            }
            if i < r.len {
                let lanes = (r.len - i) as i32;
                let mask = _mm256_cmpgt_epi32(_mm256_set1_epi32(lanes), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
                let mut a = bias;
                for t in 0..n {
                    let x = _mm256_maskload_ps(base.offset(*off.get_unchecked(t) + i as isize), mask);
                    for g in 0..4 {
                        a[g] = _mm256_add_ps(a[g], _mm256_mul_ps(_mm256_set1_ps(*taps.get_unchecked(g * n + t)), x));
                    }
                }
                for g in 0..4 {
                    _mm256_maskstore_ps(out.add(g * po + i), mask, a[g]);
                }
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
        {
            let sv = split_t.try_as_plain_ram()?;
            let split = sv.as_slice::<f32>()?;
            let mut ov = out.try_as_plain_ram_mut()?;
            let o = ov.as_slice_mut::<f32>()?;
            let mut taps: Vec<Vec<f32>> = Vec::with_capacity(self.zone_kix.len());
            for g0 in (0..self.oc).step_by(4) {
                taps.clear();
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
                let bias = &b[g0..g0 + 4];
                let group_out = &mut o[g0 * self.plane_o..(g0 + 4) * self.plane_o];
                for r in &self.runs {
                    #[cfg(target_arch = "x86_64")]
                    if r.fast {
                        // SAFETY: the swap checked AVX2 and FMA; the reads of this run stay in
                        // the input (checked at build), so in the split halves, and its writes
                        // are this group's points of the run.
                        unsafe { self.run_fast(r, split.as_ptr(), &taps[r.zone], bias, group_out.as_mut_ptr()) };
                        continue;
                    }
                    self.run_exact(r, x, &taps[r.zone], bias, group_out);
                }
            }
        }
        Ok(tvec!(out.into_tvalue()))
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
        let generic_hardswish = !std::arch::is_x86_feature_detected!("avx512f");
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
        let fast = FastPointwise { output: c_shape.to_vec(), act, k, m, n, weights, epi };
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
}

#[inline(always)]
fn vmax_like(value: f32, acc: f32) -> f32 {
    if value > acc { value } else { acc }
}

#[inline(always)]
fn vmin_like(value: f32, acc: f32) -> f32 {
    if value < acc { value } else { acc }
}

impl FastPointwise {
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

    /// `V` vectors of eight outputs of channel `j` from `m0`.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx,fma")]
    #[inline]
    unsafe fn tile<const V: usize, const K: usize>(&self, x: *const f32, w: *const f32, out: *mut f32, uni: &[&[f32]], j: usize, m0: usize) {
        use std::arch::x86_64::*;
        unsafe {
            // K, when not 0, is self.k known at compile time, so the k loop unrolls fully.
            let k = if K > 0 { K } else { self.k };
            let m = self.m;
            let mut xp = x.add(m0);
            // The first step adds to +0.0, as tract's cleared accumulators do.
            let wb = _mm256_broadcast_ss(&*w);
            let zero = _mm256_setzero_ps();
            let mut acc = [zero; V];
            for v in 0..V {
                acc[v] = _mm256_fmadd_ps(_mm256_loadu_ps(xp.add(8 * v)), wb, zero);
            }
            xp = xp.add(m);
            let mut kk = 1;
            // Four k steps per pass, still in k order for every accumulator.
            while kk + 4 <= k {
                for u in 0..4 {
                    let wb = _mm256_broadcast_ss(&*w.add(kk + u));
                    let xr = xp.add(u * m);
                    for v in 0..V {
                        acc[v] = _mm256_fmadd_ps(_mm256_loadu_ps(xr.add(8 * v)), wb, acc[v]);
                    }
                }
                xp = xp.add(4 * m);
                kk += 4;
            }
            while kk < k {
                let wb = _mm256_broadcast_ss(&*w.add(kk));
                for v in 0..V {
                    acc[v] = _mm256_fmadd_ps(_mm256_loadu_ps(xp.add(8 * v)), wb, acc[v]);
                }
                xp = xp.add(m);
                kk += 1;
            }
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
                    PwEpi::HardSwish => {
                        // f32::clamp(0, 6) keeps NaN and -0.0: max(0, t) and min(6, t) in
                        // vmaxps/vminps operand order return t on NaN and on equal zeros.
                        let (three, zero, six, inv6) =
                            (_mm256_set1_ps(3.0), _mm256_setzero_ps(), _mm256_set1_ps(6.0), _mm256_set1_ps(HARDSWISH_INV6));
                        for a in acc.iter_mut() {
                            let relu6 = _mm256_min_ps(six, _mm256_max_ps(zero, _mm256_add_ps(*a, three)));
                            *a = _mm256_mul_ps(_mm256_mul_ps(*a, relu6), inv6);
                        }
                    }
                }
            }
            let o = out.add(j * self.m + m0);
            for (v, a) in acc.iter().enumerate() {
                _mm256_storeu_ps(o.add(8 * v), *a);
            }
        }
    }

    /// Every output: blocks of 96 m values, channel by channel (the block's activations stay
    /// in cache), then the vectors left over, then the last m values one at a time.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx,fma")]
    unsafe fn run_avx(&self, x: &[f32], out: &mut [f32], uni: &[&[f32]]) {
        unsafe {
            let (xp, w, op) = (x.as_ptr(), self.w().as_ptr(), out.as_mut_ptr());
            let mut m0 = 0;
            while m0 + 96 <= self.m {
                for j in 0..self.n {
                    let wj = w.add(j * self.k);
                    match self.k {
                        16 => self.tile::<12, 16>(xp, wj, op, uni, j, m0),
                        24 => self.tile::<12, 24>(xp, wj, op, uni, j, m0),
                        32 => self.tile::<12, 32>(xp, wj, op, uni, j, m0),
                        _ => self.tile::<12, 0>(xp, wj, op, uni, j, m0),
                    }
                }
                m0 += 96;
            }
            let left = (self.m - m0) / 8;
            if left > 0 {
                for j in 0..self.n {
                    let wj = w.add(j * self.k);
                    match left {
                        1 => self.tile::<1, 0>(xp, wj, op, uni, j, m0),
                        2 => self.tile::<2, 0>(xp, wj, op, uni, j, m0),
                        3 => self.tile::<3, 0>(xp, wj, op, uni, j, m0),
                        4 => self.tile::<4, 0>(xp, wj, op, uni, j, m0),
                        5 => self.tile::<5, 0>(xp, wj, op, uni, j, m0),
                        6 => self.tile::<6, 0>(xp, wj, op, uni, j, m0),
                        7 => self.tile::<7, 0>(xp, wj, op, uni, j, m0),
                        8 => self.tile::<8, 0>(xp, wj, op, uni, j, m0),
                        9 => self.tile::<9, 0>(xp, wj, op, uni, j, m0),
                        10 => self.tile::<10, 0>(xp, wj, op, uni, j, m0),
                        _ => self.tile::<11, 0>(xp, wj, op, uni, j, m0),
                    }
                }
                m0 += 8 * left;
            }
            if m0 < self.m {
                self.run_scalar(x, out, uni, m0, self.m);
            }
        }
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
    output: (usize, usize),
    h: Option<Taps>,
    w: Option<Taps>,
}

impl FastResize {
    fn new(op: &Resize, input: &[usize], output: (usize, usize)) -> Result<FastResize> {
        ensure!(input.len() >= 2, "FastResize needs at least two axes");
        let h = Taps::plan(op, input[input.len() - 2], output.0)?;
        let w = Taps::plan(op, input[input.len() - 1], output.1)?;
        Ok(FastResize { input: input.to_vec(), output, h, w })
    }

    fn output_shape(&self) -> TVec<usize> {
        let mut shape: TVec<usize> = self.input[..self.input.len() - 2].into();
        shape.extend([self.output.0, self.output.1]);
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
        let r = self.input.len();
        let (h_in, w_in) = (self.input[r - 2], self.input[r - 1]);
        let (h_out, w_out) = self.output;
        ensure!(inputs[0].shape() == &self.input[..], "FastResize input shape changed");
        let view = inputs[0].try_as_plain_ram()?;
        let src = view.as_slice::<f32>()?;
        let mut out = unsafe { Tensor::uninitialized::<f32>(&self.output_shape())? };
        let mut out_view = out.try_as_plain_ram_mut()?;
        let dst = out_view.as_slice_mut::<f32>()?;
        let mut row = vec![0f32; w_in];
        for (plane, out_plane) in src.chunks_exact(h_in * w_in).zip(dst.chunks_exact_mut(h_out * w_out)) {
            for (y, out_row) in out_plane.chunks_exact_mut(w_out).enumerate() {
                let line: &[f32] = match &self.h {
                    None => &plane[y * w_in..][..w_in],
                    Some(taps) => {
                        match taps.pairs().is_some().then(|| taps.pair(y)) {
                            // The same two additions as the loop below, in one pass.
                            Some(((i0, w0), (i1, w1))) => {
                                let (a, b) = (&plane[i0 * w_in..][..w_in], &plane[i1 * w_in..][..w_in]);
                                for ((d, a), b) in row.iter_mut().zip(a).zip(b) {
                                    *d = (0.0 + w0 * a) + w1 * b;
                                }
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
                    Some(taps) if taps.doubling.is_some() => {
                        // Exact 2x: outputs 1..2n-1 come in pairs, both reading inputs k and k+1
                        // with fixed weights, so the loop runs over neighbouring input pairs.
                        let [o0, o1, e0, e1] = taps.doubling.unwrap().map(f32::from_bits);
                        let last = w_out - 1;
                        for x in [0, last] {
                            let ((i0, w0), (i1, w1)) = taps.pair(x);
                            out_row[x] = (0.0 + w0 * line[i0]) + w1 * line[i1];
                        }
                        for (o, t) in out_row[1..last].chunks_exact_mut(2).zip(line.windows(2)) {
                            o[0] = (0.0 + o0 * t[0]) + o1 * t[1];
                            o[1] = (0.0 + e0 * t[0]) + e1 * t[1];
                        }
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

impl TypedOp for FastResize {
    as_op!();

    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        Ok(tvec!(inputs[0].datum_type.fact(self.output_shape())))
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
        for &(c, hi, wi, ho, wo) in &[(5, 9, 16, 18, 32), (3, 18, 32, 36, 64), (2, 5, 9, 9, 17), (2, 4, 7, 4, 13), (1, 6, 8, 11, 8)] {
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
            let fast = FastResize::new(&op, &[1, c, hi, wi], (ho, wo)).unwrap();
            let got = fast.eval(&EvalContext::out_of_plan(), tvec!(input.into())).unwrap();
            let bits = |t: &Tensor| {
                t.try_as_plain_ram().unwrap().as_slice::<f32>().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            };
            assert_eq!(got[0].shape(), expected[0].shape());
            assert_eq!(bits(&got[0]), bits(&expected[0]), "{c}x{hi}x{wi} to {ho}x{wo}");
        }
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
        assert_eq!(swap_in_fast_depthwise(&sized, &mut model).unwrap(), 11);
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
    /// Every depthwise convolution of the shipped model, run by tract and by FastDepthWise on the
    /// same inputs, matches to the bit; the inputs include zeros, -0.0 and large values.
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
        let op = FastPointwise { output: vec![1, m], act: 0, k: 1, m, n: 1, weights: vec![1.0f32.to_bits()], epi: vec![PwEpi::HardSwish] };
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
}
