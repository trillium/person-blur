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
            swap_in_owned_bin(&mut model)?;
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
}
