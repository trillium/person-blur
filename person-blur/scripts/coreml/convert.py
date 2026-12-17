#!/usr/bin/env python3
"""Convert the selfie segmentation model from ONNX to a Core ML ML Program (.mlpackage).

Usage (from person-blur/):

    python3 -m venv .venv-coreml
    .venv-coreml/bin/pip install -r scripts/coreml/requirements.txt
    .venv-coreml/bin/python scripts/coreml/convert.py \
        --onnx assets/selfie_segmentation_landscape.onnx \
        --out assets/selfie_segmentation_landscape_256x144.mlpackage \
        --width 256 --height 144 --check

coremltools dropped its ONNX importer, so this script builds the Core ML graph itself with
coremltools' MIL builder. The model uses only a dozen ONNX operators (Conv, ConvTranspose,
Relu, HardSwish, Sigmoid, ReduceMean, Add, Mul, and Shape/Slice/Concat/Resize for the decoder's
upsampling), and each maps to one MIL op, so the translation is short and the weights go across
unchanged.

The ONNX export fixes the decoder's three upsampling targets for its native 256x144 input. For
another input size the script moves each target to the encoder level it rejoins, the same
rewrite as `retarget_decoder` in src/segment.rs, so a package can be built for any size the
crate supports. The Rust side uses a package only at the size it was built for.

`--check` runs the same translation through a NumPy implementation of each MIL op (written
from coremltools' op documentation) and compares it with onnxruntime on random and smooth
inputs. That checks the translation on any OS; only a Mac can run the package itself, which
`tests/coreml.rs` does.

The package keeps float32 input and output and lets Core ML compute in float16
(coremltools' default for ML Programs), which the Neural Engine needs.
"""

import argparse
import sys

import numpy as np
import onnx
from onnx import numpy_helper


# --- ONNX helpers ---------------------------------------------------------------------------

def attrs(node):
    return {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}


def level_size(n, level):
    for _ in range(level):
        n = -(-n // 2)
    return n


def native_size(model):
    dims = [d.dim_value for d in model.graph.input[0].type.tensor_type.shape.dim]
    _, c, h, w = dims
    assert c == 3, f"expected an NCHW RGB input, got {dims}"
    return w, h


def resize_targets(model, size):
    """Maps each Resize's output name to its (height, width) for an input of `size`."""
    native = native_size(model)
    inits = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
    concat = {n.output[0]: list(n.input) for n in model.graph.node if n.op_type == "Concat"}
    targets = {}
    for node in model.graph.node:
        if node.op_type != "Resize":
            continue
        a = attrs(node)
        mode = a.get("mode", b"nearest")
        ctm = a.get("coordinate_transformation_mode", b"half_pixel")
        if mode != b"linear" or ctm != b"half_pixel" or a.get("antialias", 0) or a.get("exclude_outside", 0):
            sys.exit(f"Resize {node.name}: unsupported attributes {a}")
        h, w = (int(v) for v in inits[concat[node.input[3]][1]])
        level = next(
            (l for l in range(1, 7) if level_size(native[1], l) == h and level_size(native[0], l) == w),
            None,
        )
        if level is None:
            sys.exit(f"Resize target {h}x{w} matches no encoder level")
        targets[node.output[0]] = (level_size(size[1], level), level_size(size[0], level))
    return targets


# --- the translation, written once against an op namespace -----------------------------------

SKIP = {"Shape", "Slice", "Concat"}  # only feed the Resize sizes, which are taken as constants


def onnx_pads_to_mil(pads):
    # ONNX: [top, left, bottom, right]; MIL: [top, bottom, left, right]
    t, l, b, r = pads
    return [t, b, l, r]


def translate(model, size, ops, x):
    """Runs the ONNX graph through `ops` (coremltools' `mb` or `NumpyOps`), starting from the
    input value `x`. Returns the output value."""
    inits = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
    targets = resize_targets(model, size)
    env = {model.graph.input[0].name: x}

    def get(name):
        return env[name] if name in env else inits[name]

    for node in model.graph.node:
        op, a, ins, out = node.op_type, attrs(node), node.input, node.output[0]
        name = out.strip("/").replace("/", "_")
        if op in SKIP:
            continue
        if op == "Conv":
            assert a.get("dilations", [1, 1]) == [1, 1]
            env[out] = ops.conv(
                x=get(ins[0]),
                weight=inits[ins[1]].astype(np.float32),
                bias=inits[ins[2]].astype(np.float32) if len(ins) > 2 else None,
                strides=list(a.get("strides", [1, 1])),
                pad_type="custom",
                pad=onnx_pads_to_mil(a.get("pads", [0, 0, 0, 0])),
                groups=int(a.get("group", 1)),
                name=name,
            )
        elif op == "ConvTranspose":
            assert a.get("dilations", [1, 1]) == [1, 1] and a.get("group", 1) == 1
            assert not a.get("output_padding") and not a.get("output_shape")
            env[out] = ops.conv_transpose(
                x=get(ins[0]),
                weight=inits[ins[1]].astype(np.float32),
                bias=inits[ins[2]].astype(np.float32) if len(ins) > 2 else None,
                strides=list(a.get("strides", [1, 1])),
                pad_type="custom",
                pad=onnx_pads_to_mil(a.get("pads", [0, 0, 0, 0])),
                name=name,
            )
        elif op == "Relu":
            env[out] = ops.relu(x=get(ins[0]), name=name)
        elif op == "Sigmoid":
            env[out] = ops.sigmoid(x=get(ins[0]), name=name)
        elif op == "HardSwish":
            # ONNX HardSwish: x * max(0, min(1, x/6 + 1/2))
            v = get(ins[0])
            gate = ops.sigmoid_hard(x=v, alpha=1.0 / 6.0, beta=0.5, name=name + "_gate")
            env[out] = ops.mul(x=v, y=gate, name=name)
        elif op == "ReduceMean":
            env[out] = ops.reduce_mean(
                x=get(ins[0]), axes=list(a["axes"]), keep_dims=bool(a.get("keepdims", 1)), name=name
            )
        elif op == "Add":
            env[out] = ops.add(x=get(ins[0]), y=get(ins[1]), name=name)
        elif op == "Mul":
            env[out] = ops.mul(x=get(ins[0]), y=get(ins[1]), name=name)
        elif op == "Resize":
            h, w = targets[out]
            env[out] = ops.resize_bilinear(
                x=get(ins[0]),
                target_size_height=h,
                target_size_width=w,
                sampling_mode="UNALIGN_CORNERS",  # ONNX half_pixel, edges clamped
                name=name,
            )
        else:
            sys.exit(f"unsupported ONNX operator {op} ({node.name})")
    return env[model.graph.output[0].name]


# --- NumPy versions of the MIL ops, from coremltools' op docs, for --check -------------------

class NumpyOps:
    @staticmethod
    def conv(x, weight, bias, strides, pad_type, pad, groups, name=None):
        t, b, l, r = pad
        x = np.pad(x, ((0, 0), (0, 0), (t, b), (l, r)))
        n, cin, h, w = x.shape
        cout, cin_g, kh, kw = weight.shape
        sh, sw = strides
        oh, ow = (h - kh) // sh + 1, (w - kw) // sw + 1
        out = np.zeros((n, cout, oh, ow), np.float64)
        cout_g = cout // groups
        for g in range(groups):
            xs = x[:, g * cin_g:(g + 1) * cin_g]
            ws = weight[g * cout_g:(g + 1) * cout_g]
            for i in range(kh):
                for j in range(kw):
                    patch = xs[:, :, i:i + sh * oh:sh, j:j + sw * ow:sw]
                    out[:, g * cout_g:(g + 1) * cout_g] += np.einsum("nchw,oc->nohw", patch, ws[:, :, i, j])
        if bias is not None:
            out += bias[None, :, None, None]
        return out

    @staticmethod
    def conv_transpose(x, weight, bias, strides, pad_type, pad, name=None):
        n, cin, h, w = x.shape
        _, cout, kh, kw = weight.shape
        sh, sw = strides
        full = np.zeros((n, cout, (h - 1) * sh + kh, (w - 1) * sw + kw), np.float64)
        for i in range(kh):
            for j in range(kw):
                full[:, :, i:i + sh * h:sh, j:j + sw * w:sw] += np.einsum("nchw,co->nohw", x, weight[:, :, i, j])
        t, b, l, r = pad
        out = full[:, :, t:full.shape[2] - b, l:full.shape[3] - r]
        if bias is not None:
            out = out + bias[None, :, None, None]
        return out

    relu = staticmethod(lambda x, name=None: np.maximum(x, 0))
    sigmoid = staticmethod(lambda x, name=None: 1 / (1 + np.exp(-x)))
    sigmoid_hard = staticmethod(lambda x, alpha, beta, name=None: np.clip(alpha * x + beta, 0, 1))
    add = staticmethod(lambda x, y, name=None: x + y)
    mul = staticmethod(lambda x, y, name=None: x * y)
    reduce_mean = staticmethod(lambda x, axes, keep_dims, name=None: x.mean(axis=tuple(axes), keepdims=keep_dims))

    @staticmethod
    def resize_bilinear(x, target_size_height, target_size_width, sampling_mode, name=None):
        assert sampling_mode == "UNALIGN_CORNERS"

        def grid(xin, xout):
            spacing = xin / xout
            p = np.clip(np.arange(xout) * spacing + 0.5 * spacing - 0.5, 0, xin - 1)
            lo = np.floor(p).astype(int)
            hi = np.minimum(lo + 1, xin - 1)
            return lo, hi, p - lo

        ylo, yhi, fy = grid(x.shape[2], target_size_height)
        xlo, xhi, fx = grid(x.shape[3], target_size_width)
        rows = x[:, :, ylo] * (1 - fy)[None, None, :, None] + x[:, :, yhi] * fy[None, None, :, None]
        return rows[:, :, :, xlo] * (1 - fx) + rows[:, :, :, xhi] * fx


def retargeted_onnx(model, size):
    """The ONNX model with its decoder targets moved for `size`, for onnxruntime."""
    m = onnx.ModelProto()
    m.CopyFrom(model)
    targets = resize_targets(model, size)
    concat = {n.output[0]: list(n.input) for n in m.graph.node if n.op_type == "Concat"}
    for node in m.graph.node:
        if node.op_type == "Resize":
            const = concat[node.input[3]][1]
            for init in m.graph.initializer:
                if init.name == const:
                    init.CopyFrom(numpy_helper.from_array(np.array(targets[node.output[0]], np.int64), const))
    shape = m.graph.input[0].type.tensor_type.shape.dim
    shape[2].dim_value, shape[3].dim_value = size[1], size[0]
    del m.graph.value_info[:]
    for o in m.graph.output:
        o.type.tensor_type.ClearField("shape")
    return m


def clip_frames(clip, size, indices=(0, 300, 599)):
    """Frames of the test clip as planar RGB in [0, 1], area-downscaled like the crate."""
    import shutil
    import subprocess

    if not clip or not shutil.which("ffmpeg"):
        return []
    w, h = size
    select = "+".join(f"eq(n\\,{i})" for i in indices)
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", clip, "-vf", f"select='{select}',scale={w}:{h}:flags=area",
         "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        check=True, capture_output=True,
    ).stdout
    frames = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)
    return [(f"clip frame {i}", (f.transpose(2, 0, 1)[None] / 255.0)) for i, f in zip(indices, frames)]


def check(model, size, clip):
    import onnxruntime as ort

    sess = ort.InferenceSession(retargeted_onnx(model, size).SerializeToString(), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(7)
    w, h = size
    inputs = clip_frames(clip, size) + [("random", rng.random((1, 3, h, w)))]
    worst = 0.0
    for name, x in inputs:
        x = x.astype(np.float32)
        ref = sess.run(None, {model.graph.input[0].name: x})[0]
        got = translate(model, size, NumpyOps, x.astype(np.float64))
        assert got.shape == ref.shape, (got.shape, ref.shape)
        diff = np.abs(ref - got).max()
        worst = max(worst, diff)
        print(f"check {name}: person pixels {(ref > 0.5).mean():.1%}, "
              f"max |MIL in NumPy - onnxruntime| = {diff:.2e}")
    if worst > 1e-4:
        sys.exit(f"translation check failed: max difference {worst:.2e} > 1e-4")
    print("translation check passed")


def build(model, size, out):
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb

    w, h = size
    in_name = model.graph.input[0].name
    out_name = model.graph.output[0].name

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, 3, h, w), dtype=ct.converters.mil.mil.types.fp32)],
                opset_version=ct.target.macOS13)
    def prog(pixel_values):
        y = translate(model, size, mb, pixel_values)
        return mb.identity(x=y, name=out_name)

    mlmodel = ct.convert(
        prog,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.macOS13,
        compute_precision=ct.precision.FLOAT16,
    )
    spec = mlmodel.get_spec()
    ct.utils.rename_feature(spec, spec.description.input[0].name, in_name)
    mlmodel = ct.models.MLModel(spec, weights_dir=mlmodel.weights_dir)
    mlmodel.short_description = (
        f"MediaPipe Selfie Segmentation (landscape), Apache-2.0, at {w}x{h}, converted from "
        "onnx-community/mediapipe_selfie_segmentation_landscape by person-blur's scripts/coreml/convert.py"
    )
    mlmodel.input_description[in_name] = f"planar RGB in [0, 1], 1x3x{h}x{w}"
    mlmodel.output_description[out_name] = f"person alpha, 1x1x{h}x{w}"
    mlmodel.save(out)
    print(f"wrote {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--onnx", default="assets/selfie_segmentation_landscape.onnx")
    p.add_argument("--out", default="assets/selfie_segmentation_landscape_256x144.mlpackage")
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--height", type=int, default=144)
    p.add_argument("--check", action="store_true", help="check the translation against onnxruntime first")
    p.add_argument("--clip", default="assets/speaker-720p30.mp4", help="frames for --check (needs ffmpeg)")
    p.add_argument("--check-only", action="store_true", help="run the check and write nothing")
    args = p.parse_args()
    if args.width % 16 or args.height % 16:
        sys.exit("width and height must be multiples of 16, as in the crate")
    model = onnx.load(args.onnx)
    size = (args.width, args.height)
    if args.check or args.check_only:
        check(model, size, args.clip)
    if not args.check_only:
        build(model, size, args.out)


if __name__ == "__main__":
    main()
