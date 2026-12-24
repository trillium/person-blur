//! The segmentation model on Core ML, so macOS can run it on the Neural Engine instead of the
//! CPU cores. Built only on macOS with the `coreml` feature.
//!
//! The model is the same MediaPipe selfie model, converted by `scripts/coreml/convert.py` into
//! an ML Program that computes in float16 with float32 input and output. A Core ML package has
//! one fixed input size; at any other size this segmenter hands the frame to tract, so every
//! `segmentation.long_side` keeps working.
//!
//! The bindings are `objc2-core-ml`, generated from Apple's headers by the objc2 project, the
//! same family as the Metal bindings wgpu uses. Only a dozen Core ML calls are needed, so a thin
//! wrapper over them is less to trust than a higher-level crate.

use std::cell::RefCell;
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::ptr::NonNull;

use anyhow::{bail, ensure, Context, Result};
use block2::StackBlock;
use objc2::rc::{autoreleasepool, Retained};
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2::AnyThread;
use objc2_core_ml::{
    MLComputeUnits, MLDictionaryFeatureProvider, MLFeatureProvider, MLFeatureValue, MLModel, MLModelConfiguration,
    MLMultiArray, MLMultiArrayDataType,
};
use objc2_foundation::{NSArray, NSDictionary, NSError, NSInteger, NSNumber, NSString, NSURL};

use crate::config::ComputeUnits;
use crate::mask::Mask;
use crate::segment::{SelfieSegmenter, Segmenter};

/// Input and output names, from the ONNX export (`convert.py` keeps them).
const INPUT: &str = "pixel_values";
const OUTPUT: &str = "alphas";

pub struct CoreMlSegmenter {
    model: Retained<MLModel>,
    /// The model's input, allocated once and refilled in place each frame.
    input: Retained<MLMultiArray>,
    provider: Retained<MLDictionaryFeatureProvider>,
    output_name: Retained<NSString>,
    size: (usize, usize),
    /// tract, for every size other than `size`.
    fallback: SelfieSegmenter,
    /// The `.mlmodelc` compiled at load, removed on drop. `None` when a compiled model was given.
    compiled: Option<PathBuf>,
    /// Move to tract for good if a Core ML run fails (`runtime = "auto"`), rather than return
    /// the error (`runtime = "coreml"`).
    fall_back_on_error: bool,
    /// A run failed and every later frame goes to tract.
    failed: bool,
}

/// Why filling Core ML's input did not finish.
enum FillError {
    /// Core ML's buffer was not usable; the caller's fill was not called.
    CoreMl(anyhow::Error),
    /// The caller's fill failed.
    Caller(anyhow::Error),
}

// SAFETY: the Core ML objects are owned by this segmenter alone and used through `&mut self`,
// so one thread at a time; Core ML does not tie models or multiarrays to the thread that made
// them (unlike AppKit), and every call here is synchronous.
unsafe impl Send for CoreMlSegmenter {}

fn ns_error(e: Retained<NSError>) -> anyhow::Error {
    anyhow::anyhow!("{}", e.localizedDescription())
}

fn file_url(path: &Path) -> Result<Retained<NSURL>> {
    let abs = std::fs::canonicalize(path).with_context(|| format!("reading Core ML model {}", path.display()))?;
    let s = abs.to_str().context("Core ML model path is not UTF-8")?;
    Ok(NSURL::fileURLWithPath(&NSString::from_str(s)))
}

fn units(u: ComputeUnits) -> MLComputeUnits {
    match u {
        ComputeUnits::All => MLComputeUnits::All,
        ComputeUnits::CpuAndNeuralEngine => MLComputeUnits::CPUAndNeuralEngine,
        ComputeUnits::CpuAndGpu => MLComputeUnits::CPUAndGPU,
        ComputeUnits::CpuOnly => MLComputeUnits::CPUOnly,
    }
}

impl CoreMlSegmenter {
    /// Loads `package` (an `.mlpackage`, `.mlmodel` or compiled `.mlmodelc`) for Core ML and
    /// `onnx` for tract, which runs any size the package was not converted for. With
    /// `fall_back_on_error`, a failed Core ML run moves the model to tract for good, with one
    /// message on stderr; without it the error is returned.
    pub fn load(package: &Path, compute_units: ComputeUnits, onnx: &Path, fall_back_on_error: bool) -> Result<CoreMlSegmenter> {
        let fallback = SelfieSegmenter::load(onnx)?;
        let url = file_url(package)?;
        let (url, compiled) = if package.extension().is_some_and(|e| e == "mlmodelc") {
            (url, None)
        } else {
            // The synchronous compile is deprecated in favour of a callback, which would need a
            // wait here for no gain; it still works on current macOS.
            #[allow(deprecated)]
            let c = unsafe { MLModel::compileModelAtURL_error(&url) }
                .map_err(ns_error)
                .with_context(|| format!("compiling Core ML model {}", package.display()))?;
            let path = c.path().map(|p| PathBuf::from(p.to_string()));
            (c, path)
        };
        let config = unsafe { MLModelConfiguration::new() };
        unsafe { config.setComputeUnits(units(compute_units)) };
        let model = unsafe { MLModel::modelWithContentsOfURL_configuration_error(&url, &config) }
            .map_err(ns_error)
            .with_context(|| format!("loading Core ML model {}", package.display()))?;

        let size = input_size(&model)?;
        let shape: Retained<NSArray<NSNumber>> = NSArray::from_retained_slice(&[
            NSNumber::new_isize(1),
            NSNumber::new_isize(3),
            NSNumber::new_isize(size.1 as isize),
            NSNumber::new_isize(size.0 as isize),
        ]);
        let input = unsafe {
            MLMultiArray::initWithShape_dataType_error(MLMultiArray::alloc(), &shape, MLMultiArrayDataType::Float32)
        }
        .map_err(ns_error)?;
        let value = unsafe { MLFeatureValue::featureValueWithMultiArray(&input) };
        let key = NSString::from_str(INPUT);
        let dict: Retained<NSDictionary<NSString, MLFeatureValue>> = NSDictionary::from_slices(&[&*key], &[&*value]);
        // SAFETY: MLFeatureValue is an NSObject, so the dictionary is also one of AnyObject.
        let dict: Retained<NSDictionary<NSString, AnyObject>> = unsafe { Retained::cast_unchecked(dict) };
        let provider =
            unsafe { MLDictionaryFeatureProvider::initWithDictionary_error(MLDictionaryFeatureProvider::alloc(), &dict) }
                .map_err(ns_error)?;

        Ok(CoreMlSegmenter {
            model,
            input,
            provider,
            output_name: NSString::from_str(OUTPUT),
            size,
            fallback,
            compiled,
            fall_back_on_error,
            failed: false,
        })
    }

    /// The input size, as (width, height), the Core ML model runs at.
    pub fn size(&self) -> (usize, usize) {
        self.size
    }

    fn uses_core_ml(&self, width: usize, height: usize) -> bool {
        !self.failed && (width, height) == self.size
    }

    /// Writes the next input into Core ML's own buffer through `fill`.
    fn fill_input(&self, fill: &mut dyn FnMut(&mut [f32]) -> Result<()>) -> std::result::Result<(), FillError> {
        let (w, h) = self.size;
        let n = w * h * 3;
        let fill = RefCell::new(fill);
        let result: RefCell<std::result::Result<(), FillError>> =
            RefCell::new(Err(FillError::CoreMl(anyhow::anyhow!("Core ML did not hand over its input buffer"))));
        let block = StackBlock::new(|bytes: NonNull<c_void>, len: NSInteger, strides: NonNull<NSArray<NSNumber>>| {
            // SAFETY: Core ML passes the live strides array for the duration of the call.
            let strides = strides_of(unsafe { strides.as_ref() });
            let r = if strides != [n as isize, (w * h) as isize, w as isize, 1] || (len as usize) < n * 4 {
                Err(FillError::CoreMl(anyhow::anyhow!(
                    "Core ML input buffer is not contiguous float32: strides {strides:?}, {len} bytes"
                )))
            } else {
                // SAFETY: the buffer holds `len` >= 4n bytes of float32, writable inside this
                // block, and nothing else touches it until the block returns.
                let slice = unsafe { std::slice::from_raw_parts_mut(bytes.as_ptr().cast::<f32>(), n) };
                (fill.borrow_mut())(slice).map_err(FillError::Caller)
            };
            *result.borrow_mut() = r;
        });
        unsafe { self.input.getMutableBytesWithHandler(&block) };
        result.into_inner()
    }

    /// Runs the model on the input buffer as it stands.
    fn predict(&self) -> Result<Mask> {
        let (w, h) = self.size;
        autoreleasepool(|_| {
            let provider = ProtocolObject::from_ref(&*self.provider);
            let out = unsafe { self.model.predictionFromFeatures_error(provider) }.map_err(ns_error)?;
            let value = unsafe { out.featureValueForName(&self.output_name) }.context("Core ML model has no alphas output")?;
            let array = unsafe { value.multiArrayValue() }.context("Core ML output is not a multiarray")?;
            read_mask(&array, w, h)
        })
    }

    /// A copy of the input buffer, so tract can take over a frame that Core ML failed on.
    fn input_copy(&self) -> Result<Vec<f32>> {
        let n = self.size.0 * self.size.1 * 3;
        let out: RefCell<Result<Vec<f32>>> = RefCell::new(Err(anyhow::anyhow!("Core ML did not hand over its input buffer")));
        let block = StackBlock::new(|bytes: NonNull<c_void>, len: NSInteger| {
            *out.borrow_mut() = if (len as usize) < n * 4 {
                Err(anyhow::anyhow!("Core ML input buffer is {len} bytes, expected {}", n * 4))
            } else {
                // SAFETY: the buffer holds at least 4n bytes of float32 during the block.
                Ok(unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast::<f32>(), n) }.to_vec())
            };
        });
        unsafe { self.input.getBytesWithHandler(&block) };
        out.into_inner()
    }

    /// Records a Core ML failure: with `fall_back_on_error`, says so once and moves every later
    /// frame to tract; otherwise returns the error.
    fn give_up(&mut self, e: anyhow::Error) -> Result<()> {
        if !self.fall_back_on_error {
            return Err(e);
        }
        eprintln!("person-blur: Core ML failed ({e:#}); running the model on tract from now on");
        self.failed = true;
        Ok(())
    }
}

impl Drop for CoreMlSegmenter {
    fn drop(&mut self) {
        if let Some(dir) = &self.compiled {
            let _ = std::fs::remove_dir_all(dir);
        }
    }
}

impl Segmenter for CoreMlSegmenter {
    fn runtime(&self, width: usize, height: usize) -> &'static str {
        if self.uses_core_ml(width, height) {
            "coreml"
        } else {
            "tract"
        }
    }

    fn segment(&mut self, rgb: &[f32], width: usize, height: usize) -> Result<Mask> {
        ensure!(rgb.len() == width * height * 3, "segmentation input has the wrong size");
        let mut copy = |dst: &mut [f32]| {
            dst.copy_from_slice(rgb);
            Ok(())
        };
        self.segment_filled(width, height, &mut copy)
    }

    fn segment_owned(&mut self, rgb: Vec<f32>, width: usize, height: usize) -> Result<Mask> {
        if !self.uses_core_ml(width, height) {
            return self.fallback.segment_owned(rgb, width, height);
        }
        self.segment(&rgb, width, height)
    }

    /// Fills Core ML's own input buffer in place, so the GPU readback lands there directly.
    fn segment_filled(
        &mut self,
        width: usize,
        height: usize,
        fill: &mut dyn FnMut(&mut [f32]) -> Result<()>,
    ) -> Result<Mask> {
        if !self.uses_core_ml(width, height) {
            return self.fallback.segment_filled(width, height, fill);
        }
        match self.fill_input(fill) {
            Ok(()) => {}
            Err(FillError::Caller(e)) => return Err(e),
            Err(FillError::CoreMl(e)) => {
                // `fill` has not run, so tract can take this frame from the start.
                self.give_up(e)?;
                return self.fallback.segment_filled(width, height, fill);
            }
        }
        match self.predict() {
            Ok(mask) => Ok(mask),
            Err(e) => {
                self.give_up(e)?;
                // `fill` has run, so tract takes what it wrote rather than calling it twice.
                let rgb = self.input_copy()?;
                self.fallback.segment_owned(rgb, width, height)
            }
        }
    }
}

fn strides_of(a: &NSArray<NSNumber>) -> Vec<isize> {
    a.iter().map(|n| n.integerValue()).collect()
}

/// The fixed (width, height) of the model's [1, 3, H, W] input.
fn input_size(model: &MLModel) -> Result<(usize, usize)> {
    let desc = unsafe { model.modelDescription() };
    let inputs = unsafe { desc.inputDescriptionsByName() };
    let input = inputs
        .objectForKey(&NSString::from_str(INPUT))
        .with_context(|| format!("Core ML model has no {INPUT} input"))?;
    let constraint = unsafe { input.multiArrayConstraint() }.context("Core ML model input is not a multiarray")?;
    let shape = unsafe { constraint.shape() };
    let shape = strides_of(&shape);
    match shape[..] {
        [1, 3, h, w] if h > 0 && w > 0 => Ok((w as usize, h as usize)),
        _ => bail!("Core ML model input has shape {shape:?}, expected [1, 3, H, W]"),
    }
}

/// Copies a [1, 1, H, W] output into a mask, clamped to [0, 1], following the array's own
/// strides (Core ML may pad rows) and reading float16 if Core ML hands that back.
fn read_mask(array: &MLMultiArray, w: usize, h: usize) -> Result<Mask> {
    let shape = unsafe { array.shape() };
    let shape = strides_of(&shape);
    ensure!(shape.iter().product::<isize>() == (w * h) as isize && shape.ends_with(&[h as isize, w as isize]),
        "Core ML output has shape {shape:?}, expected {h}x{w}");
    let strides = unsafe { array.strides() };
    let strides = strides_of(&strides);
    let (sy, sx) = (strides[strides.len() - 2] as usize, strides[strides.len() - 1] as usize);
    let dtype = unsafe { array.dataType() };
    let elem = match dtype {
        MLMultiArrayDataType::Float32 => 4,
        MLMultiArrayDataType::Float16 => 2,
        other => bail!("Core ML output has data type {other:?}, expected float32 or float16"),
    };
    let last = (h - 1) * sy + (w - 1) * sx;
    let data: RefCell<Result<Vec<f32>>> = RefCell::new(Ok(Vec::new()));
    let block = StackBlock::new(|bytes: NonNull<c_void>, len: NSInteger| {
        let r = if ((last + 1) * elem) > len as usize {
            Err(anyhow::anyhow!("Core ML output buffer is {len} bytes, too short for its strides"))
        } else {
            let mut out = Vec::with_capacity(w * h);
            let p = bytes.as_ptr();
            for y in 0..h {
                for x in 0..w {
                    let i = y * sy + x * sx;
                    // SAFETY: i <= last, inside the buffer checked above.
                    let v = unsafe {
                        if elem == 4 {
                            p.cast::<f32>().add(i).read()
                        } else {
                            f16_to_f32(p.cast::<u16>().add(i).read())
                        }
                    };
                    out.push(v.clamp(0.0, 1.0));
                }
            }
            Ok(out)
        };
        *data.borrow_mut() = r;
    });
    unsafe { array.getBytesWithHandler(&block) };
    Ok(Mask::new(w, h, data.into_inner()?))
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x3ff) as u32;
    let v = match exp {
        0 if frac == 0 => sign,
        0 => {
            // subnormal: frac * 2^-24
            let f = frac as f32 * f32::from_bits(0x3380_0000);
            return if sign != 0 { -f } else { f };
        }
        0x1f => sign | 0x7f80_0000 | (frac << 13),
        e => sign | ((e + 112) << 23) | (frac << 13),
    };
    f32::from_bits(v)
}

#[cfg(test)]
mod tests {
    use super::f16_to_f32;

    #[test]
    fn f16_decodes() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0x3800), 0.5);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24));
        assert!(f16_to_f32(0x7c00).is_infinite());
    }
}
