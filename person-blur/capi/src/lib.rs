//! C API over the mask half of `person-blur`: the segmentation model, temporal smoothing and
//! the edge-softening blur, all reused unchanged. See `include/person_blur.h`.

use std::ffi::{c_char, CStr};
use std::path::Path;
use std::sync::Mutex;

use anyhow::{bail, ensure, Result};
use person_blur::mask::{blur_mask, Mask, MaskSmoother};
use person_blur::segment::{segmentation_size, SelfieSegmenter};
use person_blur::{Config, Segmenter};

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PbConfig {
    pub long_side: u32,
    pub every_n_frames: u32,
    pub temporal_alpha: f32,
    pub edge_softening: i32,
    pub edge_radius: u32,
}

#[no_mangle]
pub extern "C" fn pb_default_config() -> PbConfig {
    let c = Config::default();
    PbConfig {
        long_side: c.segmentation.long_side,
        every_n_frames: c.segmentation.every_n_frames,
        temporal_alpha: c.segmentation.temporal_alpha,
        edge_softening: c.edge.softening as i32,
        edge_radius: c.edge.radius,
    }
}

/// Safety: the three out pointers must be valid.
#[no_mangle]
pub unsafe extern "C" fn pb_model_size(frame_width: u32, frame_height: u32, long_side: u32, width: *mut u32, height: *mut u32) {
    let (w, h) = segmentation_size(frame_width.max(1), frame_height.max(1), long_side);
    *width = w as u32;
    *height = h as u32;
}

/// Newest mask pair, read by the render thread while the pipeline may be computing the next.
struct Output {
    mask: Option<(Mask, Mask)>,
}

struct Pipeline {
    segmenter: SelfieSegmenter,
    smoother: MaskSmoother,
    latest: Option<Mask>,
    frame_index: u64,
    alpha: f32,
    every_n: u64,
    softening: bool,
    edge_radius: u32,
}

pub struct PbHandle {
    pipeline: Mutex<Pipeline>,
    // Levers set from another thread wait here and apply at the start of the next frame, so
    // pb_set_config never waits for a model run.
    pending: Mutex<Option<PbConfig>>,
    // Mirrors `frame_index % every_n == 0 || latest.is_none()` so pb_wants_frame never waits
    // on the pipeline lock, which is held for the whole model run.
    wants: std::sync::atomic::AtomicBool,
    output: Mutex<Output>,
}

fn write_err(err: *mut c_char, len: usize, msg: &str) {
    if err.is_null() || len == 0 {
        return;
    }
    let n = msg.len().min(len - 1);
    // Safety: err has len bytes, and n < len leaves room for the terminator.
    unsafe {
        std::ptr::copy_nonoverlapping(msg.as_ptr(), err.cast::<u8>(), n);
        *err.add(n) = 0;
    }
}

fn create(config: &PbConfig, model_path: &Path) -> Result<PbHandle> {
    let c = to_config(config)?;
    let segmenter = SelfieSegmenter::load(model_path)?;
    Ok(PbHandle {
        pipeline: Mutex::new(Pipeline {
            segmenter,
            smoother: MaskSmoother::new(c.segmentation.temporal_alpha),
            latest: None,
            frame_index: 0,
            alpha: c.segmentation.temporal_alpha,
            every_n: c.segmentation.every_n_frames as u64,
            softening: c.edge.softening,
            edge_radius: c.edge.radius,
        }),
        pending: Mutex::new(None),
        wants: true.into(),
        output: Mutex::new(Output { mask: None }),
    })
}

/// Safety: `config` and `model_path` are valid; `err` has `err_len` bytes or is null.
#[no_mangle]
pub unsafe extern "C" fn pb_create(config: *const PbConfig, model_path: *const c_char, err: *mut c_char, err_len: usize) -> *mut PbHandle {
    let result = std::panic::catch_unwind(|| -> Result<PbHandle> {
        ensure!(!config.is_null() && !model_path.is_null(), "null argument");
        let path = CStr::from_ptr(model_path).to_str()?;
        create(&*config, Path::new(path))
    });
    match result {
        Ok(Ok(h)) => Box::into_raw(Box::new(h)),
        Ok(Err(e)) => {
            write_err(err, err_len, &format!("{e:#}"));
            std::ptr::null_mut()
        }
        Err(_) => {
            write_err(err, err_len, "person-blur panicked while loading the model");
            std::ptr::null_mut()
        }
    }
}

/// Safety: `handle` came from pb_create.
#[no_mangle]
pub unsafe extern "C" fn pb_wants_frame(handle: *const PbHandle) -> i32 {
    (*handle).wants.load(std::sync::atomic::Ordering::Relaxed) as i32
}

fn to_config(config: &PbConfig) -> Result<Config> {
    let mut c = Config::default();
    c.segmentation.long_side = config.long_side;
    c.segmentation.every_n_frames = config.every_n_frames;
    c.segmentation.temporal_alpha = config.temporal_alpha;
    c.edge.softening = config.edge_softening != 0;
    c.edge.radius = config.edge_radius;
    c.validate()?;
    Ok(c)
}

/// Applies a lever change that arrived since the last frame. A new smoothing weight restarts
/// the running mask; the other levers keep it. A new mask size needs no reset: the next
/// frame has the new size, which re-runs the model and replaces the running mask.
fn apply_pending(h: &PbHandle, p: &mut Pipeline) {
    let Some(new) = h.pending.lock().unwrap_or_else(|e| e.into_inner()).take() else { return };
    let Ok(c) = to_config(&new) else { return };
    if c.segmentation.temporal_alpha != p.alpha {
        p.smoother = MaskSmoother::new(c.segmentation.temporal_alpha);
        p.alpha = c.segmentation.temporal_alpha;
    }
    p.every_n = c.segmentation.every_n_frames as u64;
    p.softening = c.edge.softening;
    p.edge_radius = c.edge.radius;
}

/// One frame of the pipeline. With `rgba` the model may run; without it (a frame the caller
/// skipped because pb_wants_frame was false) the last model output is smoothed again, which
/// the crate does on every frame.
fn advance(h: &PbHandle, rgba: Option<(&[u8], usize, usize)>) -> Result<()> {
    let mut p = h.pipeline.lock().unwrap_or_else(|e| e.into_inner());
    apply_pending(h, &mut p);
    if let Some((rgba, width, height)) = rgba {
        ensure!(width % 16 == 0 && height % 16 == 0 && width > 0 && height > 0, "frame {width}x{height} is not a model size");
        ensure!(rgba.len() == width * height * 4, "frame has the wrong size");
        let segment_now = p.latest.is_none()
            || p.frame_index % p.every_n == 0
            || p.latest.as_ref().is_some_and(|m| (m.width, m.height) != (width, height));
        if segment_now {
            let plane = width * height;
            let mut rgb = vec![0.0f32; plane * 3];
            for (i, px) in rgba.chunks_exact(4).enumerate() {
                rgb[i] = px[0] as f32 / 255.0;
                rgb[plane + i] = px[1] as f32 / 255.0;
                rgb[2 * plane + i] = px[2] as f32 / 255.0;
            }
            p.latest = Some(p.segmenter.segment(&rgb, width, height)?);
        }
    } else if p.latest.is_none() || p.frame_index % p.every_n == 0 {
        // A lever change can make this frame due after a running frame stored an older answer;
        // saying so keeps the caller's next call a push instead of a refused skip forever.
        h.wants.store(true, std::sync::atomic::Ordering::Relaxed);
        bail!("this frame runs the model and needs a frame");
    }
    let latest = p.latest.clone().expect("segmented or earlier");
    let smoothed = p.smoother.update(&latest).clone();
    let soft = if p.softening { blur_mask(&smoothed, p.edge_radius) } else { smoothed.clone() };
    p.frame_index += 1;
    h.wants.store(p.frame_index % p.every_n == 0, std::sync::atomic::Ordering::Relaxed);
    drop(p);
    h.output.lock().unwrap_or_else(|e| e.into_inner()).mask = Some((smoothed, soft));
    Ok(())
}

fn guarded(err: *mut c_char, err_len: usize, f: impl FnOnce() -> Result<()>) -> i32 {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(Ok(())) => 0,
        Ok(Err(e)) => {
            write_err(err, err_len, &format!("{e:#}"));
            -1
        }
        Err(_) => {
            write_err(err, err_len, "person-blur panicked");
            -1
        }
    }
}

/// Safety: `handle` came from pb_create; `rgba` has width * height * 4 bytes.
#[no_mangle]
pub unsafe extern "C" fn pb_push_frame(handle: *mut PbHandle, rgba: *const u8, width: u32, height: u32, err: *mut c_char, err_len: usize) -> i32 {
    let (w, h) = (width as usize, height as usize);
    let frame = std::slice::from_raw_parts(rgba, w * h * 4);
    let handle = &*handle;
    guarded(err, err_len, || advance(handle, Some((frame, w, h))))
}

/// Safety: `handle` came from pb_create.
#[no_mangle]
pub unsafe extern "C" fn pb_skip_frame(handle: *mut PbHandle, err: *mut c_char, err_len: usize) -> i32 {
    let handle = &*handle;
    guarded(err, err_len, || advance(handle, None))
}

/// Safety: `handle` came from pb_create; `err` has `err_len` bytes or is null.
#[no_mangle]
pub unsafe extern "C" fn pb_set_config(handle: *mut PbHandle, config: *const PbConfig, err: *mut c_char, err_len: usize) -> i32 {
    let handle = &*handle;
    let config = *config;
    guarded(err, err_len, || {
        to_config(&config)?;
        *handle.pending.lock().unwrap_or_else(|e| e.into_inner()) = Some(config);
        // A new mask size needs the model on the next frame whichever tick it falls on.
        handle.wants.store(true, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    })
}

/// Safety: `handle` came from pb_create; `out` has `len` floats; the size pointers are valid.
#[no_mangle]
pub unsafe extern "C" fn pb_read_mask(handle: *const PbHandle, out: *mut f32, len: usize, width: *mut u32, height: *mut u32) -> i32 {
    let o = (*handle).output.lock().unwrap_or_else(|e| e.into_inner());
    let Some((mask, soft)) = o.mask.as_ref() else { return -1 };
    if len < mask.data.len() * 2 {
        return -1;
    }
    let out = std::slice::from_raw_parts_mut(out, len);
    for (i, (m, s)) in mask.data.iter().zip(&soft.data).enumerate() {
        out[2 * i] = *m;
        out[2 * i + 1] = *s;
    }
    *width = mask.width as u32;
    *height = mask.height as u32;
    0
}

/// Safety: `handle` came from pb_create, or is null; it is not used afterwards.
#[no_mangle]
pub unsafe extern "C" fn pb_destroy(handle: *mut PbHandle) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;
    use std::sync::atomic::Ordering;

    // A frame already running when pb_set_config arrives stores its wants answer from the old
    // every_n after the config's own `true`. The pending lever is staged by hand here, with wants
    // left false, to stand in for that overwrite.
    #[test]
    #[ignore = "needs assets from scripts/fetch-assets.sh"]
    fn a_refused_skip_leaves_the_next_call_a_push() {
        let model = CString::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../assets/selfie_segmentation_landscape.onnx")).unwrap();
        let mut cfg = pb_default_config();
        cfg.every_n_frames = 3;
        let mut err = [0 as c_char; 128];
        let h = unsafe { pb_create(&cfg, model.as_ptr(), err.as_mut_ptr(), err.len()) };
        assert!(!h.is_null());
        let rgba = vec![100u8; 256 * 144 * 4];
        assert_eq!(unsafe { pb_push_frame(h, rgba.as_ptr(), 256, 144, err.as_mut_ptr(), err.len()) }, 0);
        let handle = unsafe { &*h };
        assert!(!handle.wants.load(Ordering::Relaxed));
        cfg.every_n_frames = 1;
        *handle.pending.lock().unwrap() = Some(cfg);
        assert_eq!(unsafe { pb_skip_frame(h, err.as_mut_ptr(), err.len()) }, -1);
        assert!(handle.wants.load(Ordering::Relaxed), "a refused skip left the handle not wanting a frame");
        assert_eq!(unsafe { pb_push_frame(h, rgba.as_ptr(), 256, 144, err.as_mut_ptr(), err.len()) }, 0);
        unsafe { pb_destroy(h) };
    }
}
