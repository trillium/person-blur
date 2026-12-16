//! Person-aware background blur: keep the speaker sharp and blur everything else.
//!
//! Per frame: a small public segmentation model gives a soft person mask at low resolution;
//! the mask is smoothed over time and blurred once for edge softening; a separable blur
//! weights every tap by `1 - mask` and shrinks its step on the person; the composite divides
//! by the accumulated weight and blends with the sharp frame using the mask. The blur and
//! composite run as wgpu compute shaders or on the CPU with the same maths.
//!
//! `background.mode` swaps the blur for a solid colour, a picture, or transparency (the mask
//! as alpha); those modes skip the blur passes.
//!
//! ```no_run
//! use person_blur::{Blur, Config, Frame};
//! let mut blur = Blur::new(Config::default())?;
//! let frame = Frame::new(1280, 720, vec![0; 1280 * 720 * 4])?;
//! let out: Frame = blur.process(&frame)?;
//! # anyhow::Ok(())
//! ```

pub mod background;
pub mod config;
pub mod cpu;
pub mod frame;
#[cfg(feature = "wgpu-backend")]
pub mod gpu;
pub mod mask;
pub mod quality;
pub mod segment;
#[cfg(all(feature = "coreml", target_os = "macos"))]
pub mod coreml;
pub mod usage;
pub mod video;

use std::time::Instant;

use anyhow::{bail, Context, Result};

use background::BackgroundImage;

pub use config::{Backend, BackgroundMode, Config, DebugView};
pub use frame::Frame;
pub use mask::Mask;
pub use segment::{SelfieSegmenter, Segmenter};

use cpu::CpuRenderer;
#[cfg(feature = "wgpu-backend")]
use gpu::{GpuContext, GpuRenderer};

enum Renderer {
    Cpu(CpuRenderer),
    #[cfg(feature = "wgpu-backend")]
    Gpu(Box<GpuRenderer>),
}

#[cfg(feature = "wgpu-backend")]
type Fill<'a> = Box<dyn FnOnce(&GpuContext, &wgpu::Texture) + 'a>;

enum Input<'a> {
    Memory(&'a Frame),
    #[cfg(feature = "wgpu-backend")]
    Texture { width: u32, height: u32, fill: Fill<'a> },
}

/// Timings of the last processed frame.
#[derive(Clone, Copy, Debug, Default)]
pub struct FrameStats {
    /// The model ran on this frame rather than reusing the previous mask.
    pub segmented: bool,
    /// Writing the frame into its GPU texture, in milliseconds; 0 on the CPU backend.
    pub upload_ms: f64,
    /// Downscale, readback and model inference; 0 when the previous mask was reused.
    pub segment_ms: f64,
    /// Temporal smoothing and the edge-softening mask blur.
    pub mask_ms: f64,
    /// Blur and composite, waiting for the GPU to finish.
    pub render_ms: f64,
    /// GPU execution time of blur and composite from timestamp queries, when available.
    pub gpu_ms: Option<f64>,
}

pub struct Blur {
    config: Config,
    segmenter: Box<dyn Segmenter>,
    smoother: mask::MaskSmoother,
    latest: Option<Mask>,
    /// Which mask [`Blur::current_mask`] shows: the smoother's state after a rendered frame,
    /// or, after a frame whose render failed, the one the last rendered frame used.
    shown: Shown,
    /// The edge-softening blur's horizontal pass and the allocation of its last result,
    /// reused every frame.
    blur_scratch: Vec<f32>,
    soft_spare: Vec<f32>,
    frame_index: u64,
    renderer: Renderer,
    stats: FrameStats,
    background: Option<BackgroundImage>,
}

impl Blur {
    /// Loads the segmentation model named in the config and sets up the chosen backend.
    pub fn new(config: Config) -> Result<Blur> {
        let segmenter = segment::open(&config)?;
        Blur::with_segmenter(config, segmenter)
    }

    /// Uses any [`Segmenter`], for example a fixed mask in tests.
    pub fn with_segmenter(config: Config, segmenter: Box<dyn Segmenter>) -> Result<Blur> {
        config.validate()?;
        let renderer = match config.backend {
            Backend::Cpu => Renderer::Cpu(CpuRenderer::new(&config)),
            #[cfg(feature = "wgpu-backend")]
            Backend::Gpu => Renderer::Gpu(Box::new(GpuRenderer::new(&config, GpuContext::new()?)?)),
            #[cfg(not(feature = "wgpu-backend"))]
            Backend::Gpu => bail!("this build has no wgpu backend; use backend = \"cpu\""),
        };
        let background = match &config.background.image {
            Some(path) if config.background.mode == BackgroundMode::Image => {
                let image = video::read_image(path)
                    .with_context(|| format!("reading background.image {}", path.display()))?;
                Some(BackgroundImage::new(image))
            }
            _ => None,
        };
        Ok(Blur {
            background,
            smoother: mask::MaskSmoother::new(config.segmentation.temporal_alpha),
            config,
            segmenter,
            latest: None,
            shown: Shown::Nothing,
            blur_scratch: Vec::new(),
            soft_spare: Vec::new(),
            frame_index: 0,
            renderer,
            stats: FrameStats::default(),
        })
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    /// Sets the picture that `background.mode = "image"` puts behind the person, in place of
    /// `background.image`. Any size: it is scaled to cover each frame, centred. Its alpha is
    /// ignored.
    pub fn set_background_image(&mut self, image: Frame) {
        self.background = Some(BackgroundImage::new(image));
    }

    /// Processes one frame and returns the result on the CPU.
    pub fn process(&mut self, frame: &Frame) -> Result<Frame> {
        Ok(self.run(Input::Memory(frame), true)?.expect("read back was requested"))
    }

    /// Processes one frame and leaves the result on the GPU (see [`Blur::output_texture`]);
    /// the CPU backend returns it as usual. This is the path a display or virtual camera
    /// takes, and the one the measurement harness times.
    #[cfg(feature = "wgpu-backend")]
    pub fn process_resident(&mut self, frame: &Frame) -> Result<Option<Frame>> {
        self.run(Input::Memory(frame), false)
    }

    /// Processes a frame that is already on the GPU, such as a camera texture, without a
    /// trip through memory. `fill` receives the device and queue and the `width` x `height`
    /// `Rgba8Unorm` frame texture, and must submit a copy or render pass that writes the frame
    /// into it. With `read_back` the result is returned; otherwise it stays in
    /// [`Blur::output_texture`]. GPU backend only.
    #[cfg(feature = "wgpu-backend")]
    pub fn process_texture<'a>(
        &mut self,
        width: u32,
        height: u32,
        fill: impl FnOnce(&GpuContext, &wgpu::Texture) + 'a,
        read_back: bool,
    ) -> Result<Option<Frame>> {
        if !matches!(self.renderer, Renderer::Gpu(_)) {
            bail!("the CPU backend takes frames from memory; use Blur::process");
        }
        self.run(Input::Texture { width, height, fill: Box::new(fill) }, read_back)
    }

    /// The GPU device and queue, so a capture path can create textures on it.
    #[cfg(feature = "wgpu-backend")]
    pub fn gpu(&self) -> Option<&GpuContext> {
        match &self.renderer {
            Renderer::Gpu(g) => Some(g.context()),
            Renderer::Cpu(_) => None,
        }
    }

    #[cfg(feature = "wgpu-backend")]
    pub fn output_texture(&self) -> Option<&wgpu::Texture> {
        match &self.renderer {
            Renderer::Gpu(g) => g.output_texture(),
            Renderer::Cpu(_) => None,
        }
    }

    /// The temporally smoothed mask used for the last frame, at model resolution.
    pub fn current_mask(&self) -> Option<&Mask> {
        match &self.shown {
            Shown::Nothing => None,
            Shown::Smoother => self.smoother.state(),
            Shown::Stale(m) => Some(m),
        }
    }

    pub fn last_stats(&self) -> FrameStats {
        self.stats
    }

    #[cfg_attr(not(feature = "wgpu-backend"), allow(unused_variables))]
    fn run(&mut self, input: Input<'_>, read_back: bool) -> Result<Option<Frame>> {
        let (width, height, memory) = match &input {
            Input::Memory(f) => (f.width, f.height, Some(*f)),
            #[cfg(feature = "wgpu-backend")]
            Input::Texture { width, height, .. } => (*width, *height, None),
        };
        let (sw, sh) = segment::segmentation_size(width, height, self.config.segmentation.long_side);
        let size = (sw as u32, sh as u32);
        let segment_now = self.latest.is_none()
            || self.frame_index.is_multiple_of(self.config.segmentation.every_n_frames as u64)
            || self.latest.as_ref().is_some_and(|m| (m.width, m.height) != (sw, sh));
        let mut stats = FrameStats { segmented: segment_now, ..Default::default() };

        let t = Instant::now();
        #[cfg(feature = "wgpu-backend")]
        if let Renderer::Gpu(g) = &mut self.renderer {
            match input {
                Input::Memory(frame) => g.upload(frame, size, size)?,
                Input::Texture { fill, .. } => g.fill_frame((width, height), size, size, fill),
            }
        }
        stats.upload_ms = ms(t);
        if segment_now {
            let t = Instant::now();
            self.latest = Some(match &mut self.renderer {
                #[cfg(feature = "wgpu-backend")]
                Renderer::Gpu(g) => g.with_segmentation_input(&mut |rgb| self.segmenter.segment_borrowed(rgb, sw, sh))?,
                Renderer::Cpu(_) => {
                    let rgb = segment::downscale_planar(memory.expect(CPU_INPUT), sw, sh);
                    self.segmenter.segment_owned(rgb, sw, sh)?
                }
            });
            stats.segment_ms = ms(t);
        }

        let t = Instant::now();
        // The smoother hands back its previous state, so the mask is not copied; the previous
        // state is kept only if the render fails (current_mask then shows the last rendered
        // frame's mask, as before).
        let previous = self.smoother.advance(self.latest.as_ref().expect("segmented above"));
        let smoothed = self.smoother.state().expect("advanced above");
        let soft = if self.config.edge.softening {
            mask::blur_mask_with(smoothed, self.config.edge.radius, &mut self.blur_scratch, std::mem::take(&mut self.soft_spare))
        } else {
            smoothed.clone()
        };
        stats.mask_ms = ms(t);

        let t = Instant::now();
        let image = match (self.config.background.mode, &mut self.background) {
            (BackgroundMode::Image, Some(bg)) => Some(bg.fitted(width, height)),
            (BackgroundMode::Image, None) => {
                if matches!(self.shown, Shown::Smoother) {
                    self.shown = Shown::Stale(previous.expect("a rendered frame left a smoother state"));
                }
                bail!("background.mode = \"image\" needs background.image or Blur::set_background_image")
            }
            _ => None,
        };
        let rendered = match &mut self.renderer {
            Renderer::Cpu(c) => Ok(Some(c.render_with(memory.expect(CPU_INPUT), smoothed, &soft, image.map(|(f, _)| f)))),
            #[cfg(feature = "wgpu-backend")]
            Renderer::Gpu(g) => g.render(smoothed, &soft, image, read_back).inspect(|_| stats.gpu_ms = g.last_gpu_ms()),
        };
        let out = match rendered {
            Ok(out) => out,
            Err(e) => {
                if matches!(self.shown, Shown::Smoother) {
                    self.shown = Shown::Stale(previous.expect("a rendered frame left a smoother state"));
                }
                return Err(e);
            }
        };
        stats.render_ms = ms(t);
        if self.config.edge.softening {
            self.soft_spare = soft.data;
        }

        self.shown = Shown::Smoother;
        self.frame_index += 1;
        self.stats = stats;
        Ok(out)
    }
}

enum Shown {
    Nothing,
    Smoother,
    Stale(Mask),
}

const CPU_INPUT: &str = "process_texture refuses the CPU backend";

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}
