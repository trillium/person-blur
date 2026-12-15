//! wgpu backend. The frame lives in a GPU texture from upload to output; only a small
//! downscaled copy for the segmentation model comes back to the CPU, and the mask goes up as
//! a small two-channel texture that the shaders read with bilinear filtering.

use std::sync::mpsc;

use anyhow::{anyhow, ensure, Context, Result};
use bytemuck::{Pod, Zeroable};
use half::{f16, slice::HalfFloatSliceExt};

use crate::config::{Config, DebugView, MAX_RADIUS};
use crate::frame::Frame;
use crate::mask::{self, Mask};

const WORKGROUP: u32 = 8;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DownscaleParams {
    src_size: [u32; 2],
    dst_size: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BlurParams {
    dir: [f32; 2],
    texel: [f32; 2],
    out_size: [u32; 2],
    radius: u32,
    person_step: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CompositeParams {
    tint: [f32; 4],
    out_size: [u32; 2],
    softening: u32,
    debug: u32,
    epsilon: f32,
    _pad: [f32; 3],
}

/// The device the backend runs on. A capture path creates its textures on this device and
/// copies from them in [`crate::Blur::process_texture`].
pub struct GpuContext {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter: wgpu::AdapterInfo,
    pub timestamps: bool,
}

impl GpuContext {
    pub fn new() -> Result<GpuContext> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            ..Default::default()
        }))
        .map_err(|e| {
            anyhow!(
                "no GPU adapter: {e}. Without a GPU, install Mesa's software Vulkan driver \
                 (lavapipe; on Ubuntu the mesa-vulkan-drivers package)"
            )
        })?;
        let timestamps = adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let required_features = if timestamps { wgpu::Features::TIMESTAMP_QUERY } else { wgpu::Features::empty() };
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("person-blur"),
            required_features,
            required_limits: wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits()),
            ..Default::default()
        }))
        .context("requesting GPU device")?;
        Ok(GpuContext { device, queue, adapter: adapter.get_info(), timestamps })
    }

    /// The adapter is a software renderer running on the CPU, such as Mesa's lavapipe, which
    /// wgpu picks on a machine without a GPU. Its GPU times are not a GPU's.
    pub fn is_software(&self) -> bool {
        self.adapter.device_type == wgpu::DeviceType::Cpu
    }

    fn wait(&self) -> Result<()> {
        self.device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| anyhow!("GPU wait failed: {e}"))?;
        Ok(())
    }

    fn read_buffer(&self, buffer: &wgpu::Buffer) -> Result<Vec<u8>> {
        let (tx, rx) = mpsc::channel();
        buffer.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.wait()?;
        rx.recv().context("map callback dropped")?.map_err(|e| anyhow!("buffer map failed: {e}"))?;
        let data = buffer.slice(..).get_mapped_range().map_err(|e| anyhow!("buffer view failed: {e}"))?.to_vec();
        buffer.unmap();
        Ok(data)
    }

    /// Maps `buffer` and copies its first `out.len()` floats straight into `out` (every value
    /// written), with one copy out of the mapping in place of a byte copy and then an f32 copy.
    fn read_buffer_f32_into(&self, buffer: &wgpu::Buffer, out: &mut [f32]) -> Result<()> {
        let (tx, rx) = mpsc::channel();
        buffer.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.wait()?;
        rx.recv().context("map callback dropped")?.map_err(|e| anyhow!("buffer map failed: {e}"))?;
        let copied = {
            let view = buffer.slice(..).get_mapped_range().map_err(|e| anyhow!("buffer view failed: {e}"))?;
            let n = out.len() * 4;
            let fits = view.len() >= n;
            if fits {
                bytemuck::cast_slice_mut::<f32, u8>(out).copy_from_slice(&view[..n]);
            }
            fits
        };
        buffer.unmap();
        ensure!(copied, "buffer holds fewer than {} floats", out.len());
        Ok(())
    }
}

/// Resources that depend on the frame and mask sizes.
struct Sized {
    frame: (u32, u32),
    mask: (u32, u32),
    seg: (u32, u32),
    frame_tex: wgpu::Texture,
    mask_tex: wgpu::Texture,
    acc_a: wgpu::Texture,
    acc_b: wgpu::Texture,
    out_tex: wgpu::Texture,
    seg_buf: wgpu::Buffer,
    seg_read: wgpu::Buffer,
    out_read: wgpu::Buffer,
    out_row_bytes: u32,
    downscale_params: wgpu::Buffer,
    blur_h: wgpu::Buffer,
    blur_v: wgpu::Buffer,
    composite_params: wgpu::Buffer,
    blur_size: (u32, u32),
}

pub struct GpuRenderer {
    ctx: GpuContext,
    downscale: wgpu::ComputePipeline,
    downscale_layout: wgpu::BindGroupLayout,
    blur_first: wgpu::ComputePipeline,
    blur_accum: wgpu::ComputePipeline,
    blur_layout: wgpu::BindGroupLayout,
    composite: wgpu::ComputePipeline,
    composite_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    weights: wgpu::Buffer,
    timing: Option<Timing>,
    sized: Option<Sized>,
    config: Config,
    last_gpu_ms: Option<f64>,
    mask_packed: Vec<u16>,
}

/// Writes `(f16(mask[i]), f16(soft[i]))` bit pairs into `packed` (twice the masks' length),
/// rounding to nearest even as `f16::from_f32` does. With F16C (the instruction half uses when
/// it is there) the conversion and the interleave are one pass; otherwise half converts each
/// mask a slice at a time.
fn pack_masks_f16(packed: &mut [u16], mask: &[f32], soft: &[f32]) {
    assert!(mask.len() == soft.len() && packed.len() == 2 * mask.len(), "mask sizes differ");
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx") && std::arch::is_x86_feature_detected!("f16c") {
        // SAFETY: AVX and F16C are present, and the lengths were checked above.
        unsafe { pack_masks_f16c(packed, mask, soft) };
        return;
    }
    let n = mask.len();
    let mut m16 = vec![f16::ZERO; n];
    let mut g16 = vec![f16::ZERO; n];
    m16.convert_from_f32_slice(mask);
    g16.convert_from_f32_slice(soft);
    for ((pair, m), g) in packed.as_chunks_mut::<2>().0.iter_mut().zip(&m16).zip(&g16) {
        *pair = [m.to_bits(), g.to_bits()];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,f16c")]
unsafe fn pack_masks_f16c(packed: &mut [u16], mask: &[f32], soft: &[f32]) {
    use std::arch::x86_64::*;
    let n = mask.len();
    let (m, g, o) = (mask.as_ptr(), soft.as_ptr(), packed.as_mut_ptr());
    let mut i = 0;
    while i + 8 <= n {
        let a = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(_mm256_loadu_ps(m.add(i)));
        let b = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(_mm256_loadu_ps(g.add(i)));
        _mm_storeu_si128(o.add(2 * i) as *mut __m128i, _mm_unpacklo_epi16(a, b));
        _mm_storeu_si128(o.add(2 * i + 8) as *mut __m128i, _mm_unpackhi_epi16(a, b));
        i += 8;
    }
    while i < n {
        *o.add(2 * i) = f16::from_f32(*m.add(i)).to_bits();
        *o.add(2 * i + 1) = f16::from_f32(*g.add(i)).to_bits();
        i += 1;
    }
}

struct Timing {
    queries: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    read: wgpu::Buffer,
    period_ns: f32,
}

fn texture_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn storage_texture_entry(binding: u32, format: wgpu::TextureFormat) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    }
}

fn buffer_entry(binding: u32, ty: wgpu::BufferBindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
        count: None,
    }
}

fn sampler_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}

fn pipeline(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    module: &wgpu::ShaderModule,
    entry: &str,
) -> wgpu::ComputePipeline {
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(entry),
        bind_group_layouts: &[Some(layout)],
        immediate_size: 0,
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry),
        layout: Some(&pl),
        module,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    })
}

fn uniform(device: &wgpu::Device, label: &str, size: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn groups(size: (u32, u32)) -> (u32, u32) {
    (size.0.div_ceil(WORKGROUP), size.1.div_ceil(WORKGROUP))
}

impl GpuRenderer {
    pub fn new(config: &Config, ctx: GpuContext) -> Result<GpuRenderer> {
        let device = &ctx.device;
        let shader = |label: &str, src: &str| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            })
        };
        let downscale_mod = shader("downscale", include_str!("shaders/downscale.wgsl"));
        let blur_mod = shader("blur", include_str!("shaders/blur.wgsl"));
        let composite_mod = shader("composite", include_str!("shaders/composite.wgsl"));

        let downscale_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("downscale"),
            entries: &[
                texture_entry(0),
                buffer_entry(1, wgpu::BufferBindingType::Storage { read_only: false }),
                buffer_entry(2, wgpu::BufferBindingType::Uniform),
            ],
        });
        let blur_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("blur"),
            entries: &[
                texture_entry(0),
                texture_entry(1),
                sampler_entry(2),
                storage_texture_entry(3, wgpu::TextureFormat::Rgba16Float),
                buffer_entry(4, wgpu::BufferBindingType::Storage { read_only: true }),
                buffer_entry(5, wgpu::BufferBindingType::Uniform),
            ],
        });
        let composite_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("composite"),
            entries: &[
                texture_entry(0),
                texture_entry(1),
                texture_entry(2),
                sampler_entry(3),
                storage_texture_entry(4, wgpu::TextureFormat::Rgba8Unorm),
                buffer_entry(5, wgpu::BufferBindingType::Uniform),
            ],
        });

        let downscale = pipeline(device, &downscale_layout, &downscale_mod, "main");
        let blur_first = pipeline(device, &blur_layout, &blur_mod, "first_pass");
        let blur_accum = pipeline(device, &blur_layout, &blur_mod, "accum_pass");
        let composite = pipeline(device, &composite_layout, &composite_mod, "main");

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("bilinear clamp"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let mut kernel = mask::kernel_weights(config.blur.kernel, config.blur.radius);
        kernel.resize(2 * MAX_RADIUS as usize + 1, 0.0);
        let weights = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("kernel weights"),
            size: (kernel.len() * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        ctx.queue.write_buffer(&weights, 0, bytemuck::cast_slice(&kernel));

        let timing = ctx.timestamps.then(|| Timing {
            queries: device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("frame timestamps"),
                ty: wgpu::QueryType::Timestamp,
                count: 2,
            }),
            resolve: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("timestamp resolve"),
                size: 16,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            read: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("timestamp read"),
                size: 16,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            period_ns: ctx.queue.get_timestamp_period(),
        });

        Ok(GpuRenderer {
            ctx,
            downscale,
            downscale_layout,
            blur_first,
            blur_accum,
            blur_layout,
            composite,
            composite_layout,
            sampler,
            weights,
            timing,
            sized: None,
            config: config.clone(),
            last_gpu_ms: None,
            mask_packed: Vec::new(),
        })
    }

    pub fn context(&self) -> &GpuContext {
        &self.ctx
    }

    /// GPU time of the last frame's blur and composite, when the adapter has timestamps.
    pub fn last_gpu_ms(&self) -> Option<f64> {
        self.last_gpu_ms
    }

    fn ensure_sized(&mut self, frame: (u32, u32), mask: (u32, u32), seg: (u32, u32)) {
        if let Some(s) = &self.sized {
            if s.frame == frame && s.mask == mask && s.seg == seg {
                return;
            }
        }
        let device = &self.ctx.device;
        let tex = |label: &str, size: (u32, u32), format: wgpu::TextureFormat, usage: wgpu::TextureUsages| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
        };
        use wgpu::TextureUsages as U;
        let divisor = self.config.blur.scale.divisor();
        let blur_size = (frame.0.div_ceil(divisor), frame.1.div_ceil(divisor));
        let seg_bytes = (seg.0 * seg.1 * 3 * 4) as u64;
        let out_row_bytes = (frame.0 * 4).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let buffer = |label: &str, size: u64, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false })
        };
        let sized = Sized {
            frame,
            mask,
            seg,
            frame_tex: tex(
                "frame",
                frame,
                wgpu::TextureFormat::Rgba8Unorm,
                U::TEXTURE_BINDING | U::COPY_DST | U::RENDER_ATTACHMENT,
            ),
            mask_tex: tex("mask", mask, wgpu::TextureFormat::Rg16Float, U::TEXTURE_BINDING | U::COPY_DST),
            acc_a: tex("accum a", blur_size, wgpu::TextureFormat::Rgba16Float, U::TEXTURE_BINDING | U::STORAGE_BINDING),
            acc_b: tex("accum b", blur_size, wgpu::TextureFormat::Rgba16Float, U::TEXTURE_BINDING | U::STORAGE_BINDING),
            out_tex: tex(
                "output",
                frame,
                wgpu::TextureFormat::Rgba8Unorm,
                U::STORAGE_BINDING | U::COPY_SRC | U::TEXTURE_BINDING,
            ),
            seg_buf: buffer("seg input", seg_bytes, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC),
            seg_read: buffer("seg read", seg_bytes, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST),
            out_read: buffer(
                "output read",
                (out_row_bytes * frame.1) as u64,
                wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            ),
            out_row_bytes,
            downscale_params: uniform(device, "downscale params", std::mem::size_of::<DownscaleParams>()),
            blur_h: uniform(device, "blur h params", std::mem::size_of::<BlurParams>()),
            blur_v: uniform(device, "blur v params", std::mem::size_of::<BlurParams>()),
            composite_params: uniform(device, "composite params", std::mem::size_of::<CompositeParams>()),
            blur_size,
        };
        let q = &self.ctx.queue;
        q.write_buffer(
            &sized.downscale_params,
            0,
            bytemuck::bytes_of(&DownscaleParams { src_size: [frame.0, frame.1], dst_size: [seg.0, seg.1] }),
        );
        let blur = |dir: [f32; 2]| BlurParams {
            dir,
            texel: [1.0 / blur_size.0 as f32, 1.0 / blur_size.1 as f32],
            out_size: [blur_size.0, blur_size.1],
            radius: self.config.blur.radius,
            person_step: self.config.blur.person_step,
        };
        q.write_buffer(&sized.blur_h, 0, bytemuck::bytes_of(&blur([1.0, 0.0])));
        q.write_buffer(&sized.blur_v, 0, bytemuck::bytes_of(&blur([0.0, 1.0])));
        let t = mask::DEBUG_TINT;
        q.write_buffer(
            &sized.composite_params,
            0,
            bytemuck::bytes_of(&CompositeParams {
                tint: [t[0], t[1], t[2], mask::DEBUG_TINT_STRENGTH],
                out_size: [frame.0, frame.1],
                softening: self.config.edge.softening as u32,
                debug: match self.config.debug {
                    DebugView::Off => 0,
                    DebugView::Overlay => 1,
                    DebugView::Mask => 2,
                },
                epsilon: mask::RENORM_EPSILON,
                _pad: [0.0; 3],
            }),
        );
        self.sized = Some(sized);
    }

    /// Uploads a CPU frame into the backend's frame texture.
    pub fn upload(&mut self, frame: &Frame, mask_size: (u32, u32), seg_size: (u32, u32)) {
        self.ensure_sized((frame.width, frame.height), mask_size, seg_size);
        let s = self.sized.as_ref().expect("sized above");
        self.ctx.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &s.frame_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &frame.rgba,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(frame.width * 4), rows_per_image: None },
            wgpu::Extent3d { width: frame.width, height: frame.height, depth_or_array_layers: 1 },
        );
    }

    /// Sizes the frame texture and hands it to `fill`, which copies or renders the frame
    /// into it on the GPU, in place of [`GpuRenderer::upload`].
    pub fn fill_frame(
        &mut self,
        frame: (u32, u32),
        mask_size: (u32, u32),
        seg_size: (u32, u32),
        fill: impl FnOnce(&GpuContext, &wgpu::Texture),
    ) {
        self.ensure_sized(frame, mask_size, seg_size);
        fill(&self.ctx, &self.sized.as_ref().expect("sized above").frame_tex);
    }

    /// Downscales the current frame texture on the GPU and reads back the small planar RGB
    /// copy the segmentation model needs.
    pub fn segmentation_input(&mut self) -> Result<Vec<f32>> {
        let s = self.sized.as_ref().context("no frame uploaded")?;
        let mut data = vec![0.0f32; (s.seg_read.size() / 4) as usize];
        self.segmentation_input_into(&mut data)?;
        Ok(data)
    }

    /// [`GpuRenderer::segmentation_input`] written into `out`, which must hold exactly the
    /// planar input (segmentation width * height * 3 floats); every value is written.
    pub fn segmentation_input_into(&mut self, out: &mut [f32]) -> Result<()> {
        let s = self.sized.as_ref().context("no frame uploaded")?;
        let device = &self.ctx.device;
        let view = s.frame_tex.create_view(&Default::default());
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("downscale"),
            layout: &self.downscale_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) },
                wgpu::BindGroupEntry { binding: 1, resource: s.seg_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: s.downscale_params.as_entire_binding() },
            ],
        });
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.downscale);
            pass.set_bind_group(0, &bind, &[]);
            let (gx, gy) = groups(s.seg);
            pass.dispatch_workgroups(gx, gy, 1);
        }
        enc.copy_buffer_to_buffer(&s.seg_buf, 0, &s.seg_read, 0, s.seg_read.size());
        self.ctx.queue.submit([enc.finish()]);
        ensure!(out.len() as u64 * 4 == s.seg_read.size(), "segmentation input buffer has the wrong size");
        self.ctx.read_buffer_f32_into(&s.seg_read, out)
    }

    fn upload_mask(&mut self, mask: &Mask, soft: &Mask) {
        let s = self.sized.as_ref().expect("sized before mask upload");
        // The two masks as f16 pairs (mask, soft) per texel, in a buffer kept across frames.
        let packed = &mut self.mask_packed;
        packed.resize(mask.data.len() * 2, 0);
        pack_masks_f16(packed, &mask.data, &soft.data);
        self.ctx.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &s.mask_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(packed),
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(mask.width as u32 * 4), rows_per_image: None },
            wgpu::Extent3d { width: mask.width as u32, height: mask.height as u32, depth_or_array_layers: 1 },
        );
    }

    /// Runs blur and composite on the uploaded frame. With `read_back` the result is copied
    /// to the CPU; otherwise the call waits for the GPU and the result stays in
    /// [`GpuRenderer::output_texture`].
    pub fn render(&mut self, mask: &Mask, soft: &Mask, read_back: bool) -> Result<Option<Frame>> {
        self.upload_mask(mask, soft);
        let s = self.sized.as_ref().context("no frame uploaded")?;
        let device = &self.ctx.device;
        let view = |t: &wgpu::Texture| t.create_view(&Default::default());
        let (frame_v, mask_v, a_v, b_v, out_v) =
            (view(&s.frame_tex), view(&s.mask_tex), view(&s.acc_a), view(&s.acc_b), view(&s.out_tex));
        let blur_bind = |src: &wgpu::TextureView, dst: &wgpu::TextureView, params: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("blur"),
                layout: &self.blur_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(src) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&mask_v) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(dst) },
                    wgpu::BindGroupEntry { binding: 4, resource: self.weights.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: params.as_entire_binding() },
                ],
            })
        };
        let first = blur_bind(&frame_v, &a_v, &s.blur_h);
        let a_to_b = blur_bind(&a_v, &b_v, &s.blur_v);
        let b_to_a = blur_bind(&b_v, &a_v, &s.blur_h);
        let composite = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("composite"),
            layout: &self.composite_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&frame_v) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&b_v) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&mask_v) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&out_v) },
                wgpu::BindGroupEntry { binding: 5, resource: s.composite_params.as_entire_binding() },
            ],
        });

        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("blur and composite"),
                timestamp_writes: self.timing.as_ref().map(|t| wgpu::ComputePassTimestampWrites {
                    query_set: &t.queries,
                    beginning_of_pass_write_index: Some(0),
                    end_of_pass_write_index: Some(1),
                }),
            });
            let (bx, by) = groups(s.blur_size);
            pass.set_pipeline(&self.blur_first);
            pass.set_bind_group(0, &first, &[]);
            pass.dispatch_workgroups(bx, by, 1);
            pass.set_pipeline(&self.blur_accum);
            pass.set_bind_group(0, &a_to_b, &[]);
            pass.dispatch_workgroups(bx, by, 1);
            for _ in 1..self.config.blur.passes {
                pass.set_bind_group(0, &b_to_a, &[]);
                pass.dispatch_workgroups(bx, by, 1);
                pass.set_bind_group(0, &a_to_b, &[]);
                pass.dispatch_workgroups(bx, by, 1);
            }
            pass.set_pipeline(&self.composite);
            pass.set_bind_group(0, &composite, &[]);
            let (fx, fy) = groups(s.frame);
            pass.dispatch_workgroups(fx, fy, 1);
        }
        if let Some(t) = &self.timing {
            enc.resolve_query_set(&t.queries, 0..2, &t.resolve, 0);
            enc.copy_buffer_to_buffer(&t.resolve, 0, &t.read, 0, 16);
        }
        if read_back {
            enc.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: &s.out_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &s.out_read,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(s.out_row_bytes),
                        rows_per_image: None,
                    },
                },
                wgpu::Extent3d { width: s.frame.0, height: s.frame.1, depth_or_array_layers: 1 },
            );
        }
        self.ctx.queue.submit([enc.finish()]);

        self.last_gpu_ms = match &self.timing {
            Some(t) => {
                let bytes = self.ctx.read_buffer(&t.read)?;
                let ts: &[u64] = bytemuck::cast_slice(&bytes);
                Some(ts[1].saturating_sub(ts[0]) as f64 * t.period_ns as f64 / 1e6)
            }
            None => {
                self.ctx.wait()?;
                None
            }
        };
        if !read_back {
            return Ok(None);
        }
        let bytes = self.ctx.read_buffer(&s.out_read)?;
        let row = (s.frame.0 * 4) as usize;
        let mut rgba = Vec::with_capacity(row * s.frame.1 as usize);
        for chunk in bytes.chunks_exact(s.out_row_bytes as usize) {
            rgba.extend_from_slice(&chunk[..row]);
        }
        Ok(Some(Frame { width: s.frame.0, height: s.frame.1, rgba }))
    }

    /// The composited result of the last [`GpuRenderer::render`], still on the GPU.
    pub fn output_texture(&self) -> Option<&wgpu::Texture> {
        self.sized.as_ref().map(|s| &s.out_tex)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The one-pass F16C packing against half's slice conversion and interleave, to the bit.
    #[test]
    fn pack_masks_f16_matches_half_to_the_bit() {
        let mut seed = 0x9e3779b97f4a7c15u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let specials = [0.0f32, -0.0, 1.0, 0.5, 1e-8, 6.0e-5, 6.1e-5, 65504.0, 65520.0, 1e9, f32::INFINITY, f32::NAN, 0.333_333_34];
        for n in [0usize, 1, 7, 8, 9, 31, 36864] {
            for case in 0..3 {
                let mut gen = || -> Vec<f32> {
                    (0..n)
                        .map(|i| {
                            let r = next();
                            match case {
                                0 => (r % 100_001) as f32 / 100_000.0,
                                1 if i % 4 == 0 => specials[(r % specials.len() as u64) as usize],
                                1 => (r as i32) as f32 / 2.0e9,
                                _ => f32::from_bits(r as u32),
                            }
                        })
                        .collect()
                };
                let (mask, soft) = (gen(), gen());
                let mut got = vec![0u16; 2 * n];
                pack_masks_f16(&mut got, &mask, &soft);
                let (mut m16, mut g16) = (vec![f16::ZERO; n], vec![f16::ZERO; n]);
                m16.convert_from_f32_slice(&mask);
                g16.convert_from_f32_slice(&soft);
                let want: Vec<u16> = m16.iter().zip(&g16).flat_map(|(m, g)| [m.to_bits(), g.to_bits()]).collect();
                assert_eq!(got, want, "n {n} case {case}");
            }
        }
    }
}
