//! wgpu backend. The frame lives in a GPU texture from upload to output; only a small
//! downscaled copy for the segmentation model comes back to the CPU, and the mask goes up as
//! a small two-channel texture that the shaders read with bilinear filtering.

use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;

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

    /// Maps `buffer` for reading, waits for it, hands the mapped bytes to `read`, then unmaps.
    /// `flag` carries the callback's result; one read at a time may use it.
    fn read_mapped<R>(&self, buffer: &wgpu::Buffer, flag: &Arc<AtomicU8>, read: impl FnOnce(&[u8]) -> R) -> Result<R> {
        flag.store(MAP_PENDING, Ordering::Release);
        let state = flag.clone();
        buffer.map_async(wgpu::MapMode::Read, .., move |r| {
            state.store(if r.is_ok() { MAPPED } else { MAP_FAILED }, Ordering::Release);
        });
        self.wait()?;
        match flag.load(Ordering::Acquire) {
            MAPPED => {}
            MAP_PENDING => return Err(anyhow!("map callback dropped")),
            _ => return Err(anyhow!("buffer map failed")),
        }
        let out = {
            let view = buffer.slice(..).get_mapped_range().map_err(|e| anyhow!("buffer view failed: {e}"))?;
            read(&view)
        };
        buffer.unmap();
        Ok(out)
    }
}

/// Converts `m` and `g` to f16 and writes them interleaved, `m[i]` then `g[i]`, into the
/// first `m.len() * 4` bytes of `out`. FCVTN rounds to nearest even under the default FPCR,
/// as `f16::from_f32` does.
#[cfg(target_arch = "aarch64")]
fn pack_mask(m: &[f32], g: &[f32], out: &mut [u8]) {
    let n = m.len();
    assert!(g.len() == n && out.len() >= n * 4, "mask pack sizes");
    let blocks = n / 8;
    let (mut mp, mut gp, mut op) = (m.as_ptr(), g.as_ptr(), out.as_mut_ptr());
    for _ in 0..blocks {
        // SAFETY: each block reads 8 floats of `m` and `g` and writes 32 bytes of `out`, all
        // in bounds by the assert above; st1/ld1 allow unaligned addresses.
        unsafe {
            core::arch::asm!(
                "ld1 {{v0.4s, v1.4s}}, [{m}], #32",
                "ld1 {{v2.4s, v3.4s}}, [{g}], #32",
                "fcvtn v4.4h, v0.4s",
                "fcvtn2 v4.8h, v1.4s",
                "fcvtn v5.4h, v2.4s",
                "fcvtn2 v5.8h, v3.4s",
                "zip1 v6.8h, v4.8h, v5.8h",
                "zip2 v7.8h, v4.8h, v5.8h",
                "st1 {{v6.8h, v7.8h}}, [{o}], #32",
                m = inout(reg) mp,
                g = inout(reg) gp,
                o = inout(reg) op,
                out("v0") _, out("v1") _, out("v2") _, out("v3") _,
                out("v4") _, out("v5") _, out("v6") _, out("v7") _,
                options(nostack, preserves_flags),
            );
        }
    }
    for i in blocks * 8..n {
        let pair = [f16::from_f32(m[i]).to_bits(), f16::from_f32(g[i]).to_bits()];
        out[i * 4..i * 4 + 4].copy_from_slice(bytemuck::bytes_of(&pair));
    }
}

/// Resources that depend on the frame and mask sizes.
struct Sized {
    frame: (u32, u32),
    mask: (u32, u32),
    seg: (u32, u32),
    frame_tex: wgpu::Texture,
    mask_tex: wgpu::Texture,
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
    /// Persistent staging buffer for the frame upload, kept mapped between frames.
    upload_buf: wgpu::Buffer,
    upload_row_bytes: u32,
    /// MAP_PENDING, MAPPED, MAP_FAILED or COPY_PENDING (written and unmapped, copy not yet encoded).
    upload_state: Arc<AtomicU8>,
    /// Persistent staging buffer for the two-channel mask, mapped again after each render.
    mask_buf: wgpu::Buffer,
    mask_row_bytes: u32,
    mask_state: Arc<AtomicU8>,
    /// Bind groups over the textures above, made once per size.
    binds: Binds,
}

struct Binds {
    downscale: wgpu::BindGroup,
    first: wgpu::BindGroup,
    a_to_b: wgpu::BindGroup,
    b_to_a: wgpu::BindGroup,
    composite: wgpu::BindGroup,
}

/// Scratch Vecs for the mask conversion, reused across frames.
#[derive(Default)]
struct MaskScratch {
    m16: Vec<f16>,
    g16: Vec<f16>,
    packed: Vec<u16>,
}

const MAP_PENDING: u8 = 0;
const MAPPED: u8 = 1;
const MAP_FAILED: u8 = 2;
const COPY_PENDING: u8 = 3;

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
    mask_scratch: MaskScratch,
    read_flag: Arc<AtomicU8>,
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
            mask_scratch: MaskScratch::default(),
            read_flag: Arc::new(AtomicU8::new(MAPPED)),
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
        let mask_row_bytes = (mask.0 * 4).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let buffer = |label: &str, size: u64, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false })
        };
        let frame_tex =
            tex("frame", frame, wgpu::TextureFormat::Rgba8Unorm, U::TEXTURE_BINDING | U::COPY_DST | U::RENDER_ATTACHMENT);
        let mask_tex = tex("mask", mask, wgpu::TextureFormat::Rg16Float, U::TEXTURE_BINDING | U::COPY_DST);
        let acc_a = tex("accum a", blur_size, wgpu::TextureFormat::Rgba16Float, U::TEXTURE_BINDING | U::STORAGE_BINDING);
        let acc_b = tex("accum b", blur_size, wgpu::TextureFormat::Rgba16Float, U::TEXTURE_BINDING | U::STORAGE_BINDING);
        let out_tex =
            tex("output", frame, wgpu::TextureFormat::Rgba8Unorm, U::STORAGE_BINDING | U::COPY_SRC | U::TEXTURE_BINDING);
        let seg_buf = buffer("seg input", seg_bytes, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
        let downscale_params = uniform(device, "downscale params", std::mem::size_of::<DownscaleParams>());
        let blur_h = uniform(device, "blur h params", std::mem::size_of::<BlurParams>());
        let blur_v = uniform(device, "blur v params", std::mem::size_of::<BlurParams>());
        let composite_params = uniform(device, "composite params", std::mem::size_of::<CompositeParams>());

        let view = |t: &wgpu::Texture| t.create_view(&Default::default());
        let (frame_v, mask_v, a_v, b_v, out_v) =
            (view(&frame_tex), view(&mask_tex), view(&acc_a), view(&acc_b), view(&out_tex));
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
        let binds = Binds {
            downscale: device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("downscale"),
                layout: &self.downscale_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&frame_v) },
                    wgpu::BindGroupEntry { binding: 1, resource: seg_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: downscale_params.as_entire_binding() },
                ],
            }),
            first: blur_bind(&frame_v, &a_v, &blur_h),
            a_to_b: blur_bind(&a_v, &b_v, &blur_v),
            b_to_a: blur_bind(&b_v, &a_v, &blur_h),
            composite: device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("composite"),
                layout: &self.composite_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&frame_v) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&b_v) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&mask_v) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&out_v) },
                    wgpu::BindGroupEntry { binding: 5, resource: composite_params.as_entire_binding() },
                ],
            }),
        };

        let sized = Sized {
            frame,
            mask,
            seg,
            frame_tex,
            mask_tex,
            out_tex,
            seg_buf,
            seg_read: buffer("seg read", seg_bytes, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST),
            out_read: buffer(
                "output read",
                (out_row_bytes * frame.1) as u64,
                wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            ),
            out_row_bytes,
            downscale_params,
            blur_h,
            blur_v,
            composite_params,
            blur_size,
            binds,
            upload_buf: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("frame upload"),
                size: (out_row_bytes * frame.1) as u64,
                usage: wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: true,
            }),
            upload_row_bytes: out_row_bytes,
            upload_state: Arc::new(AtomicU8::new(MAPPED)),
            mask_buf: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("mask upload"),
                size: (mask_row_bytes * mask.1) as u64,
                usage: wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: true,
            }),
            mask_row_bytes,
            mask_state: Arc::new(AtomicU8::new(MAPPED)),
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
    /// The frame goes through a staging buffer that stays alive across frames: it is written
    /// while mapped, and the copy into the frame texture is encoded into the next command
    /// buffer (see [`GpuRenderer::encode_upload`]), after which the buffer is mapped again.
    pub fn upload(&mut self, frame: &Frame, mask_size: (u32, u32), seg_size: (u32, u32)) -> Result<()> {
        self.ensure_sized((frame.width, frame.height), mask_size, seg_size);
        let s = self.sized.as_ref().expect("sized above");
        if s.upload_state.load(Ordering::Acquire) == COPY_PENDING {
            // A frame uploaded and never used: flush its copy so the buffer can be mapped.
            let mut enc = self.ctx.device.create_command_encoder(&Default::default());
            let copied = Self::encode_upload(s, &mut enc);
            self.ctx.queue.submit([enc.finish()]);
            Self::remap_upload(s, copied);
        }
        if s.upload_state.load(Ordering::Acquire) == MAP_PENDING {
            self.ctx.wait()?;
        }
        ensure!(s.upload_state.load(Ordering::Acquire) == MAPPED, "frame upload buffer could not be mapped");
        {
            let mut view = s
                .upload_buf
                .get_mapped_range_mut(..)
                .map_err(|e| anyhow!("upload buffer view failed: {e}"))?;
            let row = (frame.width * 4) as usize;
            let padded = s.upload_row_bytes as usize;
            if row == padded {
                view.slice(..frame.rgba.len()).copy_from_slice(&frame.rgba);
            } else {
                for (y, src) in frame.rgba.chunks_exact(row).enumerate() {
                    view.slice(y * padded..y * padded + row).copy_from_slice(src);
                }
            }
        }
        s.upload_buf.unmap();
        s.upload_state.store(COPY_PENDING, Ordering::Release);
        Ok(())
    }

    /// Encodes the pending frame copy, if any. Returns whether it did; the caller then calls
    /// [`GpuRenderer::remap_upload`] after submitting.
    fn encode_upload(s: &Sized, enc: &mut wgpu::CommandEncoder) -> bool {
        if s.upload_state.load(Ordering::Acquire) != COPY_PENDING {
            return false;
        }
        enc.copy_buffer_to_texture(
            wgpu::TexelCopyBufferInfo {
                buffer: &s.upload_buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(s.upload_row_bytes),
                    rows_per_image: None,
                },
            },
            wgpu::TexelCopyTextureInfo {
                texture: &s.frame_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d { width: s.frame.0, height: s.frame.1, depth_or_array_layers: 1 },
        );
        true
    }

    /// Asks for the upload buffer to be mapped again once the submitted copy is done.
    fn remap_upload(s: &Sized, copied: bool) {
        if !copied {
            return;
        }
        s.upload_state.store(MAP_PENDING, Ordering::Release);
        let state = s.upload_state.clone();
        s.upload_buf.map_async(wgpu::MapMode::Write, .., move |r| {
            state.store(if r.is_ok() { MAPPED } else { MAP_FAILED }, Ordering::Release);
        });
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
        let s = self.sized.as_ref().expect("sized above");
        if s.upload_state.load(Ordering::Acquire) == COPY_PENDING {
            // The filled frame replaces an uploaded one whose copy was never encoded.
            Self::remap_upload(s, true);
        }
        fill(&self.ctx, &s.frame_tex);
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
        let mut enc = device.create_command_encoder(&Default::default());
        let copied = Self::encode_upload(s, &mut enc);
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.downscale);
            pass.set_bind_group(0, &s.binds.downscale, &[]);
            let (gx, gy) = groups(s.seg);
            pass.dispatch_workgroups(gx, gy, 1);
        }
        enc.copy_buffer_to_buffer(&s.seg_buf, 0, &s.seg_read, 0, s.seg_read.size());
        self.ctx.queue.submit([enc.finish()]);
        Self::remap_upload(s, copied);
        ensure!(out.len() as u64 * 4 == s.seg_read.size(), "segmentation input buffer has the wrong size");
        let n = out.len() * 4;
        let copied = self.ctx.read_mapped(&s.seg_read, &self.read_flag, |view| {
            let fits = view.len() >= n;
            if fits {
                bytemuck::cast_slice_mut::<f32, u8>(out).copy_from_slice(&view[..n]);
            }
            fits
        })?;
        ensure!(copied, "buffer holds fewer than {} floats", out.len());
        Ok(())
    }

    /// Writes both masks into the mask staging buffer and encodes its copy into `enc`; the
    /// caller maps the buffer again with [`GpuRenderer::remap_mask`] after submitting.
    fn upload_mask(
        &self,
        s: &Sized,
        mask: &Mask,
        soft: &Mask,
        scratch: &mut MaskScratch,
        enc: &mut wgpu::CommandEncoder,
    ) -> Result<()> {
        ensure!((mask.width as u32, mask.height as u32) == s.mask, "mask size does not match the uploaded frame");
        ensure!(soft.data.len() == mask.data.len(), "soft mask size does not match the mask");
        if s.mask_state.load(Ordering::Acquire) == MAP_PENDING {
            self.ctx.wait()?;
        }
        ensure!(s.mask_state.load(Ordering::Acquire) == MAPPED, "mask upload buffer could not be mapped");
        #[cfg(target_arch = "aarch64")]
        if mask.width * 4 == s.mask_row_bytes as usize {
            // Rows are not padded: convert and interleave straight into the mapped buffer.
            {
                let mut view =
                    s.mask_buf.get_mapped_range_mut(..).map_err(|e| anyhow!("mask buffer view failed: {e}"))?;
                let mut bytes = view.slice(..);
                let len = bytes.len();
                // SAFETY: the pointer covers `len` writable bytes of the mapping, which stays
                // mapped while `view` lives; pack_mask only writes through it.
                let out = unsafe { std::slice::from_raw_parts_mut(bytes.as_raw_element_ptr().as_ptr(), len) };
                pack_mask(&mask.data, &soft.data, out);
            }
            s.mask_buf.unmap();
            s.mask_state.store(COPY_PENDING, Ordering::Release);
            Self::encode_mask_copy(s, enc);
            return Ok(());
        }
        // Convert each mask a slice at a time (half uses the CPU's f16 conversion instructions
        // when it has them, with the same rounding as f16::from_f32), then interleave. The
        // scratch Vecs keep their size across frames; every value is overwritten.
        let n = mask.data.len();
        scratch.m16.resize(n, f16::ZERO);
        scratch.g16.resize(n, f16::ZERO);
        scratch.packed.resize(n * 2, 0);
        let (m16, g16, packed) = (&mut scratch.m16, &mut scratch.g16, &mut scratch.packed);
        m16.convert_from_f32_slice(&mask.data);
        g16.convert_from_f32_slice(&soft.data);
        for ((pair, m), g) in packed.as_chunks_mut::<2>().0.iter_mut().zip(m16.iter()).zip(g16.iter()) {
            *pair = [m.to_bits(), g.to_bits()];
        }
        let bytes: &[u8] = bytemuck::cast_slice(packed);
        {
            let mut view =
                s.mask_buf.get_mapped_range_mut(..).map_err(|e| anyhow!("mask buffer view failed: {e}"))?;
            let row = mask.width * 4;
            let padded = s.mask_row_bytes as usize;
            if row == padded {
                view.slice(..bytes.len()).copy_from_slice(bytes);
            } else {
                for (y, src) in bytes.chunks_exact(row).enumerate() {
                    view.slice(y * padded..y * padded + row).copy_from_slice(src);
                }
            }
        }
        s.mask_buf.unmap();
        s.mask_state.store(COPY_PENDING, Ordering::Release);
        Self::encode_mask_copy(s, enc);
        Ok(())
    }

    fn encode_mask_copy(s: &Sized, enc: &mut wgpu::CommandEncoder) {
        enc.copy_buffer_to_texture(
            wgpu::TexelCopyBufferInfo {
                buffer: &s.mask_buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(s.mask_row_bytes),
                    rows_per_image: None,
                },
            },
            wgpu::TexelCopyTextureInfo {
                texture: &s.mask_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d { width: s.mask.0, height: s.mask.1, depth_or_array_layers: 1 },
        );
    }

    fn remap_mask(s: &Sized) {
        if s.mask_state.load(Ordering::Acquire) != COPY_PENDING {
            return;
        }
        s.mask_state.store(MAP_PENDING, Ordering::Release);
        let state = s.mask_state.clone();
        s.mask_buf.map_async(wgpu::MapMode::Write, .., move |r| {
            state.store(if r.is_ok() { MAPPED } else { MAP_FAILED }, Ordering::Release);
        });
    }

    /// Runs blur and composite on the uploaded frame. With `read_back` the result is copied
    /// to the CPU; otherwise the call waits for the GPU and the result stays in
    /// [`GpuRenderer::output_texture`].
    pub fn render(&mut self, mask: &Mask, soft: &Mask, read_back: bool) -> Result<Option<Frame>> {
        let mut scratch = std::mem::take(&mut self.mask_scratch);
        let s = self.sized.as_ref().context("no frame uploaded")?;
        let device = &self.ctx.device;
        let Binds { first, a_to_b, b_to_a, composite, .. } = &s.binds;

        let mut enc = device.create_command_encoder(&Default::default());
        let copied = Self::encode_upload(s, &mut enc);
        let uploaded = self.upload_mask(s, mask, soft, &mut scratch, &mut enc);
        if let Err(e) = uploaded {
            // Submit what was encoded so the staging buffers can be mapped for the next frame.
            self.ctx.queue.submit([enc.finish()]);
            Self::remap_upload(s, copied);
            Self::remap_mask(s);
            self.mask_scratch = scratch;
            return Err(e);
        }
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
            pass.set_bind_group(0, first, &[]);
            pass.dispatch_workgroups(bx, by, 1);
            pass.set_pipeline(&self.blur_accum);
            pass.set_bind_group(0, a_to_b, &[]);
            pass.dispatch_workgroups(bx, by, 1);
            for _ in 1..self.config.blur.passes {
                pass.set_bind_group(0, b_to_a, &[]);
                pass.dispatch_workgroups(bx, by, 1);
                pass.set_bind_group(0, a_to_b, &[]);
                pass.dispatch_workgroups(bx, by, 1);
            }
            pass.set_pipeline(&self.composite);
            pass.set_bind_group(0, composite, &[]);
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
        Self::remap_upload(s, copied);
        Self::remap_mask(s);
        self.mask_scratch = scratch;

        self.last_gpu_ms = match &self.timing {
            Some(t) => {
                let mut ts = [0u64; 2];
                self.ctx.read_mapped(&t.read, &self.read_flag, |view| {
                    bytemuck::bytes_of_mut(&mut ts).copy_from_slice(&view[..16]);
                })?;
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
        let row = (s.frame.0 * 4) as usize;
        let padded = s.out_row_bytes as usize;
        let rgba = self.ctx.read_mapped(&s.out_read, &self.read_flag, |bytes| {
            let mut rgba = Vec::with_capacity(row * s.frame.1 as usize);
            for chunk in bytes.chunks_exact(padded) {
                rgba.extend_from_slice(&chunk[..row]);
            }
            rgba
        })?;
        Ok(Some(Frame { width: s.frame.0, height: s.frame.1, rgba }))
    }

    /// The composited result of the last [`GpuRenderer::render`], still on the GPU.
    pub fn output_texture(&self) -> Option<&wgpu::Texture> {
        self.sized.as_ref().map(|s| &s.out_tex)
    }
}

// Only arm64 has `pack_mask`.
#[cfg(all(test, target_arch = "aarch64"))]
mod tests {
    use super::*;

    #[test]
    fn mask_pack_rounds_like_half() {
        // Steps of 2^-13 put values halfway between neighbouring f16s; 1003 leaves a tail after the blocks of eight.
        let m: Vec<f32> = (0..1003).map(|i| i as f32 / 8192.0 + 0.5).collect();
        let g: Vec<f32> = (0..1003).map(|i| 1.0 - i as f32 / 1002.0).collect();
        let mut out = vec![0u8; m.len() * 4];
        pack_mask(&m, &g, &mut out);
        let expect: Vec<u8> = m.iter().zip(&g).flat_map(|(a, b)| [f16::from_f32(*a), f16::from_f32(*b)]).flat_map(|v| v.to_bits().to_le_bytes()).collect();
        assert_eq!(out, expect);
    }
}
