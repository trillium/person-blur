//! Source: step 1 of the build request: the camera frame arrives as a GPU texture and is
//! processed without a copy through the CPU.

mod common;

use common::{test_card, EllipseSegmenter};
use person_blur::{Blur, Config};

#[test]
fn a_frame_already_on_the_gpu_gives_the_same_result_as_one_from_memory() {
    let card = test_card();
    let mut from_memory = Blur::with_segmenter(Config::default(), Box::new(EllipseSegmenter)).expect("GPU starts");
    from_memory.process(&card).unwrap();
    let expected = from_memory.process(&card).unwrap();

    let mut from_texture = Blur::with_segmenter(Config::default(), Box::new(EllipseSegmenter)).expect("GPU starts");
    // Stands in for a camera texture: the card is placed on the GPU once, before processing.
    let ctx = from_texture.gpu().expect("GPU backend");
    let size = wgpu::Extent3d { width: card.width, height: card.height, depth_or_array_layers: 1 };
    let camera = ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("camera"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    ctx.queue.write_texture(
        camera.as_image_copy(),
        &card.rgba,
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(card.width * 4), rows_per_image: None },
        size,
    );

    let mut out = None;
    for _ in 0..2 {
        out = from_texture
            .process_texture(
                card.width,
                card.height,
                |ctx, frame| {
                    let mut enc = ctx.device.create_command_encoder(&Default::default());
                    enc.copy_texture_to_texture(camera.as_image_copy(), frame.as_image_copy(), size);
                    ctx.queue.submit([enc.finish()]);
                },
                true,
            )
            .unwrap();
    }
    assert!(out.expect("read back was requested").rgba == expected.rgba, "results differ");
}
