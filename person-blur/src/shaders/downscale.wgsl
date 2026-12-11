// Area-average downscale of the frame into planar RGB floats for the segmentation model.
// Footprints match `segment::downscale_planar` on the CPU.

struct Params {
    src_size: vec2<u32>,
    dst_size: vec2<u32>,
}

@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = params.dst_size;
    if (id.x >= size.x || id.y >= size.y) {
        return;
    }
    let s = params.src_size;
    let x0 = id.x * s.x / size.x;
    let x1 = max((id.x + 1u) * s.x / size.x, x0 + 1u);
    let y0 = id.y * s.y / size.y;
    let y1 = max((id.y + 1u) * s.y / size.y, y0 + 1u);
    var sum = vec3<f32>(0.0);
    for (var y = y0; y < y1; y++) {
        for (var x = x0; x < x1; x++) {
            sum += textureLoad(src, vec2<u32>(x, y), 0).rgb;
        }
    }
    let avg = sum / f32((x1 - x0) * (y1 - y0));
    let plane = size.x * size.y;
    let i = id.y * size.x + id.x;
    dst[i] = avg.r;
    dst[plane + i] = avg.g;
    dst[2u * plane + i] = avg.b;
}
