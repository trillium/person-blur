// Mask-aware separable blur. Each pass writes the weighted colour sum to rgb and the summed
// weight to alpha; the composite divides one by the other. Because numerator and
// denominator are both plain convolutions, splitting the 2-D kernel into a horizontal and a
// vertical pass stays exact for the (1 - mask) weights.

struct Params {
    // (1, 0) for a horizontal pass, (0, 1) for a vertical one.
    dir: vec2<f32>,
    // One texel of the blur-resolution output in normalised coordinates.
    texel: vec2<f32>,
    out_size: vec2<u32>,
    radius: u32,
    // Sampling step on person pixels as a fraction of the background step.
    person_step: f32,
}

@group(0) @binding(0) var src: texture_2d<f32>;
// r: mask, g: edge-softened mask.
@group(0) @binding(1) var mask_tex: texture_2d<f32>;
@group(0) @binding(2) var lin: sampler;
@group(0) @binding(3) var dst: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var<storage, read> weights: array<f32>;
@group(0) @binding(5) var<uniform> params: Params;

fn step_at(uv: vec2<f32>) -> f32 {
    let m = textureSampleLevel(mask_tex, lin, uv, 0.0).r;
    return 1.0 + (params.person_step - 1.0) * m;
}

// First pass: reads the frame and weights every tap by (1 - mask) at the tap.
@compute @workgroup_size(8, 8)
fn first_pass(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.out_size.x || id.y >= params.out_size.y) {
        return;
    }
    let uv = (vec2<f32>(id.xy) + 0.5) * params.texel;
    let offset = params.dir * params.texel * step_at(uv);
    let r = i32(params.radius);
    var acc = vec4<f32>(0.0);
    for (var k = -r; k <= r; k++) {
        let suv = uv + offset * f32(k);
        let c = textureSampleLevel(src, lin, suv, 0.0).rgb;
        let m = textureSampleLevel(mask_tex, lin, suv, 0.0).r;
        let w = weights[k + r] * (1.0 - m);
        acc += vec4<f32>(c * w, w);
    }
    textureStore(dst, id.xy, acc);
}

// Later passes: the taps already carry their weights, so only the kernel applies.
@compute @workgroup_size(8, 8)
fn accum_pass(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.out_size.x || id.y >= params.out_size.y) {
        return;
    }
    let uv = (vec2<f32>(id.xy) + 0.5) * params.texel;
    let offset = params.dir * params.texel * step_at(uv);
    let r = i32(params.radius);
    var acc = vec4<f32>(0.0);
    for (var k = -r; k <= r; k++) {
        acc += weights[k + r] * textureSampleLevel(src, lin, uv + offset * f32(k), 0.0);
    }
    textureStore(dst, id.xy, acc);
}
