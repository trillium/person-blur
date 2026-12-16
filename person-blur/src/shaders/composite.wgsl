// Blend the renormalised blur with the sharp frame using the mask as the weight, or, in the
// other background modes, the sharp frame over a colour or a picture, or over nothing with
// the weight as alpha.

struct Params {
    // rgb: debug overlay tint, a: its strength on a full-person pixel.
    tint: vec4<f32>,
    // rgb: the colour of background mode 1.
    bg_color: vec4<f32>,
    out_size: vec2<u32>,
    softening: u32,
    // 0 off, 1 overlay, 2 mask.
    debug: u32,
    epsilon: f32,
    // 0 blur, 1 colour, 2 image, 3 transparent.
    background: u32,
}

@group(0) @binding(0) var frame_tex: texture_2d<f32>;
@group(0) @binding(1) var blur_tex: texture_2d<f32>;
@group(0) @binding(2) var mask_tex: texture_2d<f32>;
@group(0) @binding(3) var lin: sampler;
@group(0) @binding(4) var dst: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(5) var<uniform> params: Params;
// The background picture fitted to the frame, read texel for texel (mode 2 only).
@group(0) @binding(6) var bg_tex: texture_2d<f32>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.out_size.x || id.y >= params.out_size.y) {
        return;
    }
    let uv = (vec2<f32>(id.xy) + 0.5) / vec2<f32>(params.out_size);
    let sharp = textureLoad(frame_tex, id.xy, 0).rgb;
    let mm = textureSampleLevel(mask_tex, lin, uv, 0.0).rg;
    if (params.debug == 2u) {
        textureStore(dst, id.xy, vec4<f32>(vec3<f32>(mm.r), 1.0));
        return;
    }
    var w = mm.r;
    if (params.softening != 0u) {
        w = mm.r * mm.g;
    }
    var out: vec3<f32>;
    var alpha = 1.0;
    if (params.background == 1u) {
        out = mix(params.bg_color.rgb, sharp, w);
    } else if (params.background == 2u) {
        out = mix(textureLoad(bg_tex, id.xy, 0).rgb, sharp, w);
    } else if (params.background == 3u) {
        out = sharp;
        alpha = clamp(w, 0.0, 1.0);
    } else {
        let acc = textureSampleLevel(blur_tex, lin, uv, 0.0);
        let blurred = (acc.rgb + params.epsilon * sharp) / (acc.a + params.epsilon);
        out = mix(blurred, sharp, w);
    }
    if (params.debug == 1u) {
        out = mix(out, params.tint.rgb, params.tint.a * mm.r);
    }
    textureStore(dst, id.xy, vec4<f32>(clamp(out, vec3<f32>(0.0), vec3<f32>(1.0)), alpha));
}
