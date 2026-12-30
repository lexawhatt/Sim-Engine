struct MappedUniform {
    center: vec4<f32>,
    row_x: vec4<f32>,
    row_y: vec4<f32>,
    screen_to_clip: vec4<f32>,
    source: vec4<f32>,
    // Texture dimensions, polygon flag, premultiplied source flag.
    parameters: vec4<f32>,
}
@group(0) @binding(0) var pixels: texture_2d<f32>;
@group(0) @binding(1) var filtering: sampler;
@group(0) @binding(2) var<uniform> transform: MappedUniform;

struct MappedOutput {
    @builtin(position) position: vec4<f32>,
    // A centroid on a partially covered internal triangle can differ on
    // either side of the diagonal, even with an axis-aligned 1:1 quad.
    @location(0) @interpolate(perspective, center) texel: vec2<f32>,
    @location(1) @interpolate(flat) bounds: vec4<f32>,
    @location(2) @interpolate(flat) tint: vec4<f32>,
}

@vertex
fn mapped_vertex(@builtin(vertex_index) index: u32,
    @location(0) a: vec4<f32>, @location(1) b: vec4<f32>,
    @location(2) c: vec4<f32>, @location(3) d: vec4<f32>,
    @location(4) tile: vec4<f32>, @location(5) tint: vec4<f32>) -> MappedOutput {
    let polygon = transform.parameters.z > 0.5;
    // For sprites, a.zw carries the pivot instead of the redundant top-left UV.
    let top_left = vec4<f32>(a.xy, select(vec2<f32>(d.z, b.w), a.zw, polygon));
    let point = array(top_left, b, c, top_left, c, d)[index];
    let anchor = select(a.zw, point.xy, polygon);
    let relative = vec3<f32>(anchor - transform.center.xy, 0.0);
    var screen = vec2<f32>(dot(transform.row_x.xyz, relative) + transform.row_x.w,
                           dot(transform.row_y.xyz, relative) + transform.row_y.w);
    if !polygon {
        // Project local offsets separately so a large pivot cannot round them away.
        screen += vec2<f32>(dot(transform.row_x.xy, point.xy), dot(transform.row_y.xy, point.xy));
    }
    let region = select(tile, transform.source, polygon);
    var out: MappedOutput;
    out.position = vec4<f32>(screen * transform.screen_to_clip.xy + transform.screen_to_clip.zw, 0.0, 1.0);
    out.texel = region.xy + point.zw * region.zw;
    out.bounds = vec4<f32>(region.xy + 0.5, region.xy + region.zw - 0.5);
    out.tint = tint;
    return out;
}

@fragment
fn mapped_fragment(input: MappedOutput) -> @location(0) vec4<f32> {
    // Clamp after interpolation to preserve exact 1:1 texel centers, including
    // partial triangles and one-texel atlas regions.
    let uv = clamp(input.texel, input.bounds.xy, input.bounds.zw) / transform.parameters.xy;
    let texel = textureSample(pixels, filtering, uv);
    let rgb = select(texel.rgb * texel.a, texel.rgb, transform.parameters.w > 0.5);
    return vec4<f32>(rgb * input.tint.rgb, texel.a) * input.tint.a;
}
