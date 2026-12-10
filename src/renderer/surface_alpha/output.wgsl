// Composition is premultiplied in linear light. Native buffers instead carry
// sRGB electrical values, with multiplication after the transfer function.
@group(0) @binding(0) var source: texture_2d<f32>;
override PREMULTIPLIED: bool = true;
override SRGB_ATTACHMENT: bool = true;

@vertex
fn vertex_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let x = f32((index << 1u) & 2u);
    let y = f32(index & 2u);
    return vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
}

fn encode_srgb(linear: vec3<f32>) -> vec3<f32> {
    return select(1.055 * pow(linear, vec3<f32>(1.0 / 2.4)) - 0.055,
                  12.92 * linear, linear <= vec3<f32>(0.0031308));
}

fn decode_srgb(encoded: vec3<f32>) -> vec3<f32> {
    return select(pow((encoded + 0.055) / 1.055, vec3<f32>(2.4)),
                  encoded / 12.92, encoded <= vec3<f32>(0.04045));
}

@fragment
fn fragment_main(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let pixel = textureLoad(source, vec2<i32>(position.xy), 0);
    if pixel.a <= 0.0 { return vec4<f32>(0.0); }
    var electrical = encode_srgb(clamp(pixel.rgb / pixel.a, vec3<f32>(0.0), vec3<f32>(1.0)));
    if PREMULTIPLIED { electrical *= pixel.a; }
    // Cancel the attachment's automatic encoding, so stored bytes have the
    // required representation. Alpha is always linear and is never gamma encoded.
    if SRGB_ATTACHMENT { electrical = decode_srgb(electrical); }
    return vec4<f32>(electrical, pixel.a);
}
