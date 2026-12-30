// Stay inside the WGSL division accuracy domain and reject denormal geometric
// operands. This deliberately narrow transform envelope is shared by every GPU path.
pub(crate) const MAX_PORTABLE_SHADER_VALUE: f32 = f32::from_bits((247_u32) << 23); // 2^120

pub(crate) fn is_portable_shader_source(value: f32) -> bool {
    value.is_finite()
        && value.abs() <= MAX_PORTABLE_SHADER_VALUE
        && (value == 0.0 || value.abs() >= f32::MIN_POSITIVE)
}
