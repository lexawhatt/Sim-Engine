// Stay inside the WGSL division accuracy domain and reject denormal geometric
// operands. This deliberately narrow transform envelope is shared by every GPU path.
pub(crate) const MAX_PORTABLE_SHADER_VALUE: f32 = f32::from_bits((247_u32) << 23); // 2^120

#[inline]
pub(crate) fn is_portable_shader_source(value: f32) -> bool {
    // Positive IEEE 754 bit patterns sort by magnitude. Both zeros are valid,
    // subnormals fall below the range and infinities and NaNs sort above it.
    let magnitude = value.abs().to_bits();
    magnitude == 0
        || (f32::MIN_POSITIVE.to_bits()..=MAX_PORTABLE_SHADER_VALUE.to_bits()).contains(&magnitude)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn portable_magnitude_matches_float_bounds_at_every_exponent() {
        for exponent in 0..=255 {
            for mantissa in [0, 1, 0x3f_ffff, 0x40_0000, 0x7f_ffff] {
                for sign in [0, 1_u32 << 31] {
                    let value = f32::from_bits(sign | (exponent << 23) | mantissa);
                    let valid = value.is_finite()
                        && value.abs() <= MAX_PORTABLE_SHADER_VALUE
                        && (value == 0.0 || value.abs() >= f32::MIN_POSITIVE);
                    assert_eq!(is_portable_shader_source(value), valid, "{value:?}");
                }
            }
        }
    }
}
