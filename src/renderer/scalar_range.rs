//! Exact source bounds used to prove the arithmetic of heatmap normalization.

use super::{
    MAX_PORTABLE_SHADER_VALUE, ScalarField, ScalarFieldTextureError, is_portable_shader_source,
    validate_scalar_field_texture_region,
};

// The same cell may contribute to both counts on a uniform field. Track both
// independently so replacing one of many background cells stays local.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct ScalarRange {
    minimum: f32,
    maximum: f32,
    minimum_count: usize,
    maximum_count: usize,
}

impl ScalarRange {
    pub(super) fn for_field(field: &ScalarField) -> Result<Self, ScalarFieldTextureError> {
        if field
            .values()
            .iter()
            .any(|&value| !is_portable_shader_source(value))
        {
            return Err(ScalarFieldTextureError::NonPortableValue);
        }
        Self::scan(field.values()).checked_extent()
    }

    pub(super) fn bounds(self) -> (f64, f64) {
        (f64::from(self.minimum), f64::from(self.maximum))
    }

    fn checked_extent(self) -> Result<Self, ScalarFieldTextureError> {
        let (minimum, maximum) = self.bounds();
        let extent = maximum - minimum;
        if !extent.is_finite() || extent > f64::from(MAX_PORTABLE_SHADER_VALUE) {
            return Err(ScalarFieldTextureError::NonPortableValue);
        }
        Ok(self)
    }

    fn scan(values: &[f32]) -> Self {
        let mut range = Self {
            minimum: f32::INFINITY,
            maximum: f32::NEG_INFINITY,
            minimum_count: 0,
            maximum_count: 0,
        };
        range.include(values);
        range
    }

    fn include(&mut self, values: &[f32]) {
        for &value in values {
            if value < self.minimum {
                self.minimum = value;
                self.minimum_count = 1;
            } else if value == self.minimum {
                self.minimum_count += 1;
            }
            if value > self.maximum {
                self.maximum = value;
                self.maximum_count = 1;
            } else if value == self.maximum {
                self.maximum_count += 1;
            }
        }
    }

    // The validated rectangle is nonempty, and each replaced cell belongs to
    // the exact field summarized by self. Apply the delta to a copy so rejected
    // arithmetic never invalidates the previous normalization proof.
    fn local_update(
        mut self,
        field: &ScalarField,
        x: usize,
        y: usize,
        width: usize,
        values: &[f32],
    ) -> Option<Self> {
        if values.len() == field.values().len() {
            return Some(Self::scan(values));
        }
        for row in y..y + values.len() / width {
            let start = row * field.width() + x;
            for &value in &field.values()[start..start + width] {
                self.minimum_count -= usize::from(value == self.minimum);
                self.maximum_count -= usize::from(value == self.maximum);
            }
        }
        self.include(values);
        (self.minimum_count != 0 && self.maximum_count != 0).then_some(self)
    }

    pub(super) fn after_region(
        self,
        field: &ScalarField,
        x: usize,
        y: usize,
        width: usize,
        height: usize,
        values: &[f32],
    ) -> Result<Self, ScalarFieldTextureError> {
        if values.iter().any(|value| !value.is_finite()) {
            return Err(ScalarFieldTextureError::NonFiniteUpdateValue);
        }
        if values
            .iter()
            .any(|&value| !is_portable_shader_source(value))
        {
            return Err(ScalarFieldTextureError::NonPortableValue);
        }
        validate_scalar_field_texture_region(
            field.width(),
            field.height(),
            x,
            y,
            width,
            height,
            values.len(),
        )?;
        if let Some(next) = self.local_update(field, x, y, width, values) {
            return next.checked_extent();
        }

        // The last copy of an extremum disappeared. Scan the replacement and
        // the disjoint untouched slices without materializing an updated grid.
        let mut next = Self::scan(values);
        let mut cursor = 0;
        for row in y..y + height {
            let start = row * field.width() + x;
            next.include(&field.values()[cursor..start]);
            cursor = start + width;
        }
        next.include(&field.values()[cursor..]);
        next.checked_extent()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_matches_full_scan(range: ScalarRange, field: &ScalarField) {
        let (minimum, maximum) = field.value_range();
        let count = |bound| {
            field
                .values()
                .iter()
                .filter(|&&value| value == bound)
                .count()
        };
        assert_eq!((range.minimum, range.maximum), (minimum, maximum));
        assert_eq!(range.minimum_count, count(minimum));
        assert_eq!(range.maximum_count, count(maximum));
    }

    #[test]
    fn disappearing_extrema_rescan_untouched_rows_and_columns() {
        let mut field = ScalarField::filled(5, 4, -0.0).unwrap();
        field.set(2, 1, -10.0).unwrap();
        field.set(1, 2, 10.0).unwrap();
        field.set(0, 2, -3.0).unwrap();
        field.set(3, 3, 4.0).unwrap();
        let mut range = ScalarRange::for_field(&field).unwrap();
        let patch = [0.0; 6];
        assert!(range.local_update(&field, 1, 1, 3, &patch).is_none());
        range = range.after_region(&field, 1, 1, 3, 2, &patch).unwrap();
        field.replace_region(1, 1, 3, 2, &patch).unwrap();
        assert_matches_full_scan(range, &field);

        // Reintroducing the only maximum, or extending it, needs no rescan.
        for value in [4.0, 5.0] {
            assert!(range.local_update(&field, 3, 3, 1, &[value]).is_some());
            range = range.after_region(&field, 3, 3, 1, 1, &[value]).unwrap();
            field.set(3, 3, value).unwrap();
            assert_matches_full_scan(range, &field);
        }
    }

    #[test]
    fn invalid_replacement_preserves_the_previous_proof() {
        let limit = MAX_PORTABLE_SHADER_VALUE;
        let field = ScalarField::new(2, 1, vec![-limit, 0.0]).unwrap();
        let range = ScalarRange::for_field(&field).unwrap();
        for (value, error) in [
            (limit, ScalarFieldTextureError::NonPortableValue),
            (f32::from_bits(1), ScalarFieldTextureError::NonPortableValue),
            (f32::NAN, ScalarFieldTextureError::NonFiniteUpdateValue),
        ] {
            assert_eq!(range.after_region(&field, 1, 0, 1, 1, &[value]), Err(error));
        }
        assert_eq!(
            range.after_region(&field, usize::MAX, 0, 1, 1, &[0.0]),
            Err(ScalarFieldTextureError::UpdateRegionOutOfBounds),
        );
        assert_matches_full_scan(range, &field);
        let next = range.after_region(&field, 0, 0, 1, 1, &[limit]).unwrap();
        assert_eq!(next.bounds(), (0.0, f64::from(limit)));
    }

    #[test]
    fn overlapping_rectangles_match_an_independent_full_scan() {
        let mut field = ScalarField::filled(23, 13, 0.0).unwrap();
        let mut range = ScalarRange::for_field(&field).unwrap();
        let mut seed = 31_u32;
        let mut index = |limit| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as usize % limit
        };
        for step in 0..1000 {
            let x = index(field.width());
            let y = index(field.height());
            let width = index(field.width() - x) + 1;
            let height = index(field.height() - y) + 1;
            let values: Vec<f32> = (0..width * height)
                .map(|_| {
                    if step % 7 == 0 {
                        0.0
                    } else {
                        index(512) as f32 - 256.0
                    }
                })
                .collect();
            range = range
                .after_region(&field, x, y, width, height, &values)
                .unwrap();
            field.replace_region(x, y, width, height, &values).unwrap();
            assert_matches_full_scan(range, &field);
        }
        let replacement = vec![9.0; field.values().len()];
        range = range
            .after_region(&field, 0, 0, 23, 13, &replacement)
            .unwrap();
        field.replace_values(replacement).unwrap();
        assert_matches_full_scan(range, &field);
    }

    #[test]
    fn repeated_background_writes_avoid_full_grid_scans() {
        // Count full-grid fallback decisions, independent of machine speed.
        for sparse in [true, false] {
            for side in [1, 8] {
                let initial = (0..512 * 512)
                    .map(|index| if sparse { 0.0 } else { (index % 251) as f32 })
                    .collect();
                let mut field = ScalarField::new(512, 512, initial).unwrap();
                let mut range = ScalarRange::for_field(&field).unwrap();
                let mut previous_scans = 0;
                let mut current_scans = 0;
                let values = vec![1.0; side * side];
                let mut state = 49_u32;
                for _ in 0..512 {
                    state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                    let x = (state as usize & 0xffff) % (513 - side);
                    let y = (state >> 16) as usize % (513 - side);
                    // Former policy: rescan if even one overwritten cell was an extremum.
                    previous_scans += usize::from((y..y + side).any(|row| {
                        (x..x + side).any(|column| {
                            let value = field.value_at(column, row).unwrap();
                            value == range.minimum || value == range.maximum
                        })
                    }));
                    current_scans +=
                        usize::from(range.local_update(&field, x, y, side, &values).is_none());
                    range = range
                        .after_region(&field, x, y, side, side, &values)
                        .unwrap();
                    field.replace_region(x, y, side, side, &values).unwrap();
                }
                assert_matches_full_scan(range, &field);
                assert_eq!(current_scans, 0);
                if sparse {
                    assert_eq!(previous_scans, 512);
                }
                eprintln!(
                    "512x512 sparse={sparse} patch={side}x{side} updates=512 old_rescans={previous_scans} rescans={current_scans}"
                );
            }
        }
    }
}
