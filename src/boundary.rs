//! CPU validation for mapped screen boundaries, independent of texture storage.
use crate::{LogicalScreenPosition, portable::is_portable_shader_source};

/// A borrowed, strictly convex viewport-local boundary in logical pixels.
///
/// Validate before allocating a target or deciding whether to skip a view.
/// The slice stays immutable for the lifetime of this value. Either winding
/// is valid. The final edge back to the first vertex is implicit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConvexBoundary2d<'a>(&'a [LogicalScreenPosition]);

impl<'a> ConvexBoundary2d<'a> {
    /// Maximum number of vertices accepted by the mapped triangle fan.
    pub const MAX_VERTICES: usize = 32;

    /// Validates the ordered perimeter without allocating, in quadratic time.
    /// Rejects repeated, collinear, crossing or concave boundaries.
    pub fn new(points: &'a [LogicalScreenPosition]) -> Result<Self, BoundaryError> {
        validate(points.len(), |i| {
            let p = points[i].to_vec2();
            [p.x, p.y]
        })?;
        Ok(Self(points))
    }

    /// Returns the original positions in drawing order, without a closing copy.
    pub fn positions(self) -> &'a [LogicalScreenPosition] {
        self.0
    }
}

/// Reason an ordered screen boundary cannot be used as a convex fan.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoundaryError {
    /// Fewer than three or more than 32 positions.
    VertexCount,
    /// A coordinate is nonfinite, subnormal or outside the shader envelope.
    InvalidCoordinate,
    /// The perimeter does not describe a simple strictly convex polygon.
    NotStrictlyConvex,
}
impl std::fmt::Display for BoundaryError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::VertexCount => "expected 3 to 32 boundary vertices",
            Self::InvalidCoordinate => "nonportable boundary coordinate",
            Self::NotStrictlyConvex => "expected a simple strictly convex perimeter",
        })
    }
}
impl std::error::Error for BoundaryError {}

pub(crate) fn validate(
    count: usize,
    point: impl Fn(usize) -> [f32; 2],
) -> Result<(), BoundaryError> {
    if !(3..=ConvexBoundary2d::MAX_VERTICES).contains(&count) {
        return Err(BoundaryError::VertexCount);
    }
    if (0..count).any(|i| !point(i).into_iter().all(is_portable_shader_source)) {
        return Err(BoundaryError::InvalidCoordinate);
    }
    // Local turns alone would admit some self-intersecting stars.
    let mut orientation = 0.0;
    for i in 0..count {
        let next = (i + 1) % count;
        let a = point(i);
        let delta = |j| {
            let p = point(j);
            [
                f64::from(p[0]) - f64::from(a[0]),
                f64::from(p[1]) - f64::from(a[1]),
            ]
        };
        let b = delta(next);
        for j in 0..count {
            if j == i || j == next {
                continue;
            }
            let c = delta(j);
            let cross = b[0] * c[1] - b[1] * c[0];
            if cross == 0.0 || orientation * cross < 0.0 {
                return Err(BoundaryError::NotStrictlyConvex);
            }
            orientation = cross.signum();
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_order_before_allocating_a_view() {
        let [a, b, c, d] =
            [(0., 0.), (3., 0.), (3., 2.), (0., 2.)].map(|(x, y)| LogicalScreenPosition::new(x, y));
        for points in [[a, b, c, d], [d, c, b, a]] {
            assert_eq!(ConvexBoundary2d::new(&points).unwrap().positions(), points);
        }
        for points in [
            [a, b, d, c],
            [a, b, b, c],
            [a, b, c, LogicalScreenPosition::new(2., 1.)],
        ] {
            assert_eq!(
                ConvexBoundary2d::new(&points),
                Err(BoundaryError::NotStrictlyConvex)
            );
        }
        assert_eq!(
            ConvexBoundary2d::new(&[a, b]),
            Err(BoundaryError::VertexCount)
        );
        assert_eq!(
            ConvexBoundary2d::new(&[a, b, LogicalScreenPosition::new(f32::INFINITY, 1.)]),
            Err(BoundaryError::InvalidCoordinate)
        );
    }
}
