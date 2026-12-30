mod sampling;
pub(in crate::renderer::image) use sampling::verify_sampling;

use super::*;
use crate::LogicalScreenPosition;

#[test]
fn rotated_off_center_pivot_and_reflections_are_independent() {
    let s = WorldSprite2d::new(
        ImageTexelRect::new(4, 0, 4, 2).unwrap(),
        Vec2::new(10., 20.),
        Vec2::new(8., 4.),
        Vec2::new(0.25, 0.5),
        std::f32::consts::FRAC_PI_2,
    )
    .unwrap();
    let flipped = s.with_flips(true, true);
    for ((point, original), expected) in
        flipped
            .corners
            .iter()
            .zip(s.corners)
            .zip([[8., 18.], [8., 26.], [12., 26.], [12., 18.]])
    {
        assert_eq!(&point[..2], &original[..2]);
        for k in 0..2 {
            assert!((point[k] + [s.position.x, s.position.y][k] - expected[k]).abs() < 1e-5);
            assert_eq!(point[k + 2], 1. - original[k + 2]);
        }
    }
    assert_eq!(flipped.with_flips(false, false), s);
    assert_eq!(s.instance().region, [4., 0., 4., 2.]);
    assert_eq!(&s.instance().corners[0][2..], &[10.0, 20.0]);
}

#[test]
fn nonportable_or_collapsed_quads_fail_before_upload() {
    let rect = ImageTexelRect::new(0, 0, 1, 1).unwrap();
    for (at, size, pivot, angle) in [
        (Vec2::ZERO, Vec2::new(-1., 2.), Vec2::ZERO, 0.),
        (Vec2::splat(f32::MAX), Vec2::ONE, Vec2::ZERO, 0.),
        (
            Vec2::ZERO,
            Vec2::new(f32::MIN_POSITIVE, 1.),
            Vec2::splat(0.5),
            0.,
        ),
        (Vec2::ZERO, Vec2::ONE, Vec2::new(0., 1.1), 0.),
        (Vec2::ZERO, Vec2::ONE, Vec2::ZERO, f32::NAN),
    ] {
        assert_eq!(
            WorldSprite2d::new(rect, at, size, pivot, angle),
            Err(ImageError::InvalidSprite)
        );
    }
}

#[test]
fn convexity_requires_simple_boundary_and_preserves_uv_pairs() {
    let make =
        |x, y, u, v| ImageVertex2d::new(LogicalScreenPosition::new(x, y), Vec2::new(u, v)).unwrap();
    let a = make(-4., 0., 0., 0.);
    let b = make(5., -2., 1., 0.);
    let c = make(8., 6., 1., 1.);
    let d = make(0., 8., 0., 1.);
    let e = make(2., 3., 0.5, 0.5);
    for bad in [
        [a, b, d, c],
        [a, b, b, d],
        [a, b, e, d],
        [a, b, c, make(2., 3., 0., 0.)],
    ] {
        assert!(fan(&bad, Color::WHITE).is_err());
    }
    let polygon = [a, b, c, d];
    let triangles: Vec<_> = fan(&polygon, Color::WHITE).unwrap().collect();
    assert_eq!(triangles.len(), 2);
    assert_eq!(&triangles[1].corners[..3], &[a.0, c.0, d.0]);
    assert!(fan(&[d, c, b, a], Color::WHITE).is_ok());
    let star = [
        make(0., -5., 0., 0.),
        make(3., 4., 0., 0.),
        make(-5., -2., 0., 0.),
        make(5., -2., 0., 0.),
        make(-3., 4., 0., 0.),
    ];
    assert!(fan(&star, Color::WHITE).is_err());
    assert!(
        ImageVertex2d::new(LogicalScreenPosition::new(0., 0.), Vec2::new(f32::NAN, 0.)).is_err()
    );
}

#[test]
fn camera_relative_offsets_survive_translations_larger_than_a_texel() {
    let make = |position| {
        WorldSprite2d::new(
            ImageTexelRect::new(0, 0, 1, 1).unwrap(),
            position,
            Vec2::new(42.5, 16.),
            Vec2::splat(0.5),
            0.,
        )
        .unwrap()
    };
    let original = make(Vec2::ZERO);
    for anchor in [Vec2::new(16777216., 0.), Vec2::splat(1e30)] {
        let shifted = make(anchor);
        assert_eq!(original.corners, shifted.corners);
        assert_eq!(&shifted.instance().corners[0][2..], &[anchor.x, anchor.y]);
        assert_eq!(&shifted.instance().corners[0][..2], &[-21.25, 8.0]);
    }
}

#[test]
fn uploads_bound_only_changed_slots_including_resizes() {
    let instance = |x| {
        WorldSprite2d::new(
            ImageTexelRect::new(x, 0, 1, 1).unwrap(),
            Vec2::ZERO,
            Vec2::ONE,
            Vec2::ZERO,
            0.,
        )
        .unwrap()
        .instance()
    };
    let [a, b, c, d] = [0, 1, 2, 3].map(instance);
    let mut values = Vec::with_capacity(4);
    let ptr = values.as_ptr();
    for (new, expected) in [
        (&[a, b, c, d][..], 0..4),
        (&[a, b, c, d], 0..0),
        (&[a, c, c, d], 1..2),
        (&[b, c, a, d], 0..3),
        (&[b, c, a], 0..0),
        (&[b, c, a, d], 3..4),
        (&[b, a], 1..2),
        (&[], 0..0),
    ] {
        assert_eq!(update_instances(&mut values, new.iter().copied()), expected);
        assert_eq!(values, new);
        assert_eq!(values.as_ptr(), ptr);
    }
}
