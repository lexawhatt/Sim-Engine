use super::*;
use crate::LogicalViewport;

#[test]
fn opposite_corner_reuse_preserves_all_four_offsets_and_the_conversion_bound() {
    // Independent four-corner construction, including reversed and axis-aligned
    // segments and subpixel offsets near a large anchor.
    for (x, y) in [(0.0, 0.0), (17.375, -31.625), (32768.0, 65536.0)] {
        for (dx, dy) in [
            (257.0 / 256.0, 0.0),
            (0.0, -1.0),
            (-7.875, 3.0),
            (8.25, 9.0),
        ] {
            let from = LogicalScreenPosition::new(x, y);
            let to = LogicalScreenPosition::new(x + dx, y + dy);
            let width = LogicalPixels::new(1.25).unwrap();
            let primitive = ScreenPrimitive2d::round_line(from, to, width, Color::WHITE).unwrap();
            let center = [
                f64::from(x) + f64::from(dx) * 0.5,
                f64::from(y) + f64::from(dy) * 0.5,
            ];
            let [dx, dy] = [dx, dy].map(f64::from);
            let length = (dx * dx + dy * dy).sqrt();
            let radius = f64::from(width.get()) * 0.5;
            let half_extent = length * 0.5 + radius;
            let along = [dx / length * half_extent, dy / length * half_extent];
            let across = [-dy / length * radius, dx / length * radius];
            let mut error = 0.0_f64;
            let signs = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
            for (sign, corner) in signs.into_iter().zip(primitive.gpu.corners) {
                for axis in 0..2 {
                    let value = sign[0] * along[axis] + sign[1] * across[axis];
                    let stored = value as f32;
                    let expected = if axis == 0 { stored } else { -stored };
                    assert_eq!(corner[axis].to_bits(), expected.to_bits());
                    error = error.max(
                        (f64::from(center[axis] as f32) - center[axis]).abs()
                            + (f64::from(stored) - value).abs(),
                    );
                }
            }
            let extent = (along[0] * along[0] + along[1] * along[1]).sqrt()
                + (across[0] * across[0] + across[1] * across[1]).sqrt();
            let expected = 2.0 * error
                + 64.0 * f64::from(f32::EPSILON) * (extent + 1.0)
                + 64.0 * f64::EPSILON * (center[0].abs() + center[1].abs() + extent + 1.0);
            assert_eq!(primitive.source_error.to_bits(), expected.to_bits());
        }
    }
}

#[test]
fn fused_snapshot_preserves_independent_quality_summary_counts_and_instance_bytes() {
    let mut primitives = Vec::new();
    let mut counts = crate::PrimitiveCommandCounts::default();
    for index in 0..256 {
        let x = index as f32 * 2.125 - 100.0;
        primitives.push(
            ScreenPrimitive2d::circle(
                LogicalScreenPosition::new(x, 100.25),
                LogicalPixels::new(4.0).unwrap(),
                Color::WHITE,
            )
            .unwrap(),
        );
        primitives.push(
            ScreenPrimitive2d::round_line(
                LogicalScreenPosition::new(x, 20.0),
                LogicalScreenPosition::new(x + 17.0, 24.25),
                LogicalPixels::new(1.25).unwrap(),
                Color::WHITE,
            )
            .unwrap(),
        );
        primitives.push(
            ScreenPrimitive2d::rect(
                LogicalScreenPosition::new(x, 200.0),
                LogicalScreenVector::new(6.25, 3.75),
                Color::WHITE,
            )
            .unwrap(),
        );
        counts.increment(crate::ScenePrimitive::Circle);
        counts.increment(crate::ScenePrimitive::Line);
        counts.increment(crate::ScenePrimitive::Rect);
    }
    primitives.push(
        ScreenPrimitive2d::circle(
            LogicalScreenPosition::new(-1800.0, 60.0),
            LogicalPixels::new(1810.5).unwrap(),
            Color::WHITE,
        )
        .unwrap(),
    );
    primitives.push(
        ScreenPrimitive2d::round_line(
            LogicalScreenPosition::new(-2000.0, 40.0),
            LogicalScreenPosition::new(110.25, 40.75),
            LogicalPixels::new(1.25).unwrap(),
            Color::WHITE,
        )
        .unwrap(),
    );
    primitives.push(
        ScreenPrimitive2d::rect(
            LogicalScreenPosition::new(100.125, 100.25),
            LogicalScreenVector::new(16_384.0, 300.0),
            Color::WHITE,
        )
        .unwrap(),
    );
    counts.increment(crate::ScenePrimitive::Circle);
    counts.increment(crate::ScenePrimitive::Line);
    counts.increment(crate::ScenePrimitive::Rect);
    let expected_instances: Vec<_> = primitives.iter().map(|primitive| primitive.gpu).collect();
    let expected_quality = quality::Quality::new(&primitives);
    let mut instances = Vec::with_capacity(primitives.len());
    let (metadata, allocations) =
        crate::test_allocations::count(|| resources::fill_instances(&mut instances, &primitives));
    assert_eq!(allocations, 0);
    assert_eq!(metadata.counts, counts);
    assert_eq!(metadata.quality, expected_quality);
    assert_eq!(
        bytemuck::cast_slice::<_, u8>(&instances),
        bytemuck::cast_slice::<_, u8>(&expected_instances)
    );
    let viewport = LogicalViewport::new(1280.0, 800.0).unwrap();
    let uniform = CameraUniform::new(
        super::super::super::screen_camera(viewport).unwrap(),
        viewport,
    )
    .unwrap();
    assert_eq!(
        validation::instances_are_safe_accelerated(&instances, metadata.certificate, uniform),
        validation::instances_are_safe(&instances, uniform)
    );
    assert!(validation::instances_are_safe(&instances, uniform));
}
