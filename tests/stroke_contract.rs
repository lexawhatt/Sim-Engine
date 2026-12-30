//! World and logical width strokes with endpoint markers and projected guides.
#![cfg(feature = "wgpu")]

use std::error::Error;

use sim_engine::{
    Camera2d, Color, LogicalPixels, LogicalScreenPosition, LogicalScreenVector, LogicalViewport,
    Scene, ScreenScene, ShapeStyle, StrokeCap2d, StrokeMarker2d, StrokeMarkerAnchor2d,
    StrokeStyle2d, Vec2, WorldLength,
};

#[test]
fn exact_vector_page_accepts_both_widths_reversed_and_short_segments() {
    assert_eq!(build_exact_vector_scene().unwrap().command_count(), 5);
    for (width, height) in [(640.0, 480.0), (1280.0, 760.0)] {
        let mut scene = build_guide_scene(width, height).unwrap();
        let camera = Camera2d::new(Vec2::ZERO, 6000.0).unwrap();
        add_exact_vector_guides(
            &mut scene,
            camera,
            LogicalViewport::new(width, height).unwrap(),
        )
        .unwrap();
        assert_eq!(scene.command_count(), 1 + EXACT_VECTORS.len() * 4);
    }
}

fn build_guide_scene(width: f32, height: f32) -> Result<ScreenScene, Box<dyn Error>> {
    let mut scene = ScreenScene::new(Color::rgb8(8, 11, 17))?;
    scene.try_rect(
        p(28.0, 28.0),
        LogicalScreenVector::new((width - 56.0).max(1.0), (height - 56.0).max(1.0)),
        px(18.0),
        ShapeStyle::fill_stroke(Color::rgb8(15, 21, 31), 1.0, Color::rgb8(52, 67, 84)),
    )?;
    Ok(scene)
}

const fn p(x: f32, y: f32) -> LogicalScreenPosition {
    LogicalScreenPosition::new(x, y)
}

const EXACT_VECTORS: [(Vec2, Vec2); 5] = [
    (Vec2::new(-0.020, 0.020), Vec2::new(0.020, 0.020)),
    (Vec2::new(0.020, 0.010), Vec2::new(-0.020, 0.010)),
    (Vec2::new(-0.020, 0.001), Vec2::new(0.020, -0.009)),
    (Vec2::new(-0.010, -0.020), Vec2::new(-0.0096, -0.020)),
    (Vec2::new(0.0104, -0.020), Vec2::new(0.010, -0.020)),
];

fn build_exact_vector_scene() -> Result<Scene, Box<dyn Error>> {
    let mut scene = Scene::new(Color::BLACK)?;
    let marker =
        StrokeMarker2d::arrow(px(30.0), px(20.0)).with_anchor(StrokeMarkerAnchor2d::TipAtEndpoint);
    for (index, (start, end)) in EXACT_VECTORS.into_iter().enumerate() {
        let style = if matches!(index, 1 | 4) {
            StrokeStyle2d::world(
                WorldLength::new(0.0012)?,
                Color::rgb8(255, 176, 70).with_alpha(0.5),
            )
        } else {
            StrokeStyle2d::logical(px(12.0), Color::rgb8(65, 196, 255).with_alpha(0.5))
        };
        scene.try_styled_line(
            start,
            end,
            style.with_start_marker(marker).with_end_marker(marker),
        )?;
    }
    Ok(scene)
}

fn add_exact_vector_guides(
    scene: &mut ScreenScene,
    camera: Camera2d,
    viewport: LogicalViewport,
) -> Result<(), Box<dyn Error>> {
    let guide = StrokeStyle2d::logical(px(1.0), Color::rgb8(180, 190, 210).with_alpha(0.5))
        .with_cap(StrokeCap2d::Butt);
    for (start, end) in EXACT_VECTORS {
        for world in [start, end] {
            let point = camera.world_to_screen(world, viewport)?.to_vec2();
            scene.try_styled_line(
                p(point.x() - 9.0, point.y()),
                p(point.x() + 9.0, point.y()),
                guide,
            )?;
            scene.try_styled_line(
                p(point.x(), point.y() - 9.0),
                p(point.x(), point.y() + 9.0),
                guide,
            )?;
        }
    }
    Ok(())
}

fn px(value: f32) -> LogicalPixels {
    LogicalPixels::new(value).expect("fixture uses positive finite logical pixels")
}
