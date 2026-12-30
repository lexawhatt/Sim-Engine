use sim_engine::{
    Color, Fill, LinearGradient, LogicalScreenPosition, LogicalScreenVector, Rect, Scene,
    ScreenClipRect, ShapeStyle, Vec2,
};

use super::{UiLayout, WAVE_COLORS};

const EDGE_CASE_ZOOM: f32 = 10_000.0;

pub(super) fn build_menu_scene(layout: UiLayout) -> Scene {
    let background = Color::rgb8(12, 15, 19);
    let mut scene = Scene::new(background).expect("menu background is finite");

    for (index, (_, button)) in layout.menu_buttons().into_iter().enumerate() {
        let button_color = WAVE_COLORS[index];
        scene.rect(
            layout.screen_rect_to_world(button),
            12.0,
            ShapeStyle::fill_stroke(button_color.with_alpha(0.15), 2.0, button_color),
        );
        draw_pixel_text(
            &mut scene,
            layout,
            &(index + 1).to_string(),
            button.min() + Vec2::new(12.0, 10.0),
            2.5,
            button_color,
        );
    }

    scene
}

pub(super) fn build_fluid_scene(layout: UiLayout, animation_time: f32) -> Scene {
    let background = Color::rgb8(8, 18, 26);
    let water = Color::rgb8(28, 166, 201);
    let foam = Color::rgb8(154, 238, 244);
    let mut scene = Scene::new(background).expect("fluid background is finite");
    draw_pixel_text(
        &mut scene,
        layout,
        "FLUID SIMULATION",
        Vec2::new(42.0, 28.0),
        3.0,
        water,
    );

    let tank = Rect::new(
        Vec2::new(42.0, 78.0),
        Vec2::new(
            layout.surface_size.x() - 42.0,
            layout.surface_size.y() - 42.0,
        ),
    );
    let tank_world = layout.screen_rect_to_world(tank);
    scene.rect(
        tank_world,
        18.0,
        ShapeStyle::filled_with(Fill::LinearGradient(LinearGradient::new(
            Vec2::new(tank_world.min().x(), tank_world.max().y()),
            Vec2::new(tank_world.max().x(), tank_world.min().y()),
            Color::rgb8(9, 37, 53),
            Color::rgb8(7, 24, 38),
        ))),
    );
    scene.rect(
        tank_world,
        18.0,
        ShapeStyle::stroked(2.0, water.with_alpha(0.55)),
    );

    let obstacle_center = Vec2::new(tank.center().x(), tank.center().y() + 12.0);
    let obstacle_radius = tank.height().min(tank.width()) * 0.115;
    scene.circle(
        layout.screen_to_world(obstacle_center),
        obstacle_radius,
        ShapeStyle::fill_stroke(Color::rgb8(18, 45, 58), 2.0, foam.with_alpha(0.7)),
    );

    for row in 0..5 {
        let row_amount = (row as f32 + 0.5) / 5.0;
        let base_y = tank.min().y() + tank.height() * row_amount;
        let mut points = Vec::with_capacity(36);
        for sample in 0..36 {
            let amount = sample as f32 / 35.0;
            let x = tank.min().x() + tank.width() * amount;
            let obstacle_dx = (x - obstacle_center.x()) / obstacle_radius;
            let obstacle_dy = (base_y - obstacle_center.y()) / obstacle_radius;
            let influence = (1.0 - obstacle_dx.abs()).max(0.0) * (1.0 - obstacle_dy.abs()).max(0.0);
            let deflection = obstacle_dy.signum() * influence * obstacle_radius * 0.72;
            let ripple = (amount * 14.0 + row as f32 * 0.61 - animation_time * 1.8).sin()
                * (3.0 + row_amount * 4.0);
            points.push(layout.screen_to_world(Vec2::new(x, base_y + deflection + ripple)));
        }
        scene.polyline(
            points,
            if row % 3 == 0 { 2.4 } else { 1.4 },
            water.with_alpha(0.32 + row_amount * 0.46),
        );
    }

    for index in 0..36 {
        let seed = index as f32 * 0.618_034;
        let x_amount = (seed + animation_time * (0.035 + (index % 7) as f32 * 0.004)).fract();
        let y_amount = (index as f32 * 0.371).fract();
        let point = Vec2::new(
            tank.min().x() + 18.0 + x_amount * (tank.width() - 36.0),
            tank.min().y()
                + 18.0
                + y_amount * (tank.height() - 36.0)
                + (animation_time + seed * 9.0).sin() * 5.0,
        );
        let size = 3.6 + (index % 4) as f32 * 1.1;
        scene.rect(
            layout.screen_rect_to_world(Rect::from_center_size(point, Vec2::splat(size))),
            0.0,
            ShapeStyle::filled(foam.with_alpha(0.35 + (index % 5) as f32 * 0.1)),
        );
    }

    scene
}

pub(super) fn build_gas_scene(layout: UiLayout, animation_time: f32) -> Scene {
    let background = Color::rgb8(22, 12, 18);
    let hot = Color::rgb8(255, 101, 66);
    let cold = Color::rgb8(86, 195, 255);
    let mut scene = Scene::new(background).expect("gas background is finite");

    let chamber = Rect::new(
        Vec2::new(42.0, 78.0),
        Vec2::new(
            layout.surface_size.x() - 42.0,
            layout.surface_size.y() - 42.0,
        ),
    );
    scene.rect(
        layout.screen_rect_to_world(chamber),
        16.0,
        ShapeStyle::fill_stroke(
            Color::rgb8(34, 22, 29),
            2.0,
            Color::rgba8(255, 180, 150, 95),
        ),
    );
    let clip = ScreenClipRect::from_min_size(
        LogicalScreenPosition::new(chamber.min().x(), chamber.min().y()),
        LogicalScreenVector::new(chamber.width(), chamber.height()),
    )
    .expect("gas chamber clip is valid");
    scene
        .with_screen_clip(clip, |scene| {
            for index in 0..180 {
                let seed = index as f32 + 1.0;
                let speed = 0.18 + (index % 17) as f32 * 0.013;
                let x_amount = ping_pong(seed * 0.754_877_7 + animation_time * speed);
                let y_amount = ping_pong(seed * 0.569_840_3 + animation_time * speed * 0.73);
                let position = Vec2::new(
                    chamber.min().x() + 8.0 + x_amount * (chamber.width() - 16.0),
                    chamber.min().y() + 8.0 + y_amount * (chamber.height() - 16.0),
                );
                let heat = (index % 29) as f32 / 28.0;
                let color = Color::rgba(
                    cold.red() + (hot.red() - cold.red()) * heat,
                    cold.green() + (hot.green() - cold.green()) * heat,
                    cold.blue() + (hot.blue() - cold.blue()) * heat,
                    0.48 + heat * 0.42,
                );
                let size = 3.6 + (index % 5) as f32 * 0.9;
                scene.rect(
                    layout
                        .screen_rect_to_world(Rect::from_center_size(position, Vec2::splat(size))),
                    0.0,
                    ShapeStyle::filled(color),
                );
            }
        })
        .expect("gas particles use a valid clip");

    scene
}

pub(super) fn build_edge_case_scene(layout: UiLayout) -> Scene {
    let background = Color::rgb8(13, 13, 18);
    let mut scene = Scene::new(background).expect("edge-case background is finite");
    let panel = Rect::new(
        Vec2::new(34.0, 34.0),
        Vec2::new(
            layout.surface_size.x() - 34.0,
            layout.surface_size.y() - 34.0,
        ),
    );
    let short_line_center = edge_screen_to_world(
        layout,
        Vec2::new(panel.center().x(), panel.min().y() + 126.0),
    );
    scene.line(
        short_line_center - Vec2::new(0.0025, 0.0),
        short_line_center + Vec2::new(0.0025, 0.0),
        5.0,
        Color::rgb8(87, 203, 137),
    );
    scene
}

fn ping_pong(value: f32) -> f32 {
    let wrapped = value.rem_euclid(2.0);
    if wrapped <= 1.0 {
        wrapped
    } else {
        2.0 - wrapped
    }
}

fn edge_screen_to_world(layout: UiLayout, logical: Vec2) -> Vec2 {
    layout.screen_to_world(logical) / EDGE_CASE_ZOOM
}

// The menu numbers and fluid title are built from rectangles, so their
// individual draw commands contribute to the scene density checks.
fn draw_pixel_text(
    scene: &mut Scene,
    layout: UiLayout,
    text: &str,
    origin: Vec2,
    pixel_size: f32,
    color: Color,
) {
    let mut cursor_x = origin.x();
    for character in text.chars() {
        let pattern = glyph_pattern(character);
        for (row, bits) in pattern.into_iter().enumerate() {
            for column in 0..3 {
                if bits & (1 << (2 - column)) != 0 {
                    let min = Vec2::new(
                        cursor_x + column as f32 * pixel_size,
                        origin.y() + row as f32 * pixel_size,
                    );
                    scene.rect(
                        layout.screen_rect_to_world(Rect::from_min_size(
                            min,
                            Vec2::splat(pixel_size - 0.7),
                        )),
                        0.0,
                        ShapeStyle::filled(color),
                    );
                }
            }
        }
        cursor_x += pixel_size * 4.0;
    }
}

fn glyph_pattern(character: char) -> [u8; 5] {
    match character {
        '1' => [0b010, 0b110, 0b010, 0b010, 0b111],
        '2' => [0b111, 0b001, 0b111, 0b100, 0b111],
        '3' => [0b111, 0b001, 0b111, 0b001, 0b111],
        '4' => [0b101, 0b101, 0b111, 0b001, 0b001],
        'A' => [0b010, 0b101, 0b111, 0b101, 0b101],
        'D' => [0b110, 0b101, 0b101, 0b101, 0b110],
        'F' => [0b111, 0b100, 0b110, 0b100, 0b100],
        'I' => [0b111, 0b010, 0b010, 0b010, 0b111],
        'L' => [0b100, 0b100, 0b100, 0b100, 0b111],
        'M' => [0b101, 0b111, 0b111, 0b101, 0b101],
        'N' => [0b101, 0b111, 0b111, 0b111, 0b101],
        'O' => [0b111, 0b101, 0b101, 0b101, 0b111],
        'S' => [0b111, 0b100, 0b111, 0b001, 0b111],
        'T' => [0b111, 0b010, 0b010, 0b010, 0b010],
        'U' => [0b101, 0b101, 0b101, 0b101, 0b111],
        _ => [0; 5],
    }
}
