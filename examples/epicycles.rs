//! Combine two rotating arms to trace a family of closed curves.
//! Press N to change the number of lobes. Space pauses and R resets.
mod showcase;

use showcase::{Example, Result, finish};
use sim_engine::{
    Camera2d, Color, FrameBudget, FramePassOptions, LogicalPixels, PreparedScene, RenderStatus,
    RenderTarget2d, Scene, ShapeStyle, StrokeMarker2d, StrokeMarkerAnchor2d, StrokeStyle2d, Vec2,
    WgpuRenderer,
};
use std::f32::consts::TAU;
use winit::keyboard::KeyCode;

struct Compass {
    lobes: u8,
    dial: Option<PreparedScene>,
}

fn polar(angle: f32, length: f32) -> Vec2 {
    Vec2::new(angle.cos(), angle.sin()) * length
}

impl Compass {
    // For each revolution of the first arm, the second goes around in reverse.
    fn pen(&self, angle: f32, offset: f32) -> Vec2 {
        polar(angle, 176.)
            + polar(
                (1. - self.lobes as f32) * angle + offset * 0.68,
                53. + 61. * offset,
            )
    }

    fn trace(&self) -> Result<Scene> {
        let mut scene = Scene::new(Color::rgb8(19, 14, 44))?;
        let ink = Color::rgb8(255, 227, 170);
        let guide = Color::rgb8(92, 82, 137);
        for tick in 0..120 {
            let angle = TAU * tick as f32 / 120.;
            let (length, color) = if tick % 10 == 0 {
                (13., ink)
            } else {
                (5., guide)
            };
            scene.try_line(polar(angle, 310.), polar(angle, 310. + length), 1.5, color)?;
        }

        // Draw the inner ribbons first. Vary both the radius and relative phase.
        for index in 0..26 {
            let offset = index as f32 / 25.;
            let color = Color::rgb8(
                85 + (165. * offset) as u8,
                217 - (128. * offset) as u8,
                245 - (68. * offset) as u8,
            );
            let path = (0..=720)
                .map(|sample| self.pen(TAU * sample as f32 / 720., offset))
                .collect();
            scene.try_polyline(path, 1.4, color)?;
        }

        Ok(scene)
    }

    fn arms(&self, seconds: f32) -> Result<Scene> {
        let mut scene = Scene::new(Color::rgb8(19, 14, 44))?;
        let phase = (seconds * 0.32).rem_euclid(TAU);
        let ink = Color::rgb8(255, 227, 170);
        let elbow = polar(phase, 176.);
        let tip = self.pen(phase, 1.);
        let marker = StrokeMarker2d::arrow(LogicalPixels::new(22.)?, LogicalPixels::new(12.)?)
            .with_anchor(StrokeMarkerAnchor2d::TipAtEndpoint);
        let arm = StrokeStyle2d::new(1.8, ink).with_end_marker(marker);
        scene.try_styled_line(Vec2::ZERO, elbow, arm)?;
        scene.try_styled_line(elbow, tip, arm)?;
        for point in [Vec2::ZERO, elbow, tip] {
            scene.try_circle(point, 8., ShapeStyle::filled(scene.background()))?;
            scene.try_circle(point, 5., ShapeStyle::filled(ink))?;
        }
        scene.try_circle(tip, 14., ShapeStyle::stroked(2., ink))?;
        Ok(scene)
    }
}

impl Example for Compass {
    fn new(_: &mut WgpuRenderer) -> Result<Self> {
        Ok(Self {
            lobes: 7,
            dial: None,
        })
    }

    fn key(&mut self, key: KeyCode) {
        if key == KeyCode::KeyN {
            self.dial = None;
            self.lobes = match self.lobes {
                7 => 10,
                10 => 5,
                _ => 7,
            };
        }
    }

    fn draw(
        &mut self,
        renderer: &mut WgpuRenderer,
        seconds: f32,
        output: Option<&RenderTarget2d>,
    ) -> Result<RenderStatus> {
        let scene = self.arms(seconds)?;
        // Prepare the 26 static paths once per pattern. Only the arms move.
        let dial = match &self.dial {
            Some(dial) => dial,
            None => self.dial.insert(renderer.prepare_scene(&self.trace()?)?),
        };
        let (w, h) = renderer.logical_size();
        let camera = Camera2d::new(Vec2::ZERO, w.min(h) / 720.)?;
        let mut frame = renderer.begin_frame(scene.background(), FrameBudget::default())?;
        frame.draw_prepared_scene(dial, camera, FramePassOptions::new(0))?;
        frame.draw_scene(&scene, camera, FramePassOptions::new(1))?;
        finish(frame, output)
    }
}

fn main() -> Result<()> {
    showcase::run::<Compass>("Epicycles")
}
