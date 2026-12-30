//! A stylized solar corona in two layers. Press C to switch false-color maps.
mod showcase;

use showcase::{Example, Result, finish};
use sim_engine::{
    Camera2d, Color, ColorMap, ColorStop, FrameBudget, FramePassOptions, ParticleField2d,
    ParticleInstance2d, RenderStatus, RenderTarget2d, ScalarField, ScalarFieldSampling,
    ScalarFieldTexture, Vec2, WgpuRenderer,
};
use std::f32::consts::PI;
use winit::keyboard::KeyCode;

fn main() -> Result<()> {
    showcase::run::<Wind>("Solar wind")
}

struct Wind {
    size: (f32, f32),
    corona: ScalarFieldTexture,
    maps: [ColorMap; 2],
    ultraviolet: bool,
    wind: ParticleField2d,
    sparks: Vec<ParticleInstance2d>,
}

impl Example for Wind {
    fn new(renderer: &mut WgpuRenderer) -> Result<Self> {
        let size = renderer.logical_size();
        Ok(Self {
            size,
            corona: renderer.create_scalar_field_texture(corona(size)?)?,
            maps: [palette(false)?, palette(true)?],
            ultraviolet: false,
            wind: renderer.create_particle_field(&[])?,
            sparks: Vec::new(),
        })
    }

    fn key(&mut self, key: KeyCode) {
        if key == KeyCode::KeyC {
            self.ultraviolet = !self.ultraviolet;
        }
    }

    fn draw(
        &mut self,
        renderer: &mut WgpuRenderer,
        seconds: f32,
        output: Option<&RenderTarget2d>,
    ) -> Result<RenderStatus> {
        // The background is sampled once per viewport. Only the tracers move.
        let size = renderer.logical_size();
        if self.size != size {
            renderer.update_scalar_field_texture(&mut self.corona, corona(size)?)?;
            self.size = size;
        }
        let map = &self.maps[self.ultraviolet as usize];
        let camera = view(size)?;
        tracers(&mut self.sparks, map, seconds, camera, size)?;
        renderer.update_particle_field(&mut self.wind, &self.sparks)?;

        let mut frame = renderer.begin_frame(Color::BLACK, FrameBudget::default())?;
        frame.draw_scalar_field(
            &self.corona,
            map,
            (0., 1.),
            ScalarFieldSampling::Linear,
            FramePassOptions::new(0),
        )?;
        frame.draw_particle_field(&mut self.wind, camera, FramePassOptions::new(1))?;
        finish(frame, output)
    }
}

// World positions are measured in solar radii. Put the Sun low and to the left.
fn view((w, h): (f32, f32)) -> Result<Camera2d> {
    let scale = (0.435 * h).min(0.31 * w);
    Ok(Camera2d::new(Vec2::new(0.30 * w, 0.15 * h) / scale, scale)?)
}

fn corona(size: (f32, f32)) -> Result<ScalarField> {
    let camera = view(size)?;
    let (w, h) = (
        size.0.clamp(1., 1440.) as usize,
        size.1.clamp(1., 900.) as usize,
    );
    let mut values = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let dx = ((x as f32 + 0.5) / w as f32 - 0.5) * size.0;
            let dy = (0.5 - (y as f32 + 0.5) / h as f32) * size.1;
            values.push(emission(
                camera.center() + Vec2::new(dx, dy) / camera.zoom(),
            ));
        }
    }
    Ok(ScalarField::new(w, h, values)?)
}

// Each magnetic loop has an angle around the Sun and a height.
const LOOPS: [(f32, f32); 3] = [(0.33, 1.32), (1.34, 0.62), (-0.61, 0.62)];

const ANCHOR: f32 = 0.75;
const LOOP_WIDTH: f32 = 0.44;
const BEND: f32 = 0.12;

fn direction(angle: f32) -> Vec2 {
    Vec2::new(angle.cos(), angle.sin())
}

fn tracers(
    sparks: &mut Vec<ParticleInstance2d>,
    map: &ColorMap,
    seconds: f32,
    camera: Camera2d,
    size: (f32, f32),
) -> Result<()> {
    sparks.clear();
    for id in 0..5500 {
        let phase = (random(id) + seconds * (0.08 + 0.12 * random(id + 6000))).fract();
        let p = trajectory(id, phase);
        let offset = (p - camera.center()) * camera.zoom();
        // Allow room for the longest tail inside the viewport.
        if p.length_squared() < 1.
            || offset.x().abs() + 10. >= size.0 * 0.5
            || offset.y().abs() + 10. >= size.1 * 0.5
        {
            continue;
        }
        let heat = random(id + 12000);
        let color = map
            .sample(0.53 + 0.45 * heat)?
            .with_alpha((0.2 + 0.8 * heat * heat) * (PI * phase).sin().max(0.));
        let radius = 0.55 + heat.powi(6);
        sparks.push(ParticleInstance2d::new(p, radius, color, 0.)?);
        if heat > 0.85 {
            let tangent = (trajectory(id, phase + 0.002) - p).normalized();
            for step in 1..9 {
                let point = p - tangent * (step as f32 / camera.zoom());
                let tail = color.scale_alpha(0.32 * (1. - step as f32 / 9.));
                sparks.push(ParticleInstance2d::new(point, 0.9, tail, 0.)?);
            }
        }
    }
    Ok(())
}

fn trajectory(id: u32, phase: f32) -> Vec2 {
    let seed = random(id + 18000);
    if id < 2600 {
        // Bound particles run from one foot of an elliptical arch to the other.
        let (angle, height) = LOOPS[id as usize % LOOPS.len()];
        let axis = direction(angle);
        let a = PI * (phase - 0.5);
        let r = height * (0.85 + 0.3 * seed);
        axis * (ANCHOR + r * a.cos()) + axis.perp() * (LOOP_WIDTH * r * a.sin())
    } else {
        // The escaping stream accelerates and bends gently as it leaves the star.
        let altitude = 2.65 * phase * phase;
        direction(3.2 * seed - 1.05 - BEND * altitude) * (1. + altitude)
    }
}

fn emission(p: Vec2) -> f32 {
    let altitude = p.length() - 1.;
    let grain = noise(p * 150.);
    let rim = (-(altitude + 0.012 * (grain - 0.5)).abs() * 85.).exp();
    if altitude < 0. {
        // Swirl the surface granulation around a dark sunspot.
        let q = p - Vec2::new(0.43, 0.38);
        let swirl = (-8. * q.length_squared()).exp();
        let p = p + q.perp() * (1.5 * swirl);
        let flow = Vec2::new(noise(p * 5.), noise(p * 7.)) * 0.08;
        let cells = noise((p + flow) * 22.);
        let filaments = 1. - (2. * noise((p + flow) * 66.) - 1.).abs();
        let active = noise(p * 4.) + 0.4 * swirl;
        return 0.2
            + 0.27 * cells
            + 0.16 * filaments
            + 0.1 * grain
            + 0.33 * active
            + 0.16 * altitude
            - 0.55 * (-130. * q.length_squared()).exp()
            + 0.42 * rim;
    }

    // Reverse the wind bend to sample along each stream.
    let radial = direction(p.y().atan2(p.x()) + BEND * altitude);
    let ray = noise(radial * (135. + 1.5 * altitude));
    let haze = noise(radial * (14. + 2. * altitude));
    let mut light =
        0.015 * grain + 0.45 * rim + (0.16 + 0.32 * haze + 0.20 * ray) * (-1.68 * altitude).exp();
    for (angle, height) in LOOPS {
        let axis = direction(angle);
        let q = Vec2::new(p.dot(axis) - ANCHOR, p.dot(axis.perp()) / LOOP_WIDTH);
        if q.x() > 0. {
            let shell = q.length() / height + 0.023 * haze + 0.006 * ray;
            let strands = noise(Vec2::new(118. * shell, q.y() * 4.));
            light += (q.x() * 7.).min(1.)
                * (0.21 + 0.73 * strands * strands)
                * (-6.2 * (shell - 1.).abs()).exp();
        }
    }
    light
}

fn palette(ultraviolet: bool) -> Result<ColorMap> {
    let colors = if ultraviolet {
        [
            (13, 13, 38),
            (35, 17, 91),
            (44, 53, 172),
            (8, 157, 206),
            (69, 248, 230),
            (243, 255, 255),
        ]
    } else {
        [
            (13, 13, 38),
            (65, 13, 64),
            (178, 20, 35),
            (250, 73, 9),
            (255, 166, 20),
            (255, 255, 218),
        ]
    };
    let mut stops = Vec::new();
    for (i, (r, g, b)) in colors.into_iter().enumerate() {
        stops.push(ColorStop::new(i as f32 / 5., Color::rgb8(r, g, b))?);
    }
    Ok(ColorMap::new(stops)?)
}

// Deterministic seeds keep each particle on its own path across frames.
fn random(seed: u32) -> f32 {
    let n = seed.wrapping_mul(0x9e37_79b9);
    (n ^ (n >> 16)).wrapping_mul(0x85eb_ca6b) as f32 / u32::MAX as f32
}

// Interpolate four random lattice samples to get a continuous field.
fn noise(p: Vec2) -> f32 {
    let (x, y) = (p.x().floor(), p.y().floor());
    let (u, v) = (p.x() - x, p.y() - y);
    let i = (x as i32 as u32).wrapping_add((y as i32 as u32).wrapping_mul(16381));
    let row = |j: u32| random(j) * (1. - u) + random(j.wrapping_add(1)) * u;
    row(i) * (1. - v) + row(i.wrapping_add(16381)) * v
}
