//! A suspended amber crystal above a hexagonal lattice. Press E to separate the columns.

mod showcase;

use showcase::{Example, Result, finish};
use sim_engine::{
    AmbientLight3d, BlendMode, Camera2d, Camera3d, Color, DirectionalLight3d, Fill, FrameBudget,
    FramePassOptions, Lighting3d, LogicalPixels, Mesh3d, Mesh3dAttributes, Mesh3dRenderBudget,
    MeshEdge3d, MeshStyle3d, Object3dId, PreparedScene, Projection3d, RadialGradient, RenderStatus,
    RenderTarget2d, RenderTarget3d, Rotation3d, Scene, Scene3d, ShapeStyle, SurfaceLighting3d,
    SurfaceRasterization3d, SurfaceSidedness3d, SurfaceStyle3d, Transform3d, Vec2, Vec3,
    WgpuRenderer, WireframeStyle3d, WorldLength,
};
use std::f32::consts::TAU;
use winit::keyboard::KeyCode;

const NIGHT: Color = Color::rgb(0.002, 0.003, 0.01);

fn main() -> Result<()> {
    showcase::run::<Lattice>("Crystal lattice")
}

struct Column {
    id: Object3dId,
    x: f32,
    z: f32,
    height: f32,
}

struct Lattice {
    sky: PreparedScene,
    scene: Scene3d,
    target: RenderTarget3d,
    columns: Vec<Column>,
    amber: Object3dId,
    core: Object3dId,
    expanded: bool,
}

impl Example for Lattice {
    fn new(renderer: &mut WgpuRenderer) -> Result<Self> {
        let mut scene = Scene3d::with_alpha_background(Color::TRANSPARENT)?;
        // Axial hex coordinates. Every column references the same GPU allocation.
        let ice = renderer.create_mesh3d(crystal(
            0.46,
            [
                Color::rgb8(242, 255, 252),
                Color::rgb8(21, 214, 232),
                Color::rgb8(29, 58, 165),
                Color::rgb8(79, 98, 227),
            ],
        )?)?;
        let mut columns = Vec::new();
        for q in -4i32..=4 {
            for r in -4i32..=4 {
                let ring = q.abs().max(r.abs()).max((q + r).abs());
                if !(1..=4).contains(&ring) {
                    continue;
                }
                let x = 0.96 * q as f32;
                let z = 1.11 * (r as f32 + q as f32 * 0.5);
                let wave = (x * 3.1 + z * 1.8).sin();
                let height = 0.91 + 0.40 * wave + 0.22 * (4 - ring) as f32;
                let tint = Color::rgb(0.6, 0.58 + 0.37 * wave, 1.0);
                let style = MeshStyle3d::surface(
                    SurfaceStyle3d::opaque(tint)?.with_lighting(SurfaceLighting3d::Lambert),
                );
                let id = scene.try_push(&ice, Transform3d::IDENTITY, style)?;
                columns.push(Column { id, x, z, height });
            }
        }

        let gem = renderer.create_mesh3d(crystal(
            0.25,
            [
                Color::rgb8(255, 255, 212),
                Color::rgb8(255, 173, 2),
                Color::rgb8(255, 79, 0),
                Color::rgb8(255, 221, 68),
            ],
        )?)?;
        // Only the front shell blends. The solid core writes depth first.
        let shell = SurfaceStyle3d::blend(Color::WHITE.with_alpha(0.82))?
            .with_lighting(SurfaceLighting3d::Lambert)
            .with_sidedness(SurfaceSidedness3d::FrontOnly);
        let rim = WireframeStyle3d::visible(Color::rgb8(255, 224, 117), LogicalPixels::new(0.95)?)?;
        let amber = scene.try_push(
            &gem,
            Transform3d::IDENTITY,
            MeshStyle3d::surface(shell).with_wireframe(rim),
        )?;
        let solid = MeshStyle3d::surface(SurfaceStyle3d::opaque(Color::WHITE)?);
        let core = scene.try_push(&gem, Transform3d::IDENTITY, solid)?;

        // A tilted orbit is a third mesh with explicit edges and no filled triangles.
        let mut orbit = Vec::new();
        let mut edges = Vec::new();
        const SEGMENTS: u32 = 144;
        for i in 0..SEGMENTS {
            let angle = TAU * i as f32 / SEGMENTS as f32;
            let point = Vec3::new(
                5.45 * angle.cos(),
                1.0 + 1.12 * angle.cos(),
                5.45 * angle.sin(),
            )?;
            orbit.push(point);
            edges.push(MeshEdge3d::new(i, (i + 1) % SEGMENTS)?);
            if i % (SEGMENTS / 8) == 0 {
                let satellite =
                    Transform3d::new(point, Rotation3d::IDENTITY, Vec3::new(0.16, 0.29, 0.16)?)?;
                scene.try_push(&gem, satellite, solid)?;
            }
        }
        let path = renderer.create_mesh3d(Mesh3d::with_display_edges(orbit, Vec::new(), edges)?)?;
        let line = WireframeStyle3d::visible(Color::rgb8(232, 173, 98), LogicalPixels::new(1.1)?)?;
        scene.try_push(&path, Transform3d::IDENTITY, MeshStyle3d::wireframe(line))?;
        Ok(Self {
            sky: prepare_sky(renderer)?,
            scene,
            target: target(renderer)?,
            columns,
            amber,
            core,
            expanded: false,
        })
    }

    fn key(&mut self, key: KeyCode) {
        if key == KeyCode::KeyE {
            self.expanded = !self.expanded;
        }
    }

    fn draw(
        &mut self,
        renderer: &mut WgpuRenderer,
        seconds: f32,
        output: Option<&RenderTarget2d>,
    ) -> Result<RenderStatus> {
        let (width, height) = renderer.size();
        if (self.target.width(), self.target.height()) != (width, height)
            || self.target.logical_viewport() != renderer.logical_viewport()?
        {
            self.target = target(renderer)?;
        }

        // Animate retained objects by ID. Mesh data stays on the GPU.
        let spread = if self.expanded { 1.52 } else { 1.0 };
        for c in &self.columns {
            let y = -1.14 + 0.34 * (seconds * 1.62 - c.x.hypot(c.z) * 1.35).sin();
            self.scene.set_transform(
                c.id,
                Transform3d::new(
                    Vec3::new(c.x * spread, y, c.z * spread)?,
                    Rotation3d::IDENTITY,
                    Vec3::new(0.51, c.height, 0.51)?,
                )?,
            )?;
        }
        let center = Vec3::new(0.0, 2.25 + 0.15 * (seconds * 1.62).sin(), 0.0)?;
        for (id, size) in [(self.amber, 1.0), (self.core, 0.54)] {
            self.scene.set_transform(
                id,
                Transform3d::new(
                    center,
                    Rotation3d::from_euler_xyz(0.0, 0.62 * seconds, 0.0)?,
                    Vec3::new(1.39, 2.0, 1.39)?.checked_scale(size)?,
                )?,
            )?;
        }

        let yaw = 0.12 + seconds * 0.17;
        // The key light follows the camera to keep one side of each crystal lit.
        let (x, z) = (yaw - 1.4).sin_cos();
        let sun = DirectionalLight3d::new(Vec3::new(x, 0.8, z)?, Color::WHITE, 1.0)?;
        self.scene.set_lighting(
            Lighting3d::new(AmbientLight3d::new(Color::WHITE, 0.35)?).with_directional(Some(sun)),
        );
        let aspect = width as f32 / height as f32;
        let span = if self.expanded {
            11.2_f32.max(15.5 / aspect)
        } else {
            9.2_f32.max(12.3 / aspect)
        };
        let camera = Camera3d::look_at(
            Vec3::new(12.0 * yaw.sin(), 5.3, 12.0 * yaw.cos())?,
            Vec3::ZERO,
            Vec3::Y,
            Projection3d::orthographic(
                WorldLength::new(span)?,
                aspect,
                WorldLength::new(0.1)?,
                WorldLength::new(30.0)?,
            )?,
        )?;
        renderer.render_scene3d_to_target_with_budget(
            &self.target,
            &self.scene,
            camera,
            Mesh3dRenderBudget::default().with_surface_policy(SurfaceRasterization3d::Native),
        )?;
        let mut frame = renderer.begin_frame(NIGHT, FrameBudget::default())?;
        let backdrop = Camera2d::new(Vec2::ZERO, self.target.logical_viewport().height() / span)?;
        frame.draw_prepared_scene(&self.sky, backdrop, FramePassOptions::new(0))?;
        frame.draw_render_target(
            self.target.color_target(),
            BlendMode::Alpha,
            1.0,
            FramePassOptions::new(1),
        )?;
        finish(frame, output)
    }
}

fn target(renderer: &WgpuRenderer) -> Result<RenderTarget3d> {
    let (width, height) = renderer.size();
    Ok(renderer.create_render_target3d(width, height, renderer.logical_viewport()?)?)
}

// Duplicate vertices at facet boundaries so adjacent faces get independent normals.
fn crystal(belt: f32, [tip, top, bottom, root]: [Color; 4]) -> Result<Mesh3d> {
    let mut vertices = Vec::new();
    let mut colors = Vec::new();
    let mut normals = Vec::new();
    let mut edges = Vec::new();
    let ring = |i: usize, y| {
        let angle = TAU * (i % 6) as f32 / 6.0;
        Vec3::new(angle.cos(), y, angle.sin())
    };
    for i in 0..6 {
        let (a, b) = (ring(i, belt)?, ring(i + 1, belt)?);
        let (c, d) = (ring(i, -belt)?, ring(i + 1, -belt)?);
        let base = vertices.len() as u32;
        for (triangle, shades) in [
            ([Vec3::Y, b, a], [tip, top, top]),
            ([a, b, c], [top, top, bottom]),
            ([b, d, c], [top, bottom, bottom]),
            ([Vec3::new(0.0, -1.0, 0.0)?, c, d], [root, bottom, bottom]),
        ] {
            let [p, q, r] = triangle;
            let normal = q.checked_sub(p)?.checked_cross(r.checked_sub(p)?)?;
            vertices.extend(triangle);
            colors.extend(shades);
            normals.extend([normal; 3]);
        }
        // One slope and one rim edge per cap, plus one upright. Skip the side diagonal.
        for (start, end) in [(0, 2), (1, 2), (3, 5), (9, 10), (10, 11)] {
            edges.push(MeshEdge3d::new(base + start, base + end)?);
        }
    }
    let attributes = Mesh3dAttributes::new()
        .with_vertex_colors(colors)?
        .with_normals(normals)?;
    let indices = (0..vertices.len() as u32).collect();
    Ok(Mesh3d::with_attributes(
        vertices, indices, edges, attributes,
    )?)
}

// Keep the starlight behind the transparent 3D pass.
fn prepare_sky(renderer: &WgpuRenderer) -> Result<PreparedScene> {
    let mut sky = Scene::new(NIGHT)?;
    let center = Vec2::new(0.0, 1.3);
    let glow = RadialGradient::new(center, 0.0, 7.0, Color::rgb8(28, 68, 123), NIGHT);
    sky.try_circle(
        center,
        7.0,
        ShapeStyle::filled_with(Fill::RadialGradient(glow)),
    )?;
    for i in 1..220 {
        let radius = (i as f32).sqrt();
        let (x, y) = (i as f32 * 2.4).sin_cos();
        let light = Color::rgba8(192, 227, 255, 30 + (i * 17 % 140) as u8);
        sky.try_circle(
            Vec2::new(x, y) * radius,
            0.009 + (i % 4) as f32 * 0.005,
            ShapeStyle::filled(light),
        )?;
    }
    Ok(renderer.prepare_scene(&sky)?)
}
