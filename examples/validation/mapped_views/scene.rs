use super::Result;
use sim_engine::{
    Camera2d, Color, FrameBudget, FrameComposer, FramePassOptions, FrameReport, Image2d,
    ImageBudget, ImageSampling, ImageTexelRect, ImageVertex2d, LogicalScreenPosition,
    LogicalScreenVector, LogicalViewport, LogicalViewportRegion, PreparedScene, Rect,
    RenderTarget2d, RenderTargetBudget, RenderTargetLifecycleError, Scene, ScreenScene, ShapeStyle,
    TexturedPolygon2d, Vec2, WgpuRenderer, WorldSprite2d, WorldSpriteBatch2d,
};

const LIMITS: RenderTargetBudget = RenderTargetBudget::new(32 << 20, 64 << 20);
const BACKGROUND: Color = Color::rgb(0.012, 0.024, 0.045);

pub(super) fn opening(center: Vec2, half: Vec2, angle: f32) -> Result<Vec<ImageVertex2d>> {
    let (sin, cos) = angle.sin_cos();
    [[0., 0.], [1., 0.], [1., 1.], [0., 1.]]
        .into_iter()
        .map(|[u, v]| {
            let x = (2. * u - 1.) * half.x();
            let y = (2. * v - 1.) * half.y();
            let p = center + Vec2::new(x * cos - y * sin, x * sin + y * cos);
            Ok(ImageVertex2d::new(
                LogicalScreenPosition::from_vec2(p),
                Vec2::new(u, v),
            )?)
        })
        .collect()
}

pub(super) struct SceneData {
    grid: PreparedScene,
    atlas: Image2d,
    sprites: WorldSpriteBatch2d,
    openings: [TexturedPolygon2d; 2],
    pub(super) targets: Vec<RenderTarget2d>,
    anchor: Vec2,
    layout: Option<(f32, f32)>,
}

impl SceneData {
    pub(super) fn new(renderer: &WgpuRenderer) -> Result<Self> {
        let mut grid = Scene::new(BACKGROUND)?;
        for i in -30..=30 {
            let x = i as f32 * 48.;
            let color = if i % 5 == 0 {
                Color::rgb8(55, 94, 127)
            } else {
                Color::rgb8(29, 56, 82)
            };
            for (at, size) in [
                (Vec2::new(x, 0.), Vec2::new(1.5, 2880.)),
                (Vec2::new(0., x), Vec2::new(2880., 1.5)),
            ] {
                grid.try_rect(
                    Rect::from_center_size(at, size),
                    0.,
                    ShapeStyle::filled(color),
                )?;
            }
        }
        for (x, color) in [
            (-235., Color::rgb8(255, 110, 51)),
            (235., Color::rgb8(31, 206, 212)),
        ] {
            grid.try_circle(Vec2::new(x, 75.), 38., ShapeStyle::filled(color))?;
        }
        let grid = renderer.prepare_scene(&grid)?;
        let mut pixels = Vec::new();
        for y in 0..8 {
            for x in 0..16 {
                let color = if x % 8 < 2 && y < 3 {
                    [255, 255, 255, 255]
                } else if x < 8 {
                    [249, 150, 59, 255]
                } else {
                    [34, 219, 211, 255]
                };
                pixels.extend_from_slice(&color);
            }
        }
        let atlas = renderer.create_image_rgba8(16, 8, pixels, ImageBudget::default())?;
        let sprites = renderer.create_world_sprite_batch(&atlas, &[], 1)?;
        let initial = opening(Vec2::ZERO, Vec2::ONE, 0.)?;
        let openings = [
            renderer.create_textured_polygon(&initial, Color::WHITE, 4)?,
            renderer.create_textured_polygon(&initial, Color::WHITE, 4)?,
        ];
        let mut data = Self {
            grid,
            atlas,
            sprites,
            openings,
            targets: Vec::with_capacity(2),
            anchor: Vec2::ZERO,
            layout: None,
        };
        data.animate(renderer, 0.)?;
        Ok(data)
    }

    pub(super) fn animate(&mut self, renderer: &WgpuRenderer, t: f32) -> Result<usize> {
        self.anchor = Vec2::new(t.sin() * 85., t.cos() * 45.);
        let sprite = WorldSprite2d::new(
            ImageTexelRect::new(((t * 3.) as u32 % 2) * 8, 0, 8, 8)?,
            self.anchor,
            Vec2::new(76., 22.),
            Vec2::new(0.2, 0.5),
            t,
        )?
        .with_flips(t.cos() < 0., false);
        Ok(renderer.update_world_sprite_batch(&self.atlas, &mut self.sprites, &[sprite])?)
    }

    pub(super) fn target_bytes(&self) -> usize {
        self.targets
            .iter()
            .map(RenderTarget2d::allocation_bytes)
            .sum()
    }

    pub(super) fn set_views(&mut self, renderer: &WgpuRenderer, count: usize) -> Result<()> {
        self.set_views_with_budget(renderer, count, LIMITS)
    }

    pub(super) fn set_views_with_budget(
        &mut self,
        renderer: &WgpuRenderer,
        count: usize,
        budget: RenderTargetBudget,
    ) -> Result<()> {
        let size = renderer.size();
        self.targets.truncate(count.min(2));
        if self.targets.iter().any(|t| t.size() != size) {
            self.targets.clear();
        }
        while self.targets.len() < count.min(2) {
            match renderer.create_render_target_with_budget(size.0, size.1, budget) {
                Ok(target) => self.targets.push(target),
                Err(RenderTargetLifecycleError::BudgetExceeded { .. }) => break,
                Err(error) => return Err(error.into()),
            }
        }
        let (w, h) = renderer.logical_size();
        if self.layout != Some((w, h)) {
            for (i, poly) in self.openings.iter_mut().enumerate() {
                let sign = i as f32 * 2. - 1.;
                let vertices = opening(
                    Vec2::new(w * (0.5 + sign * 0.29), h * 0.5),
                    Vec2::new(w * 0.15, h * 0.15),
                    sign * 37_f32.to_radians(),
                )?;
                renderer.update_textured_polygon(poly, &vertices, Color::WHITE)?;
            }
            self.layout = Some((w, h));
        }
        Ok(())
    }

    fn world<'a>(&'a self, frame: &mut FrameComposer<'a>, camera: Camera2d) -> Result<()> {
        frame.draw_prepared_scene(&self.grid, camera, FramePassOptions::new(0))?;
        frame.draw_world_image(
            &self.atlas,
            Some(ImageTexelRect::new(8, 0, 8, 8)?),
            Rect::from_center_size(Vec2::new(125., -90.), Vec2::splat(32.)),
            0.,
            camera,
            Color::WHITE,
            ImageSampling::Nearest,
            FramePassOptions::new(1),
        )?;
        frame.draw_world_sprite_batch(
            &self.atlas,
            &self.sprites,
            camera,
            ImageSampling::Linear,
            FramePassOptions::new(1),
        )?;
        Ok(())
    }

    pub(super) fn draw(
        &self,
        renderer: &mut WgpuRenderer,
        t: f32,
        pointer: Option<LogicalScreenPosition>,
    ) -> Result<Vec<FrameReport>> {
        self.compose(renderer, t, pointer, None)
    }

    pub(super) fn compose(
        &self,
        renderer: &mut WgpuRenderer,
        t: f32,
        pointer: Option<LogicalScreenPosition>,
        destination: Option<&RenderTarget2d>,
    ) -> Result<Vec<FrameReport>> {
        let mut reports = Vec::with_capacity(3);
        for (i, target) in self.targets.iter().enumerate() {
            let camera = Camera2d::new(Vec2::new(i as f32 * 360. - 180., 0.), 1.)?;
            let mut view = renderer.begin_frame(BACKGROUND, FrameBudget::default())?;
            self.world(&mut view, camera)?;
            let report = view.render_to_target(target)?;
            assert_eq!(report.surface_present_count(), 0);
            reports.push(report);
        }
        let viewport = renderer.logical_viewport()?;
        let camera = Camera2d::new(Vec2::new(50. * t.sin(), 0.), 1. + 0.2 * (t * 0.7).sin())?;
        let pointer = pointer.unwrap_or(LogicalScreenPosition::new(
            viewport.width() * 0.6,
            viewport.height() * 0.35,
        ));
        let mut beam = Scene::new(Color::TRANSPARENT)?;
        let end = camera.screen_to_world(pointer, viewport)?;
        if end != self.anchor {
            beam.try_line(self.anchor, end, 3., Color::rgba(1., 0.6, 0.1, 0.7))?;
        }
        let mut hud = ScreenScene::new(Color::TRANSPARENT)?;
        for size in [Vec2::new(18., 2.), Vec2::new(2., 18.)] {
            hud.try_square_rect(
                LogicalScreenPosition::from_vec2(pointer.to_vec2() - size * 0.5),
                LogicalScreenVector::from_vec2(size),
                ShapeStyle::filled(Color::WHITE),
            )?;
        }
        let mut main = renderer.begin_frame(BACKGROUND, FrameBudget::default())?;
        self.world(&mut main, camera)?;
        main.draw_scene(&beam, camera, FramePassOptions::new(2))?;
        for (target, poly) in self.targets.iter().zip(&self.openings) {
            main.draw_render_target_polygon(
                target,
                poly,
                ImageSampling::Linear,
                FramePassOptions::new(3),
            )?;
        }
        main.draw_image(
            &self.atlas,
            Some(ImageTexelRect::new(0, 0, 8, 8)?),
            Color::WHITE,
            ImageSampling::Nearest,
            FramePassOptions::new(4).with_viewport(LogicalViewportRegion::new(
                LogicalScreenPosition::new(18., 18.),
                LogicalViewport::new(36., 36.)?,
            )?),
        )?;
        main.draw_screen_scene(&hud, FramePassOptions::new(5))?;
        reports.push(match destination {
            Some(target) => main.render_to_target(target)?,
            None => main.present()?,
        });
        Ok(reports)
    }
}
