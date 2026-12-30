//! Transparent native window with linear composition and native alpha encoding.
//! Run over another application. Esc exits; R requests logical-device recovery.
//! --acceptance performs resize/recovery; --hold keeps the resulting window open.
//! --require-scale waits for a real compositor scale change during acceptance.
use sim_engine::{
    Color, FontBudget, FontFace, FrameBudget, FramePassOptions, Image2d, ImageBatchPlacement,
    ImageBudget, ImageSampling, LogicalPixels, LogicalScreenPosition, LogicalScreenVector,
    LogicalViewport, LogicalViewportRegion, PhysicalPerLogical, RenderStatus, RenderTarget2d,
    RenderTargetBudget, RendererPresentMode, RendererSurfaceAlpha, ScreenScene, ShapeStyle,
    TextAtlas2d, TextAtlasBudget, TextLayoutBudget, TextRun2d, WgpuRenderer, WgpuRendererOptions,
};
use std::{
    error::Error,
    sync::Arc,
    time::{Duration, Instant},
};
use winit::{
    application::ApplicationHandler,
    dpi::LogicalSize,
    event::{ElementState, WindowEvent},
    event_loop::{ActiveEventLoop, EventLoop},
    keyboard::{KeyCode, PhysicalKey},
    window::{Window, WindowId},
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const TRANSPARENT: Color = Color::rgba(0.0, 0.0, 0.0, 0.0);
const BUDGET: RenderTargetBudget = RenderTargetBudget::new(64 * 1024 * 1024, 128 * 1024 * 1024);

struct Demo {
    renderer: WgpuRenderer,
    window: Arc<Window>,
    image: Image2d,
    panels: sim_engine::PreparedScreenScene,
    atlas: TextAtlas2d,
    text: TextRun2d,
    target: RenderTarget2d,
    drawn: usize,
    skipped: usize,
    drawn_since_transition: usize,
    rejection_checked: bool,
    resized: bool,
    recovered: bool,
    scale_changed: bool,
    initial_scale: f64,
    initial_size: winit::dpi::PhysicalSize<u32>,
    started: Instant,
    acceptance: bool,
    require_scale: bool,
    completed: bool,
}

impl Demo {
    fn new(
        event_loop: &ActiveEventLoop,
        acceptance: bool,
        require_scale: bool,
        opaque: bool,
    ) -> Result<Self> {
        let window = Arc::new(
            event_loop.create_window(
                Window::default_attributes()
                    .with_title("Sim;Engine transparent overlay - Esc closes / R restores device")
                    .with_transparent(!opaque)
                    .with_inner_size(LogicalSize::new(760.0, 440.0)),
            )?,
        );
        let size = window.inner_size();
        let policy = if opaque {
            RendererSurfaceAlpha::Opaque
        } else {
            RendererSurfaceAlpha::Transparent
        };
        let options = WgpuRendererOptions::new(RendererPresentMode::Vsync, window.scale_factor())?
            .with_surface_alpha(policy)
            .with_surface_alpha_budget(BUDGET);
        let renderer = pollster::block_on(WgpuRenderer::new_with_options(
            window.clone(),
            size.width,
            size.height,
            options,
        ))?;
        if let Ok(required) = std::env::var("SIM_ENGINE_REQUIRED_ADAPTER_PCI_BUS_ID")
            && renderer.adapter_pci_bus_id() != required
        {
            return Err("unexpected physical adapter".into());
        }
        if acceptance && renderer.adapter_backend() != "vulkan" {
            return Err("native acceptance requires Vulkan".into());
        }
        let mut renderer = renderer;
        let notify = window.clone();
        renderer.set_pre_present_notify(move || notify.pre_present_notify());
        let mut pixels = Vec::with_capacity(64 * 64 * 4);
        for y in 0..64 {
            for x in 0..64 {
                let inside = (x as f32 - 31.5).hypot(y as f32 - 31.5) < 27.0;
                pixels.extend_from_slice(&[255, 160, 32, if inside { 192 } else { 0 }]);
            }
        }
        let image = renderer.create_image_rgba8(64, 64, pixels, ImageBudget::default())?;
        let (atlas, text) = Self::make_text(&renderer)?;
        let panels = renderer.prepare_screen_scene(&Self::make_panels()?)?;
        let target = renderer.create_render_target_with_budget(size.width, size.height, BUDGET)?;
        let initial_scale = window.scale_factor();
        let demo = Self {
            renderer,
            window,
            image,
            panels,
            atlas,
            text,
            target,
            drawn: 0,
            skipped: 0,
            drawn_since_transition: 0,
            rejection_checked: false,
            resized: false,
            recovered: false,
            scale_changed: false,
            initial_scale,
            initial_size: size,
            started: Instant::now(),
            acceptance,
            require_scale,
            completed: false,
        };
        demo.log("initialized");
        Ok(demo)
    }

    fn make_text(renderer: &WgpuRenderer) -> Result<(TextAtlas2d, TextRun2d)> {
        let font = FontFace::from_bytes(
            include_bytes!("../../assets/fonts/DejaVuSans.ttf").to_vec(),
            FontBudget::default(),
        )?;
        let style = sim_engine::TextStyle::new(
            LogicalPixels::new(26.0)?,
            PhysicalPerLogical::new(renderer.scale_factor() as f32)?,
        )?;
        let mut atlas = TextAtlas2d::new(renderer, font, style, TextAtlasBudget::default())?;
        let text = atlas.prepare(
            renderer,
            "Transparent window / Прозрачное окно",
            TextLayoutBudget::default(),
        )?;
        Ok((atlas, text))
    }

    fn log(&self, stage: &str) {
        println!(
            "stage={stage} adapter={:?} pci={} backend={} driver={:?} driver_info={:?} policy={:?} alpha={:?} format={:?} samples={} size={:?} scale={} alpha_bytes={} drawn={} skipped={} desktop={:?}",
            self.renderer.adapter_name(),
            self.renderer.adapter_pci_bus_id(),
            self.renderer.adapter_backend(),
            self.renderer.adapter_driver(),
            self.renderer.adapter_driver_info(),
            self.renderer.requested_surface_alpha(),
            self.renderer.surface_alpha_mode(),
            self.renderer.surface_format(),
            self.renderer.surface_sample_count(),
            self.renderer.size(),
            self.renderer.scale_factor(),
            self.renderer.surface_alpha_allocation_bytes(),
            self.drawn,
            self.skipped,
            std::env::var("XDG_CURRENT_DESKTOP").ok()
        );
    }

    fn resize(&mut self) -> Result<()> {
        let size = self.window.inner_size();
        if size.width == 0 || size.height == 0 {
            return Ok(());
        }
        let scale = self.window.scale_factor();
        let changed = self.renderer.size() != (size.width, size.height)
            || self.renderer.scale_factor() != scale;
        self.renderer
            .resize_with_scale_factor(size.width, size.height, scale)?;
        self.renderer.replace_render_target_with_budget(
            &mut self.target,
            size.width,
            size.height,
            BUDGET,
        )?;
        if scale != self.initial_scale {
            self.scale_changed = true;
        }
        if size != self.initial_size {
            self.resized = true;
        }
        (self.atlas, self.text) = Self::make_text(&self.renderer)?;
        if changed {
            self.drawn_since_transition = 0;
        }
        self.log("resized");
        Ok(())
    }

    fn recover(&mut self) -> Result<()> {
        let old_alpha = self.renderer.surface_alpha_mode();
        let old_policy = self.renderer.requested_surface_alpha();
        let old_pci = self.renderer.adapter_pci_bus_id().to_owned();
        pollster::block_on(self.renderer.recover_device_and_surface())?;
        if self.renderer.surface_alpha_mode() != old_alpha
            || self.renderer.requested_surface_alpha() != old_policy
            || self.renderer.adapter_pci_bus_id() != old_pci
        {
            return Err("recovery changed fixture adapter or alpha policy".into());
        }
        self.image = self.renderer.restore_image(&self.image)?;
        self.panels = self.renderer.restore_prepared_screen_scene(&self.panels)?;
        self.atlas.restore(&self.renderer)?;
        self.atlas.restore_run(&self.renderer, &mut self.text)?;
        let (width, height) = self.renderer.size();
        self.renderer
            .replace_render_target_with_budget(&mut self.target, width, height, BUDGET)?;
        self.recovered = true;
        self.drawn_since_transition = 0;
        self.log("recovered");
        Ok(())
    }

    fn make_panels() -> Result<ScreenScene> {
        let mut panels = ScreenScene::new(TRANSPARENT)?;
        panels.try_rect(
            LogicalScreenPosition::new(28.0, 38.0),
            LogicalScreenVector::new(670.0, 128.0),
            LogicalPixels::new(12.0)?,
            ShapeStyle::filled(Color::rgba(0.03, 0.08, 0.16, 0.65)),
        )?;
        panels.try_square_rect(
            LogicalScreenPosition::new(50.0, 190.0),
            LogicalScreenVector::new(200.0, 120.0),
            ShapeStyle::filled(Color::rgba(0.9, 0.06, 0.02, 0.45)),
        )?;
        panels.try_square_rect(
            LogicalScreenPosition::new(160.0, 235.0),
            LogicalScreenVector::new(200.0, 120.0),
            ShapeStyle::filled(Color::rgba(0.02, 0.5, 0.15, 0.5)),
        )?;
        panels.try_line(
            LogicalScreenPosition::new(30.0, 370.0),
            LogicalScreenPosition::new(700.0, 200.0),
            LogicalPixels::new(3.0)?,
            Color::rgba(0.3, 0.7, 1.0, 0.8),
        )?;
        Ok(panels)
    }

    fn draw(&mut self) -> Result<()> {
        // An actual intermediate pass exercises the same representation used by
        // direct surface items. Its capture alone cannot prove native transparency.
        let mut offscreen = self
            .renderer
            .begin_frame(TRANSPARENT, FrameBudget::default())?;
        offscreen.draw_prepared_screen_scene(&self.panels, FramePassOptions::default())?;
        let offscreen_report = offscreen.render_to_target(&self.target)?;
        assert_eq!(offscreen_report.render_pass_count(), 1);
        assert_eq!(offscreen_report.surface_present_count(), 0);
        let expected_passes =
            if self.renderer.requested_surface_alpha() == RendererSurfaceAlpha::Transparent {
                2
            } else {
                1
            };
        let mut frame = self
            .renderer
            .begin_frame(TRANSPARENT, FrameBudget::default())?;
        frame.draw_render_target(
            &self.target,
            sim_engine::BlendMode::Alpha,
            1.0,
            FramePassOptions::default(),
        )?;
        frame.draw_glyph_run_placed(
            self.atlas.atlas(),
            self.text.glyph_run(),
            ImageBatchPlacement::new(LogicalScreenVector::new(48.0, 86.0), Color::WHITE)?,
            ImageSampling::Linear,
            FramePassOptions::new(1),
        )?;
        frame.draw_image(
            &self.image,
            None,
            Color::WHITE,
            ImageSampling::Linear,
            FramePassOptions::new(2).with_viewport(LogicalViewportRegion::new(
                LogicalScreenPosition::new(510.0, 200.0),
                LogicalViewport::new(128.0, 128.0)?,
            )?),
        )?;
        let report = frame.present()?;
        if report.status() == RenderStatus::Drawn {
            self.drawn += 1;
            self.drawn_since_transition += 1;
            assert_eq!(report.render_pass_count(), expected_passes);
            assert_eq!(report.surface_present_count(), 1);
        } else {
            self.skipped += 1;
            if self.acceptance {
                return Err(
                    "native acceptance requires every attempted frame to be presented".into(),
                );
            }
        }
        if self.acceptance {
            if self.drawn == 30 {
                let _ = self
                    .window
                    .request_inner_size(LogicalSize::new(840.0, 500.0));
            }
            if self.drawn == 70 && !self.recovered {
                if self.renderer.requested_surface_alpha() == RendererSurfaceAlpha::Transparent {
                    let before = (
                        self.renderer.size(),
                        self.renderer.scale_factor(),
                        self.renderer.surface_alpha_allocation_bytes(),
                    );
                    assert!(matches!(
                        self.renderer.resize_with_scale_factor(8192, 8192, 2.0),
                        Err(sim_engine::RendererConfigurationError::SurfaceAlphaStorage(
                            _
                        ))
                    ));
                    assert_eq!(
                        before,
                        (
                            self.renderer.size(),
                            self.renderer.scale_factor(),
                            self.renderer.surface_alpha_allocation_bytes()
                        )
                    );
                    let rejected = self
                        .renderer
                        .begin_frame(TRANSPARENT, FrameBudget::new(0, 0, 2, 0, 0, 0))?
                        .present();
                    assert!(matches!(
                        rejected,
                        Err(sim_engine::FrameComposerError::BudgetExceeded {
                            resource: sim_engine::FrameBudgetResource::Vertices,
                            limit: 2,
                            actual: 3
                        })
                    ));
                    self.rejection_checked = true;
                    self.log("rejected-resize-preserved");
                }
                // Draw the preserved old-device state before recovery can hide
                // an invalid attachment or retained-resource mutation.
                if !self.rejection_checked {
                    self.recover()?;
                }
            } else if self.drawn > 70 && self.rejection_checked && !self.recovered {
                self.log("rejected-resize-rendered");
                self.recover()?;
            }
            if !self.completed
                && acceptance_frame_ready(report.status(), self.drawn, self.drawn_since_transition)
                && self.resized
                && self.recovered
                && (!self.require_scale || self.scale_changed)
            {
                self.completed = true;
                self.log("acceptance-complete");
            }
            if !self.completed && self.started.elapsed() > Duration::from_secs(50) {
                return Err(
                    "native acceptance timed out before resize/recovery/required scale".into(),
                );
            }
        }
        Ok(())
    }
}

fn acceptance_frame_ready(
    status: RenderStatus,
    drawn: usize,
    drawn_since_transition: usize,
) -> bool {
    status == RenderStatus::Drawn && drawn >= 140 && drawn_since_transition >= 10
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delayed_transition_requires_new_successful_presents() {
        // A late DPI change invalidates completion even after many earlier frames.
        assert!(!acceptance_frame_ready(RenderStatus::Drawn, 1_000, 0));
        assert!(!acceptance_frame_ready(
            RenderStatus::Skipped(sim_engine::RendererSurfaceStatus::Outdated),
            1_000,
            10
        ));
        assert!(!acceptance_frame_ready(RenderStatus::Drawn, 1_009, 9));
        assert!(acceptance_frame_ready(RenderStatus::Drawn, 1_010, 10));
        assert!(!acceptance_frame_ready(RenderStatus::Drawn, 139, 50));
    }
}

#[derive(Default)]
struct App {
    demo: Option<Demo>,
    error: Option<String>,
    acceptance: bool,
    require_scale: bool,
    hold: bool,
    opaque: bool,
}
impl App {
    fn fail(&mut self, event_loop: &ActiveEventLoop, error: impl ToString) {
        self.error = Some(error.to_string());
        event_loop.exit();
    }
}
impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.demo.is_none() {
            match Demo::new(event_loop, self.acceptance, self.require_scale, self.opaque) {
                Ok(demo) => {
                    demo.window.request_redraw();
                    self.demo = Some(demo);
                }
                Err(error) => self.fail(event_loop, error),
            }
        }
    }
    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(demo) = &self.demo {
            demo.window.request_redraw();
        }
    }
    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(demo) = &mut self.demo else {
            return;
        };
        let result = match event {
            WindowEvent::CloseRequested => {
                event_loop.exit();
                Ok(())
            }
            WindowEvent::Resized(_) | WindowEvent::ScaleFactorChanged { .. } => demo.resize(),
            WindowEvent::RedrawRequested => demo.draw(),
            WindowEvent::KeyboardInput { event, .. } if event.state == ElementState::Pressed => {
                match event.physical_key {
                    PhysicalKey::Code(KeyCode::Escape) => {
                        event_loop.exit();
                        Ok(())
                    }
                    PhysicalKey::Code(KeyCode::KeyR) => demo.recover(),
                    _ => Ok(()),
                }
            }
            _ => Ok(()),
        };
        if let Err(error) = result {
            self.fail(event_loop, error);
            return;
        }
        if self.acceptance && !self.hold && self.demo.as_ref().is_some_and(|d| d.completed) {
            event_loop.exit();
        }
    }
}
fn main() -> Result<()> {
    let mut app = App {
        acceptance: true,
        ..App::default()
    };
    for argument in std::env::args().skip(1) {
        match argument.as_str() {
            "--acceptance" => app.acceptance = true,
            "--hold" => app.hold = true,
            "--require-scale" => app.require_scale = true,
            "--opaque" => app.opaque = true,
            "--help" => {
                println!(
                    "transparent_overlay [--acceptance] [--hold] [--require-scale] [--opaque]\nPlace over another app; Esc closes, R replaces the logical device. No always-on-top or input passthrough is configured."
                );
                return Ok(());
            }
            _ => return Err(format!("unknown option {argument}").into()),
        }
    }
    if app.require_scale && !app.acceptance {
        return Err("--require-scale needs --acceptance".into());
    }
    EventLoop::new()?.run_app(&mut app)?;
    if let Some(error) = app.error {
        return Err(error.into());
    }
    if app.acceptance && !app.demo.as_ref().is_some_and(|d| d.completed) {
        return Err("acceptance interrupted".into());
    }
    Ok(())
}
