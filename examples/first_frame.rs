//! Minimal windowed integration. Rendering errors exit; see the recovery guide
//! and larger examples for restoring retained resources after device loss.

use std::{error::Error, sync::Arc};

use sim_engine::{
    Camera2d, Color, FrameBudget, FramePassOptions, Scene, ShapeStyle, Vec2, WgpuRenderer,
    WgpuRendererOptions,
};
use winit::{
    application::ApplicationHandler,
    dpi::LogicalSize,
    event::WindowEvent,
    event_loop::{ActiveEventLoop, EventLoop},
    window::{Window, WindowId},
};

type AppResult<T> = Result<T, Box<dyn Error>>;

struct View {
    window: Arc<Window>,
    renderer: WgpuRenderer,
    scene: Scene,
    camera: Camera2d,
}

impl View {
    fn new(event_loop: &ActiveEventLoop) -> AppResult<Self> {
        let window = Arc::new(
            event_loop.create_window(
                Window::default_attributes()
                    .with_title("Sim;Engine - first frame")
                    .with_inner_size(LogicalSize::new(800.0, 600.0)),
            )?,
        );
        let size = window.inner_size();
        let options = WgpuRendererOptions::new(
            sim_engine::RendererPresentMode::Vsync,
            window.scale_factor(),
        )?;
        let mut renderer = pollster::block_on(WgpuRenderer::new_with_options(
            window.clone(),
            size.width,
            size.height,
            options,
        ))?;
        let notify_window = window.clone();
        renderer.set_pre_present_notify(move || notify_window.pre_present_notify());
        let mut scene = Scene::new(Color::rgb8(12, 14, 18))?;
        scene.try_circle(
            Vec2::ZERO,
            60.0,
            ShapeStyle::filled(Color::rgb8(86, 195, 255)),
        )?;
        window.request_redraw();
        Ok(Self {
            window,
            renderer,
            scene,
            camera: Camera2d::new(Vec2::ZERO, 1.0)?,
        })
    }

    fn handle_event(&mut self, event: WindowEvent) -> AppResult<()> {
        let size = self.window.inner_size();
        if size.width == 0 || size.height == 0 {
            return Ok(());
        }
        match event {
            WindowEvent::Resized(_) | WindowEvent::ScaleFactorChanged { .. } => {
                self.renderer.resize_with_scale_factor(
                    size.width,
                    size.height,
                    self.window.scale_factor(),
                )?;
                self.window.request_redraw();
            }
            WindowEvent::RedrawRequested => {
                let mut frame = self
                    .renderer
                    .begin_frame(self.scene.background(), FrameBudget::default())?;
                frame.draw_scene(&self.scene, self.camera, FramePassOptions::default())?;
                let report = frame.present()?;
                if let sim_engine::RenderStatus::Skipped(_) = report.status() {
                    // Retry on a later event-loop turn; skipped is not drawn.
                    self.window.request_redraw();
                }
            }
            _ => {}
        }
        Ok(())
    }
}

#[derive(Default)]
struct Application {
    view: Option<View>,
    error: Option<Box<dyn Error>>,
}

impl ApplicationHandler for Application {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.view.is_none() {
            match View::new(event_loop) {
                Ok(view) => self.view = Some(view),
                Err(error) => {
                    self.error = Some(error);
                    event_loop.exit();
                }
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, id: WindowId, event: WindowEvent) {
        let Some(view) = self.view.as_mut().filter(|view| view.window.id() == id) else {
            return;
        };
        if matches!(event, WindowEvent::CloseRequested) {
            event_loop.exit();
        } else if let Err(error) = view.handle_event(event) {
            self.error = Some(error);
            event_loop.exit();
        }
    }
}

fn main() -> AppResult<()> {
    let mut application = Application::default();
    EventLoop::new()?.run_app(&mut application)?;
    match application.error {
        Some(error) => Err(error),
        None => Ok(()),
    }
}
