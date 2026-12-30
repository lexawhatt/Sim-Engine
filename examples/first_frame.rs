//! Draw an eclipse. Copy this file into src/main.rs with the README manifest.
//! Try moving the second circle or drawing the two circles in reverse order.
use sim_engine::{
    Camera2d, Color, FrameBudget, FramePassOptions, RenderStatus, RendererPresentMode, Scene,
    SceneError, ShapeStyle, Vec2, WgpuRenderer, WgpuRendererOptions,
};
use std::{error::Error, sync::Arc};
use winit::{
    application::ApplicationHandler,
    dpi::LogicalSize,
    event::WindowEvent,
    event_loop::{ActiveEventLoop, EventLoop},
    window::{Window, WindowId},
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

// This part runs without a GPU. Later commands cover earlier ones.
fn eclipse() -> std::result::Result<Scene, SceneError> {
    let sky = Color::rgb8(18, 24, 50);
    let mut scene = Scene::new(sky)?;
    let sun = ShapeStyle::filled(Color::rgb8(255, 193, 91));
    scene.try_circle(Vec2::ZERO, 112.0, sun)?;
    scene.try_circle(Vec2::new(38.0, 22.0), 106.0, ShapeStyle::filled(sky))?;
    for (x, y) in [
        (-210., 92.),
        (-156., -105.),
        (128., 128.),
        (185., -63.),
        (200., -80.),
    ] {
        scene.try_circle(Vec2::new(x, y), 2.5, ShapeStyle::filled(Color::WHITE))?;
    }
    Ok(scene)
}

struct WindowState {
    window: Arc<Window>,
    renderer: WgpuRenderer,
}

impl WindowState {
    fn open(events: &ActiveEventLoop) -> Result<Self> {
        let attributes = Window::default_attributes()
            .with_title("Sim;Engine - Eclipse")
            .with_inner_size(LogicalSize::new(800, 600));
        let window = Arc::new(events.create_window(attributes)?);
        let size = window.inner_size();
        let options = WgpuRendererOptions::new(RendererPresentMode::Vsync, window.scale_factor())?;
        let mut renderer = pollster::block_on(WgpuRenderer::new_with_options(
            window.clone(),
            size.width,
            size.height,
            options,
        ))?;
        let notify = window.clone();
        renderer.set_pre_present_notify(move || notify.pre_present_notify());
        window.request_redraw();
        Ok(Self { window, renderer })
    }

    fn update(&mut self, event: WindowEvent, scene: &Scene) -> Result<()> {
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
                let camera = Camera2d::new(Vec2::ZERO, 1.0)?;
                let mut frame = self
                    .renderer
                    .begin_frame(scene.background(), FrameBudget::default())?;
                frame.draw_scene(scene, camera, FramePassOptions::default())?;
                if let RenderStatus::Skipped(_) = frame.present()?.status() {
                    self.window.request_redraw();
                }
            }
            _ => {}
        }
        Ok(())
    }
}

struct App {
    scene: Scene,
    state: Option<WindowState>,
    result: Result<()>,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, events: &ActiveEventLoop) {
        if self.state.is_none() {
            match WindowState::open(events) {
                Ok(state) => self.state = Some(state),
                Err(error) => {
                    self.result = Err(error);
                    events.exit();
                }
            }
        }
    }
    fn window_event(&mut self, events: &ActiveEventLoop, id: WindowId, event: WindowEvent) {
        let Some(state) = self.state.as_mut().filter(|s| s.window.id() == id) else {
            return;
        };
        if matches!(event, WindowEvent::CloseRequested) {
            events.exit();
        } else if let Err(error) = state.update(event, &self.scene) {
            self.result = Err(error);
            events.exit();
        }
    }
}

fn main() -> Result<()> {
    let mut app = App {
        scene: eclipse()?,
        state: None,
        result: Ok(()),
    };
    EventLoop::new()?.run_app(&mut app)?;
    app.result
}
