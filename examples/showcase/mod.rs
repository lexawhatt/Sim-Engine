//! Common window, playback keys and optional PNG export for the animated examples.
//! Each example constructs its own visual state and records its own frame.
mod capture;

use sim_engine::{
    FrameComposer, RenderStatus, RenderTarget2d, RendererPresentMode, WgpuRenderer,
    WgpuRendererOptions,
};
use std::{error::Error, sync::Arc, time::Instant};
use winit::{
    application::ApplicationHandler,
    dpi::LogicalSize,
    event::{ElementState, WindowEvent},
    event_loop::{ActiveEventLoop, EventLoop},
    keyboard::{KeyCode, PhysicalKey},
    window::{Window, WindowId},
};

pub type Result<T> = std::result::Result<T, Box<dyn Error>>;

pub trait Example: Sized {
    fn new(renderer: &mut WgpuRenderer) -> Result<Self>;
    fn draw(
        &mut self,
        renderer: &mut WgpuRenderer,
        seconds: f32,
        output: Option<&RenderTarget2d>,
    ) -> Result<RenderStatus>;
    fn key(&mut self, _key: KeyCode) {}
}

pub fn finish(frame: FrameComposer<'_>, output: Option<&RenderTarget2d>) -> Result<RenderStatus> {
    let report = match output {
        Some(target) => frame.render_to_target(target)?,
        None => frame.present()?,
    };
    Ok(report.status())
}

struct View<E> {
    window: Arc<Window>,
    renderer: WgpuRenderer,
    example: E,
    last_tick: Instant,
    seconds: f32,
    paused: bool,
}

impl<E: Example> View<E> {
    fn open(event_loop: &ActiveEventLoop, title: &str) -> Result<Self> {
        let window = Arc::new(
            event_loop.create_window(
                Window::default_attributes()
                    .with_title(format!("Sim;Engine - {title}"))
                    .with_inner_size(LogicalSize::new(1152, 720)),
            )?,
        );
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
        let example = E::new(&mut renderer)?;
        window.request_redraw();
        Ok(Self {
            window,
            renderer,
            example,
            last_tick: Instant::now(),
            seconds: 0.,
            paused: false,
        })
    }

    fn event(&mut self, event: WindowEvent, options: &mut capture::Options) -> Result<bool> {
        let size = self.window.inner_size();
        match event {
            WindowEvent::CloseRequested => return Ok(true),
            WindowEvent::KeyboardInput { event, .. }
                if event.state == ElementState::Pressed && !event.repeat =>
            {
                match event.physical_key {
                    PhysicalKey::Code(KeyCode::Escape) => return Ok(true),
                    PhysicalKey::Code(KeyCode::Space) => {
                        self.paused = !self.paused;
                        self.last_tick = Instant::now();
                    }
                    PhysicalKey::Code(KeyCode::KeyR) => {
                        self.example = E::new(&mut self.renderer)?;
                        self.seconds = 0.;
                        self.last_tick = Instant::now();
                    }
                    PhysicalKey::Code(key) => self.example.key(key),
                    _ => return Ok(false),
                }
                self.window.request_redraw();
            }
            _ if size.width == 0 || size.height == 0 => {}
            WindowEvent::Resized(_) | WindowEvent::ScaleFactorChanged { .. } => {
                self.renderer.resize_with_scale_factor(
                    size.width,
                    size.height,
                    self.window.scale_factor(),
                )?;
                self.window.request_redraw();
            }
            WindowEvent::RedrawRequested => {
                if let Some(path) = &options.path {
                    capture::save(&mut self.renderer, &mut self.example, options.time, path)?;
                    return Ok(true);
                }
                let now = Instant::now();
                if !self.paused {
                    self.seconds += (now - self.last_tick).as_secs_f32();
                }
                self.last_tick = now;
                let status = self.example.draw(&mut self.renderer, self.seconds, None)?;
                if status == RenderStatus::Drawn
                    && let Some(left) = &mut options.frames
                {
                    *left -= 1;
                    if *left == 0 {
                        return Ok(true);
                    }
                }
                if !self.paused || status != RenderStatus::Drawn {
                    self.window.request_redraw();
                }
            }
            _ => {}
        }
        Ok(false)
    }
}

struct Host<E> {
    title: &'static str,
    view: Option<View<E>>,
    options: capture::Options,
    result: Result<()>,
}

impl<E: Example> ApplicationHandler for Host<E> {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.view.is_none() {
            match View::open(event_loop, self.title) {
                Ok(view) => self.view = Some(view),
                Err(error) => {
                    self.result = Err(error);
                    event_loop.exit();
                }
            }
        }
    }
    fn window_event(&mut self, event_loop: &ActiveEventLoop, id: WindowId, event: WindowEvent) {
        if let Some(view) = self.view.as_mut().filter(|v| v.window.id() == id) {
            match view.event(event, &mut self.options) {
                Ok(false) => return,
                Ok(true) => {}
                Err(error) => self.result = Err(error),
            }
            event_loop.exit();
        }
    }
}

pub fn run<E: Example>(title: &'static str) -> Result<()> {
    let mut app = Host::<E> {
        title,
        view: None,
        options: capture::Options::parse()?,
        result: Ok(()),
    };
    EventLoop::new()?.run_app(&mut app)?;
    app.result
}
