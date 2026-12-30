//! Shared world snapshot, two cameras, a masked atlas and a screen-space HUD.
//! Run --acceptance for pixel checks or --measure for
//! 1920x1080 diagnostics. The host supplies camera and visibility decisions.
mod acceptance;
mod measurement;
mod scene;

use scene::SceneData;
use sim_engine::{
    LogicalScreenPosition, RenderStatus, RendererPresentMode, WgpuRenderer, WgpuRendererOptions,
};
use std::{error::Error, sync::Arc, time::Instant};
use winit::{
    application::ApplicationHandler,
    dpi::PhysicalSize,
    event::WindowEvent,
    event_loop::{ActiveEventLoop, EventLoop},
    window::{Window, WindowId},
};
type Result<T> = std::result::Result<T, Box<dyn Error>>;

#[derive(Default)]
struct App {
    window: Option<Arc<Window>>,
    renderer: Option<WgpuRenderer>,
    scene: Option<SceneData>,
    started: Option<Instant>,
    pointer: Option<LogicalScreenPosition>,
    drawn: usize,
    skipped: usize,
    acceptance: bool,
    measure: bool,
    transitions: bool,
    completed: bool,
    error: Option<Box<dyn Error>>,
}

impl App {
    fn create(&mut self, event_loop: &ActiveEventLoop) -> Result<()> {
        let size = if self.measure {
            (1920, 1080)
        } else {
            (960, 540)
        };
        let window = Arc::new(
            event_loop.create_window(
                Window::default_attributes()
                    .with_title("Sim Engine mapped views")
                    .with_decorations(false)
                    .with_inner_size(PhysicalSize::new(size.0, size.1)),
            )?,
        );
        let size = window.inner_size();
        let options = WgpuRendererOptions::new(RendererPresentMode::Vsync, window.scale_factor())?
            .with_gpu_timing(self.measure);
        let setup_started = Instant::now();
        let mut renderer = pollster::block_on(WgpuRenderer::new_with_options(
            window.clone(),
            size.width,
            size.height,
            options,
        ))?;
        println!("renderer_creation={:?}", setup_started.elapsed());
        let notify = window.clone();
        renderer.set_pre_present_notify(move || notify.pre_present_notify());
        println!(
            "adapter={:?} driver={:?} pci={} backend={} format={:?} samples={} present={:?} scale={} size={:?} timing={:?}",
            renderer.adapter_name(),
            renderer.adapter_driver_info(),
            renderer.adapter_pci_bus_id(),
            renderer.adapter_backend(),
            renderer.surface_format(),
            renderer.surface_sample_count(),
            renderer.surface_present_mode(),
            renderer.scale_factor(),
            renderer.size(),
            renderer.gpu_timing_statistics().status()
        );
        if let Ok(pci) = std::env::var("SIM_ENGINE_REQUIRED_ADAPTER_PCI_BUS_ID") {
            assert_eq!(renderer.adapter_pci_bus_id(), pci);
        }
        if self.acceptance {
            acceptance::verify(&mut renderer)?;
        }
        self.scene = Some(SceneData::new(&renderer)?);
        self.started = Some(Instant::now());
        self.renderer = Some(renderer);
        window.request_redraw();
        self.window = Some(window);
        Ok(())
    }

    fn event(&mut self, event: WindowEvent) -> Result<()> {
        let (Some(window), Some(renderer), Some(scene)) =
            (&self.window, &mut self.renderer, &mut self.scene)
        else {
            return Ok(());
        };
        let size = window.inner_size();
        if size.width == 0 || size.height == 0 {
            return Ok(());
        }
        match event {
            WindowEvent::Resized(_) | WindowEvent::ScaleFactorChanged { .. } => {
                renderer.resize_with_scale_factor(
                    size.width,
                    size.height,
                    window.scale_factor(),
                )?;
                println!(
                    "resize={:?} scale={}",
                    renderer.size(),
                    renderer.scale_factor()
                );
                window.request_redraw();
            }
            WindowEvent::CursorMoved { position, .. } => {
                let p = position.to_logical::<f32>(window.scale_factor());
                self.pointer = Some(LogicalScreenPosition::new(p.x, p.y));
            }
            WindowEvent::RedrawRequested => {
                if self.measure {
                    measurement::run(renderer, scene)?;
                    self.completed = true;
                    return Ok(());
                }
                let t = self
                    .started
                    .ok_or("missing start time")?
                    .elapsed()
                    .as_secs_f32();
                scene.set_views(renderer, 2)?;
                scene.animate(renderer, t)?;
                let reports = scene.draw(renderer, t, self.pointer)?;
                let surface = reports.last().ok_or("missing main frame")?;
                if surface.status() == RenderStatus::Drawn {
                    self.drawn += 1;
                    assert_eq!(
                        reports
                            .iter()
                            .map(|r| r.surface_present_count())
                            .sum::<usize>(),
                        1
                    );
                    if self.drawn == 1 || self.transitions && self.drawn.is_multiple_of(10) {
                        println!(
                            "presented={} size={:?} scale={} views={}",
                            self.drawn,
                            renderer.size(),
                            renderer.scale_factor(),
                            reports.len() - 1
                        );
                    }
                } else {
                    self.skipped += 1;
                }
                if self.acceptance && self.drawn >= 16 && !self.transitions {
                    self.completed = true;
                }
                if self.transitions
                    && std::env::var_os("SIM_VIEWS_FINISH")
                        .is_some_and(|path| std::path::Path::new(&path).is_file())
                    && surface.status() == RenderStatus::Drawn
                {
                    self.completed = true;
                }
                window.request_redraw();
            }
            _ => {}
        }
        Ok(())
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_none()
            && let Err(error) = self.create(event_loop)
        {
            self.error = Some(error);
            event_loop.exit();
        }
    }
    fn window_event(&mut self, event_loop: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        if matches!(event, WindowEvent::CloseRequested) {
            event_loop.exit();
            return;
        }
        if let Err(error) = self.event(event) {
            self.error = Some(error);
            event_loop.exit();
        }
        if self.completed {
            event_loop.exit();
        }
    }
}

fn main() -> Result<()> {
    let mut app = App::default();
    for arg in std::env::args().skip(1) {
        match arg.as_str() {
            "--acceptance" => app.acceptance = true,
            "--measure" => app.measure = true,
            "--transitions" => app.transitions = true,
            _ => return Err(format!("unknown argument {arg}").into()),
        }
    }
    if app.measure && (app.acceptance || app.transitions) {
        return Err("run measurement separately".into());
    }
    app.acceptance |= !app.measure && !app.transitions;
    EventLoop::new()?.run_app(&mut app)?;
    if let Some(error) = app.error {
        return Err(error);
    }
    if (app.measure || app.acceptance || app.transitions) && !app.completed {
        return Err("run interrupted".into());
    }
    if !app.measure {
        println!("complete drawn={} skipped={}", app.drawn, app.skipped);
    }
    Ok(())
}
