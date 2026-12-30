//! Bounded renderer fixture for a host-simulated supernova remnant.
//!
//! The workload exercises a low-resolution
//! scalar gas layer plus budgeted instanced ejecta and a black-hole marker.
//! --frames N limits confirmed surface frames. --recovery-smoke has a fixed schedule.

use std::{
    error::Error,
    sync::Arc,
    time::{Duration, Instant},
};

use sim_engine::{
    Camera2d, Color, ColorMap, ColorStop, LayeredVisualizationOptions, LayeredVisualizationReport,
    ParticleField2d, ParticleInstance2d, ParticleRenderBudget, RenderStatus, RenderTarget2d,
    RendererPresentMode, ScalarField, ScalarFieldTexture, Vec2, WgpuRenderer, WgpuRendererOptions,
};
use winit::{
    application::ApplicationHandler,
    dpi::LogicalSize,
    event::{ElementState, WindowEvent},
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    keyboard::{KeyCode, PhysicalKey},
    window::{Window, WindowId},
};

const FIELD_WIDTH: usize = 384;
const FIELD_HEIGHT: usize = 216;
const TARGET_SCALE: u32 = 2;
const TARGET_FRAME_INTERVAL: Duration = Duration::from_nanos(8_333_333);
const GAS_UPDATE_INTERVAL: u64 = 4;
const MAX_PARTICLE_UPDATES_PER_FRAME: usize = 12_500;
const DEFAULT_PARTICLE_COUNT: usize = 100_000;
const DEFAULT_VISIBLE_BUDGET: usize = 30_000;

fn main() -> Result<(), Box<dyn Error>> {
    env_logger::init();
    let options = Options::parse(std::env::args().skip(1))?;
    let mut app = StarRemnantApp::new(options);
    EventLoop::new()?.run_app(&mut app)?;
    if app
        .options
        .frame_limit
        .is_some_and(|limit| app.frame_index < limit)
        || (app.options.recovery_smoke && app.recovery_count != 2)
    {
        return Err("star stress benchmark interrupted".into());
    }
    println!(
        "star stress: drawn={} skipped={}",
        app.frame_index, app.skipped
    );
    Ok(())
}

#[derive(Default)]
struct Options {
    uncapped: bool,
    recovery_smoke: bool,
    frame_limit: Option<u64>,
}

impl Options {
    fn parse(mut arguments: impl Iterator<Item = String>) -> Result<Self, Box<dyn Error>> {
        let mut options = Self::default();
        while let Some(argument) = arguments.next() {
            match argument.as_str() {
                "--benchmark" | "--uncapped" => options.uncapped = true,
                "--recovery-smoke" => options.recovery_smoke = true,
                "--frames" => {
                    options.frame_limit = Some(
                        arguments
                            .next()
                            .ok_or("--frames needs a count")?
                            .parse::<std::num::NonZeroU64>()?
                            .get(),
                    )
                }
                _ => return Err(format!("unknown option: {argument}").into()),
            }
        }
        if options.recovery_smoke && options.frame_limit.is_some() {
            return Err("--recovery-smoke has its own frame count, omit --frames".into());
        }
        Ok(options)
    }
}

struct StarRemnantApp {
    window: Option<Arc<Window>>,
    renderer: Option<WgpuRenderer>,
    gas_texture: Option<ScalarFieldTexture>,
    composite_target: Option<RenderTarget2d>,
    particles: Option<ParticleField2d>,
    color_map: ColorMap,
    visualization_options: LayeredVisualizationOptions,
    camera: Camera2d,
    particle_count: usize,
    visible_budget: usize,
    frame_index: u64,
    started_at: Instant,
    previous_frame_at: Instant,
    next_frame_at: Instant,
    playing: bool,
    options: Options,
    skipped: u64,
    recovery_count: usize,
    metrics: StressMetrics,
}

impl StarRemnantApp {
    fn new(options: Options) -> Self {
        let now = Instant::now();
        let particle_count = bounded_env("SIM_ENGINE_STAR_PARTICLES", DEFAULT_PARTICLE_COUNT);
        let visible_budget = bounded_env("SIM_ENGINE_STAR_VISIBLE_BUDGET", DEFAULT_VISIBLE_BUDGET)
            .min(particle_count + 1);
        let color_map = ColorMap::new(vec![
            ColorStop::new(0.0, Color::rgba(0.002, 0.004, 0.015, 1.0)).unwrap(),
            ColorStop::new(0.22, Color::rgba(0.03, 0.02, 0.12, 1.0)).unwrap(),
            ColorStop::new(0.50, Color::rgba(0.35, 0.025, 0.08, 1.0)).unwrap(),
            ColorStop::new(0.78, Color::rgba(0.95, 0.20, 0.025, 1.0)).unwrap(),
            ColorStop::new(1.0, Color::rgba(1.0, 0.92, 0.52, 1.0)).unwrap(),
        ])
        .unwrap();
        Self {
            window: None,
            renderer: None,
            gas_texture: None,
            composite_target: None,
            particles: None,
            color_map,
            visualization_options: LayeredVisualizationOptions::new(
                (0.0, 1.0),
                Color::BLACK,
                Color::BLACK,
            )
            .unwrap(),
            camera: Camera2d::new(Vec2::ZERO, 1.35).unwrap(),
            particle_count,
            visible_budget,
            frame_index: 0,
            started_at: now,
            previous_frame_at: now,
            next_frame_at: now,
            playing: true,
            options,
            skipped: 0,
            recovery_count: 0,
            metrics: StressMetrics::new(now),
        }
    }

    fn time_seconds(&self, now: Instant) -> f32 {
        if self.playing {
            now.saturating_duration_since(self.started_at).as_secs_f32()
        } else {
            self.previous_frame_at
                .saturating_duration_since(self.started_at)
                .as_secs_f32()
        }
    }

    fn target_size(width: u32, height: u32) -> (u32, u32) {
        (
            (width / TARGET_SCALE).max(1),
            (height / TARGET_SCALE).max(1),
        )
    }

    fn recreate_target(&mut self, width: u32, height: u32) {
        let Some(renderer) = self.renderer.as_ref() else {
            return;
        };
        let (width, height) = Self::target_size(width, height);
        self.composite_target = Some(
            renderer
                .create_render_target(width, height)
                .expect("bounded target fits the active device"),
        );
    }

    fn update_visual_state(&mut self, time: f32) -> (Duration, Duration) {
        let mut gas_update = Duration::ZERO;
        if self.frame_index.is_multiple_of(GAS_UPDATE_INTERVAL) {
            let started = Instant::now();
            let field = build_gas_field(time);
            if let (Some(renderer), Some(texture)) =
                (self.renderer.as_ref(), self.gas_texture.as_mut())
            {
                renderer
                    .update_scalar_field_texture(texture, field)
                    .expect("generated scalar field remains finite");
            }
            gas_update = started.elapsed();
        }

        let started = Instant::now();
        let update_slices = self.particle_count.div_ceil(MAX_PARTICLE_UPDATES_PER_FRAME);
        let slice = self.frame_index as usize % update_slices;
        let slice_size = self.particle_count.div_ceil(update_slices);
        let first = slice * slice_size;
        let end = (first + slice_size).min(self.particle_count);
        if first < end {
            let replacement: Vec<_> = (first..end)
                .map(|index| ejecta_particle(index, time))
                .collect();
            if let (Some(renderer), Some(field)) = (self.renderer.as_ref(), self.particles.as_mut())
            {
                renderer
                    .update_particle_field_range(field, first, &replacement)
                    .expect("particle slice remains inside the retained field");
            }
        }
        (gas_update, started.elapsed())
    }

    fn recreate_renderer_resources(&mut self) -> Duration {
        let started = Instant::now();
        let old_gas = self
            .gas_texture
            .take()
            .expect("recovery needs a gas texture");
        let old_target = self
            .composite_target
            .take()
            .expect("recovery needs a render target");
        let old_particles = self
            .particles
            .take()
            .expect("recovery needs a particle field");
        let renderer = self.renderer.as_mut().expect("recovery needs a renderer");
        pollster::block_on(renderer.recover_device_and_surface())
            .expect("recover renderer device and surface");
        let gas = renderer
            .restore_scalar_field_texture(&old_gas)
            .expect("restore scalar field on replacement device");
        let particles = renderer
            .restore_particle_field(&old_particles)
            .expect("restore particles on replacement device");
        let target = renderer
            .restore_render_target(&old_target)
            .expect("restore empty target on replacement device");
        self.gas_texture = Some(gas);
        self.composite_target = Some(target);
        self.particles = Some(particles);
        self.recovery_count += 1;
        let now = Instant::now();
        self.metrics = StressMetrics::new(now);
        started.elapsed()
    }
}

impl ApplicationHandler for StarRemnantApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let attributes = Window::default_attributes()
            .with_title("Sim;Engine Star Remnant Stress")
            .with_inner_size(LogicalSize::new(1280.0, 720.0));
        let window = Arc::new(
            event_loop
                .create_window(attributes)
                .expect("create stress window"),
        );
        let size = window.inner_size();
        let present_mode = if self.options.uncapped {
            RendererPresentMode::NoVsync
        } else {
            RendererPresentMode::Vsync
        };
        let options = WgpuRendererOptions::new(present_mode, window.scale_factor()).unwrap();
        let mut renderer = pollster::block_on(WgpuRenderer::new_with_options(
            window.clone(),
            size.width.max(1),
            size.height.max(1),
            options,
        ))
        .expect("create stress renderer");
        let notify_window = Arc::clone(&window);
        renderer.set_pre_present_notify(move || notify_window.pre_present_notify());
        let gas_texture = renderer
            .create_scalar_field_texture(build_gas_field(0.0))
            .expect("create gas texture");
        let mut instances: Vec<_> = (0..self.particle_count)
            .map(|index| ejecta_particle(index, 0.0))
            .collect();
        instances.push(black_hole_particle());
        let instance_bytes = ParticleRenderBudget::INSTANCE_BYTES;
        let budget = ParticleRenderBudget::new(
            self.visible_budget,
            instances
                .len()
                .saturating_add(self.visible_budget)
                .saturating_mul(instance_bytes),
            self.visible_budget * instance_bytes,
            self.visible_budget * instance_bytes,
        )
        .and_then(|budget| budget.with_max_visibility_checks(self.visible_budget))
        .expect("stress budget fits particles");
        let particles = renderer
            .create_particle_field_with_budget(&instances, budget)
            .expect("create budgeted particle field");
        let (target_width, target_height) = Self::target_size(size.width, size.height);
        let target = renderer
            .create_render_target(target_width, target_height)
            .expect("create low-resolution composite target");
        println!(
            "star stress: {} retained particles, {} visible cap, {}x{} field, {}x{} target",
            self.particle_count + 1,
            self.visible_budget,
            FIELD_WIDTH,
            FIELD_HEIGHT,
            target_width,
            target_height
        );
        self.window = Some(window.clone());
        self.renderer = Some(renderer);
        self.gas_texture = Some(gas_texture);
        self.composite_target = Some(target);
        self.particles = Some(particles);
        let now = Instant::now();
        self.started_at = now;
        self.previous_frame_at = now;
        self.next_frame_at = now;
        self.metrics = StressMetrics::new(now);
        window.request_redraw();
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        window_id: WindowId,
        event: WindowEvent,
    ) {
        let Some(window) = self.window.clone() else {
            return;
        };
        if window.id() != window_id {
            return;
        }
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::KeyboardInput { event, .. } if event.state == ElementState::Pressed => {
                match event.physical_key {
                    PhysicalKey::Code(KeyCode::Escape) => event_loop.exit(),
                    PhysicalKey::Code(KeyCode::Space) => self.playing = !self.playing,
                    PhysicalKey::Code(KeyCode::KeyR) if !self.options.recovery_smoke => {
                        let elapsed = self.recreate_renderer_resources();
                        println!(
                            "star stress: renderer/surface recovery {} completed in {:.1} ms",
                            self.recovery_count,
                            elapsed.as_secs_f64() * 1000.0
                        );
                    }
                    _ => {}
                }
            }
            WindowEvent::Resized(size) => {
                if let Some(renderer) = self.renderer.as_mut()
                    && let Err(error) = renderer.resize(size.width, size.height)
                {
                    eprintln!("resize rejected: {error}");
                }
                self.recreate_target(size.width, size.height);
                window.request_redraw();
            }
            WindowEvent::ScaleFactorChanged { scale_factor, .. } => {
                if let Some(renderer) = self.renderer.as_mut() {
                    let size = window.inner_size();
                    renderer
                        .resize_with_scale_factor(size.width, size.height, scale_factor)
                        .expect("window scale is finite");
                    self.recreate_target(size.width, size.height);
                }
            }
            WindowEvent::RedrawRequested => {
                let frame_started = Instant::now();
                let time = self.time_seconds(frame_started);
                let (gas_update, particle_update) = self.update_visual_state(time);
                let (Some(renderer), Some(gas), Some(target), Some(particles)) = (
                    self.renderer.as_mut(),
                    self.gas_texture.as_ref(),
                    self.composite_target.as_ref(),
                    self.particles.as_mut(),
                ) else {
                    return;
                };
                let report = renderer
                    .render_layered_visualization(
                        target,
                        gas,
                        &self.color_map,
                        particles,
                        &self.camera,
                        self.visualization_options,
                    )
                    .expect("render bounded layered visualization");
                if report.status() == RenderStatus::Drawn {
                    self.frame_index += 1;
                    self.previous_frame_at = frame_started;
                    let finished = self.options.frame_limit == Some(self.frame_index);
                    let recover =
                        self.options.recovery_smoke && self.frame_index.is_multiple_of(240);
                    if let Some(title) = self.metrics.record(
                        Instant::now(),
                        gas_update,
                        particle_update,
                        report,
                        (particles, gas, target),
                        finished || recover,
                    ) {
                        window.set_title(&title);
                    }
                    if finished {
                        event_loop.exit();
                        return;
                    }
                    if recover {
                        let elapsed = self.recreate_renderer_resources();
                        println!(
                            "star stress: renderer/surface recovery {} completed in {:.1} ms",
                            self.recovery_count,
                            elapsed.as_secs_f64() * 1000.0
                        );
                        if self.recovery_count == 2 {
                            println!("star stress: recovery smoke passed");
                            event_loop.exit();
                            return;
                        }
                    }
                } else {
                    self.skipped += 1;
                }
                if self.options.uncapped {
                    window.request_redraw();
                    event_loop.set_control_flow(ControlFlow::Poll);
                } else {
                    self.next_frame_at = frame_started + TARGET_FRAME_INTERVAL;
                    event_loop.set_control_flow(ControlFlow::WaitUntil(self.next_frame_at));
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if self.options.uncapped || Instant::now() >= self.next_frame_at {
            if let Some(window) = self.window.as_ref() {
                window.request_redraw();
            }
        } else {
            event_loop.set_control_flow(ControlFlow::WaitUntil(self.next_frame_at));
        }
    }
}

struct StressMetrics {
    started: Instant,
    frames: usize,
    renderer_cpu: Duration,
    gas_update: Duration,
    particle_update: Duration,
}

impl StressMetrics {
    fn new(now: Instant) -> Self {
        Self {
            started: now,
            frames: 0,
            renderer_cpu: Duration::ZERO,
            gas_update: Duration::ZERO,
            particle_update: Duration::ZERO,
        }
    }

    fn record(
        &mut self,
        now: Instant,
        gas_update: Duration,
        particle_update: Duration,
        report: LayeredVisualizationReport,
        resources: (&ParticleField2d, &ScalarFieldTexture, &RenderTarget2d),
        force_report: bool,
    ) -> Option<String> {
        let (particles, gas, target) = resources;
        self.frames += 1;
        self.renderer_cpu += report.metrics().total_cpu();
        self.gas_update += gas_update;
        self.particle_update += particle_update;
        let elapsed = now.saturating_duration_since(self.started);
        if elapsed < Duration::from_secs(1) && !force_report {
            return None;
        }
        let frames = self.frames as f64;
        let fps = frames / elapsed.as_secs_f64();
        // Wall time between reports includes skipped attempts, per-frame CPU averages do not.
        let frame_ms = elapsed.as_secs_f64() * 1000.0 / frames;
        let renderer_ms = self.renderer_cpu.as_secs_f64() * 1000.0 / frames;
        let gas_ms = self.gas_update.as_secs_f64() * 1000.0 / frames;
        let particle_ms = self.particle_update.as_secs_f64() * 1000.0 / frames;
        let stats = particles.statistics();
        let cpu_mb =
            (particles.cpu_allocation_bytes() + gas.recovery_memory_bytes()) as f64 / 1_048_576.0;
        let gpu_mb = (particles.gpu_allocation_bytes()
            + gas.gpu_allocation_bytes()
            + target.allocation_bytes()) as f64
            / 1_048_576.0;
        println!(
            "star stress: {fps:.1} fps, frame {frame_ms:.2} ms, renderer {renderer_ms:.2} ms, gas update {gas_ms:.2} ms, particle prep {particle_ms:.2} ms, checked {}, rendered {}, budget-limited {}, CPU {:.1} MiB, bounded GPU {:.1} MiB",
            stats.visibility_checked(),
            stats.rendered(),
            stats.budget_limited(),
            cpu_mb,
            gpu_mb
        );
        let title = format!("Sim;Engine Star Remnant | {fps:.1} FPS | render {renderer_ms:.2} ms");
        *self = Self::new(now);
        Some(title)
    }
}

fn build_gas_field(time: f32) -> ScalarField {
    let mut values = Vec::with_capacity(FIELD_WIDTH * FIELD_HEIGHT);
    for y in 0..FIELD_HEIGHT {
        let py = (y as f32 / (FIELD_HEIGHT - 1) as f32 - 0.5) * 2.0;
        for x in 0..FIELD_WIDTH {
            let px = (x as f32 / (FIELD_WIDTH - 1) as f32 - 0.5) * 3.2;
            let radius = (px * px + py * py).sqrt();
            let angle = py.atan2(px);
            let shell =
                (-((radius - 0.62 - (angle * 5.0 + time * 0.4).sin() * 0.08) / 0.18).powi(2)).exp();
            let plume = ((angle * 7.0 - radius * 9.0 + time * 0.7).sin() * 0.5 + 0.5)
                * (-radius * 1.3).exp();
            let cavity = (radius / 0.16).clamp(0.0, 1.0);
            values.push((shell * 0.78 + plume * 0.35).clamp(0.0, 1.0) * cavity);
        }
    }
    ScalarField::new(FIELD_WIDTH, FIELD_HEIGHT, values).unwrap()
}

fn ejecta_particle(index: usize, time: f32) -> ParticleInstance2d {
    let phase = index as f32 * 2.399_963_1;
    let lane = (index % 997) as f32 / 996.0;
    let radius = 48.0 + lane.sqrt() * 275.0 + (phase * 0.71 + time * 0.18).sin() * 14.0;
    let angle = phase + time * (0.025 + (index % 13) as f32 * 0.0015);
    let position = Vec2::new(angle.cos() * radius, angle.sin() * radius * 0.58);
    let heat = 1.0 - lane;
    ParticleInstance2d::new(
        position,
        0.7 + heat * 1.8,
        Color::rgba(1.0, 0.12 + heat * 0.55, 0.025, 0.10 + heat * 0.42),
        lane * 4.0,
    )
    .unwrap()
}

fn black_hole_particle() -> ParticleInstance2d {
    ParticleInstance2d::new(Vec2::ZERO, 22.0, Color::BLACK, 10.0).unwrap()
}

fn bounded_env(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .filter(|value| (1..=1_000_000).contains(value))
        .unwrap_or(default)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recovery_and_explicit_frame_limits_have_separate_schedules() {
        let parse = |args: &[&str]| Options::parse(args.iter().map(|s| s.to_string()));
        let options = parse(&["--benchmark", "--frames", "3"]).unwrap();
        assert!(options.uncapped);
        assert_eq!(options.frame_limit, Some(3));
        assert!(
            parse(&["--recovery-smoke", "--uncapped"])
                .unwrap()
                .recovery_smoke
        );
        assert!(parse(&["--frames", "0"]).is_err());
        assert!(parse(&["--frames", "10", "--recovery-smoke"]).is_err());
    }
}
