//! Bounded dynamic ribbon workload. Keep the reference tessellation, camera and warmup together.
//! Pass --frames N to override the measured frame count after warmup.
use std::{
    error::Error,
    sync::Arc,
    time::{Duration, Instant},
};

use sim_engine::{
    Camera2d, DynamicMesh2d, DynamicVertex2d, Easing, Palette, RenderStatus, RendererFrameMetrics,
    RendererPresentMode, Tween, Vec2, WgpuRenderer, WgpuRendererOptions,
};
use winit::{
    application::ApplicationHandler,
    dpi::LogicalSize,
    event::WindowEvent,
    event_loop::{ActiveEventLoop, EventLoop},
    window::{Window, WindowId},
};

fn main() -> Result<(), Box<dyn Error>> {
    env_logger::init();

    let benchmark = dynamic_mesh_benchmark(std::env::args().skip(1))?;
    let mut application = RibbonBenchmark::new(benchmark);
    EventLoop::new()?.run_app(&mut application)?;
    if application.progress.drawn != benchmark.frame_count {
        return Err("dynamic mesh benchmark interrupted".into());
    }
    println!(
        "dynamic mesh benchmark: complete drawn={} skipped={} warmup={} warmup_skipped={}",
        application.progress.drawn,
        application.progress.skipped,
        benchmark.warmup_frames,
        application.progress.warmup_skipped
    );
    Ok(())
}

#[derive(Default)]
struct Progress {
    warmup_remaining: usize,
    warmup_skipped: usize,
    drawn: usize,
    skipped: usize,
}

impl Progress {
    // A failed acquire must consume neither warmup nor measured frames.
    fn measured_draw(&mut self, status: RenderStatus) -> bool {
        if self.warmup_remaining > 0 {
            if status == RenderStatus::Drawn {
                self.warmup_remaining -= 1;
            } else {
                self.warmup_skipped += 1;
            }
            return false;
        }
        if status != RenderStatus::Drawn {
            self.skipped += 1;
            return false;
        }
        self.drawn += 1;
        true
    }
}

struct RibbonBenchmark {
    window: Option<Arc<Window>>,
    renderer: Option<WgpuRenderer>,
    dynamic_mesh: Option<DynamicMesh2d>,
    present_mode: RendererPresentMode,
    camera: Camera2d,
    zoom: Tween<f32>,
    frame_metrics: FrameMetrics,
    benchmark: DynamicMeshBenchmark,
    progress: Progress,
    started_at: Instant,
    last_frame: Instant,
}

impl RibbonBenchmark {
    fn new(benchmark: DynamicMeshBenchmark) -> Self {
        let now = Instant::now();
        let camera = Camera2d::new(Vec2::ZERO, 2.2).expect("ribbon camera zoom is valid");
        Self {
            window: None,
            renderer: None,
            dynamic_mesh: None,
            present_mode: benchmark_present_mode(),
            camera,
            zoom: Tween::new(camera.zoom())
                .expect("ribbon camera zoom is a valid tween value")
                .to(2.8, Duration::from_millis(1800), Easing::EaseInOutCubic)
                .expect("ribbon target zoom is finite"),
            frame_metrics: FrameMetrics::default(),
            benchmark,
            progress: Progress {
                warmup_remaining: benchmark.warmup_frames,
                ..Progress::default()
            },
            started_at: now,
            last_frame: now,
        }
    }

    fn update_camera(&mut self, now: Instant) -> f32 {
        let dt = now.saturating_duration_since(self.last_frame);
        self.last_frame = now;

        let time_seconds = now.duration_since(self.started_at).as_secs_f32();
        if !self.zoom.is_active() {
            let target = if self.zoom.target() < 2.5 { 2.8 } else { 2.05 };
            self.zoom
                .set_target(target, Duration::from_millis(1800), Easing::EaseInOutCubic)
                .expect("ribbon zoom targets are finite");
        }

        // Dynamic triangles may not cross the full-surface clip volume.
        // The ribbon spans +/-260 by +/-63. Allow space for the animated
        // camera center (+/-18, +/-10), rotation (0.045 rad) and a margin.
        let (width, height) = self
            .renderer
            .as_ref()
            .expect("active renderer")
            .logical_size();
        let fitted_zoom = (width / 570.).min(height / 180.);
        let requested_zoom = self.zoom.update(dt).expect("finite zoom interpolation");
        self.camera
            .set_zoom(requested_zoom.min(fitted_zoom))
            .expect("ribbon zoom tween stays positive");
        self.camera
            .set_center(Vec2::new(
                (time_seconds * 0.35).sin() * 18.0,
                (time_seconds * 0.28).cos() * 10.0,
            ))
            .expect("ribbon camera center stays finite");
        self.camera
            .set_rotation((time_seconds * 0.18).sin() * 0.045)
            .expect("ribbon camera rotation stays finite");

        time_seconds
    }
}

impl ApplicationHandler for RibbonBenchmark {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }

        let attributes = Window::default_attributes()
            .with_title("Sim;Engine - Dynamic mesh benchmark")
            .with_inner_size(LogicalSize::new(1280.0, 720.0));
        let window = Arc::new(event_loop.create_window(attributes).expect("create window"));
        let size = window.inner_size();
        let scale_factor = window.scale_factor();
        println!("dynamic mesh present mode: {:?}", self.present_mode);
        let renderer_options = WgpuRendererOptions::new(self.present_mode, scale_factor)
            .expect("window scale factor is valid");

        let mut renderer = pollster::block_on(WgpuRenderer::new_with_options(
            window.clone(),
            size.width.max(1),
            size.height.max(1),
            renderer_options,
        ))
        .expect("create renderer");
        let notify_window = Arc::clone(&window);
        renderer.set_pre_present_notify(move || notify_window.pre_present_notify());

        self.dynamic_mesh = Some(
            renderer
                .create_dynamic_mesh(&build_dynamic_mesh_vertices(0.0, self.benchmark.segments))
                .expect("ribbon dynamic mesh vertices are valid"),
        );
        println!(
            "dynamic mesh benchmark: {} measured frames after {} warmup frames, {} segments / {} vertices",
            self.benchmark.frame_count,
            self.benchmark.warmup_frames,
            self.benchmark.segments,
            self.benchmark.segments * 6,
        );
        self.window = Some(window);
        self.renderer = Some(renderer);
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
            WindowEvent::Resized(size) => {
                if let Some(renderer) = self.renderer.as_mut() {
                    renderer
                        .resize_with_scale_factor(size.width, size.height, window.scale_factor())
                        .expect("window scale factor is valid");
                }
            }
            WindowEvent::ScaleFactorChanged { scale_factor, .. } => {
                if let Some(renderer) = self.renderer.as_mut() {
                    renderer
                        .set_scale_factor(scale_factor)
                        .expect("window scale factor is valid");
                }
            }
            WindowEvent::RedrawRequested => {
                let size = window.inner_size();
                if size.width == 0 || size.height == 0 {
                    return;
                }
                let frame_started_at = Instant::now();
                if self.progress.warmup_remaining == 0 {
                    self.frame_metrics
                        .report_started_at
                        .get_or_insert(frame_started_at);
                }
                let time_seconds = self.update_camera(frame_started_at);
                let (Some(renderer), Some(mesh)) = (&mut self.renderer, &mut self.dynamic_mesh)
                else {
                    return;
                };
                let vertices = build_dynamic_mesh_vertices(time_seconds, self.benchmark.segments);
                let scene_duration = frame_started_at.elapsed();
                let update = renderer
                    .update_dynamic_mesh_with_metrics(mesh, &vertices)
                    .expect("update benchmark ribbon");
                let report = renderer
                    .render_dynamic_mesh_with_metrics(
                        mesh,
                        Palette::sim().background(),
                        &self.camera,
                    )
                    .expect("draw benchmark ribbon");
                let completed = Instant::now();
                if self.progress.measured_draw(report.status()) {
                    let finished = self.progress.drawn == self.benchmark.frame_count;
                    self.frame_metrics.record(
                        completed,
                        scene_duration,
                        report.metrics(),
                        mesh.vertex_count() / 3,
                        update.upload(),
                        finished,
                    );
                    if finished {
                        event_loop.exit();
                        return;
                    }
                }
                window.request_redraw();
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(window) = self.window.as_ref() {
            window.request_redraw();
        }
    }
}

fn benchmark_present_mode() -> RendererPresentMode {
    match std::env::var("SIM_ENGINE_PRESENT_MODE") {
        Ok(value) if value == "no-vsync" || value == "novsync" || value == "immediate" => {
            RendererPresentMode::NoVsync
        }
        _ => RendererPresentMode::Vsync,
    }
}

#[derive(Clone, Copy)]
struct DynamicMeshBenchmark {
    frame_count: usize,
    warmup_frames: usize,
    segments: usize,
}

fn dynamic_mesh_benchmark(
    mut arguments: impl Iterator<Item = String>,
) -> Result<DynamicMeshBenchmark, Box<dyn Error>> {
    const DEFAULT_SEGMENTS: usize = 160;
    let mut frame_count = std::env::var("SIM_ENGINE_DYNAMIC_MESH_BENCHMARK_FRAMES")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|count| *count > 0)
        .unwrap_or(600);
    while let Some(argument) = arguments.next() {
        match argument.as_str() {
            "--frames" => {
                frame_count = arguments
                    .next()
                    .ok_or("--frames needs a count")?
                    .parse::<std::num::NonZeroUsize>()?
                    .get()
            }
            _ => return Err(format!("unknown option: {argument}").into()),
        }
    }
    let warmup_frames = std::env::var("SIM_ENGINE_DYNAMIC_MESH_BENCHMARK_WARMUP_FRAMES")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(120);
    let segments = std::env::var("SIM_ENGINE_DYNAMIC_MESH_SEGMENTS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|count| (1..=1_000_000).contains(count))
        .unwrap_or(DEFAULT_SEGMENTS);
    Ok(DynamicMeshBenchmark {
        frame_count,
        warmup_frames,
        segments,
    })
}

#[derive(Default)]
struct FrameMetrics {
    report_started_at: Option<Instant>,
    frames: usize,
    total_scene_duration: Duration,
    total_renderer_cpu_duration: Duration,
    total_tessellation_duration: Duration,
    total_upload_duration: Duration,
    total_camera_uniform_upload_duration: Duration,
    total_surface_acquire_duration: Duration,
    total_encode_submit_present_duration: Duration,
    total_dynamic_mesh_update_duration: Duration,
}

impl FrameMetrics {
    fn record(
        &mut self,
        completed: Instant,
        scene_duration: Duration,
        renderer_metrics: RendererFrameMetrics,
        triangles: usize,
        dynamic_mesh_update: Duration,
        force_report: bool,
    ) {
        let geometry_mode = if renderer_metrics.geometry_reused() {
            "prepared"
        } else if renderer_metrics.geometry_streamed() {
            "streamed GPU"
        } else {
            "streaming"
        };
        self.frames += 1;
        self.total_scene_duration += scene_duration;
        self.total_renderer_cpu_duration += renderer_metrics.total_cpu();
        self.total_tessellation_duration += renderer_metrics.tessellation();
        self.total_upload_duration += renderer_metrics.upload();
        self.total_camera_uniform_upload_duration += renderer_metrics.camera_uniform_upload();
        self.total_surface_acquire_duration += renderer_metrics.surface_acquire();
        self.total_encode_submit_present_duration += renderer_metrics.encode_submit_present();
        self.total_dynamic_mesh_update_duration += dynamic_mesh_update;

        let report_duration = completed.saturating_duration_since(
            self.report_started_at
                .expect("measurement interval started"),
        );
        if report_duration < Duration::from_secs(1) && !force_report {
            return;
        }

        let fps = self.frames as f64 / report_duration.as_secs_f64();
        let average_frame_ms = report_duration.as_secs_f64() * 1000.0 / self.frames as f64;
        let average_scene_ms =
            self.total_scene_duration.as_secs_f64() * 1000.0 / self.frames as f64;
        let average_renderer_cpu_ms =
            self.total_renderer_cpu_duration.as_secs_f64() * 1000.0 / self.frames as f64;
        let average_tessellation_ms =
            self.total_tessellation_duration.as_secs_f64() * 1000.0 / self.frames as f64;
        let average_upload_ms =
            self.total_upload_duration.as_secs_f64() * 1000.0 / self.frames as f64;
        let average_camera_uniform_upload_ms =
            self.total_camera_uniform_upload_duration.as_secs_f64() * 1000.0 / self.frames as f64;
        let average_surface_acquire_ms =
            self.total_surface_acquire_duration.as_secs_f64() * 1000.0 / self.frames as f64;
        let average_encode_submit_present_ms =
            self.total_encode_submit_present_duration.as_secs_f64() * 1000.0 / self.frames as f64;
        let average_dynamic_mesh_update_ms =
            self.total_dynamic_mesh_update_duration.as_secs_f64() * 1000.0 / self.frames as f64;
        let other_ms = (average_frame_ms
            - average_scene_ms
            - average_dynamic_mesh_update_ms
            - average_renderer_cpu_ms)
            .max(0.0);

        println!(
            "ribbon fps: {fps:.1}, avg frame: {average_frame_ms:.2} ms, scene: {average_scene_ms:.2} ms, renderer cpu: {average_renderer_cpu_ms:.2} ms, tessellate: {average_tessellation_ms:.2} ms, geometry upload: {average_upload_ms:.2} ms, dynamic update: {average_dynamic_mesh_update_ms:.2} ms, camera upload: {average_camera_uniform_upload_ms:.3} ms, acquire/wait: {average_surface_acquire_ms:.2} ms, submit/present cpu: {average_encode_submit_present_ms:.2} ms, other incl. skips: {other_ms:.2} ms, geometry: {geometry_mode}, triangles: {triangles}"
        );

        *self = Self {
            report_started_at: Some(completed),
            ..Self::default()
        };
    }
}

fn build_dynamic_mesh_vertices(time_seconds: f32, segments: usize) -> Vec<DynamicVertex2d> {
    let palette = Palette::sim();
    let start_color = palette.primary().with_alpha(0.9);
    let end_color = palette.accent().with_alpha(0.9);
    let mut vertices = Vec::with_capacity(segments * 6);
    let mut x_start = -260.0;
    let mut y_start = dynamic_wave_height(x_start, time_seconds);
    for index in 0..segments {
        let amount_start = index as f32 / segments as f32;
        let amount_end = (index + 1) as f32 / segments as f32;
        let x_end = -260.0 + amount_end * 520.0;
        let y_end = dynamic_wave_height(x_end, time_seconds);
        let half_width = 3.0
            + (amount_start * std::f32::consts::TAU + time_seconds)
                .sin()
                .abs()
                * 2.0;
        let top_start = Vec2::new(x_start, y_start - half_width);
        let bottom_start = Vec2::new(x_start, y_start + half_width);
        let top_end = Vec2::new(x_end, y_end - half_width);
        let bottom_end = Vec2::new(x_end, y_end + half_width);
        let top_start =
            DynamicVertex2d::new(top_start, 1.5, start_color).expect("finite dynamic mesh vertex");
        let bottom_start = DynamicVertex2d::new(bottom_start, 1.5, start_color)
            .expect("finite dynamic mesh vertex");
        let top_end =
            DynamicVertex2d::new(top_end, 1.5, end_color).expect("finite dynamic mesh vertex");
        let bottom_end =
            DynamicVertex2d::new(bottom_end, 1.5, end_color).expect("finite dynamic mesh vertex");
        vertices.extend([
            top_start,
            bottom_start,
            top_end,
            top_end,
            bottom_start,
            bottom_end,
        ]);
        x_start = x_end;
        y_start = y_end;
    }
    vertices
}

fn dynamic_wave_height(x: f32, time_seconds: f32) -> f32 {
    (x * 0.045 + time_seconds * 2.0).sin() * 42.0 + (x * 0.018 - time_seconds * 0.8).cos() * 16.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use sim_engine::RendererSurfaceStatus;

    #[test]
    fn missed_acquires_never_advance_warmup_or_measurement() {
        let mut progress = Progress {
            warmup_remaining: 1,
            ..Progress::default()
        };
        let skipped = RenderStatus::Skipped(RendererSurfaceStatus::Timeout);
        assert!(!progress.measured_draw(skipped));
        assert_eq!(progress.warmup_remaining, 1);
        assert!(!progress.measured_draw(RenderStatus::Drawn));
        assert!(!progress.measured_draw(skipped));
        assert_eq!(progress.drawn, 0);
        assert!(progress.measured_draw(RenderStatus::Drawn));
        assert_eq!(
            (progress.drawn, progress.skipped, progress.warmup_skipped),
            (1, 1, 1)
        );
    }

    #[test]
    fn frame_override_requires_a_positive_count() {
        let parse = |count: &str| {
            dynamic_mesh_benchmark(["--frames".to_owned(), count.to_owned()].into_iter())
        };
        assert_eq!(parse("3").unwrap().frame_count, 3);
        assert!(parse("0").is_err());
    }
}
