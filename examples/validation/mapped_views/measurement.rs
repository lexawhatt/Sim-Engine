//! Keep presentation, CPU work and asynchronous pass timestamps distinct.
use super::{Result, SceneData};
use sim_engine::{GpuTimingId, RenderStatus, WgpuRenderer};
use std::{
    collections::HashMap,
    time::{Duration, Instant},
};

fn percentiles(values: &[f64]) -> String {
    if values.is_empty() {
        return "unavailable".into();
    }
    let mut sorted = values.to_owned();
    sorted.sort_by(f64::total_cmp);
    let at = |p: usize| sorted[(sorted.len() * p).div_ceil(100) - 1];
    format!(
        "n={} p50={:.4} p95={:.4} p99={:.4}",
        sorted.len(),
        at(50),
        at(95),
        at(99)
    )
}

fn collect(renderer: &mut WgpuRenderer, times: &mut HashMap<GpuTimingId, f64>) {
    for sample in renderer.collect_gpu_timings().samples() {
        times.insert(sample.id(), sample.elapsed().as_secs_f64() * 1000.);
    }
}

pub(super) fn run(renderer: &mut WgpuRenderer, scene: &mut SceneData) -> Result<()> {
    if renderer.size() != (1920, 1080) {
        return Err("measurement requires a 1920x1080 physical surface".into());
    }
    for count in 0..=2 {
        scene.set_views(renderer, count)?;
        let bytes = scene.target_bytes();
        assert_eq!(bytes, count * 1920 * 1080 * 4);
        let mut cpu = Vec::new();
        let mut acquire = Vec::new();
        let mut upload = Vec::new();
        let mut prepare = Vec::new();
        let mut submit = Vec::new();
        let mut times = HashMap::new();
        let mut ids = Vec::new();
        let mut skips = 0;
        let mut drawn = 0;
        let before = renderer.gpu_timing_statistics();
        for attempt in 0..150 {
            collect(renderer, &mut times);
            let start = Instant::now();
            let reports = scene.draw(renderer, 0., None)?;
            let elapsed = start.elapsed().as_secs_f64() * 1000.;
            let main = reports.last().ok_or("missing surface")?;
            if main.status() != RenderStatus::Drawn {
                skips += 1;
                continue;
            }
            assert_eq!(reports.len(), count + 1);
            assert_eq!(main.surface_present_count(), 1);
            let calls = reports
                .iter()
                .map(|r| r.statistics().draw_calls())
                .sum::<usize>();
            let uploaded = reports
                .iter()
                .map(|r| r.statistics().upload_bytes())
                .sum::<usize>();
            let vertices = reports
                .iter()
                .map(|r| r.statistics().vertex_count())
                .sum::<usize>();
            let passes = reports.iter().map(|r| r.render_pass_count()).sum::<usize>();
            let retained = main.statistics();
            let cpu_bytes = retained.retained_cpu_bytes();
            let buffer_bytes = retained.retained_buffer_bytes();
            let texture_bytes = retained.texture_bytes();
            let wait = main.metrics().surface_acquire().as_secs_f64() * 1000.;
            let sum = |f: fn(sim_engine::RendererFrameMetrics) -> Duration| {
                reports
                    .iter()
                    .map(|r| f(r.metrics()).as_secs_f64() * 1000.)
                    .sum::<f64>()
            };
            let preparation = sum(|m| m.tessellation());
            let uploads = sum(|m| m.upload() + m.camera_uniform_upload());
            let encoding = sum(|m| m.encode_submit_present());
            let keys = reports
                .iter()
                .map(|r| r.gpu_timing_id())
                .collect::<Option<Vec<_>>>();
            println!(
                "sample views={count} attempt={attempt} drawn={drawn} warm={} cpu_ms={elapsed:.6} acquire_ms={wait:.6} prepare_ms={preparation:.6} upload_ms={uploads:.6} submit_ms={encoding:.6} calls={calls} vertices={vertices} passes={passes} upload_bytes={uploaded} target_bytes={bytes} main_cpu={cpu_bytes} main_buffers={buffer_bytes} main_textures={texture_bytes} ids={keys:?}",
                drawn >= 12
            );
            if drawn >= 12 {
                cpu.push(elapsed);
                acquire.push(wait);
                upload.push(uploads);
                prepare.push(preparation);
                submit.push(encoding);
                ids.push(keys);
            }
            drawn += 1;
            if cpu.len() == 90 {
                break;
            }
        }
        if cpu.len() != 90 {
            return Err("not enough confirmed presents".into());
        }
        let deadline = Instant::now() + Duration::from_secs(2);
        while renderer.gpu_timing_statistics().pending() > 0 && Instant::now() < deadline {
            collect(renderer, &mut times);
            std::thread::yield_now();
        }
        collect(renderer, &mut times);
        let mut gpu = Vec::new();
        for (i, keys) in ids.iter().enumerate() {
            let value = keys.as_ref().and_then(|keys| {
                keys.iter()
                    .map(|k| times.get(k).copied())
                    .sum::<Option<f64>>()
            });
            if let Some(v) = value {
                gpu.push(v);
            }
            println!("timestamps views={count} warm_index={i} sum_ms={value:?}");
        }
        let after = renderer.gpu_timing_statistics();
        let cache = renderer.frame_cache_statistics();
        println!(
            "summary views={count} target_bytes={bytes} drawn={drawn} skipped={skips} cpu_ms=[{}] acquire_ms=[{}] prepare_ms=[{}] upload_ms=[{}] submit_ms=[{}] gpu_pass_sum_ms=[{}] timer={:?} dropped={} missing={} cache_cpu={} cache_textures={} cache_uniforms={}",
            percentiles(&cpu),
            percentiles(&acquire),
            percentiles(&prepare),
            percentiles(&upload),
            percentiles(&submit),
            percentiles(&gpu),
            after.status(),
            after.dropped() - before.dropped(),
            cpu.len() - gpu.len(),
            cache.cpu_bytes(),
            cache.texture_bytes(),
            cache.uniform_bytes()
        );
    }
    // Dropping a host handle alone may leave a sampled view in the binding cache.
    for cycle in 0..12 {
        scene.set_views(renderer, 2)?;
        let reports = scene.draw(renderer, 0., None)?;
        assert_eq!(reports.len(), 3);
        assert_eq!(reports[2].status(), RenderStatus::Drawn);
        scene.set_views(renderer, 0)?;
        renderer.clear_frame_cache();
        assert_eq!(scene.target_bytes(), 0);
        let cache = renderer.frame_cache_statistics();
        assert_eq!(cache.texture_bytes(), 0);
        println!("closed cycle={cycle} live_target_bytes=0 cache_texture_bytes=0");
    }
    Ok(())
}
