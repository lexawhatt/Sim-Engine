//! Independent pixel probes against the public composer. Readback occurs only
//! in this mode, never when compositing the interactive or measured views.
use super::{Result, scene::opening};
use sim_engine::{
    BlendMode, Camera2d, CaptureCorrelation, Color, ColorMap, DeviceRecoveryStatus, FrameBudget,
    FrameBudgetResource, FrameComposerError, FramePassOptions, ImageBudget, ImageError,
    ImageSampling, ImageTexelRect, ImageVertex2d, LogicalScreenPosition, Rect, RenderTarget2d,
    RenderTargetBudget, RenderTargetCapture, RenderTargetLifecycleError, ScalarField,
    ScalarFieldSampling, Scene, ShapeStyle, Vec2, WgpuRenderer, WorldSprite2d,
};
use std::time::Duration;

fn capture(renderer: &WgpuRenderer, target: &RenderTarget2d) -> Result<RenderTargetCapture> {
    Ok(renderer.capture_render_target(
        target,
        CaptureCorrelation {
            frame_id: 1,
            texture_revision: 1,
        },
        64 << 20,
        Duration::from_secs(4),
    )?)
}

fn pixel(snapshot: &RenderTargetCapture, x: u32, y: u32) -> [u8; 4] {
    let offset = ((y * snapshot.size().0 + x) * 4) as usize;
    let mut rgba: [u8; 4] = snapshot.pixels()[offset..offset + 4].try_into().unwrap();
    match snapshot.format() {
        wgpu::TextureFormat::Bgra8UnormSrgb => rgba.swap(0, 2),
        wgpu::TextureFormat::Rgba8UnormSrgb => (),
        other => panic!("this byte oracle requires an sRGB target, got {other:?}"),
    }
    rgba
}

fn expect(actual: [u8; 4], expected: [u8; 4]) {
    assert!(
        actual
            .into_iter()
            .zip(expected)
            .all(|(a, b)| a.abs_diff(b) <= 3),
        "pixel {actual:?}, expected {expected:?}"
    );
}

pub(super) fn verify(renderer: &mut WgpuRenderer) -> Result<()> {
    let original = renderer.size();
    let scale = renderer.scale_factor();
    renderer.resize_with_scale_factor(640, 360, 1.)?;
    let mut out = renderer.create_render_target(640, 360)?;
    let cache_budget = renderer
        .frame_cache_budget()
        .with_upload_staging_bytes(128 << 10);
    renderer.set_frame_cache_budget(cache_budget);
    verify_texture_reads(renderer, &out)?;
    verify_scalar_order(renderer, &out)?;
    verify_streaming_clips(renderer, &out)?;
    let mut atlas = renderer.create_image_rgba8(
        4,
        1,
        vec![
            255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255,
        ],
        ImageBudget::default(),
    )?;
    let tile = |x| ImageTexelRect::new(x, 0, 1, 1).unwrap();
    let sprite = |x, position| {
        WorldSprite2d::new(tile(x), position, Vec2::new(40., 40.), Vec2::splat(0.5), 0.).unwrap()
    };
    let mut sprites = Vec::with_capacity(1000);
    for i in 0..998 {
        let pos = Vec2::new((i % 50) as f32 * 10. - 250., (i / 50) as f32 * 4. + 60.);
        sprites.push(WorldSprite2d::new(
            tile(1),
            pos,
            Vec2::splat(3.),
            Vec2::splat(0.5),
            0.,
        )?);
    }
    sprites.push(sprite(0, Vec2::ZERO).with_tint(Color::WHITE.with_alpha(0.5))?);
    sprites.push(sprite(2, Vec2::ZERO).with_tint(Color::WHITE.with_alpha(0.5))?);
    let mut batch = renderer.create_world_sprite_batch(&atlas, &sprites, 1000)?;
    let options = FramePassOptions::default();
    let camera = Camera2d::new(Vec2::ZERO, 1.)?;
    assert!(matches!(
        renderer.update_world_sprite_batch(&atlas, &mut batch, &[sprite(4, Vec2::ZERO)]),
        Err(ImageError::InvalidSprite)
    ));
    assert_eq!(batch.sprite_count(), 1000);
    assert_eq!(
        renderer.update_world_sprite_batch(&atlas, &mut batch, &sprites)?,
        0
    );
    let mut rejected = renderer.begin_frame(
        Color::BLACK,
        FrameBudget::new(8, 1000, 5999, 10000, 10 << 20, 1),
    )?;
    assert!(matches!(
        rejected.draw_world_sprite_batch(&atlas, &batch, camera, ImageSampling::Linear, options),
        Err(FrameComposerError::BudgetExceeded {
            resource: FrameBudgetResource::Vertices,
            ..
        })
    ));
    assert_eq!(rejected.planned_statistics().pass_count(), 0);
    drop(rejected);
    for (phase, offset) in [
        ("cold", 0.),
        ("idle", 0.),
        ("camera", 60.),
        ("animation", 60.),
        ("pixels", 60.),
    ] {
        if phase == "animation" {
            sprites[999] = sprite(1, Vec2::ZERO).with_tint(Color::WHITE.with_alpha(0.5))?;
        }
        let bytes = renderer.update_world_sprite_batch(&atlas, &mut batch, &sprites)?;
        let pixels = if phase == "pixels" {
            renderer
                .update_image_region(&mut atlas, tile(1), &[255, 255, 255, 255])?
                .uploaded_bytes()
        } else {
            0
        };
        assert_eq!(
            bytes,
            if phase == "animation" {
                sim_engine::WorldSpriteBatch2d::BYTES_PER_SPRITE
            } else {
                0
            }
        );
        let mut frame = renderer.begin_frame(Color::TRANSPARENT, FrameBudget::default())?;
        frame.draw_world_sprite_batch(
            &atlas,
            &batch,
            Camera2d::new(Vec2::new(offset, 0.), 1.)?,
            ImageSampling::Linear,
            options,
        )?;
        let report = frame.render_to_target(&out)?;
        let stats = report.statistics();
        assert_eq!(
            (
                stats.command_count(),
                stats.draw_calls(),
                stats.vertex_count(),
                report.surface_present_count()
            ),
            (1, 1, 6000, 0)
        );
        assert_eq!(stats.retained_buffer_bytes(), batch.buffer_bytes());
        let image = capture(renderer, &out)?;
        let expected = match phase {
            "animation" => [137, 188, 0, 191],
            "pixels" => [225, 188, 188, 191],
            _ => [137, 0, 188, 191],
        };
        for x in [301, 320, 339] {
            expect(pixel(&image, x - offset as u32, 180), expected);
        }
        println!(
            "phase={phase} commands=1 calls=1 vertices=6000 instance_bytes={bytes} pixel_bytes={pixels} frame_bytes={} cpu_batch={} gpu_batch={}",
            stats.upload_bytes(),
            batch.buffer_bytes(),
            batch.buffer_bytes()
        );
    }
    // Rotate about the left edge. A horizontal UV flip puts blue at the grip.
    let rotated = WorldSprite2d::new(
        ImageTexelRect::new(1, 0, 2, 1)?,
        Vec2::ZERO,
        Vec2::new(80., 20.),
        Vec2::new(0., 0.5),
        std::f32::consts::FRAC_PI_2,
    )?
    .with_flips(true, false);
    renderer.update_world_sprite_batch(&atlas, &mut batch, &[rotated])?;
    let mut frame = renderer.begin_frame(Color::BLACK, FrameBudget::default())?;
    frame.draw_world_sprite_batch(&atlas, &batch, camera, ImageSampling::Nearest, options)?;
    frame.render_to_target(&out)?;
    let image = capture(renderer, &out)?;
    expect(pixel(&image, 320, 175), [0, 0, 255, 255]);
    expect(pixel(&image, 320, 105), [255; 4]);
    expect(pixel(&image, 320, 185), [0, 0, 0, 255]);
    // Swap immutable static geometry without rewriting the moving batch or atlas.
    for x in [-100., 100.] {
        let mut scene = Scene::new(Color::TRANSPARENT)?;
        scene.try_rect(
            Rect::from_center_size(Vec2::new(x, 0.), Vec2::splat(32.)),
            0.,
            ShapeStyle::filled(Color::WHITE),
        )?;
        let prepared = renderer.prepare_scene(&scene)?;
        let mut frame = renderer.begin_frame(Color::BLACK, FrameBudget::default())?;
        frame.draw_prepared_scene(&prepared, camera, options)?;
        let static_bytes = frame.planned_statistics().retained_buffer_bytes();
        frame.draw_world_sprite_batch(&atlas, &batch, camera, ImageSampling::Nearest, options)?;
        let stats = frame.render_to_target(&out)?.statistics();
        assert_eq!((stats.command_count(), stats.draw_calls()), (2, 2));
        let snapshot = capture(renderer, &out)?;
        expect(pixel(&snapshot, (320. + x) as u32, 180), [255; 4]);
        expect(pixel(&snapshot, (320. - x) as u32, 180), [0, 0, 0, 255]);
        expect(pixel(&snapshot, 320, 175), [0, 0, 255, 255]);
        println!(
            "static x={x} commands=2 calls=2 static_buffer={static_bytes} frame_bytes={} instance_bytes=0 pixel_bytes=0",
            stats.upload_bytes()
        );
    }
    let mut source = renderer.create_render_target(640, 360)?;
    let budget = RenderTargetBudget::new(16 << 20, 32 << 20);
    for (w, h, dpi, pan) in [
        (640, 360, 1., 0.),
        (840, 360, 1., 24.),
        (1050, 450, 1.25, 48.),
    ] {
        renderer.resize(0, 0)?;
        renderer.resize_with_scale_factor(w, h, dpi)?;
        let previous = source.content_id();
        renderer.replace_render_target_with_budget(&mut source, w, h, budget)?;
        renderer.replace_render_target_with_budget(&mut out, w, h, budget)?;
        assert_ne!(previous, source.content_id());
        expect(pixel(&capture(renderer, &source)?, w / 2, h / 2), [0; 4]);
        verify_grid(renderer, &source, &out, pan)?;
        verify_composition(renderer, &out)?;
    }
    let old = source.content_id();
    assert!(matches!(
        renderer.replace_render_target_with_budget(
            &mut source,
            1050,
            450,
            RenderTargetBudget::new(1, 1)
        ),
        Err(RenderTargetLifecycleError::BudgetExceeded { .. })
    ));
    assert_eq!(old, source.content_id());
    let mut polygon = renderer.create_textured_polygon(
        &opening(Vec2::new(80., 80.), Vec2::splat(40.), 0.)?,
        Color::WHITE,
        8,
    )?;
    // The visible half of a sprite has its original [0.5,1] UV interval.
    let edge =
        |x, y, u, v| ImageVertex2d::new(LogicalScreenPosition::new(x, y), Vec2::new(u, v)).unwrap();
    let half = [
        edge(40., 40., 0.5, 0.),
        edge(80., 40., 1., 0.),
        edge(80., 120., 1., 1.),
        edge(40., 120., 0.5, 1.),
    ];
    renderer.update_textured_polygon(&mut polygon, &half, Color::WHITE)?;
    assert!(
        renderer
            .update_textured_polygon(
                &mut polygon,
                &[half[0], half[2], half[1], half[3]],
                Color::WHITE
            )
            .is_err()
    );
    assert_eq!(
        renderer.update_textured_polygon(&mut polygon, &half, Color::WHITE)?,
        0
    );
    let mut frame = renderer.begin_frame(Color::BLACK, FrameBudget::default())?;
    frame.draw_image_polygon(
        &atlas,
        Some(ImageTexelRect::new(1, 0, 2, 1)?),
        &polygon,
        ImageSampling::Nearest,
        options,
    )?;
    frame.render_to_target(&out)?;
    let image = capture(renderer, &out)?;
    expect(pixel(&image, 55, 85), [0, 0, 255, 255]);
    expect(pixel(&image, 45, 85), [0, 0, 0, 255]);
    expect(pixel(&image, 105, 85), [0, 0, 0, 255]);
    // Slide a sprite across a tilted edge. Intersect in edge-local space,
    // keeping the surviving part of the original two-texel UV interval.
    let angle = 37_f32.to_radians();
    let (sin, cos) = angle.sin_cos();
    let project = |x: f32, y: f32| (160. + x * cos - y * sin, 160. + x * sin + y * cos);
    for cut in [0.25, 0.75] {
        let width = 80. * (1. - cut);
        let clipped = [
            (0., -20., cut, 0.),
            (width, -20., 1., 0.),
            (width, 20., 1., 1.),
            (0., 20., cut, 1.),
        ]
        .map(|(x, y, u, v)| {
            let (px, py) = project(x, y);
            edge(px, py, u, v)
        });
        renderer.update_textured_polygon(&mut polygon, &clipped, Color::WHITE)?;
        let mut frame = renderer.begin_frame(Color::BLACK, FrameBudget::default())?;
        frame.draw_image_polygon(
            &atlas,
            Some(ImageTexelRect::new(1, 0, 2, 1)?),
            &polygon,
            ImageSampling::Nearest,
            options,
        )?;
        frame.render_to_target(&out)?;
        let image = capture(renderer, &out)?;
        for (x, color) in [
            (-5., [0, 0, 0, 255]),
            (
                5.,
                if cut < 0.5 {
                    [255; 4]
                } else {
                    [0, 0, 255, 255]
                },
            ),
            (width - 5., [0, 0, 255, 255]),
            (width + 5., [0, 0, 0, 255]),
        ] {
            let (px, py) = project(x, 0.);
            expect(pixel(&image, (px * 1.25) as u32, (py * 1.25) as u32), color);
        }
        println!("sprite_edge angle=37 scale=1.25 cut={cut}");
    }
    renderer.update_textured_polygon(&mut polygon, &half, Color::WHITE)?;
    let particles = verify_particles(renderer, &out)?;
    let pci = renderer.adapter_pci_bus_id().to_owned();
    assert!(!renderer.is_3d_initialized());
    assert!(renderer.frame_cache_statistics().binding_count() > 0);
    let warmup = std::time::Instant::now();
    renderer.warm_up_3d();
    let warmup_time = warmup.elapsed();
    assert!(renderer.is_3d_initialized());
    renderer.warm_up_3d();
    let recovery = std::time::Instant::now();
    assert_eq!(
        pollster::block_on(
            renderer.recover_device_and_surface_with_timeout(Duration::from_secs(5))
        )?,
        DeviceRecoveryStatus::QueueDrained
    );
    println!(
        "3d_warmup={warmup_time:?} healthy_replacement={:?}",
        recovery.elapsed()
    );
    assert!(!renderer.is_3d_initialized());
    assert_eq!(renderer.frame_cache_budget(), cache_budget);
    assert_eq!(renderer.frame_cache_statistics().binding_count(), 0);
    assert_eq!(renderer.quarantined_device_count(), 1);
    assert_eq!(renderer.adapter_pci_bus_id(), pci);
    let restored = renderer.restore_image(&atlas)?;
    let other = renderer.create_image_rgba8(4, 1, vec![255; 16], ImageBudget::default())?;
    assert!(matches!(
        renderer.restore_world_sprite_batch(&other, &batch),
        Err(ImageError::RecoverySourceMismatch)
    ));
    let new_batch = renderer.restore_world_sprite_batch(&restored, &batch)?;
    let new_polygon = renderer.restore_textured_polygon(&polygon)?;
    let output = renderer.restore_render_target(&out)?;
    let mut recovered_particles = renderer.restore_particle_field(&particles)?;
    assert_eq!(
        recovered_particles.statistics().uploaded_instance_bytes(),
        0
    );
    check_particle_draw(
        renderer,
        &output,
        &mut recovered_particles,
        camera,
        [0, 255, 0, 255],
        false,
    )?;
    let mut frame = renderer.begin_frame(Color::BLACK, FrameBudget::default())?;
    assert!(matches!(
        frame.draw_world_sprite_batch(&restored, &batch, camera, ImageSampling::Nearest, options),
        Err(FrameComposerError::RendererMismatch { .. })
    ));
    frame.draw_world_sprite_batch(
        &restored,
        &new_batch,
        camera,
        ImageSampling::Nearest,
        options,
    )?;
    frame.draw_image_polygon(
        &restored,
        Some(ImageTexelRect::new(1, 0, 2, 1)?),
        &new_polygon,
        ImageSampling::Nearest,
        options,
    )?;
    frame.render_to_target(&output)?;
    expect(
        pixel(&capture(renderer, &output)?, 55, 85),
        [0, 0, 255, 255],
    );
    renderer.resize_with_scale_factor(original.0, original.1, scale)?;
    println!("verified sprites=1000 order=true pivot=true clip=true recovery=true budget=true");
    Ok(())
}

fn verify_grid(
    renderer: &mut WgpuRenderer,
    source: &RenderTarget2d,
    out: &RenderTarget2d,
    pan: f32,
) -> Result<()> {
    let (w, h) = renderer.logical_size();
    let scale = renderer.scale_factor() as f32;
    let mut grid = Scene::new(Color::TRANSPARENT)?;
    for y in -4..4 {
        for x in -8..8 {
            let color = if (x + y) % 2 == 0 {
                Color::WHITE
            } else {
                Color::rgb(1., 0., 0.)
            };
            grid.try_rect(
                Rect::from_center_size(
                    Vec2::new((x as f32 + 0.5) * 64., (y as f32 + 0.5) * 64.),
                    Vec2::splat(64.),
                ),
                0.,
                ShapeStyle::filled(color.with_alpha(0.5)),
            )?;
        }
    }
    let prepared = renderer.prepare_scene(&grid)?;
    let options = FramePassOptions::default();
    let mut remote = renderer.begin_frame(Color::TRANSPARENT, FrameBudget::default())?;
    remote.draw_prepared_scene(&prepared, Camera2d::new(Vec2::new(pan, 0.), 1.)?, options)?;
    assert_eq!(remote.render_to_target(source)?.surface_present_count(), 0);
    let before = source.content_id();
    let angle = 37_f32.to_radians();
    for center in [Vec2::new(w * 0.5, h * 0.5), Vec2::new(10., h * 0.5)] {
        let half = Vec2::new(w / 5., h / 5.);
        let poly =
            renderer.create_textured_polygon(&opening(center, half, angle)?, Color::WHITE, 4)?;
        let mut alias = renderer.begin_frame(Color::BLACK, FrameBudget::default())?;
        alias.draw_render_target_polygon(source, &poly, ImageSampling::Nearest, options)?;
        assert!(matches!(
            alias.render_to_target(source),
            Err(FrameComposerError::DestinationAliasesSource)
        ));
        assert_eq!(source.content_id(), before);
        let mut frame = renderer.begin_frame(Color::rgb(0., 0., 1.), FrameBudget::default())?;
        frame.draw_render_target_polygon(source, &poly, ImageSampling::Nearest, options)?;
        frame.render_to_target(out)?;
        let result = capture(renderer, out)?;
        let (mut interior, mut exterior) = (0, 0);
        // Independently invert the tilted destination and the remote camera.
        // Skip the MSAA boundary and source texels adjacent to grid lines.
        for py in (3..out.height()).step_by(9) {
            for px in (3..out.width()).step_by(9) {
                let dx = (px as f32 + 0.5) / scale - center.x();
                let dy = (py as f32 + 0.5) / scale - center.y();
                let x = dx * angle.cos() + dy * angle.sin();
                let y = dy * angle.cos() - dx * angle.sin();
                if x.abs() > half.x() + 2. || y.abs() > half.y() + 2. {
                    expect(pixel(&result, px, py), [0, 0, 255, 255]);
                    exterior += 1;
                } else if x.abs() < half.x() - 2. && y.abs() < half.y() - 2. {
                    let world_x = x * w / (2. * half.x()) + pan;
                    let world_y = -y * h / (2. * half.y());
                    if [world_x, world_y]
                        .iter()
                        .any(|v| (v.rem_euclid(64.) - 32.).abs() > 29.)
                    {
                        continue;
                    }
                    let parity = (world_x / 64.).floor() as i32 + (world_y / 64.).floor() as i32;
                    let expected = if parity % 2 == 0 {
                        [188, 188, 255, 255]
                    } else {
                        [188, 0, 188, 255]
                    };
                    expect(pixel(&result, px, py), expected);
                    interior += 1;
                }
            }
        }
        assert!(interior > 50 && exterior > 1000);
        println!(
            "grid angle=37 size={:?} scale={scale} pan={pan} center={center:?} inside={interior} outside={exterior}",
            out.size()
        );
    }
    Ok(())
}

fn verify_composition(renderer: &mut WgpuRenderer, out: &RenderTarget2d) -> Result<()> {
    let mut scene = super::SceneData::new(renderer)?;
    let scale = renderer.scale_factor() as f32;
    let (w, h) = renderer.logical_size();
    let at = |img: &RenderTargetCapture, x: f32, y: f32| {
        pixel(img, (x * scale) as u32, (y * scale) as u32)
    };
    scene.set_views_with_budget(renderer, 2, RenderTargetBudget::new(1, 1))?;
    assert_eq!(scene.compose(renderer, 0., None, Some(out))?.len(), 1);
    expect(at(&capture(renderer, out)?, 44., 44.), [249, 150, 59, 255]);
    scene.set_views(renderer, 2)?;
    for t in [0_f32, 0.4] {
        let bytes = scene.animate(renderer, t)?;
        let x = 85. * t.sin();
        let y = 45. * t.cos();
        let zoom = 1. + 0.2 * (0.7 * t).sin();
        let grip_x = w * 0.5 + (x - 50. * t.sin()) * zoom;
        let grip_y = h * 0.5 - y * zoom;
        let pointer = LogicalScreenPosition::new(grip_x, h - 40.);
        let reports = scene.compose(renderer, t, Some(pointer), Some(out))?;
        assert_eq!(reports.len(), 3);
        let main = capture(renderer, out)?;
        expect(at(&main, 44., 44.), [249, 150, 59, 255]);
        expect(at(&main, grip_x, h - 40.), [255; 4]);
        for dy in [1., 22., 70.] {
            let [red, green, blue, _] = at(&main, grip_x, grip_y + dy);
            assert!(
                red > 200 && green > 150 && blue < 145,
                "beam {red} {green} {blue}"
            );
        }
        for (i, target) in scene.targets.iter().enumerate() {
            let remote = capture(renderer, target)?;
            let sign = i as f32 * 2. - 1.;
            let color = if i == 0 {
                [255, 110, 51, 255]
            } else {
                [31, 206, 212, 255]
            };
            expect(at(&remote, w * 0.5 + sign * 55., h * 0.5 - 75.), color);
            let tile = if t == 0. {
                [249, 150, 59, 255]
            } else {
                [34, 219, 211, 255]
            };
            expect(at(&remote, w * 0.5 + x - sign * 180., h * 0.5 - y), tile);
            assert_ne!(at(&remote, 44., 44.), [249, 150, 59, 255]);
            assert_ne!(at(&remote, grip_x, h - 40.), [255; 4]);
        }
        let stats = reports[2].statistics();
        println!(
            "snapshot t={t} size={:?} views=2 commands={} calls={} frame_bytes={} animation_bytes={bytes} hud=true beam=true fallback=true",
            out.size(),
            stats.command_count(),
            stats.draw_calls(),
            stats.upload_bytes()
        );
    }
    Ok(())
}

// Same texture, two draw paths and one layer. A red tint distinguishes
// insertion order from grouping by pipeline. The source is charged once.
fn verify_texture_reads(renderer: &mut WgpuRenderer, out: &RenderTarget2d) -> Result<()> {
    let source = renderer.create_render_target(640, 360)?;
    renderer
        .begin_frame(Color::WHITE, FrameBudget::default())?
        .render_to_target(&source)?;
    let polygon = renderer.create_textured_polygon(
        &opening(Vec2::new(320., 180.), Vec2::splat(48.), 0.)?,
        Color::rgb(1., 0., 0.),
        4,
    )?;
    let options = FramePassOptions::default();
    for mapped_last in [true, false] {
        let mut alias = renderer.begin_frame(Color::BLACK, FrameBudget::default())?;
        if mapped_last {
            alias.draw_render_target(&source, BlendMode::Replace, 1., options)?;
        } else {
            alias.draw_render_target_polygon(&source, &polygon, ImageSampling::Nearest, options)?;
        }
        let before = source.content_id();
        assert!(matches!(
            alias.render_to_target(&source),
            Err(FrameComposerError::DestinationAliasesSource)
        ));
        assert_eq!(before, source.content_id());
        let mut frame = renderer.begin_frame(Color::BLACK, FrameBudget::default())?;
        for mapped in [!mapped_last, mapped_last] {
            if mapped {
                frame.draw_render_target_polygon(
                    &source,
                    &polygon,
                    ImageSampling::Nearest,
                    options,
                )?;
            } else {
                frame.draw_render_target(&source, BlendMode::Replace, 1., options)?;
            }
        }
        assert_eq!(
            frame.planned_statistics().texture_bytes(),
            source.allocation_bytes()
        );
        let stats = frame.render_to_target(out)?.statistics();
        assert_eq!(stats.source_counts().render_targets(), 2);
        assert_eq!(
            stats.texture_bytes(),
            source.allocation_bytes() + out.allocation_bytes()
        );
        let snap = capture(renderer, out)?;
        expect(
            pixel(&snap, 320, 180),
            if mapped_last {
                [255, 0, 0, 255]
            } else {
                [255; 4]
            },
        );
        expect(pixel(&snap, 20, 20), [255; 4]);
    }
    println!("target_reads=2 source_allocations=1 alias_and_order=passed");
    Ok(())
}

fn check_particle_draw(
    renderer: &mut WgpuRenderer,
    out: &RenderTarget2d,
    field: &mut sim_engine::ParticleField2d,
    camera: Camera2d,
    color: [u8; 4],
    reuse: bool,
) -> Result<()> {
    let bytes = sim_engine::ParticleRenderBudget::INSTANCE_BYTES;
    let expected = if reuse { 0 } else { bytes };
    // A warm selection must fit even when only the camera uniform is budgeted.
    let budget = if reuse {
        FrameBudget::new(1, 1, 6, 64, out.allocation_bytes(), 1)
    } else {
        FrameBudget::default()
    };
    let mut frame = renderer.begin_frame(Color::BLACK, budget)?;
    frame.draw_particle_field(field, camera, FramePassOptions::default())?;
    if reuse {
        assert_eq!(frame.planned_statistics().streaming_upload_bytes(), 0);
    }
    let stats = frame.render_to_target(out)?.statistics();
    assert_eq!(stats.streaming_upload_bytes(), expected);
    assert_eq!(stats.draw_calls(), 1);
    assert_eq!(field.statistics().visibility_checked(), 2);
    assert_eq!(field.statistics().rendered(), 1);
    assert_eq!(field.statistics().uploaded_instance_bytes(), expected);
    expect(
        pixel(&capture(renderer, out)?, out.width() / 2, out.height() / 2),
        color,
    );
    Ok(())
}

fn verify_particles(
    renderer: &mut WgpuRenderer,
    out: &RenderTarget2d,
) -> Result<sim_engine::ParticleField2d> {
    use sim_engine::{
        ParticleFieldError, ParticleInstance2d, ParticleRenderBudget, RenderTargetLoad,
    };
    let red = ParticleInstance2d::new(Vec2::ZERO, 8., Color::rgb(1., 0., 0.), 0.)?;
    let green = ParticleInstance2d::new(Vec2::ZERO, 8., Color::rgb(0., 1., 0.), 0.)?;
    let distant = Vec2::new(1000., 0.);
    let blue = ParticleInstance2d::new(distant, 8., Color::rgb(0., 0., 1.), 0.)?;
    let mut field = renderer.create_particle_field(&[red, blue])?;
    let camera = Camera2d::new(Vec2::ZERO, 1.)?;
    let panned = Camera2d::new(distant, 1.)?;
    let red_pixel = [255, 0, 0, 255];
    let green_pixel = [0, 255, 0, 255];
    check_particle_draw(renderer, out, &mut field, camera, red_pixel, false)?;
    check_particle_draw(renderer, out, &mut field, camera, red_pixel, true)?;
    assert!(matches!(
        renderer.update_particle_field_range(&mut field, 2, &[green]),
        Err(ParticleFieldError::UpdateRangeOutOfBounds)
    ));
    check_particle_draw(renderer, out, &mut field, camera, red_pixel, true)?;
    // A later invalid pass must not evict the original view's resident
    // instances or publish its pending replacement into the destination.
    let mut invalid = Scene::new(Color::BLACK)?;
    invalid.try_line(
        Vec2::new(1.0e30, 0.),
        Vec2::new(1.1e30, 0.),
        1.,
        Color::WHITE,
    )?;
    let before = out.content_id();
    let mut rejected = renderer.begin_frame(Color::BLACK, FrameBudget::default())?;
    rejected.draw_particle_field(&mut field, panned, FramePassOptions::new(0))?;
    rejected.draw_scene(
        &invalid,
        Camera2d::new(Vec2::ZERO, 1.0e10)?,
        FramePassOptions::new(1),
    )?;
    assert!(matches!(
        rejected.render_to_target(out),
        Err(FrameComposerError::Frame(
            sim_engine::RendererFrameError::InvalidGeometryTransform
        ))
    ));
    assert_eq!(out.content_id(), before);
    check_particle_draw(renderer, out, &mut field, camera, red_pixel, true)?;
    check_particle_draw(renderer, out, &mut field, panned, [0, 0, 255, 255], false)?;
    renderer.render_particle_field_to_target(
        out,
        &mut field,
        &panned,
        RenderTargetLoad::Clear(Color::BLACK),
    )?;
    assert_eq!(field.statistics().uploaded_instance_bytes(), 0);
    renderer.update_particle_field_range(&mut field, 1, &[green])?;
    renderer.render_particle_field_to_target(
        out,
        &mut field,
        &panned,
        RenderTargetLoad::Clear(Color::BLACK),
    )?;
    assert_eq!(field.statistics().visible(), 0);
    renderer.update_particle_field(&mut field, &[green, blue])?;
    check_particle_draw(renderer, out, &mut field, camera, green_pixel, false)?;
    renderer.update_particle_field_range(&mut field, 0, &[red])?;
    check_particle_draw(renderer, out, &mut field, camera, red_pixel, false)?;
    renderer.update_particle_field(&mut field, &[green, blue])?;
    check_particle_draw(renderer, out, &mut field, camera, green_pixel, false)?;
    renderer.set_particle_field_budget(&mut field, ParticleRenderBudget::default())?;
    check_particle_draw(renderer, out, &mut field, camera, green_pixel, false)?;
    check_particle_draw(renderer, out, &mut field, camera, green_pixel, true)?;
    println!(
        "particles repeat=0 camera=true rejected_frame_preserved=true rejected_update=true partial=true full=true budget=true"
    );
    Ok(field)
}

fn verify_scalar_order(renderer: &mut WgpuRenderer, out: &RenderTarget2d) -> Result<()> {
    let grid = renderer.create_scalar_field_texture(ScalarField::filled(1, 1, 1.)?)?;
    let a = ColorMap::linear(Color::BLACK, Color::rgb(0., 1., 0.))?;
    let b = ColorMap::linear(Color::BLACK, Color::rgb(1., 0., 0.))?;
    let mut uniform_bytes = 0;
    for (index, maps) in [
        vec![(&a, 0)],
        vec![(&a, 0), (&a, 1)],
        vec![(&a, 0), (&a, 2), (&b, 1)],
    ]
    .into_iter()
    .enumerate()
    {
        let mut frame = renderer.begin_frame(Color::BLACK, FrameBudget::default())?;
        for &(map, order) in &maps {
            frame.draw_scalar_field(
                &grid,
                map,
                (0., 1.),
                ScalarFieldSampling::Nearest,
                FramePassOptions::new(order),
            )?;
        }
        let planned = frame.planned_statistics();
        let stats = frame.render_to_target(out)?.statistics();
        assert_eq!(stats.upload_bytes(), planned.upload_bytes());
        if index == 0 {
            uniform_bytes = stats.upload_bytes() - 1024;
        }
        let uploads = [1, 0, 2][index];
        assert_eq!(
            stats.upload_bytes(),
            uniform_bytes * maps.len() + uploads * 1024
        );
        expect(pixel(&capture(renderer, out)?, 320, 180), [0, 255, 0, 255]);
    }
    println!("scalar_order=A,AA,ABA lut_uploads=1,0,2");
    Ok(())
}

fn verify_streaming_clips(renderer: &mut WgpuRenderer, out: &RenderTarget2d) -> Result<()> {
    use sim_engine::{
        LogicalViewport, LogicalViewportRegion, PhysicalPerLogical, RenderTargetError,
        RenderTargetLoad, RendererFrameError, ScreenClipRect,
    };

    let (width, height) = out.size();
    let scale = renderer.scale_factor();
    let density = PhysicalPerLogical::new(1.25)?;
    let viewport = LogicalViewportRegion::new(
        LogicalScreenPosition::new(3.0, 5.0),
        LogicalViewport::new(8.0, 8.0)?,
    )?;
    let clip = |min, max| {
        ScreenClipRect::new(
            LogicalScreenPosition::new(min, min),
            LogicalScreenPosition::new(max, max),
        )
    };
    let camera = Camera2d::new(Vec2::ZERO, 1.0)?;
    let mut scene = Scene::new(Color::TRANSPARENT)?;
    scene.set_screen_clip(Some(clip(2.0, 4.0)?))?;
    scene.try_rect(
        Rect::from_center_size(Vec2::ZERO, Vec2::splat(12.0)),
        0.0,
        ShapeStyle::filled(Color::WHITE),
    )?;
    // The target's density is explicit, independent of the surface scale.
    let direct = renderer.render_scene_to_target(
        out,
        &scene,
        &camera,
        density,
        Some(viewport),
        RenderTargetLoad::Clear(Color::TRANSPARENT),
    )?;
    let stages = direct
        .metrics()
        .preparation()
        .ok_or("missing direct stages")?;
    assert_eq!(stages.streaming_geometry_checks(), 1);
    assert_eq!(stages.total(), direct.metrics().tessellation());
    let reference = capture(renderer, out)?;
    for (index, pixel) in reference.pixels().chunks_exact(4).enumerate() {
        let (x, y) = (index % width as usize, index / width as usize);
        let visible = (6..9).contains(&x) && (8..12).contains(&y);
        assert_eq!(
            pixel,
            [if visible { 255 } else { 0 }; 4],
            "pixel ({x}, {y})"
        );
    }

    let mut invalid = Scene::new(Color::BLACK)?;
    invalid.try_line(
        Vec2::new(1.0e30, 0.0),
        Vec2::new(1.1e30, 0.0),
        1.0,
        Color::WHITE,
    )?;
    assert!(matches!(
        renderer.render_scene_to_target(
            out,
            &invalid,
            &Camera2d::new(Vec2::ZERO, 1.0e10)?,
            density,
            Some(viewport),
            RenderTargetLoad::Clear(Color::BLACK),
        ),
        Err(RenderTargetError::Frame(
            RendererFrameError::InvalidGeometryTransform
        ))
    ));
    assert_eq!(out.content_id().as_ref(), Some(reference.content_id()));
    assert!(reference.pixels() == capture(renderer, out)?.pixels());

    renderer.resize_with_scale_factor(width, height, 1.25)?;
    let pass = FramePassOptions::default().with_viewport(viewport);
    for (item, visible) in [(clip(0.0, 8.0)?, true), (clip(4.01, 5.0)?, false)] {
        let mut frame = renderer.begin_frame(Color::TRANSPARENT, FrameBudget::default())?;
        frame.draw_scene(&scene, camera, pass.with_clip(item))?;
        frame.draw_scene(&scene, camera, pass.with_clip(clip(6.0, 7.0)?))?;
        let metrics = frame.render_to_target(out)?.metrics();
        let stages = metrics.preparation().ok_or("missing composition stages")?;
        assert_eq!(stages.streaming_geometry_checks(), 1);
        assert_eq!(stages.total(), metrics.tessellation());
        let actual = capture(renderer, out)?;
        if visible {
            assert!(reference.pixels() == actual.pixels());
        } else {
            assert!(actual.pixels().iter().all(|byte| *byte == 0));
        }
    }
    renderer.resize_with_scale_factor(width, height, scale)?;
    println!(
        "streaming scale=1.25 checks=1 shared_proof=true clipped_pixels=12 rejected_update_preserved=true"
    );
    Ok(())
}
