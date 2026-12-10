//! Independent source-over and transfer-function oracle; exercises production
//! geometry, glyph/image sampling, offscreen composition and native output.
use super::*;
use crate::renderer::*;
use std::{sync::Arc, time::Duration};
use wgpu::util::DeviceExt;

pub(crate) fn verify_alpha_output(
    adapter: &wgpu::Adapter,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) {
    for format in [
        wgpu::TextureFormat::Rgba8UnormSrgb,
        wgpu::TextureFormat::Bgra8UnormSrgb,
        wgpu::TextureFormat::Rgba8Unorm,
        wgpu::TextureFormat::Bgra8Unorm,
    ] {
        for samples in [1, preferred_sample_count(adapter, format)] {
            for mode in [
                RendererSurfaceAlphaMode::PreMultiplied,
                RendererSurfaceAlphaMode::PostMultiplied,
            ] {
                for alpha in [0.0, 0.25, 1.0] {
                    run_case(device, queue, format, samples, mode, alpha);
                }
            }
        }
    }
    eprintln!(
        "transparent alpha oracle: RGBA/BGRA sRGB/unorm, pre/post, 1x/selected MSAA, background/overlap/image/glyph/offscreen passed"
    );
}

fn run_case(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    format: wgpu::TextureFormat,
    samples: u32,
    mode: RendererSurfaceAlphaMode,
    alpha: f32,
) {
    let config = wgpu::SurfaceConfiguration {
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        format,
        width: 64,
        height: 64,
        present_mode: wgpu::PresentMode::Fifo,
        desired_maximum_frame_latency: 2,
        color_space: Default::default(),
        alpha_mode: mode.to_wgpu(),
        view_formats: vec![],
    };
    let output = SurfaceAlphaOutput::new(
        device,
        &config,
        samples,
        mode,
        RenderTargetBudget::new(1_000_000, 2_000_000),
        0,
    )
    .unwrap();
    let texture = |label, sample_count, usage| {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: 64,
                height: 64,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        })
    };
    let intermediate = texture(
        "alpha oracle intermediate",
        1,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
    );
    let intermediate_view = intermediate.create_view(&Default::default());
    let msaa = create_multisample_target(device, &config, samples);
    let destination = texture(
        "alpha oracle native bytes",
        1,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
    );
    let destination_view = destination.create_view(&Default::default());
    let pipelines = create_pipeline(device, format, samples);
    let viewport = LogicalViewport::new(64.0, 64.0).unwrap();
    let camera = Camera2d::new(Vec2::ZERO, 1.0).unwrap();
    queue.write_buffer(
        &pipelines.camera_uniform_buffer,
        0,
        bytemuck::bytes_of(&CameraUniform::new(camera, viewport).unwrap()),
    );
    let background = Color::rgba(0.2, 0.4, 0.8, alpha);
    let mut scene = Scene::new(background).unwrap();
    scene
        .try_rect(
            crate::Rect::from_center_size(Vec2::new(-8.0, 8.0), Vec2::new(32.0, 32.0)),
            0.0,
            crate::ShapeStyle::filled(Color::rgba(1.0, 0.0, 0.0, 0.5)),
        )
        .unwrap();
    scene
        .try_rect(
            crate::Rect::from_center_size(Vec2::new(8.0, -8.0), Vec2::new(32.0, 32.0)),
            0.0,
            crate::ShapeStyle::filled(Color::rgba(0.0, 1.0, 0.0, 0.25)),
        )
        .unwrap();
    scene
        .try_line(
            Vec2::new(-28.0, -16.0),
            Vec2::new(-12.0, -16.0),
            2.0,
            Color::rgba(0.0, 0.0, 1.0, 0.5),
        )
        .unwrap();
    // A half-pixel vertical edge covers two of the four standard MSAA samples.
    // Its half-covered pixels must preserve white chroma after native encoding.
    scene
        .try_rect(
            crate::Rect::from_center_size(Vec2::new(29.5, -8.0), Vec2::new(2.0, 16.0)),
            0.0,
            crate::ShapeStyle::filled(Color::WHITE),
        )
        .unwrap();
    let identity = Arc::new(());
    let prepared = prepare_scene_resources(device, queue, identity.clone(), &scene).unwrap();
    // Host-rasterized glyph coverage is independent of production font shaping.
    let coverage = [0u8, 64, 128, 255];
    let atlas = glyph::create_glyph_atlas_resources(
        device,
        queue,
        identity.clone(),
        4,
        1,
        coverage
            .into_iter()
            .flat_map(|a| [255, 255, 255, a])
            .collect(),
        (0..4)
            .map(|i| {
                crate::GlyphAtlasEntry::new(
                    crate::GlyphId::new(i),
                    crate::ImageTexelRect::new(i, 0, 1, 1).unwrap(),
                )
            })
            .collect(),
        crate::GlyphAtlasBudget::default(),
    )
    .unwrap();
    let run = glyph::create_glyph_run_resources(
        device,
        queue,
        identity.clone(),
        &atlas,
        (0..4)
            .map(|i| {
                crate::PositionedGlyph2d::new(
                    crate::GlyphId::new(i),
                    LogicalViewportRegion::new(
                        LogicalScreenPosition::new(i as f32 * 16.0, 0.0),
                        LogicalViewport::new(16.0, 8.0).unwrap(),
                    )
                    .unwrap(),
                    Color::WHITE,
                )
                .unwrap()
            })
            .collect(),
        crate::GlyphRunBudget::default(),
    )
    .unwrap();
    let image = image::create_image_resources(
        device,
        queue,
        identity,
        1,
        1,
        vec![128, 192, 64, 128],
        crate::ImageBudget::default(),
    )
    .unwrap();
    let images = ImageRenderer::new(device, format, samples);
    let make_binding = |view: &wgpu::TextureView, uniform: ImageUniform| {
        let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::bytes_of(&uniform),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &images.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(
                        images.sampler(crate::ImageSampling::Nearest),
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: buffer.as_entire_binding(),
                },
            ],
        })
    };
    let glyph_binding = make_binding(
        &atlas.image.view,
        image::batch_uniform(viewport, Vec2::ZERO, crate::ImageBatchPlacement::default()).unwrap(),
    );
    let image_binding = make_binding(
        &image.view,
        ImageUniform {
            destination: [1.0, 0.125, 0.0, -0.875],
            uv_rect: [0.0, 0.0, 1.0, 1.0],
            tint: [1.0; 4],
            world_clip_x: [0.0; 4],
            world_clip_y: [0.0; 4],
            world_mode: [0.0; 4],
        },
    );
    let composition_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::bytes_of(&CompositeUniform::full_surface(1.0)),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let composition_binding = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipelines.target_composition_pipelines.bind_group_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&intermediate_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: composition_buffer.as_entire_binding(),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("alpha oracle production content"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: msaa.as_ref().map_or(&intermediate_view, |m| &m.view),
                resolve_target: msaa.as_ref().map(|_| &intermediate_view),
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(clear_color(
                        RendererSurfaceAlpha::Transparent,
                        background,
                    )),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&pipelines.pipeline);
        pass.set_bind_group(0, &pipelines.camera_bind_group, &[]);
        pass.set_vertex_buffer(0, prepared.vertex_buffer.slice(..));
        for batch in &prepared.draw_batches {
            pass.draw(batch.vertex_range.clone(), 0..1);
        }
        pass.set_pipeline(&images.batch_pipeline);
        pass.set_bind_group(0, &glyph_binding, &[]);
        pass.set_vertex_buffer(0, run.batch.instance_buffer.slice(..));
        pass.draw(0..6, 0..4);
        pass.set_pipeline(&images.pipeline);
        pass.set_bind_group(0, &image_binding, &[]);
        pass.draw(0..6, 0..1);
    }
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("alpha oracle offscreen round trip"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &output.view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&pipelines.target_composition_pipelines.alpha);
        pass.set_bind_group(0, &composition_binding, &[]);
        pass.draw(0..6, 0..1);
    }
    output.encode(&mut encoder, &destination_view);
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 64 * 64 * 4,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &destination,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(256),
                rows_per_image: Some(64),
            },
        },
        wgpu::Extent3d {
            width: 64,
            height: 64,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([encoder.finish()]);
    let bytes =
        crate::renderer::test_support::read_buffer(device, &readback, Duration::from_secs(15));
    let base = [
        0.2 * f64::from(alpha),
        0.4 * f64::from(alpha),
        0.8 * f64::from(alpha),
        f64::from(alpha),
    ];
    let over = |source: [f64; 4], dest: [f64; 4]| {
        [
            source[0] * source[3] + dest[0] * (1.0 - source[3]),
            source[1] * source[3] + dest[1] * (1.0 - source[3]),
            source[2] * source[3] + dest[2] * (1.0 - source[3]),
            source[3] + dest[3] * (1.0 - source[3]),
        ]
    };
    let red = over([1.0, 0.0, 0.0, 0.5], base);
    let mut probes = vec![
        (60, 16, base),
        (16, 16, red),
        (32, 32, over([0.0, 1.0, 0.0, 0.25], red)),
        (48, 48, over([0.0, 1.0, 0.0, 0.25], base)),
        (10, 48, over([0.0, 0.0, 1.0, 0.5], base)),
    ];
    if samples == 4 {
        probes.push((60, 40, over([1.0, 1.0, 1.0, 0.5], base)));
        probes.push((62, 40, over([1.0, 1.0, 1.0, 0.5], base)));
    }
    for (i, a) in coverage.into_iter().enumerate() {
        probes.push((
            i * 16 + 8,
            4,
            over([1.0, 1.0, 1.0, f64::from(a) / 255.0], base),
        ));
    }
    let decode = |v: f64| {
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    };
    probes.push((
        32,
        60,
        over(
            [
                decode(128.0 / 255.0),
                decode(192.0 / 255.0),
                decode(64.0 / 255.0),
                128.0 / 255.0,
            ],
            base,
        ),
    ));
    let channels = if matches!(
        format,
        wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
    ) {
        [2, 1, 0, 3]
    } else {
        [0, 1, 2, 3]
    };
    for (x, y, expected) in probes {
        let mut native = [0.0; 4];
        native[3] = expected[3];
        if expected[3] > 0.0 {
            for c in 0..3 {
                let linear = expected[c] / expected[3];
                native[c] = if linear <= 0.0031308 {
                    12.92 * linear
                } else {
                    1.055 * linear.powf(1.0 / 2.4) - 0.055
                };
                if mode == RendererSurfaceAlphaMode::PreMultiplied {
                    native[c] *= expected[3];
                }
            }
        }
        for c in 0..4 {
            let actual = bytes[(y * 64 + x) * 4 + channels[c]];
            let expected = (native[c] * 255.0).round() as u8;
            // Three 8-bit attachment writes, plus transfer encode/decode quantization.
            assert!(
                actual.abs_diff(expected) <= 4,
                "{format:?} samples={samples} mode={mode:?} background={alpha} ({x},{y}) channel={c}: {actual} != {expected}"
            );
        }
    }
}
