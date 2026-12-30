//! Four gray texels surrounded by green exercise nonzero atlas origins, single
//! texel height, bilinear edge clamping and the internal MSAA triangle seam.
use super::*;
use crate::renderer::image::{
    ImageBatchPlacement, ImageBudget, ImageInstance, ImageRenderer, ImageSampling, ImageSprite2d,
    ImageUniform, batch_uniform, create_image_resources,
};
use crate::renderer::{
    Camera2d, LogicalViewport, LogicalViewportRegion, screen_camera, test_support,
};
use std::time::Duration;
use wgpu::util::DeviceExt;

const GRAY: [u8; 4] = [0, 80, 160, 255];

pub(in crate::renderer::image) fn verify_sampling(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    format: wgpu::TextureFormat,
    production_samples: u32,
) {
    let mut atlas = [[0, 255, 0, 255]; 18];
    atlas[7..11].copy_from_slice(&GRAY.map(|g| [g, g, g, 255]));
    let image = create_image_resources(
        device,
        queue,
        Arc::new(()),
        6,
        3,
        atlas.concat(),
        ImageBudget::default(),
    )
    .unwrap();
    let source = ImageTexelRect::new(1, 1, 4, 1).unwrap();
    for samples in std::iter::once(1).chain((production_samples != 1).then_some(production_samples))
    {
        let probe = Probe {
            device,
            queue,
            format,
            samples,
            image: &image,
            renderer: ImageRenderer::new(device, format, samples),
        };
        for dpi in [1.0, 1.25] {
            for scale in [1, 2] {
                for sampling in [ImageSampling::Nearest, ImageSampling::Linear] {
                    probe.compare_paths(source, scale, dpi, sampling);
                }
            }
        }
        probe.check_camera_translation(source);
        eprintln!(
            "Atlas sampling oracle passed for {format:?}, MSAA {samples}, DPI 1/1.25, 1x/2x, nearest/linear, region and flip. Sprite at 0 and 2^24 covers [280,1640)."
        );
    }
}

struct Probe<'a> {
    device: &'a wgpu::Device,
    queue: &'a wgpu::Queue,
    format: wgpu::TextureFormat,
    samples: u32,
    image: &'a Image2d,
    renderer: ImageRenderer,
}

impl Probe<'_> {
    fn compare_paths(&self, source: ImageTexelRect, scale: u32, dpi: f32, sampling: ImageSampling) {
        let size = (4 * scale, scale);
        let width = size.0 as f32 / dpi;
        let height = size.1 as f32 / dpi;
        let viewport = LogicalViewport::new(width, height).unwrap();
        let mut reference = None;
        let mut check = |name: &str, pixels: Vec<u8>, flipped: bool| {
            assert_eq!(pixels.len(), size.0 as usize * 4);
            let screen = reference.get_or_insert_with(|| pixels.clone());
            for (x, pixel) in pixels.chunks_exact(4).enumerate() {
                let column = if flipped { size.0 as usize - 1 - x } else { x };
                if sampling == ImageSampling::Nearest {
                    let first = column / scale as usize * scale as usize * 4;
                    assert_eq!(
                        pixel,
                        &screen[first..first + 4],
                        "{name} x={x} stripe width"
                    );
                }
                let expected = expected_gray(column, scale, sampling, self.format);
                // The sRGB conversions may round to an adjacent 8-bit level.
                assert!(
                    pixel[..3].iter().all(|value| value.abs_diff(expected) <= 1) && pixel[3] == 255,
                    "{name} x={x} {sampling:?} scale={scale} dpi={dpi} samples={} format={:?}: expected {expected}, got {pixel:?} in {pixels:?}",
                    self.samples,
                    self.format,
                );
            }
        };
        let screen = ImageUniform::screen([1., 1., 0., 0.], source, Color::WHITE);
        let world = ImageUniform::world(
            [
                Vec2::new(-1., 1.),
                Vec2::ONE,
                Vec2::splat(-1.),
                Vec2::new(1., -1.),
            ],
            source,
            Color::WHITE,
        );
        for (name, uniform) in [("screen", screen), ("world", world)] {
            check(
                name,
                self.render(
                    size,
                    sampling,
                    &self.renderer.pipeline,
                    bytemuck::bytes_of(&uniform),
                    None,
                ),
                false,
            );
        }
        let destination =
            LogicalViewportRegion::new(LogicalScreenPosition::new(0., 0.), viewport).unwrap();
        let sprite = ImageSprite2d::new(source, destination, Color::WHITE).unwrap();
        let instance = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::bytes_of(&ImageInstance::from_sprite(sprite)),
                usage: wgpu::BufferUsages::VERTEX,
            });
        let uniform = batch_uniform(viewport, Vec2::ZERO, ImageBatchPlacement::default()).unwrap();
        check(
            "batch",
            self.render(
                size,
                sampling,
                &self.renderer.batch_pipeline,
                bytemuck::bytes_of(&uniform),
                Some((&instance, 6, 1)),
            ),
            false,
        );
        let camera = CameraUniform::new(Camera2d::new(Vec2::ZERO, 1.).unwrap(), viewport).unwrap();
        let sprite = WorldSprite2d::new(
            source,
            Vec2::ZERO,
            Vec2::new(width, height),
            Vec2::splat(0.5),
            0.,
        )
        .unwrap();
        for flip in [false, true] {
            let instance = sprite.with_flips(flip, false).instance();
            check(
                "world sprite",
                self.mapped(size, sampling, camera, None, &[instance]),
                flip,
            );
        }
        let vertices = [[0., 0.], [1., 0.], [1., 1.], [0., 1.]].map(|[u, v]| {
            ImageVertex2d::new(
                LogicalScreenPosition::new(u * width, v * height),
                Vec2::new(u, v),
            )
            .unwrap()
        });
        let instances: Vec<_> = fan(&vertices, Color::WHITE).unwrap().collect();
        let camera = CameraUniform::new(screen_camera(viewport).unwrap(), viewport).unwrap();
        check(
            "polygon",
            self.mapped(size, sampling, camera, Some(source), &instances),
            false,
        );
    }

    fn check_camera_translation(&self, source: ImageTexelRect) {
        let viewport = LogicalViewport::new(1920., 1080.).unwrap();
        let render = |position| {
            let sprite =
                WorldSprite2d::new(source, position, Vec2::new(42.5, 16.), Vec2::splat(0.5), 0.)
                    .unwrap();
            let camera =
                CameraUniform::new(Camera2d::new(position, 32.).unwrap(), viewport).unwrap();
            self.mapped(
                (1920, 1080),
                ImageSampling::Nearest,
                camera,
                None,
                &[sprite.instance()],
            )
        };
        let original = render(Vec2::ZERO);
        let shifted = render(Vec2::new(16_777_216., 0.));
        for (x, (a, b)) in original
            .chunks_exact(4)
            .zip(shifted.chunks_exact(4))
            .enumerate()
        {
            let alpha = if (280..1640).contains(&x) { 255 } else { 0 };
            assert_eq!(a[3], alpha, "unexpected coverage at x={x}");
            assert_eq!(a, b, "moving the camera and sprite changed pixel x={x}");
        }
    }

    fn mapped(
        &self,
        size: (u32, u32),
        sampling: ImageSampling,
        camera: CameraUniform,
        source: Option<ImageTexelRect>,
        instances: &[Instance],
    ) -> Vec<u8> {
        let uniform = Uniform::new(
            camera,
            source.map_or([0.; 4], region),
            self.image.size(),
            source.is_some(),
            false,
        );
        let geometry = Geometry {
            renderer_identity: self.image.renderer_identity.clone(),
            buffer: self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: None,
                    contents: bytemuck::cast_slice(instances),
                    usage: wgpu::BufferUsages::VERTEX,
                }),
            capacity: instances.len(),
            instances: instances.to_vec(),
        };
        assert!(geometry.safe_for(camera, source.is_none()));
        self.render(
            size,
            sampling,
            &self.renderer.mapped_pipeline,
            bytemuck::bytes_of(&uniform),
            Some((
                &geometry.buffer,
                if source.is_some() { 3 } else { 6 },
                instances.len() as u32,
            )),
        )
    }

    // Read only the center scanline, even in the 1920x1080 precision case.
    fn render(
        &self,
        size: (u32, u32),
        sampling: ImageSampling,
        pipeline: &wgpu::RenderPipeline,
        uniform: &[u8],
        instances: Option<(&wgpu::Buffer, u32, u32)>,
    ) -> Vec<u8> {
        let uniform = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: uniform,
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let binding = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.renderer.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&self.image.view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(self.renderer.sampler(sampling)),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: uniform.as_entire_binding(),
                },
            ],
        });
        let descriptor = wgpu::TextureDescriptor {
            label: Some("atlas sampling oracle"),
            size: wgpu::Extent3d {
                width: size.0,
                height: size.1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        };
        let target = self.device.create_texture(&descriptor);
        let view = target.create_view(&Default::default());
        let multisampled = (self.samples > 1).then(|| {
            self.device
                .create_texture(&wgpu::TextureDescriptor {
                    sample_count: self.samples,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                    ..descriptor
                })
                .create_view(&Default::default())
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: multisampled.as_ref().unwrap_or(&view),
                    depth_slice: None,
                    resolve_target: multisampled.as_ref().map(|_| &view),
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &binding, &[]);
            if let Some((data, vertices, count)) = instances {
                pass.set_vertex_buffer(0, data.slice(..));
                pass.draw(0..vertices, 0..count);
            } else {
                pass.draw(0..6, 0..1);
            }
        }
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: u64::from(size.0) * 4,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                origin: wgpu::Origin3d {
                    x: 0,
                    y: size.1 / 2,
                    z: 0,
                },
                ..target.as_image_copy()
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: Default::default(),
            },
            wgpu::Extent3d {
                width: size.0,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit([encoder.finish()]);
        test_support::read_buffer(self.device, &readback, Duration::from_secs(5))
    }
}

fn expected_gray(x: usize, scale: u32, sampling: ImageSampling, format: wgpu::TextureFormat) -> u8 {
    let decode = |gray: u8| {
        let c = f64::from(gray) / 255.0;
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    };
    let position = (x as f64 + 0.5) / f64::from(scale);
    let linear = match sampling {
        ImageSampling::Nearest => decode(GRAY[position.floor() as usize]),
        ImageSampling::Linear => {
            let center = (position - 0.5).clamp(0., 3.);
            let a = decode(GRAY[center.floor() as usize]);
            let b = decode(GRAY[center.ceil() as usize]);
            a + (b - a) * center.fract()
        }
    };
    let encoded = if !format.is_srgb() {
        linear
    } else if linear <= 0.0031308 {
        12.92 * linear
    } else {
        1.055 * linear.powf(1. / 2.4) - 0.055
    };
    (encoded * 255.).round() as u8
}
