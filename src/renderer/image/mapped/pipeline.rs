use super::{CameraUniform, Geometry, Instance};
use crate::renderer::validation2d::{
    clip_triangle_has_stable_signed_area, clip_triangle_is_wholly_outside,
    dynamic_vertex_clip_ranges, offset_screen_ranges, screen_ranges_to_clip,
    world_vertex_screen_ranges,
};
use crate::renderer::{DynamicGpu, Vec2};

impl Geometry {
    pub(in crate::renderer) fn safe_for(&self, camera: CameraUniform, quad: bool) -> bool {
        // Hardware clips the textured triangle after projection. Require a stable
        // input winding even for an edge crossing the viewport, but do not impose
        // the dynamic mesh path's wholly-inside restriction on these images.
        for instance in &self.instances {
            // Every corner uses the same world anchor. Reuse this projection
            // only for this instance and camera, with separate offset proofs.
            let anchor = if quad {
                let [_, _, x, y] = instance.corners[0];
                let Some(screen) = world_vertex_screen_ranges([x, y], 0.0, camera) else {
                    return false;
                };
                Some(screen)
            } else {
                None
            };
            let mut projected = [[(0.0, 0.0); 2]; 4];
            for (out, p) in
                projected
                    .iter_mut()
                    .zip(instance.corners)
                    .take(if quad { 4 } else { 3 })
            {
                let clip = if let Some(anchor) = anchor {
                    offset_screen_ranges(anchor, Vec2::new(p[0], p[1]), camera)
                        .and_then(|screen| screen_ranges_to_clip(screen, camera))
                } else {
                    dynamic_vertex_clip_ranges(
                        DynamicGpu {
                            world_position: [p[0], p[1]],
                            depth: 0.0,
                            color: instance.tint,
                        },
                        camera,
                    )
                };
                let Some(clip) = clip else {
                    return false;
                };
                *out = clip;
            }
            let stable = |clip| {
                clip_triangle_is_wholly_outside(clip)
                    || clip_triangle_has_stable_signed_area(clip, f64::from(f32::MIN_POSITIVE))
            };
            let [a, b, c, d] = projected;
            if !stable([a, b, c]) || (quad && !stable([a, c, d])) {
                return false;
            }
        }
        true
    }
}

pub(in crate::renderer) fn pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    format: wgpu::TextureFormat,
    sample_count: u32,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("sim-engine mapped images"),
        source: wgpu::ShaderSource::Wgsl(include_str!("mapped.wgsl").into()),
    });
    let attributes = wgpu::vertex_attr_array![
        0 => Float32x4, 1 => Float32x4, 2 => Float32x4,
        3 => Float32x4, 4 => Float32x4, 5 => Float32x4
    ];
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("sim-engine mapped image pipeline"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("mapped_vertex"),
            compilation_options: Default::default(),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: size_of::<Instance>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &attributes,
            })],
        },
        primitive: Default::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState {
            count: sample_count,
            ..Default::default()
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("mapped_fragment"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}
