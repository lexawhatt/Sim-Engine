//! Retained 3D frame validation, staging, upload and submission.

use super::upload_changes::UploadSpan;
use super::{
    Arc, Camera3d, Camera3dUniform, Color, Duration, EdgeObjectUniform, GpuTimingSource, Instant,
    LayeredRenderError3d, LayeredRenderReport3d, LogicalPixels, Mesh3dRenderBudget,
    Mesh3dRenderError, Mesh3dRenderReport, Mesh3dRenderer, MeshColorGpu, MeshInstanceGpu,
    RenderTarget3d, Scene3d, SurfaceClipEdge, SurfaceClipVertex, SurfaceEnvironmentGpu,
    SurfaceFrame, SurfaceLightingVertex, TextureMaterial3d, buffer_capacity_fits,
    encode_ordered_scene_pass, gpu_timing, layers, material, surface, texture,
    validate_camera_target_aspect, validate_target_identity,
};

// Keep visible-index dynamic offsets unchanged when edges exist. Surface-only
// frames need neither padded edge staging nor a proportional edge GPU buffer.
pub(super) fn edge_uniform_object_count(scene: &Scene3d) -> usize {
    if scene.instances().iter().any(|instance| {
        instance.visible && instance.wireframe().is_some() && instance.mesh.edge_count > 0
    }) {
        scene.visible_object_count()
    } else {
        0
    }
}

fn camera_for_target(
    renderer_identity: &Arc<()>,
    target: &RenderTarget3d,
    camera: Camera3d,
) -> Result<Camera3dUniform, Mesh3dRenderError> {
    validate_target_identity(renderer_identity, target)?;
    validate_camera_target_aspect(camera, target.logical_viewport())?;
    Camera3dUniform::new(
        camera,
        target.width(),
        target.height(),
        target.pixels_per_logical(),
    )
}

// Scoped to a single rendering call. Its geometry lives in the corresponding
// renderer scratch slot, never reused as a proof across scene mutations.
struct PreparedPass<'a> {
    target: &'a RenderTarget3d,
    scene: &'a Scene3d,
    camera_uniform: Camera3dUniform,
    budget: Mesh3dRenderBudget,
    preflight_duration: Duration,
    previous_surface_capacities: [usize; 6],
}

impl<'a> PreparedPass<'a> {
    #[allow(clippy::too_many_arguments)]
    fn prepare(
        device: &wgpu::Device,
        renderer_identity: &Arc<()>,
        target: &'a RenderTarget3d,
        scene: &'a Scene3d,
        camera: Camera3d,
        budget: Mesh3dRenderBudget,
        edge_object_stride: usize,
        scratch: &mut SurfaceFrame,
    ) -> Result<Self, Mesh3dRenderError> {
        let start = Instant::now();
        let previous_surface_capacities = scratch.capacity_bytes();
        let camera_uniform = Mesh3dRenderer::prepare_frame(
            device,
            renderer_identity,
            target,
            scene,
            camera,
            budget,
            edge_object_stride,
            scratch,
        )?;
        Ok(Self {
            target,
            scene,
            camera_uniform,
            budget,
            previous_surface_capacities,
            preflight_duration: start.elapsed(),
        })
    }
}

impl Mesh3dRenderer {
    pub(super) fn retained_frame_cpu_bytes(&self) -> usize {
        self.instances
            .capacity()
            .saturating_mul(std::mem::size_of::<MeshInstanceGpu>())
            .saturating_add(self.edge_object_bytes.capacity())
            .saturating_add(self.surface_frame.retained_cpu_bytes())
            .saturating_add(self.layer_detail_frame.retained_cpu_bytes())
    }

    pub(super) fn retained_frame_gpu_bytes(&self) -> usize {
        [
            Some(&self.camera_uniform_buffer),
            Some(&self.instance_buffer),
            Some(&self.edge_object_buffer),
            self.clipped_surface_buffer.as_ref(),
            self.clipped_color_buffer.as_ref(),
            self.clipped_lighting_buffer.as_ref(),
            self.clipped_edge_buffer.as_ref(),
        ]
        .into_iter()
        .flatten()
        .fold(0usize, |total, buffer| {
            total.saturating_add(buffer.size() as usize)
        })
    }

    pub(super) fn preflight_scene3d(
        device: &wgpu::Device,
        renderer_identity: &Arc<()>,
        target: &RenderTarget3d,
        scene: &Scene3d,
        camera: Camera3d,
        budget: Mesh3dRenderBudget,
    ) -> Result<(Camera3dUniform, SurfaceFrame), Mesh3dRenderError> {
        let mut frame = SurfaceFrame::default();
        let camera = Self::prepare_frame(
            device,
            renderer_identity,
            target,
            scene,
            camera,
            budget,
            Self::required_edge_stride(device),
            &mut frame,
        )?;
        Ok((camera, frame))
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_frame(
        device: &wgpu::Device,
        renderer_identity: &Arc<()>,
        target: &RenderTarget3d,
        scene: &Scene3d,
        camera: Camera3d,
        budget: Mesh3dRenderBudget,
        edge_object_stride: usize,
        frame: &mut SurfaceFrame,
    ) -> Result<Camera3dUniform, Mesh3dRenderError> {
        frame.reset();
        let result = (|| {
            let mut camera_uniform = camera_for_target(renderer_identity, target, camera)?;
            if scene.visible_object_count() > u32::MAX as usize {
                return Err(Mesh3dRenderError::InstanceCapacityTooLarge);
            }
            let capacity = scene
                .visible_object_count()
                .max(1)
                .checked_next_power_of_two()
                .ok_or(Mesh3dRenderError::InstanceCapacityTooLarge)?;
            let edge_capacity = edge_uniform_object_count(scene)
                .checked_next_power_of_two()
                .ok_or(Mesh3dRenderError::InstanceCapacityTooLarge)?;
            if !buffer_capacity_fits::<MeshInstanceGpu>(device, capacity)
                || edge_capacity
                    .checked_mul(edge_object_stride)
                    .is_none_or(|bytes| {
                        bytes as u64 > device.limits().max_buffer_size || bytes > u32::MAX as usize
                    })
            {
                return Err(Mesh3dRenderError::InstanceCapacityTooLarge);
            }
            camera_uniform.environment = SurfaceEnvironmentGpu::new(scene, camera);
            let effects = budget.surface_effects();
            if (effects.affine_uv() || effects.vertex_snap_grid()[0] != 0)
                && budget.surface_policy() != super::SurfaceRasterization3d::Native
            {
                return Err(Mesh3dRenderError::UnsupportedSurfaceEffects);
            }
            camera_uniform.environment.effects = [
                f32::from(effects.quantization_levels()),
                f32::from(effects.dither_strength()) / 255.0,
                f32::from(effects.scanline_strength()) / 255.0,
                if effects.affine_uv() { 1.0 } else { 0.0 },
            ];
            let grid = effects.vertex_snap_grid();
            camera_uniform.environment.snap = [f32::from(grid[0]), f32::from(grid[1]), 0.0, 0.0];
            if grid[0] != 0 {
                for instance in scene
                    .instances()
                    .iter()
                    .filter(|instance| instance.is_visible())
                {
                    if instance.wireframe().is_some() {
                        return Err(Mesh3dRenderError::UnsupportedSurfaceEffects);
                    }
                    let model = instance
                        .transform()
                        .model_rows()
                        .map_err(|_| Mesh3dRenderError::InvalidGeometryTransform)?;
                    for &vertex in instance.mesh().source().vertices() {
                        let clip =
                            super::shader_clip_point_ranges(vertex, model, camera_uniform.rows())?;
                        let w = clip[3];
                        if w.minimum < 1.0e-10 || w.maximum > 1.0e10 {
                            return Err(Mesh3dRenderError::InvalidGeometryTransform
                                .for_object(instance.id()));
                        }
                        for coordinate in &clip[..2] {
                            let quotient = super::wgsl_division_range(
                                (coordinate.minimum, coordinate.maximum),
                                (w.minimum, w.maximum),
                            )
                            .ok_or(
                                Mesh3dRenderError::InvalidGeometryTransform
                                    .for_object(instance.id()),
                            )?;
                            if quotient.0 < -1024.0 || quotient.1 > 1024.0 {
                                return Err(Mesh3dRenderError::InvalidGeometryTransform
                                    .for_object(instance.id()));
                            }
                        }
                    }
                }
            }
            material::prepare_order_into(scene, camera, budget, &mut frame.order)?;
            surface::preflight_into(
                renderer_identity,
                scene,
                camera_uniform,
                budget,
                device.limits().max_buffer_size,
                frame,
            )?;
            Ok(camera_uniform)
        })();
        if result.is_err() {
            frame.reset();
        }
        result
    }

    /// Reference fixtures can explicitly overwrite private GPU buffers. Public
    /// callers cannot do this; a new logical renderer naturally starts empty.
    #[cfg(test)]
    pub(super) fn invalidate_upload_history(&mut self) {
        self.previous_camera = None;
        self.instances.clear();
        self.edge_object_bytes.clear();
    }
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn render_scene3d(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        renderer_identity: &Arc<()>,
        target: &RenderTarget3d,
        scene: &Scene3d,
        camera: Camera3d,
        budget: Mesh3dRenderBudget,
    ) -> Result<Mesh3dRenderReport, Mesh3dRenderError> {
        self.render_scene3d_with_timing(
            device,
            queue,
            renderer_identity,
            target,
            scene,
            camera,
            budget,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn render_scene3d_with_timing(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        renderer_identity: &Arc<()>,
        target: &RenderTarget3d,
        scene: &Scene3d,
        camera: Camera3d,
        budget: Mesh3dRenderBudget,
        gpu_timing: Option<&mut gpu_timing::GpuTimingCollector>,
    ) -> Result<Mesh3dRenderReport, Mesh3dRenderError> {
        let pass = PreparedPass::prepare(
            device,
            renderer_identity,
            target,
            scene,
            camera,
            budget,
            self.edge_object_stride,
            &mut self.surface_frame,
        )?;
        self.submit_prepared(device, queue, pass, gpu_timing)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn render_layered_passes(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        renderer_identity: &Arc<()>,
        [low_target, base_target, detail_target]: [&RenderTarget3d; 3],
        [base, detail]: [&Scene3d; 2],
        camera: Camera3d,
        budgets: [Mesh3dRenderBudget; 2],
        mut gpu_timing: Option<&mut gpu_timing::GpuTimingCollector>,
    ) -> Result<LayeredRenderReport3d, LayeredRenderError3d> {
        let [base_budget, detail_budget] = budgets.map(|budget| budget.with_existing_depth(false));
        let start = Instant::now();
        layers::validate_surface_modes(base)?;
        let base_modes_duration = start.elapsed();
        let start = Instant::now();
        layers::validate_surface_modes(detail)?;
        let detail_modes_duration = start.elapsed();
        let mut low_pass = PreparedPass::prepare(
            device,
            renderer_identity,
            low_target,
            base,
            camera,
            base_budget,
            self.edge_object_stride,
            &mut self.surface_frame,
        )?;

        low_pass.preflight_duration += base_modes_duration;
        // The same scene, camera, budget and clip-space geometry are used
        // twice. Only edge proofs depend on viewport pixels, and layered
        // scenes forbid edges. Still validate both target identities, aspects
        // and uniform ranges independently.
        let start = Instant::now();
        let mut native_camera = camera_for_target(renderer_identity, base_target, camera)?;
        native_camera.environment = low_pass.camera_uniform.environment;
        let native_pass = PreparedPass {
            target: base_target,
            scene: base,
            camera_uniform: native_camera,
            budget: base_budget,
            previous_surface_capacities: self.surface_frame.capacity_bytes(),
            preflight_duration: start.elapsed(),
        };
        let mut detail_pass = PreparedPass::prepare(
            device,
            renderer_identity,
            detail_target,
            detail,
            camera,
            detail_budget,
            self.edge_object_stride,
            &mut self.layer_detail_frame,
        )?;
        detail_pass.preflight_duration += detail_modes_duration;
        let low = self.submit_prepared(device, queue, low_pass, gpu_timing.as_deref_mut())?;
        let base = self.submit_prepared(device, queue, native_pass, gpu_timing.as_deref_mut())?;
        // Keep both allocations warm for the next call, including on an
        // error growing an upload buffer during the final submission.
        std::mem::swap(&mut self.surface_frame, &mut self.layer_detail_frame);
        let detail = self.submit_prepared(device, queue, detail_pass, gpu_timing);
        std::mem::swap(&mut self.surface_frame, &mut self.layer_detail_frame);
        Ok(LayeredRenderReport3d {
            low,
            base,
            detail: detail?,
        })
    }

    fn submit_prepared(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pass: PreparedPass<'_>,
        mut gpu_timing: Option<&mut gpu_timing::GpuTimingCollector>,
    ) -> Result<Mesh3dRenderReport, Mesh3dRenderError> {
        let upload_started_at = Instant::now();
        let PreparedPass {
            target,
            scene,
            camera_uniform,
            budget,
            preflight_duration,
            previous_surface_capacities,
        } = pass;
        let previous_instance_bytes =
            self.instances.capacity() * std::mem::size_of::<MeshInstanceGpu>();
        let previous_edge_bytes = self.edge_object_bytes.capacity();
        let previous_frame_gpu_bytes = self.retained_frame_gpu_bytes();
        let surface_frame = &self.surface_frame;
        let visible_count = scene.visible_object_count();
        let edge_object_count = edge_uniform_object_count(scene);
        let mut uploaded_bytes = surface_frame.report.generated_upload_bytes();
        let mut upload_calls = usize::from(!surface_frame.vertices.is_empty())
            + usize::from(!surface_frame.colors.is_empty())
            + usize::from(!surface_frame.lighting.is_empty())
            + usize::from(!surface_frame.edges.is_empty());
        let replacement_surface_buffer =
            if surface_frame.vertices.len() > self.clipped_surface_capacity {
                Some(device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("sim-engine clipped 3D surface buffer"),
                    size: (surface_frame.vertices.len() * std::mem::size_of::<SurfaceClipVertex>())
                        as u64,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }))
            } else {
                None
            };
        let replacement_lighting_buffer = if surface_frame.lighting.len()
            > self.clipped_lighting_capacity
        {
            Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("sim-engine canonical 3D lighting attributes"),
                size: (surface_frame.lighting.len() * std::mem::size_of::<SurfaceLightingVertex>())
                    as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }))
        } else {
            None
        };
        let replacement_color_buffer = if surface_frame.colors.len() > self.clipped_color_capacity {
            Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("sim-engine clipped 3D vertex color buffer"),
                size: (surface_frame.colors.len() * std::mem::size_of::<MeshColorGpu>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }))
        } else {
            None
        };
        let replacement_edge_buffer = if surface_frame.edges.len() > self.clipped_edge_capacity {
            Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("sim-engine canonical clip-space 3D edge buffer"),
                size: (surface_frame.edges.len() * std::mem::size_of::<SurfaceClipEdge>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }))
        } else {
            None
        };
        let replace_instance_buffer = visible_count > self.instance_capacity;
        let replace_edge_buffer = edge_object_count > self.edge_object_capacity;
        let replace_instance_staging = visible_count > self.instances.capacity();
        let replace_edge_staging =
            edge_object_count * self.edge_object_stride > self.edge_object_bytes.capacity();
        let generated_replacements = [
            replacement_surface_buffer.as_ref(),
            replacement_lighting_buffer.as_ref(),
            replacement_color_buffer.as_ref(),
            replacement_edge_buffer.as_ref(),
        ];
        let buffer_allocation_count = generated_replacements.iter().flatten().count()
            + usize::from(replace_instance_buffer)
            + usize::from(replace_edge_buffer);
        let replacement_generated_bytes = generated_replacements
            .into_iter()
            .flatten()
            .fold(0usize, |total, buffer| {
                total.saturating_add(buffer.size() as usize)
            });
        if let Err(error) = self.ensure_frame_capacity(device, visible_count, edge_object_count) {
            self.surface_frame.reset();
            return Err(error);
        }
        // Conservative overlap bound: unchanged arrays are counted once; a
        // capacity replacement may temporarily own both old and new allocations.
        let old_surface_overlap = previous_surface_capacities
            .into_iter()
            .zip(self.surface_frame.capacity_bytes())
            .filter(|(old, new)| old != new)
            .fold(0usize, |sum, (old, _)| sum.saturating_add(old));
        let peak_frame_cpu_bytes = self
            .retained_frame_cpu_bytes()
            .saturating_add(old_surface_overlap)
            .saturating_add(if replace_instance_staging {
                previous_instance_bytes
            } else {
                0
            })
            .saturating_add(if replace_edge_staging {
                previous_edge_bytes
            } else {
                0
            });
        let surface_frame = &self.surface_frame;
        let peak_frame_gpu_bytes = previous_frame_gpu_bytes
            .saturating_add(replacement_generated_bytes)
            .saturating_add(if replace_instance_buffer {
                self.instance_buffer.size() as usize
            } else {
                0
            })
            .saturating_add(if replace_edge_buffer {
                self.edge_object_buffer.size() as usize
            } else {
                0
            });
        if let Some(buffer) = replacement_surface_buffer {
            self.clipped_surface_buffer = Some(buffer);
            self.clipped_surface_capacity = surface_frame.vertices.len();
        }
        if let Some(buffer) = replacement_edge_buffer {
            self.clipped_edge_buffer = Some(buffer);
            self.clipped_edge_capacity = surface_frame.edges.len();
        }
        if let Some(buffer) = replacement_lighting_buffer {
            self.clipped_lighting_buffer = Some(buffer);
            self.clipped_lighting_capacity = surface_frame.lighting.len();
        }
        if let Some(buffer) = &self.clipped_lighting_buffer
            && !surface_frame.lighting.is_empty()
        {
            queue.write_buffer(buffer, 0, bytemuck::cast_slice(&surface_frame.lighting));
        }
        if let Some(buffer) = replacement_color_buffer {
            self.clipped_color_buffer = Some(buffer);
            self.clipped_color_capacity = surface_frame.colors.len();
        }
        if let Some(buffer) = &self.clipped_color_buffer
            && !surface_frame.colors.is_empty()
        {
            queue.write_buffer(buffer, 0, bytemuck::cast_slice(&surface_frame.colors));
        }
        if let Some(buffer) = &self.clipped_surface_buffer
            && !surface_frame.vertices.is_empty()
        {
            queue.write_buffer(buffer, 0, bytemuck::cast_slice(&surface_frame.vertices));
        }
        if let Some(buffer) = &self.clipped_edge_buffer
            && !surface_frame.edges.is_empty()
        {
            queue.write_buffer(buffer, 0, bytemuck::cast_slice(&surface_frame.edges));
        }
        let mut instance_changes = UploadSpan::default();
        let mut edge_changes = UploadSpan::default();
        let previous_edge_len = self.edge_object_bytes.len();
        self.edge_object_bytes
            .resize(edge_object_count.saturating_mul(self.edge_object_stride), 0);
        let triangle_count = surface_frame.report.submitted_triangle_count();
        let mut edge_count = 0usize;
        for (object_index, instance) in scene
            .instances()
            .iter()
            .filter(|instance| instance.visible)
            .enumerate()
        {
            let model_rows = surface_frame.objects[object_index].model_rows;
            let normal_rows = surface_frame.objects[object_index].transport.normal_rows;
            let next_instance = MeshInstanceGpu {
                normal_row_0: normal_rows[0],
                normal_row_1: normal_rows[1],
                normal_row_2: normal_rows[2],
                model_row_0: model_rows[0],
                model_row_1: model_rows[1],
                model_row_2: model_rows[2],
                surface: material::surface_parameters(instance.style.surface_style()),
                uv_transform: texture::material_uv_parameters(instance.mesh.material()),
                color: {
                    let color = instance
                        .style
                        .surface_style()
                        .map_or(Color::BLACK, |surface| surface.color())
                        .to_array();
                    let tint = instance
                        .mesh
                        .material()
                        .map_or(Color::WHITE, TextureMaterial3d::tint)
                        .to_array();
                    std::array::from_fn(|index| color[index] * tint[index])
                },
            };
            let instance_start = object_index * std::mem::size_of::<MeshInstanceGpu>();
            if let Some(previous) = self.instances.get_mut(object_index) {
                instance_changes.replace(instance_start, previous, next_instance);
            } else {
                self.instances.push(next_instance);
                instance_changes
                    .mark(instance_start..instance_start + std::mem::size_of::<MeshInstanceGpu>());
            }
            let mut edge_uniform = <EdgeObjectUniform as bytemuck::Zeroable>::zeroed();
            if let Some(style) = instance
                .wireframe()
                .filter(|_| instance.mesh.edge_count > 0)
            {
                let instance_edge_count = instance.mesh.source().display_edges().len();
                edge_count = edge_count.saturating_add(instance_edge_count);
                let hidden_color = style.hidden_color().unwrap_or(style.visible_color());
                let hidden_width = style.hidden_width().map_or(0.0, LogicalPixels::get);
                let (dash_length, gap_length) = style
                    .hidden_pattern()
                    .map_or((1.0, 1.0), |(dash, gap)| (dash.get(), gap.get()));
                edge_uniform = EdgeObjectUniform {
                    model_row_0: model_rows[0],
                    model_row_1: model_rows[1],
                    model_row_2: model_rows[2],
                    visible_color: style.visible_color().to_array(),
                    hidden_color: hidden_color.to_array(),
                    edge_style: [
                        style.visible_width().get(),
                        hidden_width,
                        dash_length,
                        gap_length,
                    ],
                };
            }
            if edge_object_count > 0 {
                let start = object_index * self.edge_object_stride;
                let end = start + std::mem::size_of::<EdgeObjectUniform>();
                edge_changes.replace_bytes(
                    start,
                    &mut self.edge_object_bytes[start..end],
                    bytemuck::bytes_of(&edge_uniform),
                );
                if start >= previous_edge_len {
                    // Newly exposed zero-valued slots are also unknown on GPU.
                    edge_changes.mark(start..start + self.edge_object_stride);
                }
            }
        }
        self.instances.truncate(visible_count);
        if replace_instance_buffer || replace_instance_staging {
            instance_changes
                .force_full(self.instances.len() * std::mem::size_of::<MeshInstanceGpu>());
        }
        if replace_edge_buffer || replace_edge_staging {
            edge_changes.force_full(self.edge_object_bytes.len());
        }
        if self.previous_camera.as_ref().is_none_or(|previous| {
            bytemuck::bytes_of(previous) != bytemuck::bytes_of(&camera_uniform)
        }) {
            queue.write_buffer(
                &self.camera_uniform_buffer,
                0,
                bytemuck::bytes_of(&camera_uniform),
            );
            uploaded_bytes = uploaded_bytes.saturating_add(std::mem::size_of::<Camera3dUniform>());
            upload_calls += 1;
        }
        self.previous_camera = Some(camera_uniform);
        if let Some(range) = instance_changes.range() {
            queue.write_buffer(
                &self.instance_buffer,
                range.start as u64,
                &bytemuck::cast_slice::<_, u8>(&self.instances)[range],
            );
            uploaded_bytes = uploaded_bytes.saturating_add(instance_changes.byte_count());
            upload_calls += 1;
        }
        if let Some(range) = edge_changes.range() {
            queue.write_buffer(
                &self.edge_object_buffer,
                range.start as u64,
                &self.edge_object_bytes[range],
            );
            uploaded_bytes = uploaded_bytes.saturating_add(edge_changes.byte_count());
            upload_calls += 1;
        }
        let staging_upload_duration = upload_started_at.elapsed();
        let upload = preflight_duration.saturating_add(staging_upload_duration);
        let encode_started_at = Instant::now();
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("sim-engine retained 3D scene encoder"),
        });
        let timing = gpu_timing
            .as_deref_mut()
            .and_then(|collector| collector.reserve(GpuTimingSource::Scene3d));
        let draw_call_count = encode_ordered_scene_pass(
            &mut encoder,
            self,
            &target.color.view,
            &target.depth_view,
            scene.background(),
            scene.instances(),
            &surface_frame.order,
            timing.as_ref().map(|timing| timing.timestamp_writes()),
            budget.loads_existing_depth(),
        );
        if let Some(timing) = &timing {
            timing.resolve(&mut encoder);
        }
        queue.submit([encoder.finish()]);
        target.color.mark_written();
        let gpu_timing_id = match (gpu_timing, timing) {
            (Some(collector), Some(timing)) => Some(collector.submitted(timing)),
            _ => None,
        };
        let encode_submit = encode_started_at.elapsed();
        Ok(Mesh3dRenderReport {
            object_count: visible_count - surface_frame.report.culled_object_count(),
            triangle_count,
            edge_count,
            render_pass_count: 1,
            draw_call_count,
            upload,
            preflight_duration,
            staging_upload_duration,
            encode_submit,
            preflight: surface_frame.report,
            gpu_timing_id,
            uploaded_bytes,
            upload_calls,
            buffer_allocation_count,
            retained_frame_cpu_bytes: self.retained_frame_cpu_bytes(),
            retained_frame_gpu_bytes: self.retained_frame_gpu_bytes(),
            staging_capacity_bytes: self.retained_frame_cpu_bytes(),
            peak_frame_cpu_bytes,
            peak_frame_gpu_bytes,
        })
    }
}
