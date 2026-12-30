//! Ordinary and prepared scene drawing through the shared geometry pipeline.

use super::{
    Arc, Camera2d, CameraUniform, Color, Duration, DynamicMesh2d, GeometryExtents,
    GeometryValidationSource, Instant, LogicalViewport, LogicalViewportRegion, PhysicalPerLogical,
    PreparedDrawBatch, PreparedScene, PreparedSceneError, PreparedSceneRenderError,
    PreparedScreenScene, RenderReport, RenderStatus, RenderTarget2d, RenderTargetError,
    RenderTargetLoad, RendererFrameError, RendererFrameMetrics, RendererPreparationMetrics, Scene,
    ScissorRect, ScreenScene, TessellationStats, Vec2, Vertex, WgpuRenderer, buffer_capacity_fits,
    create_vertex_buffer, dynamic_vertex_capacity, geometry_is_safe_for,
    initialization::SurfaceAcquisition, logical_viewport_scissor, premultiplied_wgpu_color,
    prepare_scene_resources, prepared_scene_belongs_to, render_report,
    restore_prepared_scene_resources, scene_estimate_fits_streaming_device, screen_camera,
    tessellate_scene,
};

/// Computed once per direct draw and used unchanged for proof, upload and clipping.
struct SceneProjection {
    viewport: LogicalViewport,
    origin: Vec2,
    scale: f32,
    scissor: ScissorRect,
    camera_uniform: CameraUniform,
}

impl SceneProjection {
    fn new(
        camera: Camera2d,
        target: LogicalViewport,
        region: Option<LogicalViewportRegion>,
        scale: f32,
        width: u32,
        height: u32,
    ) -> Result<Self, RendererFrameError> {
        let (viewport, origin) = match region {
            Some(region) => (region.viewport(), region.origin().to_vec2()),
            None => (target, Vec2::ZERO),
        };
        let max = origin + viewport.size();
        if !origin.is_finite()
            || !max.is_finite()
            || origin.x < 0.0
            || origin.y < 0.0
            || max.x > target.width()
            || max.y > target.height()
        {
            return Err(RendererFrameError::InvalidViewport);
        }
        let scissor = logical_viewport_scissor(origin, viewport, scale, width, height)
            .ok_or(RendererFrameError::InvalidViewport)?;
        let camera_uniform = CameraUniform::new_in_region(camera, viewport, origin, target)
            .ok_or(RendererFrameError::InvalidGeometryTransform)?;
        Ok(Self {
            viewport,
            origin,
            scale,
            scissor,
            camera_uniform,
        })
    }

    fn draw_batches(&self, pass: &mut wgpu::RenderPass<'_>, batches: &[PreparedDrawBatch]) {
        for batch in batches {
            let scissor = match batch.screen_clip {
                Some(clip) => {
                    let Some(scissor) =
                        self.scissor
                            .clipped(self.origin, self.viewport, self.scale, clip)
                    else {
                        continue;
                    };
                    scissor
                }
                None => self.scissor,
            };
            pass.set_scissor_rect(scissor.x, scissor.y, scissor.width, scissor.height);
            pass.draw(batch.vertex_range.clone(), 0..1);
        }
    }
}

// A stream stays in the renderer's scratch buffers until submission. Retained
// sources borrow their own buffers and carry no pending vertex upload.
enum ValidatedGeometry<'a> {
    Streaming(&'a TessellationStats, &'a RendererPreparationMetrics),
    Prepared(&'a PreparedScene),
    Dynamic(&'a DynamicMesh2d),
}

pub(super) fn tessellate_and_validate(
    scene: &Scene,
    camera_uniform: CameraUniform,
    vertices: &mut Vec<Vertex>,
    batches: &mut Vec<PreparedDrawBatch>,
    preparation: &mut RendererPreparationMetrics,
) -> Result<TessellationStats, RendererFrameError> {
    let start = vertices.len();
    let generation = Instant::now();
    let stats = tessellate_scene(scene, vertices, batches)?;
    preparation.tessellation += generation.elapsed();

    let validation = Instant::now();
    let appended = &vertices[start..];
    let safe = geometry_is_safe_for(
        GeometryExtents::from_vertices(appended),
        GeometryValidationSource::Tessellated(appended),
        camera_uniform,
    );
    preparation.geometry_validation += validation.elapsed();
    preparation.streaming_geometry_checks += 1;
    if !safe {
        vertices.truncate(start);
        return Err(RendererFrameError::InvalidGeometryTransform);
    }
    Ok(stats)
}

impl WgpuRenderer {
    /// Draws a retained analytic screen batch into a single-sample color target.
    ///
    /// `pixel_scale` is the target's physical texels per logical pixel, independent
    /// of window DPI. Primitive positions and captured clips are local to the
    /// optional viewport. The target is explicitly loaded or cleared, including
    /// outside the viewport. Colors use the target's existing premultiplied-alpha
    /// storage contract. This submits offscreen work, never a surface present.
    ///
    /// Restored resources must belong to the active renderer. All synchronous
    /// source/viewport/clear-color validation happens before a queue write.
    pub fn render_screen_primitive_batch_to_target(
        &mut self,
        target: &RenderTarget2d,
        batch: &super::ScreenPrimitiveBatch2d,
        pixel_scale: PhysicalPerLogical,
        viewport: Option<LogicalViewportRegion>,
        load: RenderTargetLoad,
    ) -> Result<RenderReport, RenderTargetError> {
        super::primitive_targets::PrimitiveTargetRenderer {
            renderer_identity: &self.renderer_identity,
            device: &self.device,
            queue: &self.queue,
            pipeline: &self.target_screen_primitive_pipeline,
            camera_uniform_buffer: &self.camera_uniform_buffer,
            camera_bind_group: &self.camera_bind_group,
        }
        .draw(target, batch, pixel_scale, viewport, load)
    }

    /// Draws a scene using the supplied camera.
    ///
    /// Scene positions and sizes are in world units unless a style explicitly
    /// says logical screen pixels. The renderer converts world coordinates to
    /// logical screen coordinates through [`Camera2d`], then to normalized device
    /// coordinates for `wgpu`. Scissor rectangles are converted to physical
    /// surface pixels at the final backend boundary.
    pub fn render(
        &mut self,
        scene: &Scene,
        camera: &Camera2d,
    ) -> Result<RenderStatus, RendererFrameError> {
        self.render_with_metrics(scene, camera)
            .map(RenderReport::status)
    }

    /// Draws fixed logical-screen geometry independently of any world camera.
    pub fn render_screen_scene(
        &mut self,
        scene: &ScreenScene,
    ) -> Result<RenderStatus, RendererFrameError> {
        self.render_screen_scene_with_metrics(scene)
            .map(RenderReport::status)
    }

    /// Draws fixed logical-screen geometry and returns CPU-side stage timings.
    pub fn render_screen_scene_with_metrics(
        &mut self,
        scene: &ScreenScene,
    ) -> Result<RenderReport, RendererFrameError> {
        let viewport = LogicalViewport::new(self.logical_size().0, self.logical_size().1)
            .map_err(|_| RendererFrameError::InvalidGeometryTransform)?;
        let camera =
            screen_camera(viewport).map_err(|_| RendererFrameError::InvalidGeometryTransform)?;
        self.render_with_metrics(scene.as_scene(), &camera)
    }

    /// Draws a scene and returns a CPU-side timing breakdown.
    ///
    /// [`RendererFrameMetrics::preparation`] separates tessellation from numeric
    /// validation. Buffer upload, surface acquisition and presentation dispatch
    /// are timed separately. These durations exclude GPU completion and monitor
    /// scanout. Use [`WgpuRenderer::render`] when only status is needed.
    pub fn render_with_metrics(
        &mut self,
        scene: &Scene,
        camera: &Camera2d,
    ) -> Result<RenderReport, RendererFrameError> {
        self.render_with_metrics_in_region(scene, camera, None)
    }

    /// Draws a world scene through a camera into one bounded logical viewport.
    ///
    /// Scene-local clips are interpreted relative to the viewport and are
    /// intersected in logical space before the absolute edges are rounded
    /// outward to physical pixels. The surface outside the viewport
    /// is cleared but receives no scene geometry.
    pub fn render_scene_in_viewport(
        &mut self,
        scene: &Scene,
        camera: &Camera2d,
        viewport: LogicalViewportRegion,
    ) -> Result<RenderStatus, RendererFrameError> {
        self.render_scene_in_viewport_with_metrics(scene, camera, viewport)
            .map(RenderReport::status)
    }

    /// Draws one bounded scene viewport and returns CPU-side stage timings.
    pub fn render_scene_in_viewport_with_metrics(
        &mut self,
        scene: &Scene,
        camera: &Camera2d,
        viewport: LogicalViewportRegion,
    ) -> Result<RenderReport, RendererFrameError> {
        self.render_with_metrics_in_region(scene, camera, Some(viewport))
    }

    /// Renders an ordinary world scene into an offscreen target.
    ///
    /// Target dimensions are physical texels. `pixel_scale` defines their
    /// logical viewport density independently of window DPI. Scene-local clips
    /// are relative to `viewport`, or to the complete logical target when no
    /// region is supplied. `load` explicitly controls preservation or clearing.
    #[allow(clippy::too_many_arguments)]
    pub fn render_scene_to_target(
        &mut self,
        target: &RenderTarget2d,
        scene: &Scene,
        camera: &Camera2d,
        pixel_scale: PhysicalPerLogical,
        viewport: Option<LogicalViewportRegion>,
        load: RenderTargetLoad,
    ) -> Result<RenderReport, RenderTargetError> {
        self.validate_render_target(target)?;
        if let RenderTargetLoad::Clear(color) = load
            && !color.is_normalized()
        {
            return Err(RenderTargetError::InvalidBackground);
        }

        let frame_started_at = Instant::now();
        let scale = pixel_scale.get();
        let target_viewport = LogicalViewport::new(
            target.width() as f32 / scale,
            target.height() as f32 / scale,
        )
        .map_err(|_| RenderTargetError::Frame(RendererFrameError::InvalidViewport))?;
        let projection = SceneProjection::new(
            *camera,
            target_viewport,
            viewport,
            scale,
            target.width(),
            target.height(),
        )
        .map_err(RenderTargetError::Frame)?;
        let (tessellation_stats, preparation) = self
            .prepare_direct_scene(scene, &projection, frame_started_at)
            .map_err(RenderTargetError::Frame)?;
        let upload_started_at = Instant::now();
        self.ensure_vertex_capacity(self.vertices.len())
            .map_err(RenderTargetError::Frame)?;
        if !self.vertices.is_empty() {
            self.queue
                .write_buffer(&self.vertex_buffer, 0, bytemuck::cast_slice(&self.vertices));
        }
        let upload = upload_started_at.elapsed();
        let uniform_started_at = Instant::now();
        self.queue.write_buffer(
            &self.camera_uniform_buffer,
            0,
            bytemuck::bytes_of(&projection.camera_uniform),
        );
        let camera_uniform_upload = uniform_started_at.elapsed();

        let encode_started_at = Instant::now();
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sim-engine scene target encoder"),
            });
        {
            let load = match load {
                RenderTargetLoad::Load => wgpu::LoadOp::Load,
                RenderTargetLoad::Clear(color) => {
                    wgpu::LoadOp::Clear(premultiplied_wgpu_color(color))
                }
            };
            let color_attachment = wgpu::RenderPassColorAttachment {
                view: &target.view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load,
                    store: wgpu::StoreOp::Store,
                },
            };
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("sim-engine scene target pass"),
                color_attachments: &[Some(color_attachment)],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            if !self.vertices.is_empty() {
                pass.set_pipeline(&self.target_pipeline);
                pass.set_bind_group(0, &self.camera_bind_group, &[]);
                pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
                projection.draw_batches(&mut pass, &self.draw_batches);
            }
        }
        self.queue.submit([encoder.finish()]);
        target.mark_written();
        let encode = encode_started_at.elapsed();

        let mut report = render_report(
            RenderStatus::Drawn,
            preparation.total(),
            upload,
            camera_uniform_upload,
            Duration::ZERO,
            encode,
            frame_started_at.elapsed(),
            false,
            true,
            tessellation_stats,
        );
        report.metrics.preparation = Some(preparation);
        Ok(report)
    }

    fn render_with_metrics_in_region(
        &mut self,
        scene: &Scene,
        camera: &Camera2d,
        viewport: Option<LogicalViewportRegion>,
    ) -> Result<RenderReport, RendererFrameError> {
        let frame_started_at = Instant::now();
        let projection = self.surface_geometry_context(*camera, viewport)?;
        let (stats, preparation) =
            self.prepare_direct_scene(scene, &projection, frame_started_at)?;
        self.draw_validated_geometry(
            scene.background(),
            projection,
            ValidatedGeometry::Streaming(&stats, &preparation),
            frame_started_at,
        )
    }

    fn prepare_direct_scene(
        &mut self,
        scene: &Scene,
        projection: &SceneProjection,
        started: Instant,
    ) -> Result<(TessellationStats, RendererPreparationMetrics), RendererFrameError> {
        if !scene_estimate_fits_streaming_device(scene, &self.device, 0, self.vertex_capacity) {
            return Err(RendererFrameError::GeometryCapacityTooLarge);
        }
        self.vertices.clear();
        self.draw_batches.clear();
        let mut preparation = RendererPreparationMetrics::default();
        let stats = tessellate_and_validate(
            scene,
            projection.camera_uniform,
            &mut self.vertices,
            &mut self.draw_batches,
            &mut preparation,
        )?;
        preparation.other = started.elapsed().saturating_sub(preparation.total());
        Ok((stats, preparation))
    }

    /// Tessellates a scene once and uploads immutable geometry to a dedicated GPU buffer.
    ///
    /// Preparing is appropriate for geometry that will be drawn repeatedly while
    /// only the camera or target dimensions change. Any shape, style, gradient,
    /// ordering, or clipping change requires preparing a replacement scene.
    pub fn prepare_scene(&self, scene: &Scene) -> Result<PreparedScene, PreparedSceneError> {
        prepare_scene_resources(
            &self.device,
            &self.queue,
            Arc::clone(&self.renderer_identity),
            scene,
        )
    }

    /// Tessellates fixed logical-screen geometry once for repeated composition.
    pub fn prepare_screen_scene(
        &self,
        scene: &ScreenScene,
    ) -> Result<PreparedScreenScene, PreparedSceneError> {
        self.prepare_scene(scene.as_scene())
            .map(|scene| PreparedScreenScene { scene })
    }

    /// Restores prepared logical-screen geometry on a recreated renderer.
    pub fn restore_prepared_screen_scene(
        &self,
        source: &PreparedScreenScene,
    ) -> Result<PreparedScreenScene, PreparedSceneError> {
        self.restore_prepared_scene(&source.scene)
            .map(|scene| PreparedScreenScene { scene })
    }

    /// Recreates prepared GPU resources on this renderer from a retained CPU snapshot.
    ///
    /// This supports renderer recreation after device loss without requiring the
    /// original high-level [`Scene`]. The returned snapshot belongs to this renderer.
    pub fn restore_prepared_scene(
        &self,
        source: &PreparedScene,
    ) -> Result<PreparedScene, PreparedSceneError> {
        restore_prepared_scene_resources(
            &self.device,
            &self.queue,
            Arc::clone(&self.renderer_identity),
            source,
        )
    }

    /// Draws geometry previously uploaded by [`WgpuRenderer::prepare_scene`].
    ///
    /// Camera and viewport changes are applied by the vertex shader and do not
    /// rebuild or re-upload the prepared geometry.
    pub fn render_prepared(
        &mut self,
        scene: &PreparedScene,
        camera: &Camera2d,
    ) -> Result<RenderStatus, PreparedSceneRenderError> {
        self.render_prepared_with_metrics(scene, camera)
            .map(RenderReport::status)
    }

    /// Draws prepared logical-screen geometry independently of a world camera.
    ///
    /// The prepared resource must have been built from a [`ScreenScene`]. The
    /// renderer cannot infer the original coordinate space from raw prepared
    /// vertices, so passing world-space geometry is a caller contract error.
    pub fn render_prepared_screen_scene(
        &mut self,
        scene: &PreparedScreenScene,
    ) -> Result<RenderStatus, PreparedSceneRenderError> {
        let (width, height) = self.logical_size();
        let viewport = LogicalViewport::new(width, height).map_err(|_| {
            PreparedSceneRenderError::Frame(RendererFrameError::InvalidGeometryTransform)
        })?;
        let camera = screen_camera(viewport).map_err(|_| {
            PreparedSceneRenderError::Frame(RendererFrameError::InvalidGeometryTransform)
        })?;
        self.render_prepared(&scene.scene, &camera)
    }

    /// Draws prepared geometry and reports per-frame CPU timing.
    ///
    /// Tessellation and geometry upload durations are zero because both happened
    /// in [`WgpuRenderer::prepare_scene`]. The camera uniform is still updated
    /// once per frame.
    pub fn render_prepared_with_metrics(
        &mut self,
        scene: &PreparedScene,
        camera: &Camera2d,
    ) -> Result<RenderReport, PreparedSceneRenderError> {
        if !prepared_scene_belongs_to(&self.renderer_identity, &scene.renderer_identity) {
            return Err(PreparedSceneRenderError::RendererMismatch);
        }

        let started = Instant::now();
        let projection = self
            .surface_geometry_context(*camera, None)
            .map_err(PreparedSceneRenderError::Frame)?;
        if !scene.geometry_validation_cache.validate(
            scene.geometry_extents,
            GeometryValidationSource::Tessellated(&scene.vertices),
            projection.camera_uniform,
        ) {
            return Err(PreparedSceneRenderError::Frame(
                RendererFrameError::InvalidGeometryTransform,
            ));
        }
        self.draw_validated_geometry(
            scene.background,
            projection,
            ValidatedGeometry::Prepared(scene),
            started,
        )
        .map_err(PreparedSceneRenderError::Frame)
    }

    pub(super) fn draw_dynamic_geometry(
        &mut self,
        mesh: &DynamicMesh2d,
        background: Color,
        camera: Camera2d,
    ) -> Result<RenderReport, RendererFrameError> {
        let started = Instant::now();
        let projection = self.surface_geometry_context(camera, None)?;
        if !mesh.geometry_validation_cache.validate(
            mesh.geometry_extents,
            GeometryValidationSource::Dynamic(&mesh.vertices),
            projection.camera_uniform,
        ) {
            return Err(RendererFrameError::InvalidGeometryTransform);
        }
        self.draw_validated_geometry(
            background,
            projection,
            ValidatedGeometry::Dynamic(mesh),
            started,
        )
    }

    fn surface_geometry_context(
        &self,
        camera: Camera2d,
        viewport_region: Option<LogicalViewportRegion>,
    ) -> Result<SceneProjection, RendererFrameError> {
        let (logical_width, logical_height) = self.logical_size();
        let target_viewport = LogicalViewport::new(logical_width, logical_height)
            .map_err(|_| RendererFrameError::InvalidGeometryTransform)?;
        SceneProjection::new(
            camera,
            target_viewport,
            viewport_region,
            self.scale_factor as f32,
            self.config.width,
            self.config.height,
        )
    }

    fn draw_validated_geometry(
        &mut self,
        background: Color,
        projection: SceneProjection,
        geometry: ValidatedGeometry<'_>,
        frame_started_at: Instant,
    ) -> Result<RenderReport, RendererFrameError> {
        let mut metrics = RendererFrameMetrics::default();
        match geometry {
            ValidatedGeometry::Streaming(stats, preparation) => {
                metrics.tessellation = preparation.total();
                metrics.preparation = Some(*preparation);
                metrics.tessellation_stats = *stats;
                metrics.geometry_streamed = true;
                let started = Instant::now();
                self.ensure_vertex_capacity(self.vertices.len())?;
                metrics.upload = started.elapsed();
            }
            ValidatedGeometry::Prepared(scene) => {
                metrics.tessellation_stats = scene.tessellation;
                metrics.geometry_reused = true;
            }
            ValidatedGeometry::Dynamic(_) => metrics.geometry_streamed = true,
        }

        let surface_acquire_started_at = Instant::now();
        let acquired = self.acquire_surface()?;
        metrics.surface_acquire = surface_acquire_started_at.elapsed();
        let surface_texture = match acquired {
            SurfaceAcquisition::Acquired(texture) => texture,
            SurfaceAcquisition::Skipped(status) => {
                metrics.total_cpu = frame_started_at.elapsed();
                return Ok(RenderReport {
                    status: RenderStatus::Skipped(status),
                    metrics,
                });
            }
        };

        let dynamic_batch;
        let (pipeline, vertex_buffer, batches): (_, _, &[PreparedDrawBatch]) = match geometry {
            ValidatedGeometry::Streaming(..) => {
                if !self.vertices.is_empty() {
                    let started = Instant::now();
                    self.queue.write_buffer(
                        &self.vertex_buffer,
                        0,
                        bytemuck::cast_slice(&self.vertices),
                    );
                    metrics.upload += started.elapsed();
                }
                (&self.pipeline, &self.vertex_buffer, &self.draw_batches)
            }
            ValidatedGeometry::Prepared(scene) => {
                (&self.pipeline, &scene.vertex_buffer, &scene.draw_batches)
            }
            ValidatedGeometry::Dynamic(mesh) => {
                dynamic_batch = (!mesh.vertices.is_empty()).then_some(PreparedDrawBatch {
                    vertex_range: 0..mesh.vertices.len() as u32,
                    screen_clip: None,
                });
                (
                    &self.dynamic_pipeline,
                    &mesh.vertex_buffer,
                    dynamic_batch.as_slice(),
                )
            }
        };
        let camera_uniform_upload_started_at = Instant::now();
        self.queue.write_buffer(
            &self.camera_uniform_buffer,
            0,
            bytemuck::bytes_of(&projection.camera_uniform),
        );
        metrics.camera_uniform_upload = camera_uniform_upload_started_at.elapsed();

        let encode_submit_present_started_at = Instant::now();
        let surface_view = surface_texture
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let render_view = self.surface_render_view(&surface_view);
        let (view, resolve_target) = match &self.multisample_target {
            Some(target) => (&target.view, Some(render_view)),
            None => (render_view, None),
        };

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sim-engine render encoder"),
            });

        {
            let color_attachment = wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(self.surface_clear_color(background)),
                    store: wgpu::StoreOp::Store,
                },
            };
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("sim-engine render pass"),
                color_attachments: &[Some(color_attachment)],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });

            if !batches.is_empty() {
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &self.camera_bind_group, &[]);
                pass.set_vertex_buffer(0, vertex_buffer.slice(..));
                projection.draw_batches(&mut pass, batches);
            }
        }

        self.encode_surface_output(&mut encoder, &surface_view);
        self.queue.submit([encoder.finish()]);
        self.notify_before_present();
        self.queue.present(surface_texture);
        metrics.encode_submit_present = encode_submit_present_started_at.elapsed();
        metrics.total_cpu = frame_started_at.elapsed();
        Ok(RenderReport {
            status: RenderStatus::Drawn,
            metrics,
        })
    }

    pub(super) fn ensure_vertex_capacity(
        &mut self,
        vertex_count: usize,
    ) -> Result<(), RendererFrameError> {
        if vertex_count <= self.vertex_capacity {
            return Ok(());
        }

        self.vertex_capacity = dynamic_vertex_capacity(vertex_count)
            .filter(|capacity| buffer_capacity_fits::<Vertex>(&self.device, *capacity))
            .ok_or(RendererFrameError::GeometryCapacityTooLarge)?;
        self.vertex_buffer = Arc::new(create_vertex_buffer(&self.device, self.vertex_capacity));
        Ok(())
    }
}
