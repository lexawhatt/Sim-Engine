//! Frame admission for retained world quads and viewport-local UV fans.
use super::{
    FrameComposer, FrameComposerError, FrameItem, FramePassOptions, FramePayload, FrameSourceKind,
    FrameSourceStatistics, FrameStatistics, ResolvedViewport, ResourceClass,
    RetainedResourceAccounting, retained_arc_key, retained_key,
};
pub(super) use crate::renderer::image::mapped::Uniform;
use crate::renderer::image::mapped::{Geometry, region};
use crate::renderer::{
    Camera2d, CameraUniform, Image2d, ImageSampling, ImageTexelRect, LogicalViewport,
    RenderTarget2d, RendererFrameError, TexturedPolygon2d, WorldSpriteBatch2d, screen_camera,
};
use std::sync::Arc;

#[derive(Clone, Copy)]
pub(super) enum Texture<'a> {
    Atlas(&'a Image2d),
    Target(&'a RenderTarget2d),
}
impl<'a> Texture<'a> {
    pub(super) fn view(self) -> &'a wgpu::TextureView {
        match self {
            Self::Atlas(image) => &image.view,
            Self::Target(target) => &target.view,
        }
    }
    pub(super) fn identity(self) -> &'a Arc<()> {
        match self {
            Self::Atlas(image) => &image.resource_identity,
            Self::Target(target) => &target.resource_identity,
        }
    }
    pub(super) fn bytes(self) -> usize {
        match self {
            Self::Atlas(image) => image.gpu_allocation_bytes(),
            Self::Target(target) => target.allocation_bytes(),
        }
    }
    pub(super) fn accounting(self) -> RetainedResourceAccounting {
        let (class, cpu) = match self {
            Self::Atlas(image) => (ResourceClass::Image, image.recovery_memory_bytes()),
            Self::Target(_) => (ResourceClass::RenderTarget, 0),
        };
        RetainedResourceAccounting::new(
            retained_arc_key(self.identity(), class),
            cpu,
            0,
            self.bytes(),
        )
    }
    fn kind(self) -> FrameSourceKind {
        match self {
            Self::Atlas(_) => FrameSourceKind::Image,
            Self::Target(_) => FrameSourceKind::RenderTarget,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Draw<'a> {
    pub(super) texture: Texture<'a>,
    pub(super) geometry: &'a Geometry,
    pub(super) sampling: ImageSampling,
    camera: Option<Camera2d>,
    source: [f32; 4],
}

impl Draw<'_> {
    pub(super) fn vertices(self) -> u32 {
        if self.camera.is_some() { 6 } else { 3 }
    }
    pub(super) fn work(self) -> FrameStatistics {
        let count = self.geometry.count();
        let vertices = count.saturating_mul(self.vertices() as usize);
        FrameStatistics {
            pass_count: 1,
            command_count: usize::from(count > 0),
            vertex_count: vertices,
            reused_vertex_count: vertices,
            upload_bytes: size_of::<Uniform>(),
            draw_calls: usize::from(count > 0),
            source_counts: FrameSourceStatistics::single(self.texture.kind()),
            ..Default::default()
        }
    }
    pub(super) fn uniform(
        self,
        viewport: ResolvedViewport,
        target: LogicalViewport,
    ) -> Result<Uniform, RendererFrameError> {
        let camera = match self.camera {
            Some(camera) => camera,
            None => screen_camera(viewport.viewport)
                .map_err(|_| RendererFrameError::InvalidGeometryTransform)?,
        };
        let camera =
            CameraUniform::new_in_region(camera, viewport.viewport, viewport.origin, target)
                .ok_or(RendererFrameError::InvalidGeometryTransform)?;
        let (w, h) = match self.texture {
            Texture::Atlas(image) => image.size(),
            Texture::Target(target) => target.size(),
        };
        Ok(Uniform::new(
            camera,
            self.source,
            (w, h),
            self.camera.is_none(),
            matches!(self.texture, Texture::Target(_)),
        ))
    }
    pub(super) fn validate(
        self,
        viewport: ResolvedViewport,
        target: LogicalViewport,
    ) -> Result<Uniform, RendererFrameError> {
        let uniform = self.uniform(viewport, target)?;
        if !self
            .geometry
            .safe_for(uniform.camera, self.camera.is_some())
        {
            return Err(RendererFrameError::InvalidGeometryTransform);
        }
        Ok(uniform)
    }
}

impl<'frame> FrameComposer<'frame> {
    /// Draws one shared atlas at world depth zero in placement order. Camera
    /// changes only affect the draw uniform. Split batches to interleave layers.
    pub fn draw_world_sprite_batch(
        &mut self,
        image: &'frame Image2d,
        batch: &'frame WorldSpriteBatch2d,
        camera: Camera2d,
        sampling: ImageSampling,
        options: FramePassOptions,
    ) -> Result<(), FrameComposerError> {
        if !Arc::ptr_eq(&batch.image_identity, &image.resource_identity) {
            return Err(FrameComposerError::RendererMismatch {
                source: FrameSourceKind::Image,
            });
        }
        self.push_mapped(
            Draw {
                texture: Texture::Atlas(image),
                geometry: &batch.geometry,
                sampling,
                camera: Some(camera),
                source: [0.; 4],
            },
            options,
        )
    }

    /// Draws an atlas region through a viewport-local convex fan. Normalized
    /// UVs refer to that region, including when the polygon crosses the screen.
    pub fn draw_image_polygon(
        &mut self,
        image: &'frame Image2d,
        source: Option<ImageTexelRect>,
        polygon: &'frame TexturedPolygon2d,
        sampling: ImageSampling,
        options: FramePassOptions,
    ) -> Result<(), FrameComposerError> {
        let source = source.unwrap_or_else(|| image.full_rect());
        if !source.fits(image.width(), image.height()) {
            return Err(FrameComposerError::InvalidImageRegion);
        }
        self.push_mapped(
            Draw {
                texture: Texture::Atlas(image),
                geometry: &polygon.0,
                sampling,
                camera: None,
                source: region(source),
            },
            options,
        )
    }

    /// Samples a premultiplied target through a convex screen polygon. UVs
    /// refer to the entire target. Rendering back to that target is rejected.
    pub fn draw_render_target_polygon(
        &mut self,
        target: &'frame RenderTarget2d,
        polygon: &'frame TexturedPolygon2d,
        sampling: ImageSampling,
        options: FramePassOptions,
    ) -> Result<(), FrameComposerError> {
        self.push_mapped(
            Draw {
                texture: Texture::Target(target),
                geometry: &polygon.0,
                sampling,
                camera: None,
                source: [0., 0., target.width() as f32, target.height() as f32],
            },
            options,
        )
    }

    fn push_mapped(
        &mut self,
        draw: Draw<'frame>,
        options: FramePassOptions,
    ) -> Result<(), FrameComposerError> {
        let mismatch = FrameComposerError::RendererMismatch {
            source: draw.texture.kind(),
        };
        if !Arc::ptr_eq(
            &self.renderer.renderer_identity,
            &draw.geometry.renderer_identity,
        ) {
            return Err(mismatch);
        }
        match draw.texture {
            Texture::Atlas(image) => self.renderer.validate_image(image).map_err(|_| mismatch)?,
            Texture::Target(target) => self
                .renderer
                .validate_render_target(target)
                .map_err(|_| mismatch)?,
        }
        let bytes = draw.geometry.bytes();
        self.push_accounted_item(
            &[
                draw.texture.accounting(),
                RetainedResourceAccounting::new(
                    retained_key(draw.geometry, ResourceClass::MappedGeometry),
                    bytes,
                    bytes,
                    0,
                ),
            ],
            draw.work(),
            FrameItem {
                options,
                insertion: self.next_insertion,
                payload: FramePayload::Mapped {
                    draw,
                    prepared: None,
                },
            },
        )
    }
}
