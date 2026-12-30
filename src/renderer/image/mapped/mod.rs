//! Retained quads and convex triangle fans share one ordered instance stream.
use std::sync::Arc;

use super::{Image2d, ImageError, ImageTexelRect};
use crate::renderer::{
    CameraUniform, Color, LogicalScreenPosition, Vec2, WgpuRenderer, is_portable_shader_source,
    submit_pending_uploads,
};

mod pipeline;
pub(in crate::renderer) use pipeline::pipeline;
#[cfg(test)]
mod tests;
#[cfg(test)]
pub(super) use tests::verify_sampling;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(in crate::renderer) struct Uniform {
    pub(in crate::renderer) camera: CameraUniform,
    source: [f32; 4],
    parameters: [f32; 4],
}
// Both pipelines share the same binding layout and cache storage.
const _: () = assert!(size_of::<Uniform>() == size_of::<super::ImageUniform>());

impl Uniform {
    pub(in crate::renderer) fn new(
        camera: CameraUniform,
        source: [f32; 4],
        size: (u32, u32),
        polygon: bool,
        premultiplied: bool,
    ) -> Self {
        Self {
            camera,
            source,
            parameters: [
                size.0 as f32,
                size.1 as f32,
                f32::from(polygon),
                f32::from(premultiplied),
            ],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct Instance {
    // A fan uses three (x, y, u, v) vertices. Quads keep local offsets
    // in xy and the world pivot in corner zero's zw. Its UV is implicit
    // from the adjacent corners, including when either axis is flipped.
    corners: [[f32; 4]; 4],
    region: [f32; 4],
    tint: [f32; 4],
}

fn unit(value: f32) -> bool {
    (0.0..=1.0).contains(&value) && is_portable_shader_source(value)
}

pub(in crate::renderer) fn region(rect: ImageTexelRect) -> [f32; 4] {
    [
        rect.x() as f32,
        rect.y() as f32,
        rect.width() as f32,
        rect.height() as f32,
    ]
}

/// One atlas placement at world depth zero. Geometry is independent of the camera.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WorldSprite2d {
    source: ImageTexelRect,
    position: Vec2,
    corners: [[f32; 4]; 4],
    tint: Color,
}

impl WorldSprite2d {
    /// Places the normalized top-left-relative pivot at `position` in world units.
    /// Width and height must be positive. Rotation is counterclockwise in radians
    /// in Y-up world space. Local offsets are projected separately from the
    /// camera-relative pivot. Rejects nonportable or collapsed geometry.
    pub fn new(
        source: ImageTexelRect,
        position: Vec2,
        size: Vec2,
        pivot: Vec2,
        rotation: f32,
    ) -> Result<Self, ImageError> {
        if ![position.x, position.y, size.x, size.y, rotation]
            .into_iter()
            .all(is_portable_shader_source)
            || size.x <= 0.0
            || size.y <= 0.0
            || !unit(pivot.x)
            || !unit(pivot.y)
        {
            return Err(ImageError::InvalidSprite);
        }
        let (sin, cos) = f64::from(rotation).sin_cos();
        let corners = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]].map(|[u, v]| {
            let x = (f64::from(u) - f64::from(pivot.x)) * f64::from(size.x);
            let y = (f64::from(pivot.y) - f64::from(v)) * f64::from(size.y);
            [(x * cos - y * sin) as f32, (x * sin + y * cos) as f32, u, v]
        });
        validate_boundary(&corners)?;
        Ok(Self {
            source,
            position,
            corners,
            tint: Color::WHITE,
        })
    }

    /// Sets horizontal and vertical texture reflection without moving the pivot.
    #[must_use]
    pub fn with_flips(mut self, horizontal: bool, vertical: bool) -> Self {
        for (i, point) in self.corners.iter_mut().enumerate() {
            point[2] = f32::from(matches!(i, 1 | 2) ^ horizontal);
            point[3] = f32::from((i >= 2) ^ vertical);
        }
        self
    }

    /// Multiplies straight linear RGBA. Tint alpha controls opacity.
    pub fn with_tint(mut self, tint: Color) -> Result<Self, ImageError> {
        if !tint.is_normalized() {
            return Err(ImageError::InvalidSprite);
        }
        self.tint = tint;
        Ok(self)
    }

    fn instance(&self) -> Instance {
        let mut corners = self.corners;
        corners[0][2] = self.position.x;
        corners[0][3] = self.position.y;
        Instance {
            corners,
            region: region(self.source),
            tint: self.tint.to_array(),
        }
    }
}

/// A viewport-local logical position with normalized top-left source coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImageVertex2d([f32; 4]);

impl ImageVertex2d {
    /// UVs span the selected source region's edges in 0..=1. Positions may be
    /// offscreen. Rejects nonportable coordinates and out-of-range UVs.
    pub fn new(position: LogicalScreenPosition, uv: Vec2) -> Result<Self, ImageError> {
        let p = position.to_vec2();
        if !is_portable_shader_source(p.x)
            || !is_portable_shader_source(p.y)
            || !unit(uv.x)
            || !unit(uv.y)
        {
            return Err(ImageError::InvalidSprite);
        }
        Ok(Self([p.x, -p.y, uv.x, uv.y]))
    }
}

fn validate_boundary(points: &[[f32; 4]]) -> Result<(), ImageError> {
    crate::boundary::validate(points.len(), |i| [points[i][0], points[i][1]])
        .map_err(|_| ImageError::InvalidSprite)
}

pub(in crate::renderer) struct Geometry {
    pub(in crate::renderer) renderer_identity: Arc<()>,
    pub(in crate::renderer) buffer: wgpu::Buffer,
    instances: Vec<Instance>,
    capacity: usize,
}

fn update_instances(
    current: &mut Vec<Instance>,
    values: impl ExactSizeIterator<Item = Instance>,
) -> std::ops::Range<usize> {
    current.truncate(values.len());
    let mut changed = 0..0;
    for (index, value) in values.enumerate() {
        if let Some(old) = current.get_mut(index) {
            if *old == value {
                continue;
            }
            *old = value;
        } else {
            current.push(value);
        }
        if changed.is_empty() {
            changed.start = index;
        }
        changed.end = index + 1;
    }
    changed
}

impl Geometry {
    fn create(renderer: &WgpuRenderer, capacity: usize) -> Result<Self, ImageError> {
        let requested_bytes = capacity
            .checked_mul(size_of::<Instance>())
            .ok_or(ImageError::DimensionsTooLarge)?;
        if capacity == 0 {
            return Err(ImageError::InvalidBudget);
        }
        if capacity > u32::MAX as usize
            || requested_bytes as u64 > renderer.device.limits().max_buffer_size
        {
            return Err(ImageError::DimensionsTooLarge);
        }
        let mut instances = Vec::new();
        instances
            .try_reserve_exact(capacity)
            .map_err(|_| ImageError::AllocationFailed { requested_bytes })?;
        if instances.capacity() > capacity {
            return Err(ImageError::BatchBudgetExceeded {
                limit: capacity,
                actual: instances.capacity(),
            });
        }
        let buffer = renderer.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sim-engine mapped image geometry"),
            size: requested_bytes as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Ok(Self {
            renderer_identity: renderer.renderer_identity.clone(),
            buffer,
            instances,
            capacity,
        })
    }

    fn update(
        &mut self,
        renderer: &WgpuRenderer,
        values: impl ExactSizeIterator<Item = Instance>,
    ) -> Result<usize, ImageError> {
        if !Arc::ptr_eq(&self.renderer_identity, &renderer.renderer_identity) {
            return Err(ImageError::RendererMismatch);
        }
        if values.len() > self.capacity {
            return Err(ImageError::BatchBudgetExceeded {
                limit: self.capacity,
                actual: values.len(),
            });
        }
        // Validation has completed and capacity is fixed. Retain unchanged
        // prefixes and suffixes, and issue at most one ordered queue write.
        let changed = update_instances(&mut self.instances, values);
        if changed.is_empty() {
            return Ok(0);
        }
        let offset = (changed.start * size_of::<Instance>()) as u64;
        let bytes = bytemuck::cast_slice(&self.instances[changed]);
        renderer.queue.write_buffer(&self.buffer, offset, bytes);
        submit_pending_uploads(&renderer.queue);
        Ok(bytes.len())
    }

    fn restore(&self, renderer: &WgpuRenderer) -> Result<Self, ImageError> {
        let mut result = Self::create(renderer, self.capacity)?;
        result.update(renderer, self.instances.iter().copied())?;
        Ok(result)
    }

    pub(in crate::renderer) fn count(&self) -> usize {
        self.instances.len()
    }
    pub(in crate::renderer) fn bytes(&self) -> usize {
        self.capacity * size_of::<Instance>()
    }
}

/// A fixed-capacity world-space atlas batch, drawn in input order.
pub struct WorldSpriteBatch2d {
    pub(in crate::renderer) geometry: Geometry,
    pub(in crate::renderer) image_identity: Arc<()>,
    recovery_identity: Arc<()>,
}

impl WorldSpriteBatch2d {
    /// Bytes per capacity slot in each of the CPU recovery and GPU buffers.
    pub const BYTES_PER_SPRITE: usize = size_of::<Instance>();
    /// Number of live placements.
    pub fn sprite_count(&self) -> usize {
        self.geometry.count()
    }
    /// Maximum number of placements, fixed at creation.
    pub fn capacity(&self) -> usize {
        self.geometry.capacity
    }
    /// Retained bytes per buffer, excluding the atlas and driver metadata.
    pub fn buffer_bytes(&self) -> usize {
        self.geometry.bytes()
    }
}

/// Strictly convex, ordered screen polygon. Reusable with different textures.
/// Each fan triangle interpolates the supplied UVs affinely from vertex zero.
pub struct TexturedPolygon2d(pub(in crate::renderer) Geometry);

impl TexturedPolygon2d {
    /// Maximum boundary length, bounding validation and fan storage.
    pub const MAX_VERTICES: usize = crate::ConvexBoundary2d::MAX_VERTICES;
    /// Bytes per retained CPU or GPU buffer. No texture is retained.
    pub fn buffer_bytes(&self) -> usize {
        self.0.bytes()
    }
    /// Current number of boundary vertices.
    pub fn vertex_count(&self) -> usize {
        self.0.count() + 2
    }
}

fn fan(
    vertices: &[ImageVertex2d],
    tint: Color,
) -> Result<impl ExactSizeIterator<Item = Instance> + Clone + '_, ImageError> {
    if !tint.is_normalized() || !(3..=TexturedPolygon2d::MAX_VERTICES).contains(&vertices.len()) {
        return Err(ImageError::InvalidSprite);
    }
    let mut points = [[0.; 4]; TexturedPolygon2d::MAX_VERTICES];
    for (out, vertex) in points.iter_mut().zip(vertices) {
        *out = vertex.0;
    }
    validate_boundary(&points[..vertices.len()])?;
    Ok(vertices[1..].windows(2).map(move |edge| Instance {
        corners: [vertices[0].0, edge[0].0, edge[1].0, vertices[0].0],
        region: [0.; 4],
        tint: tint.to_array(),
    }))
}

fn validate_sources(image: &Image2d, sprites: &[WorldSprite2d]) -> Result<(), ImageError> {
    if sprites
        .iter()
        .any(|s| !s.source.fits(image.width(), image.height()))
    {
        return Err(ImageError::InvalidSprite);
    }
    Ok(())
}

impl WgpuRenderer {
    /// Allocates exactly `capacity` sprite slots per buffer and uploads the
    /// initial placements. The count limit also bounds each subsequent upload.
    pub fn create_world_sprite_batch(
        &self,
        image: &Image2d,
        sprites: &[WorldSprite2d],
        capacity: usize,
    ) -> Result<WorldSpriteBatch2d, ImageError> {
        self.validate_image(image)?;
        if sprites.len() > capacity {
            return Err(ImageError::BatchBudgetExceeded {
                limit: capacity,
                actual: sprites.len(),
            });
        }
        validate_sources(image, sprites)?;
        let mut geometry = Geometry::create(self, capacity)?;
        geometry.update(self, sprites.iter().map(WorldSprite2d::instance))?;
        Ok(WorldSpriteBatch2d {
            geometry,
            image_identity: image.resource_identity.clone(),
            recovery_identity: image.recovery_identity.clone(),
        })
    }

    /// Returns the bytes uploaded between the first and last changed slots.
    /// Unchanged input and removal of a trailing suffix require no upload.
    /// Invalid regions, a different atlas or excess count leave the old batch intact.
    pub fn update_world_sprite_batch(
        &self,
        image: &Image2d,
        batch: &mut WorldSpriteBatch2d,
        sprites: &[WorldSprite2d],
    ) -> Result<usize, ImageError> {
        self.validate_image(image)?;
        if !Arc::ptr_eq(&batch.image_identity, &image.resource_identity) {
            return Err(ImageError::RendererMismatch);
        }
        if sprites.len() > batch.capacity() {
            return Err(ImageError::BatchBudgetExceeded {
                limit: batch.capacity(),
                actual: sprites.len(),
            });
        }
        validate_sources(image, sprites)?;
        batch
            .geometry
            .update(self, sprites.iter().map(WorldSprite2d::instance))
    }

    /// Restores a batch after restoring its original atlas. Both old and new
    /// allocations coexist until the caller drops the old handle.
    pub fn restore_world_sprite_batch(
        &self,
        image: &Image2d,
        batch: &WorldSpriteBatch2d,
    ) -> Result<WorldSpriteBatch2d, ImageError> {
        self.validate_image(image)?;
        if !Arc::ptr_eq(&batch.recovery_identity, &image.recovery_identity) {
            return Err(ImageError::RecoverySourceMismatch);
        }
        Ok(WorldSpriteBatch2d {
            geometry: batch.geometry.restore(self)?,
            image_identity: image.resource_identity.clone(),
            recovery_identity: image.recovery_identity.clone(),
        })
    }

    /// Creates a convex fan with room for 3 to 32 vertices. Either winding
    /// is valid. Repetition, collinearity, crossings and concavity are rejected.
    pub fn create_textured_polygon(
        &self,
        vertices: &[ImageVertex2d],
        tint: Color,
        capacity: usize,
    ) -> Result<TexturedPolygon2d, ImageError> {
        if !(3..=TexturedPolygon2d::MAX_VERTICES).contains(&capacity) {
            return Err(ImageError::InvalidBudget);
        }
        if vertices.len() > capacity {
            return Err(ImageError::BatchBudgetExceeded {
                limit: capacity,
                actual: vertices.len(),
            });
        }
        let values = fan(vertices, tint)?;
        let mut geometry = Geometry::create(self, capacity - 2)?;
        geometry.update(self, values)?;
        Ok(TexturedPolygon2d(geometry))
    }

    /// Replaces the boundary and tint atomically. Returns uploaded fan bytes
    /// between the first and last changed triangles, or zero if none changed.
    pub fn update_textured_polygon(
        &self,
        polygon: &mut TexturedPolygon2d,
        vertices: &[ImageVertex2d],
        tint: Color,
    ) -> Result<usize, ImageError> {
        if vertices.len() > polygon.0.capacity + 2 {
            return Err(ImageError::BatchBudgetExceeded {
                limit: polygon.0.capacity + 2,
                actual: vertices.len(),
            });
        }
        polygon.0.update(self, fan(vertices, tint)?)
    }

    /// Recreates a polygon on this device from its retained fan.
    pub fn restore_textured_polygon(
        &self,
        polygon: &TexturedPolygon2d,
    ) -> Result<TexturedPolygon2d, ImageError> {
        Ok(TexturedPolygon2d(polygon.0.restore(self)?))
    }
}
