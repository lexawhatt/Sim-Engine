use super::{
    Color, Image2d, ImageBatch2d, ImageBatchBudget, ImageBatchPlacement, ImageBatchUploadReport,
    ImageError, ImageInstance, ImageSprite2d, LogicalViewportRegion,
    logical_image_region_is_portable, preflight_image_batch_capacity, proof,
};
use crate::renderer::{LogicalScreenPosition, WgpuRenderer, submit_pending_uploads};

pub(in crate::renderer) fn batch_retained_bytes(count: usize) -> usize {
    count.saturating_mul(ImageBatchBudget::RETAINED_BYTES_PER_SPRITE)
}

impl WgpuRenderer {
    /// Atomically updates retained sprite descriptions from borrowed input.
    ///
    /// Reuses both CPU arrays and the GPU buffer while capacity permits. Equal
    /// input submits no upload. Shrinking, including to zero sprites, retains
    /// capacity. Growth reserves exact bounded replacement arrays before changing
    /// drawable state. Synchronous validation/allocation errors preserve the old
    /// batch. Device failure is not a rollback of already submitted GPU work.
    ///
    /// The original image and current renderer generation must match. The queue
    /// orders uploads after previously submitted draws; the frame borrow prevents
    /// updating a batch still referenced by an unsubmitted composer.
    pub fn update_image_batch(
        &self,
        image: &Image2d,
        batch: &mut ImageBatch2d,
        sprites: &[ImageSprite2d],
    ) -> Result<ImageBatchUploadReport, ImageError> {
        self.validate_image_batch(image, batch)?;
        update_image_batch_resources(
            &self.device,
            &self.queue,
            image,
            batch,
            sprites.iter().copied(),
            sprites.len(),
            batch.budget,
        )
    }
}

impl ImageSprite2d {
    // Both inputs already have normalized tints. Their product stays in [0, 1],
    // so only the translated bounds need checking here. The batch updater still
    // validates the final source, tint and portable destination before publication.
    #[inline]
    pub(in crate::renderer) fn placed(
        self,
        placement: ImageBatchPlacement,
    ) -> Result<Self, ImageError> {
        let origin = self.destination.origin().to_vec2() + placement.translation.to_vec2();
        let viewport = self.destination.viewport();
        let destination =
            LogicalViewportRegion::new(LogicalScreenPosition::from_vec2(origin), viewport)
                .map_err(|_| ImageError::InvalidPlacement)?;
        if !(origin + viewport.size()).is_finite() {
            return Err(ImageError::InvalidSprite);
        }
        let [r, g, b, a] = self.tint.raw_channels();
        let [tr, tg, tb, ta] = placement.tint.raw_channels();
        Ok(Self {
            source: self.source,
            destination,
            tint: Color::rgba(r * tr, g * tg, b * tb, a * ta),
        })
    }
}

fn replacement_array<T: Copy>(
    current_capacity: usize,
    count: usize,
    compact: bool,
) -> Result<Option<Vec<T>>, ImageError> {
    if count <= current_capacity && !compact {
        return Ok(None);
    }
    let mut replacement = Vec::new();
    replacement
        .try_reserve_exact(count)
        .map_err(|_| ImageError::AllocationFailed {
            requested_bytes: count.saturating_mul(std::mem::size_of::<T>()),
        })?;
    Ok(Some(replacement))
}

#[allow(clippy::too_many_arguments)]
pub(in crate::renderer) fn update_image_batch_resources<I>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    image: &Image2d,
    batch: &mut ImageBatch2d,
    sprites: I,
    count: usize,
    budget: ImageBatchBudget,
) -> Result<ImageBatchUploadReport, ImageError>
where
    I: Iterator<Item = ImageSprite2d> + Clone,
{
    batch
        .update_tracking_sources(device, queue, image, sprites, count, budget)
        .map(|(report, _)| report)
}

impl ImageBatch2d {
    // Glyph snapshots also need to know whether the ordered source rectangles
    // changed. Gather this in the same pass that validates the lazy iterator.
    pub(in crate::renderer) fn update_tracking_sources(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        image: &Image2d,
        sprites: impl Iterator<Item = ImageSprite2d> + Clone,
        count: usize,
        budget: ImageBatchBudget,
    ) -> Result<(ImageBatchUploadReport, bool), ImageError> {
        super::validate_batch_image(image, self)?;
        preflight_image_batch_capacity(device, count, budget)?;
        let mut destinations_unchanged = count == self.sprites.len();
        let mut sources_unchanged = destinations_unchanged;
        let mut sprites_unchanged = destinations_unchanged;
        let mut actual_count = 0;
        for (index, sprite) in sprites.clone().enumerate() {
            if index >= count {
                return Err(ImageError::InvalidSprite);
            }
            let previous = self.sprites.get(index);
            let same_destination = previous.is_some_and(|previous| {
                proof::destination_bits(*previous) == proof::destination_bits(sprite)
            });
            // Each previous rectangle already fits this exact image identity.
            // Replacing the image, even at the same size, changes its identity.
            let same_source = previous.is_some_and(|old| old.source == sprite.source);
            if (!same_source && !sprite.source.fits(image.width, image.height))
                || !sprite.tint.is_normalized()
                || (!same_destination && !logical_image_region_is_portable(sprite.destination))
            {
                return Err(ImageError::InvalidSprite);
            }
            sources_unchanged &= same_source;
            destinations_unchanged &= same_destination;
            // Once a write is needed, stop comparing full sprites. Keep checking
            // every source and destination independently through the last glyph.
            sprites_unchanged = sprites_unchanged && previous == Some(&sprite);
            actual_count += 1;
        }
        if actual_count != count {
            return Err(ImageError::InvalidSprite);
        }
        let report = publish(
            device,
            queue,
            self,
            sprites,
            count,
            budget,
            destinations_unchanged,
            sprites_unchanged,
        )?;
        Ok((report, sources_unchanged))
    }
}

#[allow(clippy::too_many_arguments)]
fn publish(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    batch: &mut ImageBatch2d,
    sprites: impl Iterator<Item = ImageSprite2d>,
    count: usize,
    budget: ImageBatchBudget,
    destinations_unchanged: bool,
    sprites_unchanged: bool,
) -> Result<ImageBatchUploadReport, ImageError> {
    let old_cpu = batch.recovery_memory_bytes();
    let old_gpu = batch.gpu_allocation_bytes();
    if sprites_unchanged && old_cpu <= budget.max_retained_bytes {
        batch.budget = budget;
        return Ok(report(batch, 0, false, old_cpu, old_gpu));
    }
    let compact = old_cpu > budget.max_retained_bytes;
    let new_sprites: Option<Vec<ImageSprite2d>> =
        replacement_array(batch.sprites.capacity(), count, compact)?;
    let new_instances: Option<Vec<ImageInstance>> =
        replacement_array(batch.instances.capacity(), count, compact)?;
    let sprite_capacity = new_sprites
        .as_ref()
        .map_or(batch.sprites.capacity(), Vec::capacity);
    let instance_capacity = new_instances
        .as_ref()
        .map_or(batch.instances.capacity(), Vec::capacity);
    let cpu_bytes = sprite_capacity
        .saturating_mul(std::mem::size_of::<ImageSprite2d>())
        .saturating_add(instance_capacity.saturating_mul(std::mem::size_of::<ImageInstance>()));
    if cpu_bytes > budget.max_retained_bytes {
        return Err(ImageError::BatchBudgetExceeded {
            limit: budget.max_retained_bytes,
            actual: cpu_bytes,
        });
    }
    let peak_cpu = old_cpu
        .saturating_add(new_sprites.as_ref().map_or(0, |v| {
            v.capacity()
                .saturating_mul(std::mem::size_of::<ImageSprite2d>())
        }))
        .saturating_add(new_instances.as_ref().map_or(0, |v| {
            v.capacity()
                .saturating_mul(std::mem::size_of::<ImageInstance>())
        }));
    let gpu_bytes = count.max(1) * std::mem::size_of::<ImageInstance>();
    let replacement = (gpu_bytes > old_gpu).then(|| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sim-engine grown image sprite instances"),
            size: gpu_bytes as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    });
    let replaced = replacement.is_some();
    let peak_gpu = old_gpu.saturating_add(if replaced { gpu_bytes } else { 0 });
    // No remaining synchronous rejection precedes publishing the new arrays.
    // UV/tint never participate in the geometry proof. Keep that exact result
    // when every ordered destination component is bit-identical; any changed
    // position, size or count invalidates before the new arrays are published.
    if !destinations_unchanged {
        batch.geometry_proof.invalidate();
    }
    if let Some(values) = new_sprites {
        batch.sprites = values;
    }
    if let Some(values) = new_instances {
        batch.instances = values;
    }
    if let Some(buffer) = replacement {
        batch.instance_buffer = buffer;
    }
    batch.sprites.clear();
    batch.instances.clear();
    for sprite in sprites {
        batch.instances.push(ImageInstance::from_sprite(sprite));
        batch.sprites.push(sprite);
    }
    batch.budget = budget;
    // A clip-only glyph update can force CPU compaction while the existing
    // instance buffer already holds every active sprite in the correct order.
    let uploaded = if sprites_unchanged && !replaced {
        0
    } else {
        count * std::mem::size_of::<ImageInstance>()
    };
    if uploaded > 0 {
        queue.write_buffer(
            &batch.instance_buffer,
            0,
            bytemuck::cast_slice(&batch.instances),
        );
        submit_pending_uploads(queue);
    }
    Ok(report(batch, uploaded, replaced, peak_cpu, peak_gpu))
}

fn report(
    batch: &ImageBatch2d,
    uploaded: usize,
    replaced: bool,
    peak_cpu: usize,
    peak_gpu: usize,
) -> ImageBatchUploadReport {
    ImageBatchUploadReport {
        uploaded_instance_bytes: uploaded,
        replaced_instance_buffer: replaced,
        sprite_count: batch.sprite_count(),
        retained_capacity: batch.capacity(),
        gpu_capacity: batch.gpu_allocation_bytes() / std::mem::size_of::<ImageInstance>(),
        retained_bytes: batch.recovery_memory_bytes(),
        peak_retained_bytes: peak_cpu,
        peak_gpu_bytes: peak_gpu,
    }
}
