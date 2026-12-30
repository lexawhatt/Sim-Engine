//! Transactional scene resource restoration with alias preservation.

use super::{
    Arc, Mesh3dResourceError, Scene3d, Scene3dRestoreReport, texture, upload,
    upload_prepared_retained_mesh,
};

pub(super) fn staging<T>(count: usize) -> Result<Vec<T>, Mesh3dResourceError> {
    let bytes = count
        .checked_mul(std::mem::size_of::<T>())
        .and_then(|bytes| u64::try_from(bytes).ok())
        .ok_or(Mesh3dResourceError::CapacityTooLarge)?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| Mesh3dResourceError::HostAllocationFailed {
            requested_bytes: bytes,
        })?;
    Ok(values)
}

// Sort lightweight borrows first. Large upload records and GPU handles are
// reserved only for distinct stale allocations. The source scene keeps the
// keys alive until every replacement has been allocated.
pub(super) fn distinct_sources<'a, T>(
    sources: impl Iterator<Item = &'a T> + Clone,
    key: impl Fn(&T) -> usize,
) -> Result<Vec<&'a T>, Mesh3dResourceError> {
    let mut pending = staging(sources.clone().count())?;
    pending.extend(sources);
    pending.sort_unstable_by_key(|source| key(source));
    pending.dedup_by_key(|source| key(source));
    Ok(pending)
}

impl Scene3dRestoreReport {
    pub(super) fn restore_without_upload(scene: &mut Scene3d, identity: &Arc<()>) -> Option<Self> {
        // Restoring an empty scene still binds future insertions to the new
        // renderer, both before first use and after removing the last object.
        if scene.instances.is_empty() {
            scene.renderer_identity = Some(Arc::clone(identity));
        }
        // Insertion and rebinding require one renderer identity for the
        // entire scene, including all per-instance texture materials.
        scene
            .renderer_identity
            .as_ref()
            .filter(|id| Arc::ptr_eq(id, identity))
            .map(|_| Self {
                object_count: scene.object_count(),
                migrated_object_count: 0,
                restored_mesh_count: 0,
                restored_gpu_bytes: 0,
                restored_texture_count: 0,
                restored_texture_bytes: 0,
            })
    }
}

pub(super) fn restore_scene3d_resources(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture_layout: &wgpu::BindGroupLayout,
    renderer_identity: Arc<()>,
    scene: &mut Scene3d,
) -> Result<Scene3dRestoreReport, Mesh3dResourceError> {
    if let Some(report) = Scene3dRestoreReport::restore_without_upload(scene, &renderer_identity) {
        return Ok(report);
    }
    let prepared_textures = texture::prepare_scene_restoration(device, &renderer_identity, scene)?;
    let mut restored_textures = staging(prepared_textures.len())?;
    let pending = distinct_sources(
        scene
            .instances
            .iter()
            .map(|instance| &instance.mesh)
            .filter(|mesh| !Arc::ptr_eq(&renderer_identity, &mesh.renderer_identity)),
        |mesh| Arc::as_ptr(&mesh.vertex_buffer) as usize,
    )?;
    let mut prepared = staging(pending.len())?;
    let mut restored = staging(pending.len())?;

    // Complete every device-limit check and caller-scale host allocation
    // before the first replacement GPU resource is created or written.
    for mesh in pending {
        let key = Arc::as_ptr(&mesh.vertex_buffer) as usize;
        prepared.push((key, upload::prepare_restoration(device, mesh)?));
    }
    for (key, upload) in prepared {
        let replacement =
            upload_prepared_retained_mesh(device, queue, Arc::clone(&renderer_identity), upload);
        restored.push((key, replacement));
    }
    for prepared in prepared_textures {
        let restored = texture::upload_chain(
            device,
            queue,
            &renderer_identity,
            texture_layout,
            prepared.chain,
            prepared.preserves_alpha,
        );
        restored_textures.push((prepared.key, restored));
    }

    // All fallible work is finished. Rebind in place, preserving the existing
    // instance capacity and avoiding a second copy of every scene object.
    let mut migrated_object_count = 0;
    for instance in &mut scene.instances {
        let key = Arc::as_ptr(&instance.mesh.vertex_buffer) as usize;
        let previous_material = instance.mesh.material.clone();
        let mut migrated = false;
        if let Ok(index) = restored.binary_search_by_key(&key, |entry| entry.0) {
            instance.mesh = restored[index].1.clone();
            migrated = true;
        }
        if let Some(material) = previous_material {
            if let Ok(index) = restored_textures
                .binary_search_by_key(&material.texture().identity_key(), |entry| entry.0)
            {
                instance.mesh.material =
                    Some(material.with_restored_texture(&restored_textures[index].1));
                migrated = true;
            } else {
                instance.mesh.material = Some(material);
            }
        }
        migrated_object_count += usize::from(migrated);
    }
    let restored_gpu_bytes = restored.iter().fold(0_usize, |total, (_, mesh)| {
        total.saturating_add(mesh.gpu_allocation_bytes())
    });
    scene.renderer_identity = Some(renderer_identity);
    scene.rebuild_resource_keys();
    Ok(Scene3dRestoreReport {
        object_count: scene.object_count(),
        migrated_object_count,
        restored_mesh_count: restored.len(),
        restored_gpu_bytes,
        restored_texture_count: restored_textures.len(),
        restored_texture_bytes: restored_textures
            .iter()
            .map(|(_, texture)| texture.gpu_allocation_bytes())
            .sum(),
    })
}
