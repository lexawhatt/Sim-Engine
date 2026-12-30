//! Budgeted particle selection shared by direct, layered and composed draws.

use super::{
    CameraUniform, LogicalViewport, ParticleDrawPreparation, ParticleField2d, ParticleGpu,
    ParticleRenderBudget, RendererFrameError, particle_staging_target,
    particle_statistics_with_budget, particle_visible_index_is_selected, uniformly_sampled_index,
    validate_particle_staging_capacity,
};

// Selection depends only on the local camera and viewport. The target offset,
// target transform and scissor cannot change which instances are selected.
// Always prove the target separately before reusing the instance buffer.
#[derive(Default)]
pub(super) struct ParticleSelection {
    uploaded: Option<SelectedView>,
    pending: Option<SelectedView>,
}

#[derive(Clone, Copy)]
struct SelectedView {
    camera: CameraUniform,
    viewport: LogicalViewport,
    count: usize,
}

fn same_view(
    camera: CameraUniform,
    viewport: LogicalViewport,
    other: CameraUniform,
    other_viewport: LogicalViewport,
) -> bool {
    viewport == other_viewport && bytemuck::bytes_of(&camera) == bytemuck::bytes_of(&other)
}

impl ParticleField2d {
    pub(super) fn uploaded_particle_count(
        &self,
        camera: CameraUniform,
        viewport: LogicalViewport,
    ) -> Option<usize> {
        let selection = self.selection.uploaded?;
        same_view(selection.camera, selection.viewport, camera, viewport).then_some(selection.count)
    }

    pub(super) fn prepare_selection(
        &mut self,
        camera: CameraUniform,
        viewport: LogicalViewport,
        target: Option<(CameraUniform, LogicalViewport)>,
    ) -> Result<ParticleDrawPreparation, RendererFrameError> {
        let reuse = self.uploaded_particle_count(camera, viewport).is_some();
        let checked = self
            .instances
            .len()
            .min(self.budget.max_visibility_checks_per_frame);
        // A previous preparation may have been skipped before acquisition.
        // Only staging is overwritten here. The GPU still holds the last
        // confirmed selection, even when validating another view fails.
        self.selection.pending = None;
        let (visible, selected) = select_particles(
            &self.instances,
            &mut self.visible_instances,
            self.budget,
            camera,
            viewport,
            target,
            reuse,
        )?;
        if !reuse {
            self.selection.pending = Some(SelectedView {
                camera,
                viewport,
                count: selected,
            });
        }
        Ok(ParticleDrawPreparation {
            camera_uniform: target.map_or(camera, |(uniform, _)| uniform),
            visible_count: selected,
            statistics: particle_statistics_with_budget(
                self.instances.len(),
                checked,
                visible,
                selected,
                0,
            ),
        })
    }

    pub(super) fn pending_particle_bytes(&self) -> usize {
        self.selection.pending.map_or(0, |selection| {
            selection
                .count
                .saturating_mul(ParticleRenderBudget::INSTANCE_BYTES)
        })
    }

    // Called only after acquisition and all synchronous frame validation.
    pub(super) fn upload_selection(&mut self, queue: &wgpu::Queue) -> usize {
        let Some(selection) = self.selection.pending.take() else {
            return 0;
        };
        let selected = if selection.count == self.instances.len() {
            &self.instances
        } else {
            &self.visible_instances
        };
        debug_assert_eq!(selected.len(), selection.count);
        if !selected.is_empty() {
            queue.write_buffer(&self.instance_buffer, 0, bytemuck::cast_slice(selected));
        }
        self.selection.uploaded = Some(selection);
        std::mem::size_of_val(selected.as_slice())
    }
}

fn select_particles(
    instances: &[ParticleGpu],
    staging: &mut Vec<ParticleGpu>,
    budget: ParticleRenderBudget,
    camera: CameraUniform,
    viewport: LogicalViewport,
    target: Option<(CameraUniform, LogicalViewport)>,
    reuse: bool,
) -> Result<(usize, usize), RendererFrameError> {
    let target = target.filter(|&(other, size)| !same_view(camera, viewport, other, size));
    let checked = instances.len().min(budget.max_visibility_checks_per_frame);
    let sampled = checked < instances.len();
    let staging_limit = particle_staging_target(instances.len(), budget);
    validate_particle_staging_capacity(staging, staging_limit)?;
    if !reuse {
        staging.clear();
    }
    let mut visible = 0;
    let mut compact = sampled;
    for candidate in 0..checked {
        let index = if sampled {
            uniformly_sampled_index(candidate, instances.len(), checked)
        } else {
            candidate
        };
        let instance = instances[index];
        if target.is_some_and(|(uniform, size)| !instance.is_safe_for(uniform, size)) {
            return Err(RendererFrameError::InvalidGeometryTransform);
        }
        let intersects = instance
            .validated_viewport_intersection(camera, viewport)
            .ok_or(RendererFrameError::InvalidGeometryTransform)?;
        if intersects {
            if !reuse && compact && visible < staging_limit {
                staging.push(instance);
            }
            visible += 1;
        } else if !reuse && !compact {
            // Avoid copying fully visible inputs. Materialize the leading run
            // only when a gap is actually found and staging can still fit it.
            if visible <= staging_limit {
                staging.extend_from_slice(&instances[..visible]);
            }
            compact = true;
        }
    }
    let selected = visible.min(budget.instance_limit());
    if !reuse && selected < visible {
        if !compact {
            // All visible: uniformly select directly from the retained source.
            for index in 0..selected {
                staging.push(instances[uniformly_sampled_index(index, visible, selected)]);
            }
        } else if visible > staging_limit {
            // Only a mixed, over-budget full scan requires a second pass. The
            // final visible count determines which entries survive sampling.
            staging.clear();
            for (index, instance) in instances
                .iter()
                .copied()
                .filter(|instance| instance.intersects_viewport(camera, viewport))
                .enumerate()
            {
                if index >= visible {
                    return Err(RendererFrameError::InvalidGeometryTransform);
                }
                if particle_visible_index_is_selected(index, visible, selected) {
                    staging.push(instance);
                }
            }
        } else {
            let mut index = 0;
            staging.retain(|_| {
                let keep = particle_visible_index_is_selected(index, visible, selected);
                index += 1;
                keep
            });
        }
    }
    if !reuse && selected != instances.len() && staging.len() != selected {
        return Err(RendererFrameError::InvalidGeometryTransform);
    }
    Ok((visible, selected))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Camera2d, Vec2};

    #[test]
    fn selection_matches_uniform_sampling_within_exact_staging_capacity() {
        let viewport = LogicalViewport::new(100., 100.).unwrap();
        let camera = CameraUniform::new(Camera2d::new(Vec2::ZERO, 1.).unwrap(), viewport).unwrap();
        let count = 12;
        let stride = ParticleRenderBudget::INSTANCE_BYTES;
        for mask in [0, 1, 0b1111_1111_1110, 0b1010_1010_1010, 0b1111_1111_1111] {
            let instances: Vec<ParticleGpu> = (0..count)
                .map(|index| ParticleGpu {
                    world_position: [if mask & (1 << index) != 0 { 0. } else { 1000. }, 0.],
                    depth: index as f32,
                    radius: 2.,
                    color: [1.; 4],
                })
                .collect();
            for checks in [3, 7, count] {
                for limit in 1..=checks {
                    let budget = ParticleRenderBudget::new(
                        limit,
                        2 * count * stride,
                        limit * stride,
                        limit * stride,
                    )
                    .unwrap()
                    .with_max_visibility_checks(checks)
                    .unwrap();
                    let mut staging = Vec::with_capacity(particle_staging_target(count, budget));
                    let expected_visible: Vec<usize> = (1..=checks)
                        .map(|step| (step * count).div_ceil(checks) - 1)
                        .filter(|index| mask & (1 << index) != 0)
                        .collect();
                    let selected = limit.min(expected_visible.len());
                    let expected: Vec<usize> = (1..=selected)
                        .map(|step| {
                            expected_visible[(step * expected_visible.len()).div_ceil(selected) - 1]
                        })
                        .collect();
                    let (outcome, allocations) = crate::test_allocations::count(|| {
                        select_particles(
                            &instances,
                            &mut staging,
                            budget,
                            camera,
                            viewport,
                            None,
                            false,
                        )
                    });
                    assert_eq!(outcome.unwrap(), (expected_visible.len(), selected));
                    assert_eq!(allocations, 0);
                    let result = if selected == count {
                        &instances
                    } else {
                        &staging
                    };
                    let actual: Vec<usize> =
                        result.iter().map(|item| item.depth as usize).collect();
                    assert_eq!(actual, expected);
                }
            }
        }
    }

    #[test]
    fn replay_preserves_visibility_near_the_viewport_boundary() {
        let viewport = LogicalViewport::new(100., 100.).unwrap();
        let camera = CameraUniform::new(Camera2d::new(Vec2::ZERO, 1.).unwrap(), viewport).unwrap();
        let boundary = 52.0_f32.to_bits();
        let mut observed = [false; 2];
        for bits in (boundary - 512)..=(boundary + 512) {
            let instance = ParticleGpu {
                world_position: [f32::from_bits(bits), 0.],
                depth: 0.,
                radius: 2.,
                color: [1.; 4],
            };
            if let Some(visible) = instance.validated_viewport_intersection(camera, viewport) {
                observed[usize::from(visible)] = true;
                assert_eq!(instance.intersects_viewport(camera, viewport), visible);
            }
        }
        assert_eq!(observed, [true; 2]);
    }

    #[test]
    fn uploaded_selection_does_not_bypass_target_validation() {
        let viewport = LogicalViewport::new(100., 100.).unwrap();
        let camera = CameraUniform::new(Camera2d::new(Vec2::ZERO, 1.).unwrap(), viewport).unwrap();
        let mut invalid_target = camera;
        invalid_target.screen_to_clip[0] = f32::MAX;
        let instance = ParticleGpu {
            world_position: [0., 0.],
            depth: 0.,
            radius: 1.,
            color: [1.; 4],
        };
        assert!(matches!(
            select_particles(
                &[instance],
                &mut Vec::with_capacity(1),
                ParticleRenderBudget::default(),
                camera,
                viewport,
                Some((invalid_target, viewport)),
                true,
            ),
            Err(RendererFrameError::InvalidGeometryTransform)
        ));
    }
}
