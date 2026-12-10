//! Native-window alpha selection and final electrical-color conversion.

use super::{
    Color, RenderTargetBudget, RenderTargetLifecycleError, RendererInitError, WgpuRenderer,
};

/// Native window alpha policy. Window creation and compositor support remain host concerns.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum RendererSurfaceAlpha {
    /// Ignore surface alpha during desktop composition. This is the default.
    #[default]
    Opaque,
    /// Require explicit per-pixel alpha; never silently fall back to opaque or inherited behavior.
    Transparent,
}

/// Concrete alpha mode selected from GPU surface capabilities, not proof of desktop transparency.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RendererSurfaceAlphaMode {
    /// Desktop composition ignores alpha.
    Opaque,
    /// Stored sRGB electrical RGB is multiplied by linear alpha.
    PreMultiplied,
    /// Stored sRGB electrical RGB is straight; the compositor applies alpha.
    PostMultiplied,
}

impl RendererSurfaceAlphaMode {
    pub(super) const fn to_wgpu(self) -> wgpu::CompositeAlphaMode {
        match self {
            Self::Opaque => wgpu::CompositeAlphaMode::Opaque,
            Self::PreMultiplied => wgpu::CompositeAlphaMode::PreMultiplied,
            Self::PostMultiplied => wgpu::CompositeAlphaMode::PostMultiplied,
        }
    }
}

pub(super) fn select_mode(
    requested: RendererSurfaceAlpha,
    supported: &[wgpu::CompositeAlphaMode],
) -> Result<RendererSurfaceAlphaMode, RendererInitError> {
    let candidates: &[RendererSurfaceAlphaMode] = match requested {
        RendererSurfaceAlpha::Opaque => &[RendererSurfaceAlphaMode::Opaque],
        RendererSurfaceAlpha::Transparent => &[
            RendererSurfaceAlphaMode::PreMultiplied,
            RendererSurfaceAlphaMode::PostMultiplied,
        ],
    };
    candidates
        .iter()
        .copied()
        .find(|mode| supported.contains(&mode.to_wgpu()))
        .ok_or(RendererInitError::UnsupportedSurfaceAlpha { requested })
}

pub(super) fn configure(
    config: &mut wgpu::SurfaceConfiguration,
    requested: RendererSurfaceAlpha,
    capabilities: &wgpu::SurfaceCapabilities,
) -> Result<RendererSurfaceAlphaMode, RendererInitError> {
    let mode = select_mode(requested, &capabilities.alpha_modes)?;
    let format = if requested == RendererSurfaceAlpha::Transparent {
        // Prefer sRGB attachments to retain precision during linear composition.
        [
            wgpu::TextureFormat::Rgba8UnormSrgb,
            wgpu::TextureFormat::Bgra8UnormSrgb,
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureFormat::Bgra8Unorm,
        ]
        .into_iter()
        .find(|format| capabilities.formats.contains(format))
        .ok_or(RendererInitError::UnsupportedTransparentSurfaceFormat {
            format: config.format,
        })?
    } else {
        config.format
    };
    // Commit only after both policy and format can be satisfied.
    config.alpha_mode = mode.to_wgpu();
    config.format = format;
    Ok(mode)
}

pub(super) fn attachment_bytes(
    width: u32,
    height: u32,
    samples: u32,
) -> Result<usize, RenderTargetLifecycleError> {
    (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(4))
        .and_then(|bytes| bytes.checked_mul(if samples > 1 { samples as usize + 1 } else { 1 }))
        .ok_or(RenderTargetLifecycleError::SizeOverflow)
}

pub(super) struct SurfaceAlphaOutput {
    _texture: wgpu::Texture,
    pub(super) view: wgpu::TextureView,
    pipeline: wgpu::RenderPipeline,
    bind_group: wgpu::BindGroup,
    pub(super) mode: RendererSurfaceAlphaMode,
    pub(super) bytes: usize,
}

impl SurfaceAlphaOutput {
    pub(super) fn new(
        device: &wgpu::Device,
        config: &wgpu::SurfaceConfiguration,
        samples: u32,
        mode: RendererSurfaceAlphaMode,
        budget: RenderTargetBudget,
        previous_bytes: usize,
    ) -> Result<Self, RenderTargetLifecycleError> {
        let bytes = attachment_bytes(config.width, config.height, samples)?;
        budget.admit(previous_bytes, bytes)?;
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("sim-engine transparent surface linear composition"),
            size: wgpu::Extent3d {
                width: config.width,
                height: config.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: config.format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sim-engine transparent surface encoding"),
            source: wgpu::ShaderSource::Wgsl(include_str!("output.wgsl").into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sim-engine transparent surface texture layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }],
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sim-engine transparent surface texture"),
            layout: &layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&view),
            }],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sim-engine transparent surface layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let constants = [
            (
                "PREMULTIPLIED",
                if mode == RendererSurfaceAlphaMode::PreMultiplied {
                    1.0
                } else {
                    0.0
                },
            ),
            (
                "SRGB_ATTACHMENT",
                if config.format.is_srgb() { 1.0 } else { 0.0 },
            ),
        ];
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sim-engine transparent surface output"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vertex_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fragment_main"),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &constants,
                    ..Default::default()
                },
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        Ok(Self {
            _texture: texture,
            view,
            pipeline,
            bind_group,
            mode,
            bytes,
        })
    }

    pub(super) fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        destination: &wgpu::TextureView,
    ) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("sim-engine native alpha encoding pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: destination,
                depth_slice: None,
                resolve_target: None,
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
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.draw(0..3, 0..1);
    }
}

impl WgpuRenderer {
    /// Returns the requested surface alpha policy, preserved through resize and recovery.
    pub fn requested_surface_alpha(&self) -> RendererSurfaceAlpha {
        self.requested_surface_alpha
    }

    /// Reports the selected GPU alpha mode. A transparent native window and a
    /// cooperating compositor must be verified separately by the host.
    pub fn surface_alpha_mode(&self) -> RendererSurfaceAlphaMode {
        self.surface_alpha_output
            .as_ref()
            .map_or(RendererSurfaceAlphaMode::Opaque, |output| output.mode)
    }

    /// Returns nominal transparent composition and MSAA attachment bytes.
    /// Zero in opaque mode; excludes swapchain/driver storage and in-flight retention.
    pub fn surface_alpha_allocation_bytes(&self) -> usize {
        self.surface_alpha_output
            .as_ref()
            .map_or(0, |output| output.bytes)
    }

    pub(super) fn surface_render_view<'a>(
        &'a self,
        surface: &'a wgpu::TextureView,
    ) -> &'a wgpu::TextureView {
        self.surface_alpha_output
            .as_ref()
            .map_or(surface, |output| &output.view)
    }

    pub(super) fn surface_clear_color(&self, color: Color) -> wgpu::Color {
        clear_color(self.requested_surface_alpha, color)
    }

    pub(super) fn encode_surface_output(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        surface: &wgpu::TextureView,
    ) {
        if let Some(output) = &self.surface_alpha_output {
            output.encode(encoder, surface);
        }
    }
}

pub(super) fn clear_color(policy: RendererSurfaceAlpha, color: Color) -> wgpu::Color {
    match policy {
        RendererSurfaceAlpha::Opaque => color.to_wgpu(),
        RendererSurfaceAlpha::Transparent => super::premultiplied_wgpu_color(color),
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
pub(super) use tests::gpu::verify_alpha_output;
