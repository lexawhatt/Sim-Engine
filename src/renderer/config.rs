use super::{
    Arc, LogicalScreenPosition, PhysicalScreenPosition, RendererConfigurationError,
    RendererCoordinateError, RendererInitError, RetiredDevice, WgpuRenderer,
};
use std::{
    fmt,
    panic::{AssertUnwindSafe, catch_unwind, resume_unwind},
    sync::atomic::{AtomicBool, Ordering},
    time::Duration,
};

const DEFAULT_MAX_QUARANTINED_DEVICES: usize = 4;
const MAX_QUARANTINED_DEVICES: usize = 8;

pub(super) struct MultisampleTarget {
    pub(super) _texture: wgpu::Texture,
    pub(super) view: wgpu::TextureView,
}

/// Presentation behavior for the window surface.
///
/// `Vsync` requests strict FIFO presentation for stable frame pacing and no
/// tearing. `NoVsync` requests the fastest available non-VSync mode, but may
/// fall back to FIFO when the platform exposes no Immediate or Mailbox mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RendererPresentMode {
    /// Use strict FIFO presentation synchronized to display refresh.
    Vsync,
    /// Prefer Immediate, then Mailbox, and fall back to FIFO when necessary.
    NoVsync,
}

/// Concrete presentation mode selected from the active Linux surface.
///
/// This is deliberately separate from [`RendererPresentMode`]: `NoVsync` is a
/// preference with fallbacks, while this type reports the mode actually passed
/// to `wgpu` after inspecting the surface capabilities. A compositor may still
/// pace redraw callbacks or scanout independently of this selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RendererSurfacePresentMode {
    /// Immediate replacement without a presentation queue or refresh pacing.
    Immediate,
    /// Single-slot replacement queue synchronized to display refresh.
    Mailbox,
    /// Strict first-in-first-out queue synchronized to display refresh.
    Fifo,
    /// FIFO that may tear when a frame misses the refresh interval.
    FifoRelaxed,
}

impl RendererSurfacePresentMode {
    pub(super) const fn to_wgpu(self) -> wgpu::PresentMode {
        match self {
            Self::Immediate => wgpu::PresentMode::Immediate,
            Self::Mailbox => wgpu::PresentMode::Mailbox,
            Self::Fifo => wgpu::PresentMode::Fifo,
            Self::FifoRelaxed => wgpu::PresentMode::FifoRelaxed,
        }
    }

    /// Returns whether this mode presents on display refresh boundaries.
    pub const fn is_refresh_synchronized(self) -> bool {
        !matches!(self, Self::Immediate)
    }
}

impl fmt::Display for RendererSurfacePresentMode {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Immediate => formatter.write_str("Immediate"),
            Self::Mailbox => formatter.write_str("Mailbox"),
            Self::Fifo => formatter.write_str("FIFO"),
            Self::FifoRelaxed => formatter.write_str("FIFO relaxed"),
        }
    }
}

pub(super) fn select_surface_present_mode(
    requested: RendererPresentMode,
    supported: &[wgpu::PresentMode],
) -> RendererSurfacePresentMode {
    match requested {
        RendererPresentMode::Vsync => RendererSurfacePresentMode::Fifo,
        RendererPresentMode::NoVsync => [
            RendererSurfacePresentMode::Immediate,
            RendererSurfacePresentMode::Mailbox,
            RendererSurfacePresentMode::Fifo,
        ]
        .into_iter()
        .find(|candidate| supported.contains(&candidate.to_wgpu()))
        .unwrap_or(RendererSurfacePresentMode::Fifo),
    }
}

/// Options used when creating a [`WgpuRenderer`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WgpuRendererOptions {
    present_mode: RendererPresentMode,
    scale_factor: f64,
    max_quarantined_devices: usize,
    gpu_timing: bool,
    surface_alpha: super::RendererSurfaceAlpha,
    surface_alpha_budget: super::RenderTargetBudget,
}

impl WgpuRendererOptions {
    /// Builds options from presentation behavior and display scale.
    ///
    /// `scale_factor` is physical surface pixels per logical screen pixel. It
    /// must be finite, representable as `f32`, and bounded so every non-empty
    /// `u32` surface keeps its logical dimensions and reciprocal clip scale in
    /// the normal finite `f32` range.
    pub fn new(
        present_mode: RendererPresentMode,
        scale_factor: f64,
    ) -> Result<Self, RendererConfigurationError> {
        validate_scale_factor(scale_factor)?;
        Ok(Self {
            present_mode,
            scale_factor,
            max_quarantined_devices: DEFAULT_MAX_QUARANTINED_DEVICES,
            gpu_timing: false,
            surface_alpha: super::RendererSurfaceAlpha::Opaque,
            surface_alpha_budget: super::RenderTargetBudget::new(
                256 * 1024 * 1024,
                512 * 1024 * 1024,
            ),
        })
    }

    /// Requests opaque (default) or explicitly supported transparent composition.
    ///
    /// Transparent output requires a transparent native host window as well.
    /// Unsupported alpha modes return an initialization/recovery error; there
    /// is no opaque fallback. This does not set window position or input policy.
    pub const fn with_surface_alpha(mut self, alpha: super::RendererSurfaceAlpha) -> Self {
        self.surface_alpha = alpha;
        self
    }

    /// Returns the requested native surface alpha policy.
    pub const fn surface_alpha(self) -> super::RendererSurfaceAlpha {
        self.surface_alpha
    }

    /// Sets transparent-surface attachment limits, including MSAA and old/new overlap.
    ///
    /// Defaults to 256 MiB final and 512 MiB peak. Opaque surfaces do not use
    /// this budget. Counts the single-sample conversion source and any MSAA
    /// attachment, not swapchain storage, driver metadata or in-flight retention.
    /// Initialization, resize and recovery reject over-budget replacements
    /// before changing the configured surface. No per-frame CPU upload is needed.
    pub const fn with_surface_alpha_budget(mut self, budget: super::RenderTargetBudget) -> Self {
        self.surface_alpha_budget = budget;
        self
    }

    /// Returns transparent-surface attachment admission limits in nominal bytes.
    pub const fn surface_alpha_budget(self) -> super::RenderTargetBudget {
        self.surface_alpha_budget
    }

    /// Sets the bounded number of previous logical devices retained after recovery.
    ///
    /// The default is 4 and the supported range is `1..=8`. Retention avoids a
    /// native Linux driver crash observed when a healthy device is destroyed
    /// immediately after surface migration. Once the limit is reached, another
    /// recovery returns [`RendererInitError::RecoveryLimitReached`] before
    /// requesting or installing a replacement device.
    pub fn with_max_quarantined_devices(
        mut self,
        limit: usize,
    ) -> Result<Self, RendererConfigurationError> {
        if !(1..=MAX_QUARANTINED_DEVICES).contains(&limit) {
            return Err(RendererConfigurationError::InvalidRecoveryLimit { limit });
        }
        self.max_quarantined_devices = limit;
        Ok(self)
    }

    /// Returns presentation behavior for the surface.
    pub fn present_mode(self) -> RendererPresentMode {
        self.present_mode
    }

    /// Returns physical surface pixels per logical screen pixel.
    pub fn scale_factor(self) -> f64 {
        self.scale_factor
    }

    /// Returns the maximum previous logical devices retained after recovery.
    pub fn max_quarantined_devices(self) -> usize {
        self.max_quarantined_devices
    }

    /// Requests bounded, asynchronous GPU timestamp diagnostics when supported.
    ///
    /// Disabled by default, with no query/readback resource cost. Unsupported
    /// adapters still initialize successfully and report `Unavailable` through
    /// [`WgpuRenderer::gpu_timing_statistics`]. The measured paths are retained
    /// 3D target rendering and [`FrameComposer`](crate::FrameComposer); CPU submissions and presentation
    /// waits are never reported as GPU time. Recovery preserves this preference.
    pub const fn with_gpu_timing(mut self, enabled: bool) -> Self {
        self.gpu_timing = enabled;
        self
    }

    /// Returns whether optional GPU timestamp diagnostics were requested.
    pub const fn gpu_timing(self) -> bool {
        self.gpu_timing
    }
}

impl Default for WgpuRendererOptions {
    fn default() -> Self {
        Self {
            present_mode: RendererPresentMode::Vsync,
            scale_factor: 1.0,
            max_quarantined_devices: DEFAULT_MAX_QUARANTINED_DEVICES,
            gpu_timing: false,
            surface_alpha: super::RendererSurfaceAlpha::Opaque,
            surface_alpha_budget: super::RenderTargetBudget::new(
                256 * 1024 * 1024,
                512 * 1024 * 1024,
            ),
        }
    }
}

pub(super) fn create_multisample_target(
    device: &wgpu::Device,
    config: &wgpu::SurfaceConfiguration,
    sample_count: u32,
) -> Option<MultisampleTarget> {
    if sample_count <= 1 {
        return None;
    }

    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("sim-engine multisample target"),
        size: wgpu::Extent3d {
            width: config.width,
            height: config.height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count,
        dimension: wgpu::TextureDimension::D2,
        format: config.format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());

    Some(MultisampleTarget {
        _texture: texture,
        view,
    })
}

pub(super) fn validate_scale_factor(scale_factor: f64) -> Result<(), RendererConfigurationError> {
    let scale_factor_f32 = scale_factor as f32;
    if scale_factor_f32.is_finite()
        && crate::units::stable_physical_per_logical(scale_factor)
        && crate::units::stable_physical_per_logical(f64::from(scale_factor_f32))
    {
        Ok(())
    } else {
        Err(RendererConfigurationError::InvalidScaleFactor { scale_factor })
    }
}

pub(super) fn validate_surface_dimensions(
    width: u32,
    height: u32,
    limit: u32,
) -> Result<(), RendererConfigurationError> {
    if width <= limit && height <= limit {
        Ok(())
    } else {
        Err(RendererConfigurationError::SurfaceDimensionsTooLarge {
            width,
            height,
            limit,
        })
    }
}

pub(super) fn physical_to_logical_screen(
    position: PhysicalScreenPosition,
    scale_factor: f32,
) -> Result<LogicalScreenPosition, RendererCoordinateError> {
    let logical = position.to_vec2() / scale_factor;
    (position.is_finite() && logical.is_finite())
        .then_some(LogicalScreenPosition::from_vec2(logical))
        .ok_or(RendererCoordinateError::NonFiniteConversion)
}

pub(super) fn logical_to_physical_screen(
    position: LogicalScreenPosition,
    scale_factor: f32,
) -> Result<PhysicalScreenPosition, RendererCoordinateError> {
    let physical = position.to_vec2() * scale_factor;
    (position.is_finite() && physical.is_finite())
        .then_some(PhysicalScreenPosition::from_vec2(physical))
        .ok_or(RendererCoordinateError::NonFiniteConversion)
}

/// State observed on the previous device before successful replacement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceRecoveryStatus {
    /// The previous device completed the requested wait.
    QueueDrained,
    /// The backend reported device loss, so draining its queue was unnecessary.
    DeviceLost,
}

// Native wgpu 30 can invoke the lost callback and then unwind from
// Device::poll on a HAL failure. Only retire that confirmed-lost device.
// Never turn an unrelated panic into a successful queue wait.
pub(super) fn wait_for_recovery(
    lost: &AtomicBool,
    poll: impl FnOnce() -> Result<wgpu::PollStatus, wgpu::PollError>,
) -> Result<DeviceRecoveryStatus, RendererInitError> {
    if lost.load(Ordering::Acquire) {
        return Ok(DeviceRecoveryStatus::DeviceLost);
    }
    match catch_unwind(AssertUnwindSafe(poll)) {
        Ok(result) => recovery_poll_status(result, lost.load(Ordering::Acquire)),
        Err(_) if lost.load(Ordering::Acquire) => Ok(DeviceRecoveryStatus::DeviceLost),
        Err(payload) => resume_unwind(payload),
    }
}

pub(super) fn recovery_poll_status(
    result: Result<wgpu::PollStatus, wgpu::PollError>,
    lost: bool,
) -> Result<DeviceRecoveryStatus, RendererInitError> {
    if lost {
        return Ok(DeviceRecoveryStatus::DeviceLost);
    }
    match result {
        Ok(status) if status.wait_finished() => Ok(DeviceRecoveryStatus::QueueDrained),
        Ok(_) | Err(wgpu::PollError::Timeout) => Err(RendererInitError::RecoveryTimeout),
        Err(error) => Err(RendererInitError::RecoveryPoll(error)),
    }
}

impl WgpuRenderer {
    /// Requests a replacement logical device for the existing surface and
    /// recreates the 2D pipelines and transient buffers. Retained 3D
    /// pipelines initialize on demand on the replacement device.
    ///
    /// Every external retained GPU resource deliberately keeps the previous
    /// renderer identity and is rejected until restored after this succeeds.
    /// Restore prepared and prepared-screen scenes, dynamic meshes, particle
    /// fields, scalar fields, 2D targets, and trails with their matching
    /// `restore_*` methods. Restore images before dependent image batches;
    /// glyph atlases before dependent glyph runs; and retained 3D meshes/scenes
    /// before their empty 3D target. Both 2D/3D targets and trails restore
    /// without prior pixels and must be redrawn. See each resource's
    /// `WgpuRenderer::restore_*` method for its exact retained-state contract.
    ///
    /// Replaced logical devices enter a bounded quarantine until this renderer
    /// is dropped. Some native swapchain drivers crash if a healthy previous
    /// device is destroyed immediately after the surface migrates to its
    /// replacement. The requested alpha policy and attachment budget are
    /// revalidated on the replacement adapter before installing it. Unsupported
    /// transparency returns an error and leaves the previous configuration and
    /// resource identities unchanged; a lost old device may still be unusable.
    /// Device recovery should therefore remain exceptional rather
    /// than a normal quality switch. Query
    /// [`WgpuRenderer::remaining_device_recoveries`] before attempting it.
    ///
    /// Allows up to two seconds for the old queue to drain. The timeout applies
    /// only to the synchronous device poll, not the whole async operation.
    pub async fn recover_device_and_surface(&mut self) -> Result<(), RendererInitError> {
        self.recover_device_and_surface_with_timeout(Duration::from_secs(2))
            .await
            .map(|_| ())
    }

    /// Replaces the device with a host-specified timeout for the old queue.
    ///
    /// A timeout without a backend loss notification returns
    /// [`RendererInitError::RecoveryTimeout`] without replacing resources or
    /// consuming a quarantine slot. A confirmed loss allows replacement to
    /// proceed. Adapter requests, pipeline creation and surface configuration
    /// are outside this timeout. The wait itself runs on the calling thread.
    /// A native backend panic after reporting loss can be handled only in
    /// builds with panic unwinding. Process aborts cannot be recovered.
    pub async fn recover_device_and_surface_with_timeout(
        &mut self,
        timeout: Duration,
    ) -> Result<DeviceRecoveryStatus, RendererInitError> {
        if !recovery_quarantine_has_capacity(
            self.retired_devices.len(),
            self.max_quarantined_devices,
        ) {
            return Err(RendererInitError::RecoveryLimitReached {
                limit: self.max_quarantined_devices,
            });
        }
        self.retired_devices.try_reserve(1).map_err(|_| {
            RendererInitError::RecoveryAllocationFailed {
                requested_bytes: std::mem::size_of::<RetiredDevice>(),
            }
        })?;
        let status = wait_for_recovery(&self.device_lost, || {
            self.device.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: Some(timeout),
            })
        })?;
        let options = WgpuRendererOptions {
            present_mode: self.requested_present_mode,
            scale_factor: self.scale_factor,
            max_quarantined_devices: self.max_quarantined_devices,
            gpu_timing: self.gpu_timing_requested,
            surface_alpha: self.requested_surface_alpha,
            surface_alpha_budget: self.surface_alpha_budget,
        };
        let mut next = Self::from_surface(
            self._instance.clone(),
            Arc::clone(&self.surface),
            self.config.width,
            self.config.height,
            options,
            self.surface_alpha_allocation_bytes(),
        )
        .await?;
        next.set_frame_cache_budget(self.frame_cache_budget());
        next.pre_present_notify = self.pre_present_notify.take();
        next.retired_devices = std::mem::take(&mut self.retired_devices);
        let previous = std::mem::replace(self, next);
        self.retired_devices.push(RetiredDevice {
            _capture: previous.capture_state,
            _adapter: previous._adapter,
            _device: previous.device,
            _queue: previous.queue,
        });
        Ok(status)
    }
}

pub(super) fn recovery_quarantine_has_capacity(retired: usize, limit: usize) -> bool {
    retired < limit
}
