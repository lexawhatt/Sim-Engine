use super::*;

#[test]
fn explicit_modes_never_fall_back_to_inherited_or_opaque_transparency() {
    use wgpu::CompositeAlphaMode as Mode;
    assert_eq!(
        select_mode(
            RendererSurfaceAlpha::Opaque,
            &[Mode::PreMultiplied, Mode::Opaque]
        )
        .unwrap(),
        RendererSurfaceAlphaMode::Opaque
    );
    assert_eq!(
        select_mode(
            RendererSurfaceAlpha::Transparent,
            &[Mode::PostMultiplied, Mode::PreMultiplied]
        )
        .unwrap(),
        RendererSurfaceAlphaMode::PreMultiplied
    );
    assert_eq!(
        select_mode(RendererSurfaceAlpha::Transparent, &[Mode::PostMultiplied]).unwrap(),
        RendererSurfaceAlphaMode::PostMultiplied
    );
    for modes in [&[][..], &[Mode::Opaque], &[Mode::Auto, Mode::Inherit]] {
        assert!(matches!(
            select_mode(RendererSurfaceAlpha::Transparent, modes),
            Err(RendererInitError::UnsupportedSurfaceAlpha {
                requested: RendererSurfaceAlpha::Transparent
            })
        ));
    }
    assert!(select_mode(RendererSurfaceAlpha::Opaque, &[Mode::Inherit]).is_err());
    let options = super::super::super::WgpuRendererOptions::default();
    assert_eq!(options.surface_alpha(), RendererSurfaceAlpha::Opaque);
}

#[test]
fn transparent_clear_is_linear_premultiplied_and_opaque_clear_is_unchanged() {
    let color = Color::rgba(0.8, 0.4, 0.2, 0.5);
    let transparent = clear_color(RendererSurfaceAlpha::Transparent, color);
    assert_eq!(
        [transparent.r, transparent.g, transparent.b, transparent.a],
        [f64::from(0.4f32), f64::from(0.2f32), f64::from(0.1f32), 0.5]
    );
    assert_eq!(
        clear_color(RendererSurfaceAlpha::Opaque, color),
        color.to_wgpu()
    );
    assert_eq!(
        clear_color(
            RendererSurfaceAlpha::Transparent,
            Color::rgba(1.0, 0.5, 0.25, 0.0)
        ),
        wgpu::Color::TRANSPARENT
    );
}

#[test]
fn storage_admission_counts_msaa_and_replacement_overlap() {
    assert_eq!(attachment_bytes(100, 80, 1).unwrap(), 32_000);
    assert_eq!(attachment_bytes(100, 80, 4).unwrap(), 160_000);
    assert!(attachment_bytes(u32::MAX, u32::MAX, 4).is_err());
    let budget = RenderTargetBudget::new(160_000, 320_000);
    assert!(budget.admit(160_000, 160_000).is_ok());
    assert!(budget.admit(160_001, 160_000).is_err());
    assert!(budget.admit(0, 160_001).is_err());
}

pub(crate) mod gpu;

#[test]
fn reconfiguration_rechecks_support_before_committing_alpha_or_format() {
    let mut config = wgpu::SurfaceConfiguration {
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        format: wgpu::TextureFormat::Bgra8UnormSrgb,
        color_space: Default::default(),
        width: 64,
        height: 64,
        present_mode: wgpu::PresentMode::Fifo,
        desired_maximum_frame_latency: 2,
        alpha_mode: wgpu::CompositeAlphaMode::PreMultiplied,
        view_formats: vec![],
    };
    let mut capabilities = wgpu::SurfaceCapabilities {
        formats: vec![wgpu::TextureFormat::Bgra8UnormSrgb],
        alpha_modes: vec![wgpu::CompositeAlphaMode::Opaque],
        ..Default::default()
    };
    let before = config.clone();
    assert!(
        configure(
            &mut config,
            RendererSurfaceAlpha::Transparent,
            &capabilities
        )
        .is_err()
    );
    assert_eq!(config, before);
    capabilities.alpha_modes = vec![wgpu::CompositeAlphaMode::PostMultiplied];
    capabilities.formats = vec![wgpu::TextureFormat::Rgb10a2Unorm];
    assert!(
        configure(
            &mut config,
            RendererSurfaceAlpha::Transparent,
            &capabilities
        )
        .is_err()
    );
    assert_eq!(config, before);
    capabilities.formats.push(wgpu::TextureFormat::Rgba8Unorm);
    assert_eq!(
        configure(
            &mut config,
            RendererSurfaceAlpha::Transparent,
            &capabilities
        )
        .unwrap(),
        RendererSurfaceAlphaMode::PostMultiplied
    );
    assert_eq!(config.format, wgpu::TextureFormat::Rgba8Unorm);
    assert_eq!(config.alpha_mode, wgpu::CompositeAlphaMode::PostMultiplied);
}
