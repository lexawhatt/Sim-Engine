//! Draw ready visual state. The host owns the window, input and simulation.
//!
//! ## Start with a CPU scene
//!
//! Build a [`Scene`] from a [`Color`], [`Vec2`] positions and a [`ShapeStyle`].
//! A [`Camera2d`] projects the result when you draw. These checks need no window.
//!
//! ```
//! use sim_engine::drawing2d::{Color, Scene, ShapeStyle, Vec2};
//! let mut scene = Scene::new(Color::BLACK)?;
//! scene.try_circle(Vec2::ZERO, 60.0, ShapeStyle::filled(Color::WHITE))?;
//! assert_eq!(scene.command_count(), 1);
//! # Ok::<(), sim_engine::SceneError>(())
//! ```
//!
//! ## Camera and units
//!
//! A zoom of 1 maps a world unit to one logical pixel. The viewport center
//! is the camera center. Convert physical inputs before picking.
//!
//! ```
//! use sim_engine::{Camera2d, LogicalViewport, LogicalScreenPosition, Vec2};
//! let camera = Camera2d::new(Vec2::ZERO, 1.0)?;
//! let viewport = LogicalViewport::new(800.0, 600.0)?;
//! let point = camera.world_to_screen(Vec2::new(80.0, 0.0), viewport)?;
//! assert_eq!(point, LogicalScreenPosition::new(480.0, 300.0));
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! ## Diagnose a rejected command
//!
//! A zero radius fails validation before any GPU work. The scene retains
//! its previous content and counts the rejected insertion.
//!
//! ```
//! use sim_engine::{Color, Scene, SceneError, ScenePrimitive, ShapeStyle, Vec2};
//! let mut scene = Scene::new(Color::BLACK)?;
//! let result = scene.try_circle(Vec2::ZERO, 0.0, ShapeStyle::filled(Color::WHITE));
//! assert_eq!(result, Err(SceneError::InvalidDimension(ScenePrimitive::Circle)));
//! assert_eq!(scene.statistics().rejected_commands(), 1);
//! assert_eq!(scene.command_count(), 0);
//! # Ok::<(), SceneError>(())
//! ```
//!
//! ## Find the next API
//!
//! - [`drawing2d`] groups world and screen drawing. Use [`ScreenScene`] for a fixed panel.
//! - [`drawing3d`] groups mesh topology, cameras, materials and retained drawing.
//! - [`diagnostics`] groups errors, budgets and reports. Check [`Scene::statistics`]
//!   for rejected commands before investigating the GPU.
//! - The [0.7.0 window example](https://github.com/lexawhatt/Sim-Engine/blob/v0.7.0/examples/first_frame.rs)
//!   uses winit and pollster. For this checkout run `cargo run --example first_frame`
//!   and open `DOCUMENTATION.md` at the repository root for the integration guide.
#![cfg_attr(
    feature = "wgpu",
    doc = "
- Window and frame (`wgpu`, enabled by default). Create a [`WgpuRenderer`],
  call [`WgpuRenderer::begin_frame`], record [`FrameComposer::draw_scene`],
  then inspect the [`FrameReport`] from [`FrameComposer::present`].
- Resources. Reuse [`PreparedScene`] for static shapes, [`Image2d`] for
  pixels and [`RenderTarget2d`] for offscreen composition. Create and
  update them before borrowing the renderer for a frame.
- Mapped views (0.7). [`WorldSpriteBatch2d`] groups atlas
  placements. [`TexturedPolygon2d`] maps an image or target onto a convex fan.
"
)]
#![cfg_attr(
    any(feature = "fonts", feature = "wgpu"),
    doc = "
- [`typography`] groups CPU shaping (`fonts`), glyph resources (`wgpu`)
  and font-backed rendering (`text`).
"
)]
#![warn(missing_docs)]

// The README uses repository-relative links. Keep its samples in the
// doctest suite without emitting those links into the generated API site.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
mod readme_examples {}

// Compile the handbook's complete recipes with all optional APIs available.
// This module exists only for rustdoc tests and adds no public runtime API.
#[cfg(all(doctest, feature = "text"))]
#[doc = include_str!("../DOCUMENTATION.md")]
mod handbook_examples {}

/// Common world and fixed-screen drawing types. GPU resources require `wgpu`.
pub mod drawing2d {
    pub use crate::{Camera2d, Color, Rect, Scene, ScreenScene, ShapeStyle, Vec2};
    #[cfg(feature = "wgpu")]
    pub use crate::{
        FrameBudget, FrameComposer, FramePassOptions, Image2d, ImageBatch2d, PreparedScene,
        PreparedScreenScene, RenderTarget2d, ScreenPrimitiveBatch2d, TexturedPolygon2d,
        WgpuRenderer, WorldSprite2d, WorldSpriteBatch2d,
    };
}

/// 3D geometry, cameras and styles. Retained resources require `wgpu`.
pub mod drawing3d {
    pub use crate::{
        Camera3d, Mesh3d, MeshStyle3d, Projection3d, SurfaceStyle3d, Transform3d, Vec3,
        WireframeStyle3d,
    };
    #[cfg(feature = "wgpu")]
    pub use crate::{RenderTarget3d, RetainedMesh3d, Scene3d, Texture3d, TextureMaterial3d};
}

/// Scene validation and accounting, plus frame reports with `wgpu`.
pub mod diagnostics {
    pub use crate::{Camera2dError, SceneBudget, SceneError, SceneStatistics};
    #[cfg(feature = "wgpu")]
    pub use crate::{
        FrameBudget, FrameCacheBudget, FrameComposerError, FrameReport, FrameStatistics,
        RenderReport, RenderStatus, RendererDiagnostics, RendererFrameError, RendererInitError,
    };
}

/// Font shaping (`fonts`), host-defined glyphs (`wgpu`) and rendered labels (`text`).
#[cfg(any(feature = "fonts", feature = "wgpu"))]
pub mod typography {
    #[cfg(feature = "fonts")]
    pub use crate::{FontBudget, FontFace, ShapedLine, TextLayoutBudget, TextStyle};
    #[cfg(feature = "wgpu")]
    pub use crate::{GlyphAtlas2d, GlyphBatch2d, GlyphId, GlyphRun2d, PositionedGlyph2d};
    #[cfg(feature = "text")]
    pub use crate::{TextAtlas2d, TextAtlasBudget, TextRun2d};
}

mod boundary;
mod camera;
mod color;
mod easing;
mod field;
mod math;
mod mesh3d;
mod particle;
mod portable;
mod pseudo3d;
mod scene;
mod screen;
mod tween;
mod units;

#[cfg(feature = "fonts")]
mod text;
#[cfg(feature = "text")]
pub use renderer::{
    PreparedTextError, TextAtlas2d, TextAtlasBudget, TextError, TextRun2d, TextUpdateReport,
};
#[cfg(feature = "fonts")]
pub use text::{
    FontBudget, FontBudgetResource, FontError, FontFace, LigatureCaretPolicy, RasterizedGlyph,
    ShapedCaret, ShapedCluster, ShapedClusters, ShapedGeometryError, ShapedGlyph, ShapedLine,
    ShapedLineError, ShapedSelection, TextDirection, TextLayoutBudget, TextPenPosition,
    TextShapingSession, TextStyle,
};

#[cfg(test)]
mod test_allocations;

#[cfg(feature = "wgpu")]
mod renderer;

pub use boundary::{BoundaryError, ConvexBoundary2d};
pub use camera::{
    Camera2d, Camera2dError, LogicalScreenPosition, LogicalScreenVector, LogicalViewport,
    LogicalViewportError, LogicalViewportRegion, PhysicalScreenPosition, Projection2d,
    Projection2dError,
};
pub use color::{Color, Palette};
pub use easing::Easing;
pub use field::{
    ColorMap, ColorMapError, ColorStop, ScalarField, ScalarFieldError, ScalarFieldSampling,
};
pub use math::{Rect, Vec2};
pub use mesh3d::{
    AmbientLight3d, DirectionalLight3d, Fog3d, Fog3dError, Lighting3d, Lighting3dError, Mesh3d,
    Mesh3dAttributes, Mesh3dError, Mesh3dStyleError, MeshEdge3d, MeshStyle3d, SurfaceAlphaMode3d,
    SurfaceLighting3d, SurfaceSidedness3d, SurfaceStyle3d, TextureAddressMode3d,
    TextureCoordinate2d, TextureUvTransform3d, TextureUvTransformError, WireframeStyle3d,
};
pub use particle::{ParticleInstance2d, ParticleInstanceError};
pub use pseudo3d::{
    Camera3d, ProjectedPoint3d, Projection3d, Pseudo3dError, Rotation3d, Transform3d, Vec3,
};
pub use scene::{
    Circle, DrawCommand, Fill, Layer, Line, LinearGradient, MAX_STROKE_DASH_SUBSEGMENTS, Polyline,
    PrimitiveCommandCounts, RadialGradient, RectShape, Scene, SceneBudget, SceneBudgetResource,
    SceneCommand, SceneError, ScenePrimitive, SceneStatistics, ScreenClipRect, Shadow, ShapeStyle,
    Stroke, StrokeCap2d, StrokeDashPattern2d, StrokeJoin2d, StrokeMarker2d, StrokeMarkerAnchor2d,
    StrokeStyle2d, StrokeStyleError, StrokeWidthMode2d,
};
pub use screen::ScreenScene;
pub use tween::{Interpolate, Tween, TweenError};
pub use units::{LogicalPixels, PhysicalPerLogical, UnitError, WorldLength};

#[cfg(feature = "wgpu")]
pub use renderer::{
    BlendMode, CaptureCorrelation, CaptureError, DeviceRecoveryStatus, DynamicMesh2d,
    DynamicMesh3dBudget, DynamicMesh3dBudgetResource, DynamicMesh3dError,
    DynamicMesh3dUpdateReport, DynamicMeshBudget, DynamicMeshBudgetResource, DynamicMeshError,
    DynamicMeshRenderError, DynamicMeshUpdateReport, DynamicVertex2d, FrameBudget,
    FrameBudgetResource, FrameCacheBudget, FrameCacheStatistics, FrameComposer, FrameComposerError,
    FramePassOptions, FrameReport, FrameSourceKind, FrameSourceStatistics, FrameStatistics,
    GlyphAtlas2d, GlyphAtlasBudget, GlyphAtlasEntry, GlyphBatch2d, GlyphBatchBudget,
    GlyphBatchUploadReport, GlyphError, GlyphId, GlyphRun2d, GlyphRunBounds, GlyphRunBudget,
    GlyphRunPlacement2d, GlyphRunStatistics, GlyphRunUploadReport, GlyphUploadReport,
    GpuTimingBatch, GpuTimingId, GpuTimingSample, GpuTimingSource, GpuTimingStatistics,
    GpuTimingStatus, Image2d, ImageBatch2d, ImageBatchBudget, ImageBatchPlacement,
    ImageBatchUploadReport, ImageBudget, ImageError, ImageSampling, ImageSprite2d, ImageTexelRect,
    ImageUploadReport, ImageVertex2d, LayeredVisualizationError, LayeredVisualizationOptions,
    LayeredVisualizationReport, Mesh3dInstance, Mesh3dObjectError, Mesh3dPreflightReport,
    Mesh3dRenderBudget, Mesh3dRenderError, Mesh3dRenderReport, Mesh3dResourceError,
    Mesh3dSurfaceError, Mesh3dUploadBudget, Mesh3dUploadBudgetResource, Mesh3dUploadReport,
    Object3dId, ParticleBudgetError, ParticleField2d, ParticleFieldError, ParticleFieldRenderError,
    ParticleFieldUpdateReport, ParticleRenderBudget, ParticleStatistics, PositionedGlyph2d,
    PreparedScene, PreparedSceneError, PreparedSceneRenderError, PreparedScreenScene, RenderReport,
    RenderStatus, RenderTarget2d, RenderTarget3d, RenderTargetBudget, RenderTargetCapture,
    RenderTargetError, RenderTargetLifecycleError, RenderTargetLoad, RenderTargetReplacementReport,
    RendererConfigurationError, RendererCoordinateError, RendererDiagnostics, RendererFrameError,
    RendererFrameMetrics, RendererInitError, RendererPreparationMetrics, RendererPresentMode,
    RendererSurfaceAlpha, RendererSurfaceAlphaMode, RendererSurfacePresentMode,
    RendererSurfaceStatus, RetainedMesh3d, ScalarFieldRenderError, ScalarFieldTexture,
    ScalarFieldTextureError, ScalarFieldUploadReport, Scene3d, Scene3dBudget,
    Scene3dBudgetResource, Scene3dError, Scene3dMeshUpdateReport, Scene3dRestoreReport,
    Scene3dStatistics, ScreenPrimitive2d, ScreenPrimitiveBatch2d, ScreenPrimitiveBudget,
    ScreenPrimitiveError, ScreenPrimitiveUploadReport, SurfaceRasterization3d, TessellationStats,
    Texture3d, Texture3dError, Texture3dOptions, Texture3dUpdateBudget,
    Texture3dUpdateBudgetResource, Texture3dUpdateError, Texture3dUpdateReport, TextureMaterial3d,
    TextureMipmaps3d, TexturedPolygon2d, TrailBuffer2d, WgpuRenderer, WgpuRendererOptions,
    WorldSprite2d, WorldSpriteBatch2d,
};

pub use mesh3d::{SurfaceEffects3d, SurfaceEffectsError3d};
#[cfg(feature = "wgpu")]
pub use renderer::{LayeredRenderError3d, LayeredRenderReport3d, LayeredTarget3d};

#[cfg(feature = "wgpu")]
pub use renderer::RenderTargetContentId;

#[cfg(feature = "wgpu")]
pub use renderer::Texture3dContentId;
