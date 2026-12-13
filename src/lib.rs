#![doc = include_str!("../README.md")]
#![warn(missing_docs)]

// Compile the handbook's complete recipes with all optional APIs available.
// This module exists only for rustdoc tests and adds no public runtime API.
#[cfg(all(doctest, feature = "text"))]
#[doc = include_str!("../DOCUMENTATION.md")]
mod handbook_examples {}

mod camera;
mod color;
mod easing;
mod field;
mod math;
mod mesh3d;
mod particle;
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

pub use camera::{
    Camera2d, Camera2dError, LogicalScreenPosition, LogicalScreenVector, LogicalViewport,
    LogicalViewportError, LogicalViewportRegion, PhysicalScreenPosition, Projection2d,
    Projection2dError,
};
pub use color::{Color, Palette};
pub use easing::Easing;
pub use field::{ColorMap, ColorMapError, ColorStop, ScalarField, ScalarFieldError};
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
    BlendMode, CaptureCorrelation, CaptureError, DynamicMesh2d, DynamicMesh3dBudget,
    DynamicMesh3dBudgetResource, DynamicMesh3dError, DynamicMesh3dUpdateReport, DynamicMeshBudget,
    DynamicMeshBudgetResource, DynamicMeshError, DynamicMeshRenderError, DynamicMeshUpdateReport,
    DynamicVertex2d, FrameBudget, FrameBudgetResource, FrameCacheBudget, FrameCacheStatistics,
    FrameComposer, FrameComposerError, FramePassOptions, FrameReport, FrameSourceKind,
    FrameSourceStatistics, FrameStatistics, GlyphAtlas2d, GlyphAtlasBudget, GlyphAtlasEntry,
    GlyphBatch2d, GlyphBatchBudget, GlyphBatchUploadReport, GlyphError, GlyphId, GlyphRun2d,
    GlyphRunBounds, GlyphRunBudget, GlyphRunPlacement2d, GlyphRunStatistics, GlyphRunUploadReport,
    GlyphUploadReport, GpuTimingBatch, GpuTimingId, GpuTimingSample, GpuTimingSource,
    GpuTimingStatistics, GpuTimingStatus, Image2d, ImageBatch2d, ImageBatchBudget,
    ImageBatchPlacement, ImageBatchUploadReport, ImageBudget, ImageError, ImageSampling,
    ImageSprite2d, ImageTexelRect, ImageUploadReport, LayeredVisualizationError,
    LayeredVisualizationOptions, LayeredVisualizationReport, Mesh3dInstance, Mesh3dObjectError,
    Mesh3dPreflightReport, Mesh3dRenderBudget, Mesh3dRenderError, Mesh3dRenderReport,
    Mesh3dResourceError, Mesh3dSurfaceError, Mesh3dUploadBudget, Mesh3dUploadBudgetResource,
    Mesh3dUploadReport, Object3dId, ParticleBudgetError, ParticleField2d, ParticleFieldError,
    ParticleFieldRenderError, ParticleFieldUpdateReport, ParticleRenderBudget, ParticleStatistics,
    PositionedGlyph2d, PreparedScene, PreparedSceneError, PreparedSceneRenderError,
    PreparedScreenScene, RenderReport, RenderStatus, RenderTarget2d, RenderTarget3d,
    RenderTargetBudget, RenderTargetCapture, RenderTargetError, RenderTargetLifecycleError,
    RenderTargetLoad, RenderTargetReplacementReport, RendererConfigurationError,
    RendererCoordinateError, RendererDiagnostics, RendererFrameError, RendererFrameMetrics,
    RendererInitError, RendererPreparationMetrics, RendererPresentMode, RendererSurfaceAlpha,
    RendererSurfaceAlphaMode, RendererSurfacePresentMode, RendererSurfaceStatus, RetainedMesh3d,
    ScalarFieldRenderError, ScalarFieldSampling, ScalarFieldTexture, ScalarFieldTextureError,
    ScalarFieldUploadReport, Scene3d, Scene3dBudget, Scene3dBudgetResource, Scene3dError,
    Scene3dMeshUpdateReport, Scene3dRestoreReport, Scene3dStatistics, ScreenPrimitive2d,
    ScreenPrimitiveBatch2d, ScreenPrimitiveBudget, ScreenPrimitiveError,
    ScreenPrimitiveUploadReport, SurfaceRasterization3d, TessellationStats, Texture3d,
    Texture3dError, Texture3dOptions, Texture3dUpdateBudget, Texture3dUpdateBudgetResource,
    Texture3dUpdateError, Texture3dUpdateReport, TextureMaterial3d, TextureMipmaps3d,
    TrailBuffer2d, WgpuRenderer, WgpuRendererOptions,
};

pub use mesh3d::{SurfaceEffects3d, SurfaceEffectsError3d};
#[cfg(feature = "wgpu")]
pub use renderer::{LayeredRenderError3d, LayeredRenderReport3d, LayeredTarget3d};

#[cfg(feature = "wgpu")]
pub use renderer::RenderTargetContentId;

#[cfg(feature = "wgpu")]
pub use renderer::Texture3dContentId;
