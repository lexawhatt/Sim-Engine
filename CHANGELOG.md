# Changelog

All notable user-visible changes to Sim;Engine are recorded here. The project
uses a Keep a Changelog-style structure and Semantic Versioning. While the
public API is pre-1.0, minor releases may contain documented source-breaking
changes.

## 0.7.0 - 2026-12-30

### Added

- Batch world-space atlas placements with per-sprite pivots, rotation, flips
  and linear RGBA tint using `WorldSprite2d` and `WorldSpriteBatch2d`.
- Draw a convex `TexturedPolygon2d` with explicit `ImageVertex2d` UVs from an
  atlas region or a premultiplied render target. The `mapped_views`
  fixture includes pixel checks and separate multi-camera diagnostics.
- Validate a viewport-local perimeter with `ConvexBoundary2d` before creating
  a GPU target. CPU consumers can also inspect `ScalarField::value_allocation_bytes`
  and specify `ScalarFieldSampling` without enabling `wgpu`.
- `drawing2d`, `drawing3d`, `typography` and `diagnostics` group common imports.
  Existing crate-root paths remain available.
- Explicit `WgpuRenderer::warm_up_3d`, `is_3d_initialized` and
  `recover_device_and_surface_with_timeout`. Direct streaming scenes expose
  preparation intervals and a `streaming_geometry_checks` counter.
- A standalone eclipse lesson and five animated examples cover strokes,
  atlas mapping, scalar fields and particles, retained text and lit 3D.
  The animated examples can export a frame with `--capture FILE.png --time S`.
- `ParticleStatistics::uploaded_instance_bytes()` reports actual instance
  transfers separately from selected workload and uniform writes.

### Fixed

- Refresh the lockfile entries for `owned_ttf_parser`, `pin-project-lite`
  and the three `serde` packages to replace yanked patch releases.
  The optional `fonts` feature requires `ab_glyph` 0.2.33 or newer for
  compatibility with `owned_ttf_parser` 0.25.3.
- Panning and zooming a flat camera skip the general rotation and tilt
  transform. Analytic primitives reuse symmetric corner bounds. Glyph batch
  updates keep the ID array when the same atlas rectangles stay in order.
- Maximum-radius rounded fills share tangents without zero-area triangles.
  Repeated particle draws can reuse the instance buffer. Both phases of
  capped visibility selection apply the same boundary test.
- Glyph batch recovery checks each retained ID and atlas rectangle. A forked
  atlas missing a glyph or moving it fails with `RecoverySourceMismatch`.
  Changing clip spans alone leaves identical GPU instances untouched.
- Screen images, world images, batches and mapped geometry interpolate source
  edges at pixel centers, then clamp inside the selected region. This fixes
  uneven nearest-neighbor scaling, linear 1:1 sampling and MSAA diagonal seams.
  Local sprite offsets preserve camera-relative placement at large coordinates.
- Disjoint clips and extreme scalar indices no longer trigger integer overflow.
  Clip intersections use logical bounds before a single absolute DPI rounding.
- Coplanar 3D edges no longer show the hidden stroke. Camera basis checks reject
  nearly parallel hints. Triangle degeneracy is invariant under cyclic ordering.
  Normal transform errors name a source triangle when the vertex is referenced.
- Direct target and polygon reads share texture accounting and alias rejection.
  Direct scene drawing validates the streamed geometry once. Scalar maps keep
  their planned lookup table through binding, and regional field writes track
  extremum counts to avoid redundant full scans.
- 3D pipeline creation is lazy. Layered rendering prepares base geometry once
  for both resolutions. Scene recovery stages distinct stale resources.
  Mapped updates upload only the contiguous changed span.

### Migration

- The [illustrated examples](DOCUMENTATION.md#17-examples) replace the old
  interactive demos. The former `demo` ribbon benchmark now runs as
  `dynamic_mesh_benchmark`. Automated native targets remain available by
  their Cargo names under `examples/validation`. Use `--acceptance` for checks.
  The dynamic ribbon, stellar remnant and cylinder benchmarks support
  `--frames N` and count confirmed presents separately from skips and warmup.
  The ribbon camera now limits zoom to keep the mesh inside the viewport.
- Keep one Engine version and source throughout an application. The mapped
  GPU APIs require `wgpu`. The standalone window example also uses `winit`
  and `pollster` in the host's manifest.
- Review pixel snapshots for atlas scaling and fractional clipping. Remove
  manual half-texel compensation for the old center-to-center mapping.
  Font-backed text retains its baseline and raster scale. Its transparent
  border extends half a physical pixel farther on each side.
- Recalculate tight CPU limits using `GlyphBatchBudget::RETAINED_BYTES_PER_GLYPH`
  (includes four bytes for the ID) and `RETAINED_BYTES_PER_PLACEMENT`.
  `WorldSprite2d` input includes a separate anchor. Retained CPU and GPU
  slots remain 96 bytes each.
- The default recovery poll now allows two seconds. Update exhaustive
  `RendererInitError` matches for `RecoveryTimeout` and `RecoveryPoll`.
  A timeout leaves the old identity installed. Device requests and driver
  calls can still take additional time. Warm 3D again after recovery if needed.
- `Camera3d::look_at` requires an absolute sine above `f32::EPSILON` between
  the view direction and the up hint. Choose a stable alternative near poles.

## 0.6.1 - 2026-12-14

### Documentation

- Reorganize the integration handbook by task, keeping existing section anchors
  available. Move text, dense-2D, 3D, transparency and performance recipes beside
  the paths they explain; keep release history in this changelog.
- Shorten the README and update rendering-path selectors with compact primitives,
  glyph batches and fixed-screen scenes, with registry and local-development
  dependency instructions.
- Add a small `first_frame` windowed example with explicit window/renderer
  ownership, resize/DPI forwarding and zero-size handling.
- Compile self-contained handbook recipes in all-feature doctests and check local
  documentation links in CI. Host-dependent fragments remain explicitly ignored.
- Clarify existing surface requirements, eager subsystem creation and the
  unbounded synchronous wait inside device recovery.

### Compatibility

- No runtime rendering behavior, public rendering API, feature defaults, MSRV or
  dependency versions change. Existing 0.6.0 integrations need no migration.

### Validation

- Documentation checks, core/fonts/all-feature doctests, warning-free rustdoc and
  compilation/linting of the new example passed locally. Ignored host-dependent
  snippets remain explicitly marked.
- CI completion is not a release prerequisite for this documentation patch, as
  authorized by the maintainer. Native visual/GPU/performance qualification was
  not rerun; this patch makes no new platform or performance claims.

## 0.6.0 - 2026-12-10

### Added

- Explicit `RendererSurfaceAlpha::{Opaque, Transparent}` creation policy and
  concrete `RendererSurfaceAlphaMode` diagnostics. Transparent initialization
  and recovery select supported PreMultiplied or PostMultiplied, never Auto,
  Inherit or opaque fallback.
- Bounded transparent-window color conversion after linear composition/MSAA.
  Native buffers contain straight or premultiplied sRGB electrical values as
  selected; public colors and offscreen targets retain their existing contracts.
- Transparent attachment budgets with transactional resize/recovery admission,
  requested/selected alpha and allocation diagnostics, and a native
  `transparent_overlay` example with text, image, overlap and recovery probes.

### Migration

- Add new `RendererInitError` alpha/format/storage cases and
  `RendererConfigurationError::SurfaceAlphaStorage` to exhaustive matches.
- Default surfaces explicitly select Opaque rather than backend Auto. Their
  existing RGB/clear behavior is unchanged. A surface exposing only inherited
  alpha now returns `UnsupportedSurfaceAlpha` instead of leaving composition
  policy to the platform. Hosts must opt into transparent composition.
- Transparent surface frames add one render pass, one draw and three generated
  vertices. FrameBudget includes that draw/vertex cost; FrameReport reports the
  extra render pass. Composition GPU timestamps exclude the final conversion
  pass. Offscreen composed frames keep their original representation and counts.
- Creating a transparent native window remains the host's responsibility.
  Transparency, topmost placement and input passthrough are separate features.
  See the transparent-window integration guide for budgets and platform limits.

## 0.5.0 - 2026-11-25

### Added

- CPU shaped-cluster editor geometry: pre-offset pen positions, UTF-8 cluster
  and glyph ranges, visual order, resolved direction and allocation-free caret/
  selection queries. Explicit ClusterBoundaries policy rejects interior-ligature
  and combining-cluster positions; font/style provenance remains tied to the line.
- Native-depth composition of independently sized base/detail surface layers,
  with explicit intermediate attachment budgets and transactional replacement.
- Per-pass linear quantization, Bayer dither, scanlines, bounded vertex snapping
  and opt-in Native affine UV interpolation; legacy effects remain disabled.
- Existing-color/depth load for later 3D passes, complete offscreen FrameComposer
  rendering and bounded GPU capture with host correlation labels and Engine-owned
  target content IDs. Pending timed-out capture storage remains bounded across
  device replacement; accepted texture edits also expose content IDs.
- Glyph-atlas snapshots for texturing arbitrary consumer-generated 3D surfaces.
- CPU-copy diagnostics and patch-only CPU copying for unique single-level
  texture edits. Mipmapped/aliased edits retain complete candidate preparation.
- A `layered_3d` visual/acceptance example, with optional curved font text.
- Explicit per-operation offscreen color/depth storage budgets and transactional
  replacement APIs for resize and device recovery. Reports include old, new and
  overlap bytes; returned errors retain the previous target. Successful
  replacement requires a redraw. Existing target constructors remain available.

### Migration

New FrameComposer and Mesh3d render errors require exhaustive matches to account
for invalid offscreen destinations and unsupported effect/policy combinations.
Existing constructors and default render settings preserve their behavior.
ShapedGlyph now retains additional pen metadata; glyph-count budgets are unchanged
and line/session allocation diagnostics include the larger entry size. Exact
editor geometry is cluster-aligned; no GDEF ligature carets or native IME are added.
These APIs were introduced after 0.4.2; consumers must select 0.5.0 to use them.

### Fixed during qualification

- The interactive layered example no longer applies the acceptance-only frame
  attempt ceiling during normal interactive use.

- Offscreen composed frames report zero surface presents while retaining their
  submitted draw/pass counts; only actual surface presentation counts as one.
- Nonempty text removed entirely by shaping remains accepted with zero advance.
  Editor geometry represents it as one zero-width source cluster, preserving
  source endpoint carets without inventing drawable glyphs.

### Supported boundaries

- Independent-resolution layers accept Opaque/Mask surfaces. Blended surfaces
  and mathematical edges use the appropriate subsequent native rendering path.
  The native base pass still includes shading; lower color resolution alone is
  not a measured GPU speedup.
- Vertex snapping and affine UVs require Native rasterization. Other effects are
  per pass; fog participation remains per material.
- Capture returns GPU target contents, not compositor scanout. Editor geometry
  supplies shaping-cluster boundaries, not interior ligature or paragraph bidi
  layout. Existing host input, UI and IME ownership is unchanged.

## 0.4.2 - 2026-09-25

Dense 2D mathematical visualization: compact retained primitives, many-label
batches, and measurable preparation costs. These are additive opt-in APIs;
existing 0.4 integrations need no source migration. Applications must select
the new paths and retain their resources to benefit from their smaller geometry
and fewer draw calls. Updating the dependency alone does not convert a streamed
scene or individually submitted labels.

### Added

- Separate composed-frame CPU preparation into geometry generation, numeric
  validation, retained draw preparation, and remaining preflight/bookkeeping.
  The existing total preparation, upload, acquire, and asynchronous hardware
  GPU diagnostics retain their meanings.
- Add an allocation-free `WgpuRenderer::diagnostics` view of the selected
  adapter, physical PCI identity when available, backend, driver, DPI, surface
  format, MSAA, and actual present mode.
- Add retained same-atlas `GlyphBatch2d` snapshots of prepared run placements,
  with individual translations, tints, and clips. Only adjacent equal-clip
  spans merge; transparent painter order is preserved without reshaping text.
- Add an opt-in compact retained screen-primitive path for solid circles,
  independent round-capped lines and axis-aligned rectangles. Analytic boundaries
  replace polygon fans, with per-sample MSAA coverage, explicit CPU/GPU/upload
  budgets, capacity-reusing atomic updates and device recovery. Ordinary scene
  styles and their existing numeric validation remain supported unchanged.
- Add composed and independently scaled offscreen-target draws for these
  batches, plus an explicit compatible `ScreenScene` converter that rejects
  unsupported commands without silently dropping them.
- Bound compact-source and transformed boundary error to 0.25 physical pixels
  at the actual destination scale. Unrepresentable precision is a structured
  error, not a silently deformed shape. Fractional coordinates, HiDPI, clips,
  transparent overlap and independently scaled targets have pixel regressions.

### Performance

- Reuse exact stroke direction, vertex-position, and branch interval proofs
  within a validation call. Caches are bounded and compare complete bitwise
  source keys; shader arithmetic, rejection guarantees, and geometry are
  unchanged. Independent frozen 0.4.1 CPU references check equivalence.
- Use sufficient bounded analytic-primitive and image-target certificates for
  common coordinates. Inconclusive cases retain the original per-instance
  interval checks. Full camera/scale keys, source-precision invalidation and
  fresh proof state after recovery prevent stale success reuse.
- Fuse glyph-placement validation and reuse valid unchanged destinations;
  source UV/tint validation and transactional failure are preserved. Repeated
  identical updates perform no instance upload; clip-only changes update spans.
- Share compact instance generation, command accounting and source-bound scans.
  Capacity-reusing updates retain complete recovery snapshots and report their
  own upload bytes, separately from subsequent frame composition.

### Verification and tooling

- Add `dense_scene_benchmark`: identical 100/500/2000-construction visual inputs,
  24 clips and three labels per construction under streaming, prepared and
  compact paths. Idle, pan, zoom and drag have cold/warm p50/p95/p99, independent
  CPU/GPU scopes, memory/vertices/uploads/draws, exact GPU correlation and recovery.
- Add a reference-adapter acceptance gate: three 120-frame trials per phase,
  each requiring end-to-end p95 <= 16.67 ms, all expected geometry and confirmed
  draws. This is not an application-wide or arbitrary-hardware FPS guarantee.
- Preserve failed release evidence separately from successful bundles, and
  cover exact-SHA, dirty-tree and read-only archive rerun boundaries with
  hermetic shell regressions.
- Qualify every observed dense-workload surface format/MSAA pair with the
  mandatory pixel oracle on the same revision and physical Vulkan adapter,
  including formats observed after device recovery.

## 0.4.1 - 2026-09-17

Profiling-driven CPU, upload and texture-update improvements, plus source and
test organization. Existing 0.4 integrations require no source migration.
Rendering quality, validation, resource budgets, immutable aliases and recovery
contracts are preserved. Offscreen surface culling is explicitly opt-in;
performance depends on the workload and qualified adapter, not a universal FPS
guarantee.

### Performance

- 3D texture region edits regenerate and upload only affected lower-mip
  rectangles. Filtering remains byte-identical to full regeneration, including
  odd dimensions, linear-light RGB and premultiplied-alpha accumulation. Reports
  and upload/staging limits charge the smaller work. Complete CPU recovery
  copies, opacity scans and immutable-alias GPU copies remain; full-image edits
  still process the complete chain.
- Optional `Mesh3dRenderBudget::with_offscreen_surface_culling(true)` omits
  Native surface-only objects proven wholly outside one homogeneous frustum
  plane. All original validation and unculled admission budgets run first;
  uncertain bounds, StrictPortable and wireframe styles retain their submissions.
  Reports distinguish culled objects/triangles from CPU-generated clipping and
  actual submissions. Default behavior is unchanged. Individual omissions can
  split shared instanced runs: this is a measured scene-specific option, not a
  universal speedup or spatial visibility system.

- Native 3D transform validation can prove finite arithmetic for an entire
  immutable mesh using cached source bounds and nonzero-component magnitudes.
  Inconclusive cases use the original per-vertex validation and error attribution.
  StrictPortable topology, mathematical edges, lighting and fog keep their
  independent checks. This is not frustum culling or a relaxed safety mode.
- Adjacent retained Opaque/Mask objects sharing geometry streams, material
  bindings and compatible pipelines use instanced draws without reordering.
  Per-instance transforms, colors, UV mapping and cutoff remain independent.
  Blended and CPU-clipped surfaces keep separate draws. Draw reports count actual
  encoded commands, rather than one assumed draw per object.
- Surface-only 3D frames no longer stage, upload or grow unused per-object
  edge-uniform storage. Existing edge capacity is retained for reuse, and mixed
  surface/edge scenes preserve their dynamic uniform offsets.
- Active fog can use a sufficient whole-mesh arithmetic proof instead of
  recomputing world/depth envelopes for every vertex. Inconclusive proofs retain
  the original combined normal/fog loop and first-error attribution.
- Active directional lighting reuses successful proofs for identical source
  normals within one object validation call. The bounded cache does not retain
  state across transforms, meshes, frames or device recovery; generated clipping
  attributes still use the original per-vertex calculations.
- StrictPortable classification reuses successful source-index calculations
  within one mesh/model/camera invocation using bounded stack storage. It keeps
  original triangle-local provenance, failure order and generated-budget checks.
  A proven all-inside triangle bypasses polygon clipping without reducing its
  plane, positive-W or orientation requirements. Exact orthographic division
  skips redundant arithmetic while retaining the same outward uncertainty.
- 3D frame preparation retains clipping, attribute, object and sorting storage
  across draws. Every draw still validates all sources and exact budgets; a
  rejected draw clears derived records without changing the target or GPU history.
  A smaller sorting budget replaces oversized idle capacity transactionally.
- Camera, instance and edge uniforms use exact byte comparisons against the
  previous GPU contents and upload at most one changed range per buffer. Growth,
  lost staging history and renderer replacement force reinitialization. Unchanged
  draws still clear, encode, submit and produce GPU timing samples; generated clip
  streams remain uploaded each draw. Upload reports count actual queue writes.
- Frame CPU memory reports include retained generated/sorting capacity, even
  when idle. Preparation peak is an explicit conservative old/new allocation
  overlap bound, not process RSS or allocator-internal telemetry.
- Retained 3D scenes maintain exact deduplicated resource byte/count totals and
  visible-object counts at accepted mutation boundaries. Statistics and visible
  counts are constant-time; insertion and rebind budget checks no longer rescan
  the resource table. Shared aliases, final/overlap limits and failed-update
  rollback are unchanged. Recovery reconstructs the counters from live objects.

### Development tooling

- Unified modules with children under `mod.rs` and external tests under their
  owning module's `tests/`, named by contract. Removed path overrides and
  historical dev/reviewer filenames. Added a CI/release layout check, explicit
  production imports and shared test-only raw GPU readback transport; independent
  pixel expectations and frozen mathematical references remain separate.
- The retained-3D release fixture requires the exact instanced draw count (99,
  previously 146), while preserving all object, triangle, edge and composition
  counts. Negative regressions reject missing work and the old unbatched count.
- Split the renderer facade into initialization, ordinary scenes, dynamic meshes,
  particles, scalar fields, targets, pipelines, outcomes and numerical-validation
  modules. Frame composition/presentation, scene styles and large test fixtures
  now have separate modules. Public imports, feature boundaries, shader formulas
  and the mandatory GPU-test entry point are preserved.
- Added active `lit`, `lit_smooth`, `fog` and `lit_fog` workloads to the 3D diagnostics matrix,
  with dense and small-mesh cases under both surface policies. Fixture provenance
  is distinct from library provenance for controlled before/after comparisons.
- Split the retained 3D implementation by resource allocation, recovery, frame
  preparation, encoding, numerical proofs and regression fixtures. Public import
  paths and behavior are unchanged.

## 0.4.0 - 2026-09-12

Dynamic 3D visual state, explicit alpha materials, lighting, texture lifecycle
and reusable text preparation. This is the complete delta from 0.3.0, including
the consumer-reported standalone restoration correction. Intensive optimization
is planned for 0.4.1; measurement tooling is not a universal performance promise.

### Fixed

- Fixed standalone `restore_mesh3d` reconstructing an opaque material instead
  of preserving the source material. Transparent texels and alpha tint now
  restore without rejection; signed UV scale/offset, Repeat, filtering and
  the original opaque/alpha-capable rebinding policy survive along with all
  committed mip bytes/options and reserved attribute-buffer capacity.
  Whole-scene deduplicated restoration retains its existing contract.
- Added material restoration pixel regressions on a second logical device and
  public gallery acceptance through actual standalone restoration/rebinding.

### Added

- Added transactional `Scene3d::set_background` for normalized straight RGBA,
  including alpha below one. It preserves object IDs, resource residency,
  capacities, materials and environment without a geometry update or upload.
- Added `Scene3d::set_texture_material(id, Some(&material))` and `None` removal,
  preserving shared topology/attribute buffers and all other object state.
  Final resource/storage limits and unique old-plus-incoming peak reports use
  the existing scene rebind contract; rejected changes preserve visual state.
- Added `RetainedMesh3d::without_material` for an upload-free immutable plain
  handle. Old aliases keep their material; UVs remain available for rebinding.
- `fonts` feature exposes CPU font loading, shaping and rasterization without
  wgpu dependencies. `text` continues to include fonts and GPU atlas integration.
- `TextShapingSession` retains a parsed face, one property-matched shaping plan
  and reusable transactional scratch for changing lines, without a global cache.
- `TextAtlas2d::prepare_from_shaped` and `update_from_shaped` consume validated
  CPU layout by reference without shaping again. Font/style provenance, failure
  preservation and compatible zero-work updates are explicit.
- `SurfaceRasterization3d::Native` opts filled surfaces into native hardware
  clipping/rasterization while preserving finite shader-arithmetic checks.
  `StrictPortable` remains the default; mathematical-edge validation is separate.
- Exact combined retained/generated triangle limits through
  `Mesh3dRenderBudget::with_max_surface_triangles`, with authoritative preflight
  submission and generated-object counts consumed directly by rendering.
- Object-attributed surface failures include original triangle index and a
  detailed arithmetic/clipping/orientation reason. Non-triangle vertex failures
  preserve their vertex index and reason.
- CPU-only `text_shaping_benchmark` and prepared-line checks in the real-font
  example's acceptance mode; expanded CPU/GPU surface-policy and budget tests.
- Scene-owned `update_scene3d_mesh` with explicit capacity and transient-overlap
  budgets. Unique fitting GPU bundles are reused; shared snapshots, capacity
  growth and UV/color-layout changes cause whole-bundle replacement. Other objects
  retain their old geometry, and recovery preserves reserved capacities.
- `DynamicMesh3dUpdateReport` exposes live/reserved bytes, actual uploads,
  buffer allocations, alias detachment and reusable CPU scratch. Renderer
  scratch can be queried and explicitly cleared independently of scene data.
- `mesh3d_scene_benchmark` compares repeated/outside/host-hidden geometry and
  immutable/dynamic single-object updates with confirmed presents and separated
  CPU/acquire metrics. It is a diagnostic fixture, not a universal FPS gate.
- `Mesh3dAttributes` and `Mesh3d::with_attributes` accept normalized linear RGBA
  vertex colors alongside optional UVs. Colors interpolate through both retained
  and CPU-clipped surfaces and multiply surface/texture tints. Missing colors
  preserve the colorless path; Opaque ignores stored alpha, while Mask and Blend
  use the combined vertex/texture/material/surface alpha.
  Color storage participates in upload/clipping budgets, dynamic capacity reuse,
  immutable-alias isolation and exact recovery.
- `SurfaceStyle3d::mask` and `blend`, alongside the unchanged `opaque` constructor.
  Mask discards fragments below its alpha cutoff and writes surviving depth;
  Blend tests depth without writing it and sorts objects back-to-front using
  camera-forward distance, with stable insertion ties. Intersecting transparent
  surfaces and triangle sorting within a mesh are not solved.
- `SurfaceSidedness3d` selects two-sided rendering (default) or projected-CCW
  front faces only. Display-edge presentation remains independent; Blend
  surfaces do not occlude mathematical edges.
- Explicit alpha-capable texture/material creation and normalized transparent
  scene backgrounds. Offscreen color remains premultiplied for composition;
  legacy opaque constructors keep their validation. Recovery preserves alpha.
- Bounded, allocation-fallible Blend draw-order staging, reported separately
  from retained scene memory; it does not reorder scene objects or their IDs.
- `materials_3d` gallery for manual inspection and bounded confirmed-present
  acceptance, with material/sidedness controls and device recovery.
- Optional host-supplied model normals and explicit `SurfaceLighting3d::Lambert`.
  The default `Unlit` path keeps the original color product. `Lighting3d` holds
  bounded ambient illumination and one optional directional source; no normals,
  simulation lights, shadows or physical materials are generated by Engine.
  Two-sided lighting flips back-facing normals. Nonuniform scale uses inverse
  transpose direction transport; interpolated normals normalize in the fragment.
- Opt-in `Fog3d` using camera-forward world distance for either projection.
  Fog changes RGB after lighting without changing alpha, depth, edge colors or
  submission counts; zero density disables it. Each material can opt out,
  independently of whether it uses lighting.
- Normal attributes join the retained/clipped, dynamic whole-bundle reuse,
  byte-budget and device-recovery contracts. Missing or unusable active Lambert
  normals produce structured errors rather than silently becoming Unlit.
- `lighting_3d` inspection gallery with lighting/fog controls, nonuniform scale,
  alpha materials, projection switching and bounded recovery acceptance.
- Opt-in `Texture3dOptions` complete mip chains, generated in linear light with
  alpha-aware filtering, including non-power-of-two and one-pixel dimensions.
  Full-chain storage participates in preflight, scene budgets and exact recovery.
  Ordinary mip averaging does not preserve alpha-test coverage or add anisotropy.
- `crop_texture3d_tile` creates an independent tile before generating its mip
  chain. Neighbouring packed-atlas entries cannot enter that chain. Mipmapped
  packed-atlas `region_coordinates` is rejected; use isolated tiles instead.
- `TextureUvTransform3d` applies continuous scale then offset, with explicit
  clamp/repeat sampling. Negative coordinates/scales are supported; bounded
  validation rejects unsupported derived arithmetic. Hardware repeat preserves
  implicit texture derivatives at seams in retained and CPU-clipped paths.
- `update_texture3d_region` and scene-owned `update_scene3d_texture_region` stage
  validated CPU recovery pixels before writes. Unique textures reuse allocation;
  immutable aliases detach through GPU copies and retain their old contents.
  Mip zero uploads only the dirty rectangle; lower levels are regenerated and
  uploaded in full with explicit upload/copy/staging/peak-memory budgets.
- Optional bounded GPU render-pass timestamps for retained 3D and
  `FrameComposer`, with correlation IDs, explicit unavailable status, nonblocking
  fixed-capacity collection, loss counters and measurement-overhead accounting.
  Timing is disabled by default and does not replace CPU/acquire diagnostics.
- Expanded 3D diagnostic fixtures: distinct/shared resources, both surface
  policies, frustum crossings, explicit growth, mipmapped/repeating and updated
  textures, Opaque/Mask/Blend materials and changing pre-shaped labels. A separate
  exact-source snapshot matrix records every trial rather than declaring a
  platform-independent frame-rate guarantee.

### Migration notes from 0.3.0

- `Scene3dError::Texture` exposes material-rebinding failures; exhaustive enum
  matches must account for it. `set_background` explicitly permits normalized
  alpha, while the legacy scene constructors still require an opaque clear.
- `ShapedLine` now retains its UTF-8 and shared font/style provenance. Its
  `allocation_bytes` includes the owned string, but not shared font storage.
  One-shot shaping therefore has one additional allocation; use a warmed
  `TextShapingSession` when repeatedly replacing line content.
- CPU clipped/discarded source counts in `Mesh3dPreflightReport` now return
  `Option<usize>`: `Some` for strict classification and `None` for Native.
  Hardware visibility must not be inferred from submitted triangle counts.
- Exhaustive matches on `Mesh3dObjectError`/`Mesh3dRenderError` need the new
  source-context and total-budget variants. Use diagnostic accessors when an
  exhaustive category match is unnecessary.
- `Mesh3dError` adds source-indexed invalid vertex colors and color-count
  mismatch errors. Existing mesh constructors still construct colorless data.
- Normal attribute/count errors and active-lighting validation extend the
  diagnostic enums. Existing meshes and material constructors remain Unlit
  with fog disabled; no normal allocation is required for the old path.

### Known limitations

- Blend sorts objects, not intersecting surfaces or triangles within a mesh.
- Point lights, shadows, PBR, hatching, projected 3D anchors and picking are
  not included. Lighting/fog remain opt-in; the old path remains Unlit.
- Mipmap generation does not preserve alpha-test coverage or add anisotropy.
  A region edit regenerates/uploads all lower mip levels within explicit budgets.
- Intel UHD (CML GT2) / Mesa 26.1.6 Vulkan qualification did not complete the
  material readback fixture; unchanged dev.4 reproduces the wait. It is not
  qualified by NVIDIA or software-Vulkan evidence; no root cause is asserted.

## 0.3.0 - 2026-09-11

Retained text and scene editing, real-font rendering, and bounded composition
optimizations for Linux integrations. This section describes the complete
user-visible delta from 0.2.0; migration notes follow the additions.

### Added

- Optional `text` feature for trusted TTF/OTF outline assets: `FontFace` loads
  owned bytes without copying their backing allocation, rustybuzz shapes one
  directional line, and ab_glyph rasterizes grayscale antialiased coverage.
  Logical EM sizes, baselines, advances, kerning, ligatures and glyph offsets
  are explicit; unsupported text, missing glyphs and work limits return errors.
- `TextAtlas2d` and `TextRun2d` reuse the retained glyph rendering path. Each
  atlas fixes font, size and DPI; glyphs never move or evict existing runs.
  Unchanged UTF-8 updates skip shaping/upload, changed text reuses instance
  capacity, and warm cache glyphs are not rasterized again. Failure preserves
  old runs but may retain new bounded cache entries. Recovery is explicit.
- Real-font `text_ui_updates` example with licensed DejaVu Sans, Cyrillic,
  16/24/48 px sizes, baseline placement, tinted/clipped copies, and `--font PATH`.
  Run it with `--features text`; default `wgpu` remains independent of shaping.
- Three-page type lab adds Sans/Serif/Mono/Inter/Math comparisons, exact
  supplementary mathematical Unicode, Japanese Han/Kana, combining marks and
  an explicit Arabic RTL run. Japanese uses a renamed, licensed, reproducible
  89 KiB example-only subset. Font selection remains explicit per row.
  Wheel scrolling, `--page` and `1`/`2`/`3` navigation are example-owned.
  Bounded acceptance requires real presents on every page; GPU glyph readback
  covers 48 position/tint/filter cells across DPI and sample configurations.
- Strict GPU scissor coverage checks all four pixel boundaries with native and
  fractional DPI, both single-sample and production MSAA rendering. Placement
  failures report logical/physical coordinates, format and sample count.
- Borrowed-slice `update_glyph_run` and `update_image_batch`: unchanged data
  skips upload; same-capacity edits retain CPU conversion arrays and GPU instance
  buffers; growth is bounded and synchronous errors preserve the old drawable.
- `GlyphRunUploadReport` and expanded `ImageBatchUploadReport` distinguish live
  count, CPU/GPU capacity, actual upload, replacement, and old/new overlap.
- `ImageBatchPlacement`, `draw_glyph_run_placed` and `draw_image_batch_placed`
  apply logical translation and multiplicative normalized linear tint without
  rebuilding a shared run. Clip and viewport remain stationary.
- `FrameCacheBudget` and cache statistics for reusable composition scratch and
  camera/image/target bindings; unchanged uniforms skip writes. Cache clearing,
  abort cleanup, and renderer-generation reset are explicit.
- Bounded six-plane filled-triangle clipping for retained 3D, sharing the same
  authoritative preflight with `validate_scene3d_for_target`; generated work is
  reported and limited by `Mesh3dRenderBudget`.
- Object-local preflight failures carry a stable `Object3dId` and original
  category. Camera, target and aggregate capacity errors remain scene-level.
- Constant-time live-object lookup; `Scene3d::instance`, `remove`, `set_mesh`,
  explicit `Scene3dBudget`, and deduplicated source/buffer accounting. Removal
  preserves survivor IDs and insertion order; freed slots do not revive old IDs.
- Budgeted immutable mesh creation/replacement with nominal staging and old/new
  overlap reports. Replacing one handle does not mutate its existing clones.
- Optional per-vertex `TextureCoordinate2d` data on `Mesh3d::textured`, shared
  immutable `Texture3d` resources and `TextureMaterial3d` for unlit opaque
  surfaces. Materials provide nearest/linear mip-zero sampling and linear tint;
  the existing untextured and edge-only paths remain available.
- Textured surfaces carry UVs through six-plane clipping, retain sRGB RGBA8
  pixels for recovery and expose separate mesh/texture accounting. Material
  variants share topology buffers; scene recovery deduplicates shared textures.
- `StrokeMarkerAnchor2d::TipAtEndpoint` for exact scientific vectors. The
  existing outward `BaseAtEndpoint` remains the default. Exact-tip markers
  currently require undashed two-point paths and use a butt-ended shaft.
- Public text/UI update/recovery fixture and paired frame-cache benchmark.
  Regression coverage includes clipped and tinted shared glyphs, fractional
  DPI, allocation reuse, short exact-tip arrows, and 3D frustum boundaries.

### Changed and migration from 0.2

- The software-Vulkan CI job uses explicit Ubuntu 26.04 and packaged lavapipe
  with Mesa 25.3 or newer, with driver-package versions in its evidence. Mesa
  25.2.8 llvmpipe was reproduced leaking MSAA coverage beyond scissor bounds;
  upstream fixed the scissor planes in 25.3. Tests and pixel tolerances remain
  strict. This is a software-driver CI requirement, not a new minimum Ubuntu
  version for Engine applications or certification of other drivers.
- `ImageBatchBudget` and `GlyphRunBudget` now include retained GPU-instance
  conversion staging in their CPU byte limits. Increase hand-computed 0.2
  limits to cover it; count limits alone do not override byte limits.
- `replace_image_batch` delegates to the capacity-aware update route: a
  successful replacement no longer necessarily creates a new instance buffer.
- `Scene3d` has finite default object/source/buffer limits; use `with_budget`
  for an explicitly sized workload. Mixing renderer generations is rejected
  when inserting or rebinding meshes, not only at render time.
- Match context-bearing 3D preflight errors instead of assuming every geometry
  rejection is a bare scene-level category. Numerically ambiguous clipping
  still fails closed; supported clipping does not relax precision validation.
- Monotonically ordered Scene insertion appends directly, with the existing
  ordering fallback for out-of-order input. Paired warmed tests preserve exact
  command order, statistics, budgets and zero allocation counts.
- Tessellated geometry validation reuses exact per-call position proofs and
  removes a redundant projection pass; image/glyph composition no longer
  repeats its completed per-sprite preflight. Conservative arithmetic and
  rejection behavior are retained through differential tests.
- Frame-cache peak accounting includes scratch retained after late transform
  rejection and conservative old/new Vec growth headroom before idle eviction.
- Repeated streaming scenes within one frame reuse a bounded exact tessellation
  proof and the same uploaded vertex ranges, preserving draw ordering and
  per-item clips. Proofs cannot outlive their immutable scene borrows. Frame
  vertex counts still count draw references; upload counters report the smaller
  actual payload, while construction budgets remain conservative.
- Retained glyph/sprite batches cache their last exact geometry transform proof.
  Per-draw recoloring and UV/tint-only instance updates do not rerun per-glyph
  validation. Changed destinations/count invalidate the proof, changed
  placement/target transforms are checked again, and device restoration starts
  with an empty proof. This adds no heap allocation.
- Warmed composition avoids transient provenance-reference clones and repeated
  scratch-capacity scans without changing cache budgets or memory accounting.
- Identical camera/image/target bindings can share one uniform buffer and bind
  group within a composed frame on persistent-slot misses. A fixed eight-entry
  memo compares exact resource, sampling and uniform keys; aliases never become
  independent mutable retained slots. `shared_bind_groups()` separates these
  reuses from ordinary retained-slot hits, with physical creation/upload counts.
- The frame encoder skips redundant full-buffer vertex bindings and scissor
  setters within a render pass, preserving all draws, clipping and painter order.
- Frame-cache diagnostics support case/count/cache filters and repeated,
  independently reported trials with alternating case order and unchanged
  workload sizes. CPU time outside the renderer report is reported separately.
- Changed retained uniforms can be packed into one bounded upload, then copied
  to their existing independent buffers before drawing. Default cache staging
  is capped at 256 KiB; custom `FrameCacheBudget::new` stays disabled unless
  configured with `with_upload_staging_bytes`. Small/oversized batches and
  optional scratch-allocation failures fall back to the direct-write path.
- Frame-cache statistics expose uniform queue-write calls, internal copy counts
  and bytes, transfer-buffer creations and current/peak transfer-buffer bytes.
  CPU staging capacity remains part of the CPU cache budget. Host uploads are
  counted once; additional GPU copy traffic is explicitly separate.
- Frame-cache benchmark `--upload-staging 0` disables only packed uploads for
  same-workload comparisons while retaining scene/binding caches.
- Shared world-anchor projections are computed once per consecutive fan in
  2D validation. Interval analysis counts terms in one pass and precomputes
  exact rounding coefficients; frozen-reference tests compare output bits,
  overflow/subnormal rejection, and the general fallback formula.

### Scope and measurement

Mesh replacement is immutable, not in-place topology streaming. Cache metrics
exclude opaque driver allocations; no whole-frame zero-allocation or universal
FPS claim follows from library staging reuse. Performance comparisons require
the same workload, adapter, format and presentation mode. Release qualification
requires the complete Linux gate on the exact clean source commit; focused
tests, development benchmarks or a version heading alone are not release evidence.

## 0.2.0 - 2026-09-02

Second official Linux release. This release turns the Sim;X integration
foundation developed after 0.1.0 into supported, bounded APIs for complete
composed frames, fixed-screen UI, retained images, and host-shaped text.

### Breaking changes and migration from 0.1

- `WgpuRenderer::resize` now returns
  `Result<(), RendererConfigurationError>` so active-device surface limits are
  checked before configuration. Propagate the result with `?`, handle the
  structured error, or use an explicit `expect` where the host has already
  bounded window dimensions.
- `ParticleRenderBudget::new(visible, gpu, upload)` now takes an explicit
  combined CPU-retention ceiling as its second argument:
  `ParticleRenderBudget::new(visible, retained, gpu, upload)`. Size `retained`
  for both the exact recovery snapshot and the worst visibility-staging
  allocation; `ParticleRenderBudget::INSTANCE_BYTES` is available for deriving
  the byte count from instance capacities.
- `WgpuRenderer::render_layered_visualization` now returns
  `LayeredVisualizationReport` instead of `RenderReport`. Existing
  `status()`/`metrics()` call sites remain source-compatible unless they name or
  store the concrete result type; update those annotations and use the new
  `render_pass_count()`/`draw_call_count()` accessors when encoded-work evidence
  is required.
- Existing public error enums gained structured capacity,
  portability, recovery, and transform variants, including
  the core-only `LogicalViewportError`, `Mesh3dError`, and `SceneError`, plus
  `RendererConfigurationError`, `RendererInitError`, `PreparedSceneError`,
  `RendererFrameError`, `DynamicMeshError`, `ParticleFieldError`,
  `Mesh3dResourceError`, `Mesh3dRenderError`, `Scene3dError`, and
  `ScalarFieldTextureError` with `wgpu` enabled.
  Downstream exhaustive matches must add the new arms (or a deliberate
  fallback arm) when moving from 0.1.
- Hardware clipping of partially visible caller-provided triangles is no
  longer accepted implicitly. Retained 3D surfaces return
  `UnportableSurfaceTopology`, and `DynamicMesh2d` frames return
  `InvalidGeometryTransform`; keep triangles inside the full target clip
  volume, split them at a host-controlled clipping boundary, or use edge-only
  3D geometry when only a crossing construction line is required. Positioned
  item viewport/scissor clipping remains supported.

### Added

- Explicit `SceneBudget` limits for commands, points, retained payload,
  committed command/polyline allocation, conservative tessellation/upload, and
  draw batches. `SceneStatistics` reports logical construction/estimate usage,
  `Scene::allocation_bytes` reports committed allocation, and
  `TessellationStats` reports actual rendering work. Budgeted command-vector
  growth is transactional and cannot commit above its allocation cap;
  documentation specifies bounded replacement headroom while old and staging
  allocations coexist.
- Atomic `Scene::try_extend_to_layers` for high-volume mixed-layer construction
  with one `O(N log N)` ordering pass, plus validated `DrawCommand` builders.
- `ScreenScene` and `PreparedScreenScene` for fixed top-left logical-pixel
  geometry that cannot accidentally receive a world camera.
- Positioned `LogicalViewportRegion` rendering for ordinary scenes and an
  explicit ordinary-scene-to-`RenderTarget2d` path with independent
  `PhysicalPerLogical` scale and `RenderTargetLoad` behavior.
- `FrameComposer`, `FrameBudget`, per-item ordering/viewports/clips, and
  `FrameReport` for one bounded surface frame containing streaming or prepared
  world/screen scenes, dynamic meshes, particles, scalar fields, and composable
  2D or retained-3D color targets.
- Frame diagnostics for total, streaming, and reused vertices, streaming and
  total upload bytes, referenced nominal texel-storage bytes, passes, commands, and draw
  calls.
- Actual encoder, render-pass, queue-submission, and surface-present counts on
  `FrameReport`, including zeroes for skipped surface frames.
- `Mesh3dRenderReport` now exposes actual retained-scene render-pass and draw-
  call counts, allowing compound offscreen-plus-surface workloads to report
  complete encoded GPU work.
- `LayeredVisualizationReport` with actual encoded pass/draw counts for the
  fused scalar-field, particle-overlay, and surface-composition path.
- Bounded retained `Image2d` resources, partial region upload, atlas source
  rectangles, nearest/linear sampling, logical sprite batches, world-space
  image quads, exact pixels for recovery, and image composition in
  `FrameComposer`.
- Low-level host-shaped text through `GlyphAtlas2d`, opaque `GlyphId` metadata,
  bounded `GlyphRun2d` instancing, deterministic logical bounds, structured
  missing-glyph outcomes, incremental uploads, and exact atlas/run recovery.
- `DynamicMeshBudget` and `create_dynamic_mesh_with_budget` for bounded raw
  filled triangles in the common frame ordering path.
- Particle budgets now cap the combined retained recovery snapshot and
  visibility-staging CPU allocation in addition to visible instances, GPU
  bytes, per-frame uploads, and visibility checks.
- Reusable `StrokeStyle2d` with explicit logical-pixel or world-unit widths,
  butt/square/round caps, bevel/round/bounded-miter joins, allocation-free dash
  patterns with phase and expansion limits, and logical-pixel arrow markers.
- Styled line/polyline entry points on `Scene`, `ScreenScene`, and
  `DrawCommand`, while legacy methods preserve their existing presentation.
- Primitive-grouped requested/accepted/rejected `SceneStatistics` and
  rendered/dropped `TessellationStats`, plus source-grouped frame counts and
  referenced CPU/GPU retained-memory diagnostics.
- A core-only adversarial scene-construction benchmark.
- A release-mode `rendering_benchmark_suite` and matrix runner covering the
  named static-10k, 90/10 prepared/streaming, four-viewport, image-atlas,
  scientific-text, bounded particle/scalar, retained-3D, mixed-layer, budget-
  rejection, HiDPI-resize, and retained-resource recovery fixtures.
- Repository-only nested-KWin HiDPI gate scripts, which fail closed
  when the required compositor or output-control tooling is unavailable.
- The named performance matrix now owns a fixed single-output virtual-KWin
  session, preventing desktop interaction, occlusion, and monitor churn from
  changing or closing release workloads.
- Surface benchmark scenes use monotonic layers for linear fixture setup;
  adversarial interleaved-layer construction remains isolated in the dedicated
  core-only construction benchmark.
- `Scene` caches its owned polyline-payload allocation total, removing an
  accidental full-scene scan from every ordinary command insertion and storage
  preflight. Its custom `Clone` recomputes capacity-derived payload and retained
  byte accounting for the cloned vectors instead of copying stale capacities.
- Prepared scenes and dynamic meshes retain a bounded eight-entry validation
  cache keyed by the exact camera/viewport uniform. Immutable geometry is no
  longer re-proved vertex-by-vertex every frame; successful dynamic updates
  invalidate the cache before the next draw.
- Numerically ambiguous almost-collinear stroke turns are rejected at scene
  insertion. Streaming `ScreenScene` frames retain the same generated-source
  and per-triangle portability proof as the direct renderer path.
- The `ui_90_10` surface workload streams 1,000 square-cornered UI rectangles;
  the 9,000-command retained portion keeps rounded geometry. This bounds the
  intended changing-UI workload without weakening runtime validation.
- A retained scientific glyph-atlas probe in `ui_demo`, reused above all four
  world-camera workloads without steady-state atlas or instance upload.

### Changed

- Image texture uploads and image-batch replacement now return distinct
  reports, so hosts can distinguish texture replacement from instance-buffer
  replacement without false cache invalidation.
- Glyph atlases reject overlapping rectangles for distinct identities during
  both initial construction and incremental upload, so existing retained runs
  cannot silently sample texels overwritten by a later glyph.
- Glyph-run recovery verifies every retained glyph-to-rectangle mapping, not
  only the ancestor image identity, so divergent restored atlas branches
  cannot silently remap an existing run.
- Particle-only and fused layered frames now include camera validation and
  visibility selection in the common pre-upload preparation metric. Like
  ordinary and composed scenes, skipped surface frames retain that completed
  CPU work while reporting no queue upload or encode/submit/present stage.
- Screen-space polylines validate coordinates, every segment and turn, stroke
  arithmetic, and bounded dash expansion before allocating their converted
  point buffer or applying work budgets, preserving the same deterministic
  validation-error precedence as ordinary `Scene` polylines.
- 3D camera/target and target-texel scale matching now use symmetric relative
  `f64` tolerance, including portrait ratios below one, so extreme narrow
  targets cannot accept materially anisotropic logical viewports.
- `FrameComposer::present` performs a zero-allocation viewport/camera/uniform
  preflight before caller-count-sized ready-item scratch reservation. Streaming
  scenes validate their camera before device estimates and tessellation, and a
  late geometry-transform rejection rolls back appended transient vertices.
- Initial construction and device recovery share one submitted particle-unit
  buffer helper, so a recovered queue cannot retain a deferred static upload
  while subsequent surface frames are skipped.

- Ordinary tessellation now uses fallible CPU reservations and rechecks actual
  vertex, upload-byte, and batch work against the originating scene budget
  before GPU submission.
- `TessellationStats` now reports actual vertex count, upload bytes, and draw
  batches in addition to command outcomes and primitive categories.
- Dash phase remains continuous through polyline vertices; a visible dash that
  crosses a bend receives one configured join and no artificial internal caps.
- Open strokes now use one non-overlapping joined topology. Inner segment
  corners meet at a bounded intersection, only the projected outer bevel/round
  fan survives, and over-limit logical miters produce a real bevel wedge.
- Arrow markers use the path endpoint as a shared butt boundary and extend
  outward from it. The body never reverses or overlaps a marker, even when two
  markers are longer than a short path or the terminal dash run is absent.
- Exact and numerically indistinguishable 180-degree polyline retraces, plus
  repeated adjacent points, are rejected during scene validation instead of
  producing pinched or multiply blended stroke quads.
- Frame retained-memory diagnostics count each referenced CPU allocation, GPU
  buffer allocation, and nominal texture payload once even when the same
  resource is drawn multiple times.
- Target and heatmap composition uniforms now carry an explicit logical
  destination, allowing offscreen resources to scale into bounded frame
  viewports without abusing scissor clipping.
- Dynamic-mesh creation, replacement, and restoration now reserve CPU recovery
  storage fallibly; full replacement commits retained state only after all
  validation, reservation, and replacement-buffer creation succeeds.
- Streaming composition reuses its transient vertex allocation, tessellates
  directly into the upload buffer without an intermediate full-payload copy,
  and caches the immutable circle/corner unit samples used by primitive
  tessellation. The retained/streaming 90/10 release split therefore measures
  host scene work and GPU upload rather than repeated trigonometry and
  allocator churn; as noted above, its streamed rectangles now use square
  corners.
- Cached circle and quarter-circle samples use exact cardinal endpoints, so
  large finite circles close without a residual retrace and maximum-radius
  rounded rectangles meet straight edges without a scale-amplified tangent
  kink.
- Circle vertices retain the center and local radius offset separately through
  camera-relative WGSL arithmetic. Fill, stroke, shadow/spread, and radial
  gradients therefore remain drawable when a small radius lies below a large
  finite center's source `f32` ULP. Tessellated vertices are now 80 bytes, and
  scene estimates, upload budgets, recovery memory, and diagnostics reflect
  that exact payload.
- Rounded-corner arcs and world-unit stroke bodies, joins, and caps use the
  same anchor-plus-local-offset representation. Positive normal `f32`
  radii/ranges remain nonzero; closed-stroke deduplication no longer erases
  geometry merely because its squared length is below `f32::EPSILON`.
- GPU-transform validation now applies one conservative portability envelope
  to tessellated 2D, dynamic triangles, particles, and retained 3D. Nonzero
  subnormal geometric sources, coordinate/transform values outside `2^120`,
  and arithmetic that cannot be bounded inside WGSL's specified accuracy
  domains are rejected uniformly. Normalized color channels remain outside
  this transform envelope.
- Display and render-target pixel scales are bounded so all non-empty `u32`
  target dimensions, half-viewport translations, and reciprocal clip
  coefficients remain normal finite `f32` values.
- Dot-product envelopes use directed-rounding error bounds rather than assuming
  Rust's round-to-nearest result. Retained 3D vertices whose conservative
  clip-plane classification is ambiguous are rejected before GPU submission.
- Hidden 3D dash arithmetic is validated against the complete clipped viewport
  diagonal. A fixed CPU dot-product fold can no longer hide dash-phase overflow
  available to another legal GPU association.
- Retained 3D display-edge validation propagates transform association ranges
  through perspective division and rejects edges whose screen length crosses
  the shader's extrusion threshold or whose direction can reverse. A legal GPU
  association can no longer collapse a line that another backend renders.
  Frustum-side checks follow the shader's common homogeneous scaling and reject
  negative plane distances that can flush to the inclusive `-0` boundary or
  change side when scaled clip components are rounded separately. Homogeneous
  reciprocals are restricted to the WGSL division-accuracy domain.
- Camera/geometry validation preserves base/offset correlation between
  commands and rejects both pre-transform relative-coordinate overflow and
  final screen-to-clip overflow, including particle-radius extrusion and
  retained image/glyph sprite bounds.
- Camera-row validation now bounds every WGSL dot-product term and every
  permitted accumulation order. Extreme finite world/depth cancellation can
  no longer hide an overflowing `f32` product and reach the GPU as `Inf`/`NaN`.
- Dot-product validation now carries a conservative rounding/FMA output range
  into the next shader operation. A finite cancellation can no longer become
  an overflowing 2D screen-to-clip multiplication or an overflowing retained-
  3D camera product after a different legal GPU association.
- The 2D geometry envelope provides a conservative aggregate proof, followed
  where necessary by exact retained-source scans for per-vertex FTZ,
  direction, and stroke-branch hazards. Geometry is accepted only when both
  the aggregate arithmetic and every relevant shader source are portable.
- Base and generated local offsets are projected independently before their
  logical-screen values are added. The matching conservative envelope cannot
  lose small geometry inside a large world anchor or miss a one-ULP extremum.
- Particle projection and CPU culling apply the same association-independent
  camera-row envelope through radius extrusion and screen-to-clip arithmetic.
  A particle is no longer silently culled according to a different CPU fold.
- Retained 3D model and camera dot products now reject every backend-dependent
  overflowing association, even when the CPU's left fold remains finite.
- Retained 3D edge validation mirrors the complete post-projection shader
  arithmetic, including doubled raster width, logical-distance and dash phase,
  NDC extrusion, homogeneous scaling, and the final clip-coordinate addition.
- Retained 3D transform validation checks every visible mesh vertex instead of
  relying on an AABB proof that can miss interior cancellation or
  flush-to-zero cases. Homogeneous clipping, division, projection, and edge
  extrusion propagate conservative ranges through the actual shader order.
- Retained images and glyph sprites now validate viewport, origin, extent, and
  final clip arithmetic against the same portability envelope as ordinary
  scene geometry.
- Prepared scenes reject non-portable command sources before tessellation can
  allocate caller-sized staging, then reject non-portable derived vertices
  before allocating or uploading retained GPU buffers. Streaming and offscreen scenes complete all
  fallible geometry validation before queue mutation.
- Particle conversion, visibility staging, restoration, and retained-3D
  per-frame growth use fallible host reservations. Multi-buffer 3D growth is
  atomic: either both replacement staging/buffer pairs are ready or renderer
  state is unchanged.
- Retained-3D insertion, prepared-scene restoration, scalar-field restoration,
  image/glyph staging, and dynamic-mesh creation now complete deterministic
  validation and fallible host reservation before mutating GPU or retained
  state. Colormap caching uses its fixed 256-entry LUT as the cache key instead
  of cloning an unbounded host stop list during rendering.
- Retained dynamic meshes, particles, 3D mesh vertices, model transforms,
  image sprites, and glyph placements now reject non-portable shader sources
  at create/update/restore boundaries before staging or GPU mutation.
- Composed-frame color-map accounting follows the renderer's one-entry cache
  exactly after stable pass ordering: adjacent equal LUTs share work, while an
  `A, B, A` sequence reports and budgets all three simultaneously referenced
  LUT allocations.
- Logical round joins no longer use WGSL `atan2`, `sin`, or `cos`; a normalized
  fixed fan avoids undefined-accuracy domains at exact right angles. CPU
  validation rejects join/reversal/miter configurations too close to
  topology-changing shader thresholds.
- 3D per-frame buffers are sized from visible objects only. Every visible
  transform is validated before host/GPU staging grows, and host reservations
  are fallible rather than panic-prone.
- Streaming composition returns its reusable transient vertex allocation to
  the renderer on every structured error path, preserving steady-state memory
  behavior after a rejected frame.
- Surface paths now acquire successfully before enqueueing any per-frame GPU
  writes, so repeated timeout/occlusion/outdated skips cannot accumulate native
  upload staging. Standalone retained-resource mutations immediately submit
  their transfers without waiting, bounding the same staging lifetime when no
  surface frame is presented.
- `WgpuRenderer::set_pre_present_notify` owns the host pacing boundary:
  registered callbacks run after queue submission and immediately before
  FIFO/FIFO-relaxed/Mailbox presentation, while Immediate stays uncapped.
- Adapter diagnostics now expose PCI vendor/device IDs, physical PCI bus
  address, surface format, and sample count. Release evidence rejects any
  semantic, performance, or compositor process that selects a different
  physical adapter instance.
- `SceneError::DegenerateGeometry` documentation now matches validation: one
  non-drawable consecutive segment is sufficient to reject a polyline.

### Testing

- Release performance fixtures now require and report a fixed `1280x720`
  physical surface at scale `1.0`, reject zero-sized or drifted surfaces, and
  perform a post-present event-loop finalization check before publishing the
  last trial.
- The DPI reconfiguration p95 now includes the timed renderer resize/surface
  configure operation instead of measuring only the following frame.
- Release scripts now compile and run from a read-only detached worktree of the
  exact evidence SHA with replacement objects disabled and a separate Cargo
  target directory. Evidence is staged and atomically published as one bundle
  only after the complete gate succeeds, so crashes cannot expose partial
  manifests as a passed run.
- A nonblocking process lock serializes release-evidence invalidation and
  publication, and Linux `mv -T` makes the completed directory replacement
  explicit. The bundle now includes a structured performance manifest with
  all nine surface fixture reports and their exact-SHA passed verdicts.
- Surface benchmark and HiDPI renderers register winit's
  `Window::pre_present_notify`; synchronized modes invoke it after submission
  and immediately before present, while Immediate benchmarks remain unpaced.
  Finalization still crosses a compositor-aware redraw boundary before
  accepting the final output/generation snapshot.

- Added exact-limit/one-over budget tests, atomic batch rejection tests,
  conservative-estimate checks against actual tessellation, positioned
  viewport/DPI math coverage, logical-screen coordinate regressions, frame
  budget/order/clip tests, and semantic GPU readback of positioned target
  composition.
- Added image dimension/row-pitch/atlas-boundary tests, glyph metadata/missing
  glyph/measurement tests, second-device image/glyph recovery, and semantic GPU
  readback for screen/world image placement, sRGB alpha tint, atlas isolation,
  and instanced sprite drawing.
- Added complete cap/join combinations, miter fallback, dash phase/continuity,
  clipping, logical/world zoom behavior, finite-width overflow, bounded dash
  expansion, deterministic topology, and real GPU dash/gap readback coverage.
- Extended the mandatory GPU oracle with half-alpha pixel comparisons for all
  36 cap/join/width-mode/turn-direction combinations at the production-selected
  MSAA count, plus a four-pixel body with short start-and-end arrow markers and
  miter-to-bevel probes. It rejects repeated alpha blending, asymmetric CW/CCW
  shader behavior, and any cap protruding through a marker boundary.
- Replaced the synthetic `hidpi_resize` claim with a deterministic
  `dpi_reconfigure` workload and an event-driven `hidpi_transition` fixture.
  The release matrix drives a nested KWin compositor from scale 1.00 to 1.25
  and accepts evidence only for one paired `ScaleFactorChanged -> Resized ->
  successful present` transaction from the exact release revision.
- The named matrix now uses four independent prepared world scenes and four
  independent cameras, reports renderer work separately from surface acquire,
  prints the actual adapter/backend/driver and present mode, validates fixture
  source/count contracts, and pins semantic/performance/HiDPI evidence to one
  physical Vulkan adapter through its PCI bus address. A real surface probe
  also makes the semantic oracle use the production surface format and selected
  MSAA count. The matrix enforces per-fixture renderer-work p95
  thresholds. Immediate requires 60 FPS; Mailbox/FIFO require 95% of the
  positive confirmed current-monitor refresh within a 30-60 Hz release
  reference. Every gated run first submits an unmeasured `Drawn` frame;
  Immediate does not require refresh metadata, while synchronized modes reject
  missing or zero refresh and never substitute another enumerated monitor.
  Every warmup/measured frame must be `Drawn`. Each of the three independent
  120-frame trials must clear the wall-throughput floor; the median is reported
  only for diagnosis, and work percentiles combine all 360 frames. Acquire
  percentiles are diagnostics rather than a scheduler-sensitive one-run
  verdict. Standalone matrix and HiDPI scripts reject dirty worktrees before
  assigning evidence to `HEAD`, retain the starting SHA, and recheck unchanged
  `HEAD` plus clean state before promotion and on completion. Gated workloads
  yield to the event loop between every frame; resize, scale, or output changes
  invalidate generation-bound confirmation and restart timing after a new
  unmeasured `Drawn`. The 120th refresh-metadata confirmation present receives
  its own final follow-up check. HiDPI evidence pins the same physical PCI
  adapter without incorrectly requiring a nested compositor to advertise the
  desktop surface's format; production-format/MSAA equality remains mandatory
  for the semantic oracle and production performance fixtures.
- CI semantic evidence records and asserts the exact GitHub revision instead
  of permitting `vcs_sha=unknown`.
- Added the interactive `stroke_gallery` visual oracle with four pages for all
  v0.2 stroke styles, alpha contracts, markers, dashes, camera motion, and short
  accepted geometry.
- The mandatory performance matrix now exercises the fused bounded
  scalar/particle presentation path with visibility capping and per-frame
  instance upload, plus independently transformed retained 3D surfaces and
  visible/hidden edge passes composed through a color target. The retained-3D
  fixture also validates 4,096 budgeted dynamic triangles per frame.

### Fixed

- Reject world-unit `StrokeStyle2d` widths at the fixed-screen `ScreenScene`
  boundary instead of numerically reinterpreting them as logical pixels.
- Keep `ScreenScene`'s internally Y-flipped ordinary commands private instead
  of exposing untyped `Vec2` values that contradict its top-left/downward-Y
  public coordinate contract.
- Interpret generic `ShapeStyle` gradient coordinates in `ScreenScene`'s
  downward-Y space and convert them exactly once, and reject non-positive
  rectangle sizes so the supplied `min` remains the promised top-left.
- Add `ScreenScene::try_square_rect` and its layer variant so exact square
  corners do not require an invalid zero-valued `LogicalPixels` length.
- Reject every surface triangle that requires hardware frustum clipping, and
  separately reject fully inside triangles whose projected topology can change
  across legal shader association/FMA choices. Fully inside triangles must
  retain one normal signed-area direction; triangles wholly outside one common
  frustum plane remain deterministic raster no-ops.
- Apply the same per-triangle clip and signed-area interval proof to
  `DynamicMesh2d`, preventing a legal shader FMA association from turning one
  host-side collapsed triangle into a large visible primitive.
- Project tessellator local offsets and particle quad radii independently from
  large anchors/viewport origins, and reject ambiguous fill, stroke, or particle
  visibility before GPU submission.

## 0.1.0 - 2026-08-25

First official Linux release of the validated 2D scene, scientific
visualization renderer, and focused retained 3D stereometry path.

### Added

- Validated 2D primitives, styles, gradients, clipping, cameras, pseudo-depth,
  and fallible tweening.
- Streaming scenes, prepared geometry, and capacity-managed dynamic triangles.
- Instanced particle fields with explicit draw, memory, upload, culling, and
  visibility-check budgets.
- Finite scalar fields, incremental `R32Float` texture updates, deterministic
  nearest/manual-linear sampling, and quantized GPU color maps.
- Offscreen render targets, explicit alpha/additive/replace composition,
  bounded trail accumulation, and fused scalar/particle/surface rendering.
- Renderer metrics covering CPU tessellation, uploads, surface acquisition,
  submission, command counts, and dropped-command diagnostics.
- Device and surface recovery with explicit restoration for retained geometry,
  dynamic meshes, particles, scalar textures, targets, trails, and 3D meshes.
- Validated `Vec3`, `Rotation3d`, `Transform3d`, `Projection3d`, and `Camera3d`.
- Retained `Mesh3d` topology, stable `Object3dId` scene handles, independent
  transforms, hardware depth, and logical-pixel visible/dashed hidden edges.
- Interactive 2D, particle, star-remnant, cube/octahedron, and cylinder
  derivation examples with bounded performance diagnostics.
- Concrete Immediate/Mailbox/FIFO presentation diagnostics and a completed-work
  GPU synchronization point for controlled benchmarks.
- Scene provenance in `Object3dId`, preventing a handle from one `Scene3d`
  from mutating an object with the same local number in another scene.
- Bounded device-recovery quarantine configuration and telemetry through
  `WgpuRendererOptions::with_max_quarantined_devices`,
  `quarantined_device_count`, and `remaining_device_recoveries`.
- Fallible, byte-budgeted `ScalarField::filled` allocation with an explicit
  `filled_with_byte_limit` override.
- Explicit `LogicalPixels`, `WorldLength`, and `PhysicalPerLogical` scalar unit
  types for 3D edge, projection-range, and target-scale boundaries.
- Atomic `restore_scene3d` migration that preserves object IDs and instance
  state while recreating each distinct stale mesh once.
- Seeded CPU/WGSL clipping equivalence readback and persistent Vulkan adapter
  evidence artifacts in the local and CI release gates.

### Changed

- The supported v0.1.0 target is explicitly Linux with Vulkan. Windows, macOS,
  and web are not release-gated platforms.
- The minimum supported Rust version is 1.90, matching the complete currently
  resolved renderer dependency graph.
- Public data fields are private behind validated constructors and accessors.
- Pseudo-depth affects projection but never reorders commands within a layer.
- Screen clips and shadow offsets use explicit logical-screen types.
- GPU color maps use a documented 256-entry RGBA8 lookup table.
- `ParticleInstance2d` remains available without the `wgpu` feature so visual
  state generation can be validated and benchmarked CPU-only.
- No-VSync selection resolves to an advertised concrete surface mode and can
  be inspected through `RendererSurfacePresentMode`.
- Render-bound colors must be normalized linear RGBA. Finite overshoot remains
  available for interpolation but must be explicitly clamped before insertion.
- Hidden-line classification is explicitly conservative within two
  implementation depth units; coplanar and sub-resolution separation resolves
  visible.
- CI actions and Rust toolchains are pinned, and CI now verifies doctests,
  warning-free rustdoc, the package boundary, and the package archive.
- 3D wireframe metrics, projection distances, and target scale now use opaque
  unit types instead of interchangeable raw scalars.

### Fixed

- Unified accepted short-line invariants across Scene and tessellation.
- Rejected finite source geometry whose derived arithmetic would overflow.
- Made forward camera and DPI conversions fallible on non-finite output.
- Validated backgrounds and clips at their public mutation boundaries.
- Corrected manual bilinear heatmap Y orientation.
- Corrected double alpha attenuation in target and trail composition.
- Rejected scalar textures, buffers, and retained resources beyond real device
  limits before creating invalid GPU objects.
- Corrected particle metrics for skipped surface frames and recovery.
- Removed Wayland frame-callback throttling from uncapped example paths.
- Removed renderer-internal product/debug scene construction.
- Homogeneously clip 3D display edges against the complete frustum before
  perspective division, instead of rejecting the whole frame when an edge
  crosses the camera or near plane.
- Reject display edges whose distinct indices reference coincident model-space
  vertices instead of accepting a zero-length mathematical edge.
- Preflight retained 3D vertex, index, and edge buffer sizes and draw-count
  representation before fallible host staging allocation.
- Require and assert Vulkan in the strict Linux semantic GPU gate.
- Prevent unbounded accumulation of previous logical GPU devices after repeated
  recovery.
- Keep extreme homogeneous clipping equivalent on Vulkan implementations that
  flush subnormal reciprocals by using a shared normal-range scale.

### Testing

- Added finite and overflow boundary coverage across math, cameras, scenes,
  tweening, scalar fields, particles, resources, and 3D projection.
- Added semantic GPU readback for camera/depth/clip, scalar sampling direction,
  sRGB conversion, half-alpha composition, retained-resource restoration,
  3D depth ordering, coplanar visible edges, and dashed hidden edges.
- Added a 256-case seeded CPU/WGSL homogeneous-clipping equivalence fixture and
  second-logical-device `Scene3d` recovery validation.
- The Linux gate builds and lints all targets with and without default features,
  checks Rust 1.90, generates warning-free rustdoc, requires a GPU semantic
  fixture, records exact adapter/driver evidence, and verifies the offline
  package archive.
