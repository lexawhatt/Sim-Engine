# Sim;Engine

A Rust visualization library for simulation products: validated 2D drawing,
scientific fields and particles, text, and retained 3D stereometry. Applications
provide ready visual state; Engine owns drawing, cameras, composition, GPU
resources and diagnostics. Simulation stepping, physics, domain entities, UI
navigation and window creation belong to the host.

**0.6.1 is a documentation patch with the 0.6.0 rendering API unchanged.**
The supported release target is **Linux/Vulkan**, with **Rust 1.90** or newer. Support for a concrete
adapter/driver requires its semantic fixture to pass; successful software-GPU
CI does not qualify other drivers or platforms.

## Installation

Add the crate to your application:

```toml
[dependencies]
sim-engine = "0.6.1"
```

For local development, adjust the checkout path relative to your app:

```toml
[dependencies]
sim-engine = { path = "../Sim-Engine" }
```

| Configuration | Use |
| --- | --- |
| Default (`wgpu`) | GPU rendering, targets, composition and retained resources |
| `default-features = false` | CPU scenes, cameras, fields, mesh topology and styles |
| `default-features = false, features = ["fonts"]` | CPU font shaping, rasterization and cluster geometry |
| `features = ["text"]` | Font-backed GPU text; includes `fonts` and `wgpu` |

## Quick Start

Run a complete small windowed example from the repository:

```sh
cargo run --example first_frame
```

[first_frame.rs](examples/first_frame.rs) shows window ownership, one scene,
HiDPI resize handling and presentation. Creating visual state itself needs no GPU:

```rust
use sim_engine::{Camera2d, Color, Rect, Scene, ShapeStyle, Vec2};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let camera = Camera2d::new(Vec2::ZERO, 2.0)?;
    let mut scene = Scene::new(Color::rgb8(12, 14, 18))?;

    scene.try_circle(
        Vec2::new(10.0, 20.0),
        8.0,
        ShapeStyle::filled(Color::rgb8(86, 195, 255)),
    )?;
    scene.try_rect(
        Rect::from_center_size(Vec2::ZERO, Vec2::new(120.0, 64.0)),
        8.0,
        ShapeStyle::fill_stroke(
            Color::rgb8(24, 31, 44),
            2.0,
            Color::rgb8(86, 195, 255),
        ),
    )?;

    let _ = camera;
    Ok(())
}
```

The renderer requires a host-created surface even when drawing into offscreen
targets. Follow the [frame model](DOCUMENTATION.md#3-frame-model),
[initialization guide](DOCUMENTATION.md#8-initialize-and-configure-the-renderer)
and [recovery contract](DOCUMENTATION.md#15-recovery) when integrating it into
an existing application.

## Choose A Rendering Path

| Workload | Start with |
| --- | --- |
| Small changing world-space scene | `Scene` |
| Static geometry, moving camera | `PreparedScene` |
| Fixed-screen UI | `ScreenScene` / `PreparedScreenScene` |
| Dense solid circles, independent round lines and rectangles | `ScreenPrimitiveBatch2d` |
| Frequently changing triangles | `DynamicMesh2d` |
| Images and atlas sprites | `Image2d` + `ImageBatch2d` |
| Font-backed labels (`text`) | `TextAtlas2d` + `TextRun2d` |
| Many placements from one atlas | `GlyphBatch2d` |
| Externally shaped glyphs | `GlyphAtlas2d` + `GlyphRun2d` |
| Particle populations / scalar grids | `ParticleField2d` / `ScalarFieldTexture` |
| Mixed ordered views and targets | `FrameComposer` |
| Retained solids and mathematical edges | `Mesh3d` + `Scene3d` |

Retain reusable resources and update them when their content changes. Upgrading
the dependency does not automatically convert streaming scenes into batches.
The [full selector](DOCUMENTATION.md#10-select-a-rendering-path) explains costs,
constraints and advanced paths.

## Documentation

- [Integration handbook](DOCUMENTATION.md) - task-based navigation and examples.
- [Text and fonts](DOCUMENTATION.md#loading-ttfotf-fonts-optional-text-feature),
  [dense 2D](DOCUMENTATION.md#042-dense-2d-rendering),
  [retained 3D](DOCUMENTATION.md#14-retained-3d-stereometry), and
  [transparent windows](DOCUMENTATION.md#transparent-native-windows-06).
- [Architecture](DOCUMENTATION.md#part-ii-engineering-reference),
  [performance](DOCUMENTATION.md#16-performance-guidance), and
  [known boundaries](DOCUMENTATION.md#28-known-boundaries).
- [Changelog and migration notes](CHANGELOG.md).
- API reference: `cargo doc --all-features --no-deps --open`.

## Examples

| Task | Command |
| --- | --- |
| First window | `cargo run --example first_frame` |
| Strokes and clipping | `cargo run --example stroke_gallery` |
| Font-backed text | `cargo run --features text --example text_ui_updates` |
| Editable textured 3D | `cargo run --example editable_textured_3d` |
| Transparent native surface | `cargo run --features text --example transparent_overlay` |

See the [example catalog](DOCUMENTATION.md#17-examples) for galleries and
benchmarks. Examples with windows need a compatible graphical session. Font
loading expects trusted font data; paragraph bidi, automatic fallback, wrapping
and native IME are host concerns.

## Verification

From a repository checkout, documentation checks compile the self-contained
handbook recipes without launching their GPU/font operations. The `scripts/`
tooling is not included in the published crate:

```sh
python3 scripts/check_documentation.py
cargo test --doc --all-features
```

The [complete Linux release gate](DOCUMENTATION.md#29-verification-and-contribution-gate)
additionally checks native rendering, resource recovery, HiDPI, performance and
the package boundary. Documentation checks alone do not qualify a release.
See the [release procedure](DOCUMENTATION.md#30-official-release-procedure).

## License

Licensed under either [MIT](https://github.com/lexawhatt/Sim-Engine/blob/master/LICENSE) or
[Apache-2.0](https://github.com/lexawhatt/Sim-Engine/blob/master/LICENSE-APACHE), at your option.
