# ![Sim;Engine](examples/assets/brand/sim-engine.svg)

**Sim;Engine** is a Rust library for drawing simulations. Give it a scene,
a field of values or a set of 3D meshes. It handles cameras, clipping,
composition and GPU resources. Your application owns the window, input
and simulation clock.

[Quick start](#quick-start) · [Installation](#installation) · [Examples](#examples) · [Handbook](DOCUMENTATION.md) · [Changelog](CHANGELOG.md)

**Linux / Vulkan** · **Rust 1.90+** · **MIT or Apache-2.0**

## Gallery

| [Solar wind](examples/solar_wind.rs) · Fields and particles | [Archipelago](examples/archipelago.rs) · Sprites and textured polygons |
| --- | --- |
| ![Bright particles arc above an orange solar disk](examples/assets/gallery/solar_wind.png) | ![A striped sailboat passes a lighthouse on a pixel-art island](examples/assets/gallery/archipelago.png) |
| **[Crystal lattice](examples/crystal_lattice.rs)** · Lighting and transparency | **[Seismograph](examples/seismograph.rs)** · Live traces and type |
| ![A translucent amber crystal above blue columns](examples/assets/gallery/crystal_lattice.png) | ![Three signals on a calibrated paper grid](examples/assets/gallery/seismograph.png) |

These are frames from the running examples at 1.25 seconds. [Run a scene](#examples)
or [reproduce a frame](DOCUMENTATION.md#reproduce-a-frame).

## Pick a starting point

- To draw an eclipse with two circles, follow [Quick Start](#quick-start).
- For a simulation with its own clock and window, start with [CPU visual state](#cpu-visual-state).
- To let Sim;Logic run your application, first [choose a compatible pair](#using-simlogic).

## Installation

Add [Sim;Engine 0.7.0](https://crates.io/crates/sim-engine/0.7.0) to your application's `Cargo.toml`.

```toml
[dependencies]
sim-engine = "0.7.0"
```

Version 0.7 includes [world sprites and convex textured polygons](DOCUMENTATION.md#world-sprites-and-convex-textured-polygons).
To work from a local checkout, use a path relative to your application.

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

### Using Sim;Logic

Add a direct Engine dependency only when your code imports `sim_engine`.
If both libraries exchange a type such as `Color`, they must use the same
Engine package version **and source**.

| Application | Sim;Logic | Direct Sim;Engine dependency |
| --- | --- | --- |
| Standalone rendering, published example | None | `sim-engine = "=0.7.0"` |
| Published pair | `sim-logic = "=0.3.0"` | `sim-engine = "=0.6.0"` |

Run `cargo tree -i sim-engine` in the application and check that it lists one
Engine package. The published Logic 0.3.0 requires Engine 0.6.0. Local Logic
0.4.0-dev.1 checkouts pinned to `=0.7.0-dev.1` also need their matching
prerelease until the host updates that pin. Mixing a registry dependency
and a local path can produce distinct Rust types even at the same version.

## Quick Start

Run a complete small windowed example from the repository:

```sh
cargo run --example first_frame
```

Expect a gold crescent and five stars on a dark sky in an 800 x 600 window.
Open [first_frame.rs](examples/first_frame.rs) and start in `eclipse()`.
The first circle is the sun. The second circle covers part of it with the sky
color. Change its center from `Vec2::new(38.0, 22.0)` to `Vec2::ZERO` for a
thin ring. Reverse the two commands for a full disk. A zero radius returns
`SceneError::InvalidDimension` before drawing.

### Run it in your own crate

From this checkout, create a sibling application and copy the window host:

```sh
cargo new --bin ../circle
cp examples/first_frame.rs ../circle/src/main.rs
cd ../circle
```

Replace the new application's `Cargo.toml` with the complete manifest below.
Window events come from `winit` and `pollster` drives async renderer creation.
Both are development dependencies of Engine, so your app must declare them.

```toml
[package]
name = "circle"
version = "0.1.0"
edition = "2024"

[dependencies]
sim-engine = { path = "../Sim-Engine" }
winit = "0.30.12"
pollster = "1.0.1"
```

Adjust `../Sim-Engine` if your checkout has a different name.
Run `cargo run`, then keep the generated `Cargo.lock` and use `cargo run --locked`
for repeat runs. For the published example, change just the Engine line to
`sim-engine = "=0.7.0"`. The same window should appear.

The host creates the window and builds a `Scene`. On `RedrawRequested`, it calls
`begin_frame`, registers the scene with `draw_scene` and calls `present`. Check
the registration result first. The returned `FrameReport` then distinguishes
`Drawn` from `Skipped`, which the example retries on a later redraw.

### CPU visual state

This example runs without a window or GPU. It checks that two commands were
accepted. In a window, the panel goes first so the circle stays visible.
Swap their order to trigger the order check below. In a window the opaque
panel would then cover the circle.

```rust
use sim_engine::{Camera2d, Color, LogicalViewport, Rect, Scene, ShapeStyle, Vec2};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let camera = Camera2d::new(Vec2::ZERO, 2.0)?;
    let mut scene = Scene::new(Color::rgb8(12, 14, 18))?;

    scene.try_rect(
        Rect::from_center_size(Vec2::ZERO, Vec2::new(120.0, 64.0)),
        8.0,
        ShapeStyle::fill_stroke(
            Color::rgb8(24, 31, 44),
            2.0,
            Color::rgb8(86, 195, 255),
        ),
    )?;

    scene.try_circle(
        Vec2::new(10.0, 20.0),
        8.0,
        ShapeStyle::filled(Color::rgb8(86, 195, 255)),
    )?;
    assert_eq!(scene.command_count(), 2);
    assert!(matches!(scene.commands()[1].command(), sim_engine::DrawCommand::Circle(_)));
    let viewport = LogicalViewport::new(400.0, 240.0)?;
    let center = camera.world_to_screen(Vec2::new(10.0, 20.0), viewport)?;
    assert_eq!(center.to_vec2(), Vec2::new(220.0, 80.0));
    Ok(())
}
```

The renderer requires a host-created surface even when drawing into offscreen
targets. Follow the [frame model](DOCUMENTATION.md#3-frame-model),
[initialization guide](DOCUMENTATION.md#8-initialize-and-configure-the-renderer)
and [recovery contract](DOCUMENTATION.md#15-recovery) when integrating it into
an existing application.

## Choose a rendering path

Start with `Scene` for a changing picture. When only the camera moves,
prepare the geometry once with `PreparedScene`. Give a fixed panel its own
`ScreenScene` so it stays put as the world moves.

In 0.7, `sim_engine::drawing2d`, `drawing3d`,
`typography` and `diagnostics` group common imports. All types also remain
available from `sim_engine` directly.

| Workload | Start with |
| --- | --- |
| Small changing world-space scene | `Scene` |
| Static geometry, moving camera | `PreparedScene` |
| Fixed-screen UI | `ScreenScene` / `PreparedScreenScene` |
| Dense solid circles, independent round lines and rectangles | `ScreenPrimitiveBatch2d` |
| Frequently changing triangles | `DynamicMesh2d` |
| Images and atlas sprites | `Image2d` + `ImageBatch2d` |
| Rotating world sprites or convex views | `WorldSpriteBatch2d` or `TexturedPolygon2d` |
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

| [Eclipse](examples/first_frame.rs) · Draw order | [Epicycles](examples/epicycles.rs) · Paths and vectors |
| --- | --- |
| ![Five stars around a gold crescent](examples/assets/gallery/first_frame.png) | ![Gold vectors tracing a seven-lobed curve](examples/assets/gallery/epicycles.png) |

| Scene | Run from this checkout | Try |
| --- | --- | --- |
| [Eclipse](examples/first_frame.rs) | `cargo run --example first_frame` | Move the second circle in the source |
| [Epicycles](examples/epicycles.rs) | `cargo run --example epicycles` | N changes the number of lobes |
| [Archipelago](examples/archipelago.rs) | `cargo run --example archipelago` | Z follows the boat at 2x zoom |
| [Solar wind](examples/solar_wind.rs) | `cargo run --example solar_wind` | C switches the color map |
| [Seismograph](examples/seismograph.rs) | `cargo run --features text --example seismograph` | G changes the gain |
| [Crystal lattice](examples/crystal_lattice.rs) | `cargo run --example crystal_lattice` | E separates the columns |

All six need a graphical session. In animated scenes, **Space** pauses or
resumes, **R** resets and **Esc** closes the window. The [illustrated
guide](DOCUMENTATION.md#17-examples) covers frame export, benchmarks and
native checks. Use trusted fonts for custom text. Paragraph bidi, fallback,
wrapping and IME integration belong to the host.

## Verification

Linux/Vulkan is the supported release target. Qualify each adapter and driver
with the [native checks](DOCUMENTATION.md#29-verification-and-contribution-gate).
Software GPU tests cover their own driver only.

From a repository checkout, documentation checks compile the self-contained
handbook recipes without launching their GPU/font operations. The `scripts/`
tooling is not included in the published crate:

```sh
cargo test --doc --all-features
cargo doc --all-features --no-deps
python3 scripts/check_documentation.py --rustdoc --consumer
```

The last command checks generated navigation and compiles the window host
as an external app against this checkout. Add `--registry` to check the
same host against the 0.7.0 package on crates.io.

The [complete Linux release gate](DOCUMENTATION.md#29-verification-and-contribution-gate)
additionally checks native rendering, resource recovery, HiDPI, performance and
the package boundary. Documentation checks alone do not qualify a release.
See the [release procedure](DOCUMENTATION.md#30-official-release-procedure).

## License

Licensed under either [MIT](https://github.com/lexawhatt/Sim-Engine/blob/master/LICENSE) or
[Apache-2.0](https://github.com/lexawhatt/Sim-Engine/blob/master/LICENSE-APACHE), at your option.
