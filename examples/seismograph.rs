//! A strip chart with three synthetic channels. Press G to cycle display gain.
//! The graph paper stays on the GPU while the pen strokes and clock change.

mod showcase;

use showcase::{Example, Result, finish};
use sim_engine::{
    Color, FontBudget, FontFace, FrameBudget, FrameComposer, FramePassOptions, ImageBatchPlacement,
    ImageSampling, LogicalPixels, LogicalScreenPosition as Point, LogicalScreenVector as Offset,
    PhysicalPerLogical, PreparedScreenScene, RenderStatus, RenderTarget2d,
    ScreenPrimitive2d as Mark, ScreenPrimitiveBatch2d, ScreenPrimitiveBudget, ScreenScene,
    ShapeStyle, TextAtlas2d, TextAtlasBudget, TextLayoutBudget, TextRun2d, TextStyle, WgpuRenderer,
};
use winit::keyboard::KeyCode;

fn main() -> Result<()> {
    showcase::run::<Recorder>("Seismograph")
}

const LEFT: f32 = 145.5;
const TOP: f32 = 147.5;
const WIDTH: f32 = 896.0;
const ROW: f32 = 144.0;
const WINDOW: f32 = 16.0;
const SHEAR_DELAY: f32 = 2.4;
const SAMPLES: usize = 1344;
const GAINS: [f32; 3] = [1.0, 1.5, 0.5];

fn ink(channel: usize) -> Color {
    match channel {
        0 => Color::rgb8(31, 46, 63),
        1 => Color::rgb8(194, 63, 37),
        _ => Color::rgb8(14, 107, 103),
    }
}

// Repeat an earthquake-like pulse once per chart. The early compressional wave
// dominates the vertical channel. The later shear wave shakes the other two.
fn age(time: f32) -> f32 {
    (time + 10.0).rem_euclid(WINDOW)
}

fn signal(time: f32, channel: usize) -> f32 {
    let phase = channel as f32 * 1.7;
    let age = age(time);
    let packet = |delay: f32, frequency: f32, decay: f32| {
        let t = (age - delay).max(0.0);
        let angle = std::f32::consts::TAU * frequency * t;
        let envelope = (1.0 - (-18.0 * t).exp()) * (-t / decay).exp();
        envelope
            * ((angle + phase).sin()
                + 0.57 * (1.69 * angle - phase).sin()
                + 0.32 * (2.53 * angle + phase).sin())
    };
    let primary = [37.0, 13.0, 17.0][channel] * packet(0.0, 5.6, 1.4);
    let shear = [23.0, 44.0, 40.0][channel] * packet(SHEAR_DELAY, 3.8 + phase * 0.35, 2.75);
    let coda = 15.0 * packet(4.2, 1.6, 3.0) + 9.0 * packet(5.9, 7.8, 1.5);
    let noise = 2.3 * (time * 8.2 + phase).sin()
        + 1.4 * (time * 41.6 - phase).sin()
        + 1.2 * (time * 93.0 + phase).sin();
    primary + shear + coda + noise
}

// Fit a 1152 x 720 drawing into the current logical viewport.
#[derive(Clone, Copy, PartialEq)]
struct Sheet {
    scale: f32,
    origin: Offset,
    dpi: f32,
}

impl Sheet {
    fn fit(renderer: &WgpuRenderer) -> Result<Self> {
        let viewport = renderer.logical_viewport()?;
        let scale = (viewport.width() / 1152.0).min(viewport.height() / 720.0);
        let margin = (viewport.size() - sim_engine::Vec2::new(1152.0, 720.0) * scale) * 0.5;
        Ok(Self {
            scale,
            origin: Offset::from_vec2(margin),
            dpi: renderer.scale_factor() as f32,
        })
    }

    fn point(self, x: f32, y: f32) -> Point {
        Point::from_vec2(self.origin.to_vec2() + sim_engine::Vec2::new(x, y) * self.scale)
    }

    fn paper(self, renderer: &WgpuRenderer) -> Result<PreparedScreenScene> {
        let mut scene = ScreenScene::new(Color::WHITE)?;
        scene.try_square_rect(
            self.point(LEFT, TOP),
            Offset::new(WIDTH * self.scale, ROW * 3.0 * self.scale),
            ShapeStyle::filled(Color::rgb8(255, 251, 240)),
        )?;
        let mut line = |x, y, end_x, end_y, color| -> Result<()> {
            scene.try_line(
                self.point(x, y),
                self.point(end_x, end_y),
                LogicalPixels::new(self.scale)?,
                color,
            )?;
            Ok(())
        };
        let minor = Color::rgb8(245, 229, 211);
        let major = Color::rgb8(226, 191, 167);
        let bottom = TOP + 3.0 * ROW;
        for i in 0..=112 {
            let x = LEFT + i as f32 * 8.0;
            let second = i % 7 == 0;
            line(x, TOP, x, bottom, if second { major } else { minor })?;
            line(
                x,
                bottom,
                x,
                bottom + if second { 9.0 } else { 3.0 },
                ink(0),
            )?;
        }
        for i in 0..=54 {
            let y = TOP + i as f32 * 8.0;
            let color = if i % 9 == 0 { major } else { minor };
            line(LEFT, y, LEFT + WIDTH, y, color)?;
            line(
                LEFT - if i % 3 == 0 { 8.0 } else { 4.0 },
                y,
                LEFT,
                y,
                ink(0),
            )?;
        }
        for y in [TOP, bottom, 643.5] {
            line(49.5, y, 1102.5, y, ink(0))?;
        }
        for (x, width) in [(49.0, 25.0), (231.0, 64.0), (409.0, 25.0)] {
            scene.try_rect(
                self.point(x, 664.0),
                Offset::new(width * self.scale, 28.0 * self.scale),
                LogicalPixels::new(4.0 * self.scale)?,
                ShapeStyle::stroked(self.scale, ink(0)),
            )?;
        }
        scene.try_circle(
            self.point(55.0, 39.0),
            LogicalPixels::new(5.0 * self.scale)?,
            ShapeStyle::filled(ink(1)),
        )?;
        Ok(renderer.prepare_screen_scene(&scene)?)
    }
}

// Retain the shaped runs with the atlas that owns their pixels.
struct Lettering {
    atlas: TextAtlas2d,
    lines: Vec<(TextRun2d, ImageBatchPlacement)>,
}

impl Lettering {
    fn new(
        renderer: &WgpuRenderer,
        sheet: Sheet,
        font: &[u8],
        size: f32,
        labels: &[(&str, f32, f32, Color)],
    ) -> Result<Self> {
        let face = FontFace::from_bytes(font.to_vec(), FontBudget::default())?;
        let style = TextStyle::new(
            LogicalPixels::new(size * sheet.scale)?,
            PhysicalPerLogical::new(sheet.dpi)?,
        )?;
        let mut atlas = TextAtlas2d::new(renderer, face, style, TextAtlasBudget::default())?;
        let mut lines = Vec::new();
        for &(text, x, y, color) in labels {
            let run = atlas.prepare(renderer, text, TextLayoutBudget::default())?;
            let position = Offset::from_vec2(sheet.point(x, y).to_vec2());
            lines.push((run, ImageBatchPlacement::new(position, color)?));
        }
        Ok(Self { atlas, lines })
    }

    fn draw<'a>(&'a self, frame: &mut FrameComposer<'a>) -> Result<()> {
        for (run, placement) in &self.lines {
            frame.draw_glyph_run_placed(
                self.atlas.atlas(),
                run.glyph_run(),
                *placement,
                ImageSampling::Linear,
                FramePassOptions::new(2),
            )?;
        }
        Ok(())
    }
}

struct Recorder {
    sheet: Sheet,
    paper: PreparedScreenScene,
    title: Lettering,
    captions: Lettering,
    clock: Lettering,
    strokes: Vec<Mark>,
    batch: ScreenPrimitiveBatch2d,
    gain: usize,
}

impl Recorder {
    fn trace(&mut self, seconds: f32) -> Result<()> {
        let s = self.sheet;
        let width = LogicalPixels::new(1.8 * s.scale)?;
        self.strokes.clear();

        // Move each arrival label with its dashed guide, without reshaping.
        for (index, delay) in [0.0, SHEAR_DELAY].into_iter().enumerate() {
            let x = LEFT + WIDTH * (1.0 - age(seconds - delay) / WINDOW);
            let label = s.point(x - 4.5, TOP - 7.0);
            self.captions.lines[index + 1].1 =
                ImageBatchPlacement::new(Offset::from_vec2(label.to_vec2()), ink(index + 1))?;
            for step in 0..36 {
                let y = TOP + step as f32 * 12.0;
                self.strokes.push(Mark::round_line(
                    s.point(x, y),
                    s.point(x, y + 5.0),
                    LogicalPixels::new(1.4 * s.scale)?,
                    ink(index + 1).with_alpha(0.68),
                )?);
            }
        }
        for channel in 0..3 {
            let center = TOP + ROW * (channel as f32 + 0.5);
            let sample = |index: usize| {
                let fraction = index as f32 / SAMPLES as f32;
                let time = seconds - WINDOW * (1.0 - fraction);
                let deflection = signal(time, channel) * GAINS[self.gain];
                s.point(
                    LEFT + fraction * WIDTH,
                    center - deflection.clamp(-67.0, 67.0),
                )
            };
            let mut pen = sample(0);
            for i in 1..=SAMPLES {
                let next = sample(i);
                self.strokes
                    .push(Mark::round_line(pen, next, width, ink(channel))?);
                pen = next;
            }

            // The moving pen is linked to a stationary pivot on the right.
            let pivot = s.point(1090.0, center);
            self.strokes.push(Mark::round_line(
                pen,
                pivot,
                LogicalPixels::new(4.0 * s.scale)?,
                ink(0),
            )?);
            for (point, radius, color) in [
                (pivot, 10.0, ink(0)),
                (pivot, 6.0, Color::rgb8(223, 193, 131)),
                (pivot, 2.0, ink(0)),
                (pen, 5.0, ink(channel)),
            ] {
                self.strokes.push(Mark::circle(
                    point,
                    LogicalPixels::new(radius * s.scale)?,
                    color,
                )?);
            }
        }
        Ok(())
    }
}

impl Example for Recorder {
    fn new(renderer: &mut WgpuRenderer) -> Result<Self> {
        let sheet = Sheet::fit(renderer)?;
        let serif = include_bytes!("assets/fonts/DejaVuSerif.ttf");
        let mono = include_bytes!("assets/fonts/DejaVuSansMono.ttf");
        let title = Lettering::new(
            renderer,
            sheet,
            serif,
            57.0,
            &[
                ("Seismograph", 47.0, 110.0, ink(0)),
                ("Z", 49.0, 228.0, ink(0)),
                ("N", 49.0, 372.0, ink(1)),
                ("E", 49.0, 516.0, ink(2)),
            ],
        )?;
        let captions = Lettering::new(
            renderer,
            sheet,
            mono,
            15.0,
            &[
                ("G   GAIN  1.0×", 57.0, 684.0, ink(0)),
                ("P", 0.0, 0.0, ink(1)),
                ("S", 0.0, 0.0, ink(2)),
                ("STATION 04   /   SYNTHETIC RECORD", 72.0, 44.0, ink(1)),
                ("ELAPSED   MM:SS.s", 944.0, 44.0, ink(0)),
                ("VERTICAL", 52.0, 253.0, ink(0)),
                ("NORTH", 52.0, 397.0, ink(1)),
                ("EAST", 52.0, 541.0, ink(2)),
                ("-16", 132.0, 610.0, ink(0)),
                ("-14", 244.0, 610.0, ink(0)),
                ("-12", 356.0, 610.0, ink(0)),
                ("-10", 468.0, 610.0, ink(0)),
                ("-8", 584.0, 610.0, ink(0)),
                ("-6", 696.0, 610.0, ink(0)),
                ("-4", 808.0, 610.0, ink(0)),
                ("-2", 920.0, 610.0, ink(0)),
                ("NOW", 1028.0, 610.0, ink(1)),
                ("TIME / s", 51.0, 610.0, ink(0)),
                ("SPACE   PAUSE", 240.0, 684.0, ink(0)),
                ("R   RESET", 418.0, 684.0, ink(0)),
                ("P  COMPRESSIONAL", 847.0, 684.0, ink(1)),
                ("S  SHEAR", 1030.0, 684.0, ink(2)),
            ],
        )?;
        let clock = Lettering::new(
            renderer,
            sheet,
            mono,
            47.0,
            &[("00:00.0", 905.0, 108.0, ink(0))],
        )?;
        Ok(Self {
            sheet,
            paper: sheet.paper(renderer)?,
            title,
            captions,
            clock,
            strokes: Vec::new(),
            batch: renderer.create_screen_primitive_batch(&[], ScreenPrimitiveBudget::default())?,
            gain: 0,
        })
    }

    fn key(&mut self, key: KeyCode) {
        if key == KeyCode::KeyG {
            self.gain = (self.gain + 1) % GAINS.len();
        }
    }

    fn draw(
        &mut self,
        renderer: &mut WgpuRenderer,
        seconds: f32,
        output: Option<&RenderTarget2d>,
    ) -> Result<RenderStatus> {
        if self.sheet != Sheet::fit(renderer)? {
            let gain = self.gain;
            *self = Self::new(renderer)?;
            self.gain = gain;
        }
        self.trace(seconds)?;
        renderer.update_screen_primitive_batch(&mut self.batch, &self.strokes)?;
        let tenths = (seconds * 10.0).round() as u32;
        let clock = format!(
            "{:02}:{:02}.{}",
            tenths / 600 % 100,
            tenths / 10 % 60,
            tenths % 10
        );
        self.clock.atlas.update(
            renderer,
            &mut self.clock.lines[0].0,
            &clock,
            TextLayoutBudget::default(),
        )?;
        let gain = format!("G   GAIN  {:.1}×", GAINS[self.gain]);
        self.captions.atlas.update(
            renderer,
            &mut self.captions.lines[0].0,
            &gain,
            TextLayoutBudget::default(),
        )?;

        let mut frame = renderer.begin_frame(Color::rgb8(247, 244, 233), FrameBudget::default())?;
        frame.draw_prepared_screen_scene(&self.paper, FramePassOptions::new(0))?;
        frame.draw_screen_primitive_batch(&self.batch, FramePassOptions::new(1))?;
        self.title.draw(&mut frame)?;
        self.captions.draw(&mut frame)?;
        self.clock.draw(&mut frame)?;
        finish(frame, output)
    }
}
