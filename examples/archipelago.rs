//! A pixel-art chart from one atlas. Press Z to follow the boat or see the islands.
mod showcase;

use showcase::{Example, Result, finish};
use sim_engine::{
    Camera2d, Color, FrameBudget, FramePassOptions, Image2d, ImageBudget, ImageSampling,
    ImageTexelRect, ImageVertex2d, LogicalViewport, RenderStatus, RenderTarget2d,
    TexturedPolygon2d, Vec2, WgpuRenderer, WorldSprite2d, WorldSpriteBatch2d,
};
use winit::keyboard::KeyCode;

fn main() -> Result<()> {
    showcase::run::<Chart>("Archipelago")
}

struct Chart {
    atlas: Image2d,
    scenery: WorldSpriteBatch2d,
    moving: WorldSpriteBatch2d,
    sprites: Vec<WorldSprite2d>,
    sail: TexturedPolygon2d,
    follow: bool,
}

// The upper 384 x 240 texels hold the chart. Small cutouts share the last row.
type Tile = [u32; 4];
const MAP: Tile = [0, 0, 384, 240];
const PALM: Tile = [0, 240, 21, 21];
const LIGHTHOUSE: Tile = [24, 240, 17, 34];
const BOAT: Tile = [48, 240, 32, 32];
const CANVAS: Tile = [80, 240, 16, 20];
const GLINT: Tile = [96, 240, 9, 3];
const GULL: Tile = [112, 240, 9, 4];
const SHADOW: Tile = [128, 240, 20, 4];
const HUT: Tile = [152, 240, 21, 17];

fn source([x, y, width, height]: Tile) -> Result<ImageTexelRect> {
    Ok(ImageTexelRect::new(x, y, width, height)?)
}

// Chart coordinates run down the page. World Y points up.
fn sprite(tile: Tile, x: f32, y: f32, scale: f32) -> Result<WorldSprite2d> {
    let size = Vec2::new(tile[2] as f32, tile[3] as f32) * scale;
    Ok(WorldSprite2d::new(
        source(tile)?,
        Vec2::new(x, -y),
        size,
        Vec2::splat(0.5),
        0.,
    )?)
}

fn shadow(x: f32, y: f32, scale: f32) -> Result<WorldSprite2d> {
    Ok(sprite(SHADOW, x, y, scale)?.with_tint(Color::rgba(0., 0.04, 0.10, 0.36))?)
}

impl Example for Chart {
    fn new(renderer: &mut WgpuRenderer) -> Result<Self> {
        let atlas = renderer.create_image_rgba8(384, 276, paint_atlas(), ImageBudget::default())?;
        let islands = scenery()?;
        let scenery = renderer.create_world_sprite_batch(&atlas, &islands, islands.len())?;
        let sprites = Vec::with_capacity(64);
        let moving = renderer.create_world_sprite_batch(&atlas, &sprites, sprites.capacity())?;
        let center = Vec2::new(192., -120.);
        let (camera, viewport) = view(renderer, center, false)?;
        let vertices = sail_shape(camera, viewport, center, 1., 0.)?;
        let sail = renderer.create_textured_polygon(&vertices, Color::WHITE, vertices.len())?;
        Ok(Self {
            atlas,
            scenery,
            moving,
            sprites,
            sail,
            follow: false,
        })
    }

    fn key(&mut self, key: KeyCode) {
        if key == KeyCode::KeyZ {
            self.follow = !self.follow;
        }
    }

    fn draw(
        &mut self,
        renderer: &mut WgpuRenderer,
        seconds: f32,
        output: Option<&RenderTarget2d>,
    ) -> Result<RenderStatus> {
        let course = seconds * 0.24;
        let x = 192. + 92. * course.sin();
        let y = 117. + 13. * course.cos() + (3. * seconds).sin();
        let direction = course.cos().signum();
        let boat = Vec2::new(x, -y);
        let (camera, viewport) = view(renderer, boat, self.follow)?;

        // Only the moving batch and the four sail corners change each frame.
        let motion = &mut self.sprites;
        motion.clear();
        for i in 0..50 {
            let phase = seconds * 2. + i as f32 * 1.7;
            let px = (i * 167 % 384) as f32 + phase.cos();
            let py = (i * 83 % 240) as f32;
            if shore(px, py) > 7. {
                let shine = Color::rgba(1., 1., 1., 0.55 * phase.sin().max(0.));
                motion.push(sprite(GLINT, px, py, 1.)?.with_tint(shine)?);
            }
        }
        motion.push(shadow(x, y + 23., 2.)?);
        for i in 0..8 {
            let age = (seconds * 0.85 + i as f32 / 8.).fract();
            let wake = sprite(
                GLINT,
                x - direction * (16. + age * 42.),
                y + 21. + age * 5. * (i as f32).cos(),
                1.3 - age,
            )?;
            motion.push(wake.with_tint(Color::rgba(1., 1., 1., 1. - age))?);
        }
        motion.push(sprite(BOAT, x, y, 1.5)?.with_flips(direction < 0., false));
        for (i, offset) in [(-12., 7.), (0., 0.), (17., 4.)].into_iter().enumerate() {
            let phase = seconds * 3. + i as f32;
            let gull = sprite(
                GULL,
                200. + offset.0 + 42. * (seconds * 0.35).sin(),
                35. + offset.1 + phase.sin(),
                1.,
            )?;
            motion.push(gull.with_flips(false, phase.cos() < 0.));
        }
        renderer.update_world_sprite_batch(&self.atlas, &mut self.moving, motion)?;
        let vertices = sail_shape(camera, viewport, boat, direction, seconds)?;
        renderer.update_textured_polygon(&mut self.sail, &vertices, Color::WHITE)?;

        let mut frame = renderer.begin_frame(Color::BLACK, FrameBudget::default())?;
        for (layer, batch) in [(0, &self.scenery), (1, &self.moving)] {
            frame.draw_world_sprite_batch(
                &self.atlas,
                batch,
                camera,
                ImageSampling::Nearest,
                FramePassOptions::new(layer),
            )?;
        }
        frame.draw_image_polygon(
            &self.atlas,
            Some(source(CANVAS)?),
            &self.sail,
            ImageSampling::Nearest,
            FramePassOptions::new(2),
        )?;
        finish(frame, output)
    }
}

fn view(renderer: &WgpuRenderer, boat: Vec2, follow: bool) -> Result<(Camera2d, LogicalViewport)> {
    let (w, h) = renderer.logical_size();
    let zoom = (w / 384.).max(h / 240.);
    let camera = if follow {
        Camera2d::new(boat, zoom * 2.)?
    } else {
        // Keep the chart centered until the window would crop the boat.
        let focus = |center: f32, position: f32, extent: f32| {
            let margin = (extent / (2. * zoom) - 38.).max(0.);
            center.clamp(position - margin, position + margin)
        };
        Camera2d::new(
            Vec2::new(focus(192., boat.x(), w), focus(-120., boat.y(), h)),
            zoom,
        )?
    };
    Ok((camera, LogicalViewport::new(w, h)?))
}

// A textured polygon uses logical screen positions and UVs local to its tile.
// Project the sail with the boat's camera so it stays attached at either zoom.
fn sail_shape(
    camera: Camera2d,
    viewport: LogicalViewport,
    boat: Vec2,
    direction: f32,
    seconds: f32,
) -> Result<[ImageVertex2d; 4]> {
    let vertex = |x, y, u, v| -> Result<ImageVertex2d> {
        let world = boat + Vec2::new(x * direction, y) * 1.5;
        Ok(ImageVertex2d::new(
            camera.world_to_screen(world, viewport)?,
            Vec2::new(u, v),
        )?)
    };
    let wind = (4. * seconds).sin();
    Ok([
        vertex(-1., 11., 1., 0.)?,
        vertex(-1., -8., 1., 1.)?,
        vertex(-15. + wind, -8., 0., 1.)?,
        vertex(-11. + wind, 2., 0.25, 0.5)?,
    ])
}

fn scenery() -> Result<Vec<WorldSprite2d>> {
    let mut islands = vec![sprite(MAP, 192., 120., 1.)?];
    // The sign selects which way the trunk bends.
    for (x, y, size) in [
        (352., 15., 1.3),
        (369., 24., -1.),
        (322., 32., -0.9),
        (53., 49., 1.1),
        (43., 58., -1.3),
        (70., 56., 1.6),
        (128., 60., -1.2),
        (90., 72., 0.8),
        (268., 176., -1.2),
        (292., 173., 1.),
        (324., 186., 1.7),
        (310., 193., -1.3),
        (253., 193., -1.5),
        (341., 198., 0.9),
        (54., 221., 1.4),
        (27., 230., -1.8),
        (43., 237., 1.1),
    ] {
        let scale = f32::abs(size);
        islands.push(shadow(x + 3., y, scale)?);
        islands.push(sprite(PALM, x, y - 10. * scale, scale)?.with_flips(size < 0., false));
    }
    islands.push(shadow(107., 61., 1.6)?);
    islands.push(shadow(282., 192., 1.7)?);
    islands.push(sprite(HUT, 281., 181., 1.4)?);
    islands.push(sprite(LIGHTHOUSE, 104., 35., 1.5)?);
    Ok(islands)
}

// A union of flattened circles gives continuous contours for reefs and beaches.
fn shore(x: f32, y: f32) -> f32 {
    let x = x + 2.8 * (y * 0.23).sin() + 1.2 * (y * 0.51).sin();
    let y = y + 2.6 * (x * 0.14).cos() + 0.9 * (x * 0.49).sin();
    [
        (44., 52., 23.),
        (76., 61., 37.),
        (106., 51., 34.),
        (130., 61., 22.),
        (155., 78., 7.),
        (264., 185., 30.),
        (295., 179., 30.),
        (322., 190., 39.),
        (357., 201., 14.),
        (223., 200., 10.),
        (11., 253., 48.),
        (50., 230., 29.),
        (85., 211., 10.),
        (378., 3., 49.),
        (331., 21., 31.),
    ]
    .into_iter()
    .map(|(cx, cy, radius)| (x - cx).hypot((y - cy) * 1.65) - radius)
    .fold(f32::INFINITY, f32::min)
}

fn terrain(x: f32, y: f32) -> u32 {
    let distance = shore(x, y);
    let grain = (x * 47.7 + y * 17.2).sin() * (x * 3.2 - y * 6.5).cos();
    let ripple = (x * 0.35 + y * 1.85).sin() + (x * 0.14 - y * 1.1).cos();
    let depth = distance + 3. * ripple;
    match () {
        _ if distance < -17. && grain > 0.82 => 0x4ba64d,
        _ if distance < -21. && grain < -0.85 => 0xdcee70,
        _ if distance + grain * 3. < -21. => 0x62bc4e,
        _ if distance + grain * 3. < -15. => 0xa2df52,
        _ if distance + grain * 3. < -12. => 0xdcee70,
        _ if distance < -4. && grain > 0.82 => 0xecad54,
        _ if distance < -3. => 0xffdf87,
        _ if distance < 0. => 0xffefb0,
        _ if distance < 2. => 0xf9ffff,
        _ if distance < 9. && (distance - 5.5).abs() < 1.3 && ripple > 0.2 => 0xf0fffc,
        _ if distance < 7. => 0x7bf1d5,
        _ if depth < 14. => 0x3cdac9,
        _ if depth < 25. => 0x18bfc6,
        _ if depth < 39. => 0x119fbb,
        _ if depth < 54. => 0x1085ae,
        _ if ripple > 1.7 => 0x147eaa,
        _ => 0x0c699d,
    }
}

// An opaque RGB palette leaves unpainted texels transparent.
fn paint_atlas() -> Vec<u8> {
    let mut pixels = vec![0; 384 * 276 * 4];
    let mut put = |x: usize, y: usize, rgb: u32| {
        let offset = (y * 384 + x) * 4;
        pixels[offset..offset + 4].copy_from_slice(&((rgb << 8) | 255).to_be_bytes());
    };
    for y in 0..240 {
        for x in 0..384 {
            put(x, y, terrain(x as f32, y as f32));
        }
    }
    for y in 0..20 {
        for x in 0..16 {
            let stripe = (5..9).contains(&y) || (15..19).contains(&y);
            put(
                CANVAS[0] as usize + x,
                CANVAS[1] as usize + y,
                match (stripe, x > 12) {
                    (true, true) => 0xb93938,
                    (true, false) => 0xf75540,
                    (false, true) => 0xffc06a,
                    (false, false) => 0xfff5ce,
                },
            );
        }
    }
    for (tile, pattern) in [
        (
            PALM,
            "
          GG
    ggg  gggg  gg
  gggllggglggggllgg
 gg    gglGGglgg  gg
 g  gggggGGGGgggg  g
   gglgGGBBBBGGglgg
  glgG  GBAABB  Gggg
  ggG  ggGBOOBG   Gg
 gg   ggG  BAOB    G
 G    gG   BAAB
      G    BBOB
           BOB
           BAB
          BBOB
          BOB
         BAOB
        BBOB
       BAOB
      BAAOB
     BBOOBBB
    GGGGGGGGGG",
        ),
        (
            LIGHTHOUSE,
            "
        B
        BRRRRR
        BRrrr
        B
       BBB
      BrRrB
     BrRRRrB
    BrRRRRrrB
   BBBBBBBBBBB
     BWYYYAB
     BYWWYAB
     BWYYYAB
   BBBBBBBBBBB
    BAAAAAAB
     BWWWCB
     BWWWCB
     BRRRrB
     BRRRrB
    BRRRRrrB
    BWWWWCCB
    BWWBWCCB
    BWWBWCCB
    BWWWWCCB
   BRRRRRRrrB
   BRRRRRRrrB
   BRRRRRRrrB
   BRRRRRRrrB
  BWWWWWWWCCCB
  BWWBBBBWWCCB
  BWWBAOBWWCCB
  BWWBAOBWWCCB
  BWWBAOBWWCCB
 BBBBBBBBBBBBBB
BBBBBBBBBBBBBBBB",
        ),
        (
            BOAT,
            "
               B
        RRRRRRRB
          rRRRRB
        RRR    B
               B
               B
               B
               B W
               B WW
               B WWW
               B CWW
               B CWWW
               B CWWWW
               B CWWWWW
               B CWWWWWW
               B CWWWWWW
               B CCWWWWWW
               B CCWWWWWWW
               B CCWWWWWWWW
               B CCWWWWWWWWW
               B CCCWWWWWWWWW
               B CCCWWWWWWWWWW
               B CCCCCCCCCCCCC
               B
 BBBBBB        B          BBBBBB
 BAAAABBBBBBBBBBBBBBBBBBBBAAAAB
  BROAAAAAAAAAAAAAAAAAAAAAOrBB
   BOBBYBOOBYBOOBYBOOBYBOOOB
    BBOOOOOOOOOOOOOOOOOOOBB
     BBBBBBBBBBBBBBBBBBBB
  WWWWCCCCCCCCCCCCCCCCCWWWW
WW    WWWWWWWWWWWWWWWWW   WWW",
        ),
        (
            SHADOW,
            "     WWWWWWWWWWW\n WWWWWWWWWWWWWWWWWW\nWWWWWWWWWWWWWWWWWWWW\n     WWWWWWWWWWWW",
        ),
        (
            HUT,
            "
              BBB
              BOB
         BBB  BOB
        BRRRBBBBB
       BRRRRRBRRB
      BRRRRRRRBRRB
     BRRRRRRRRRBRRB
    BRRRRRRRRRRRBRRB
   BRRRRRRRRRRRRRBRRB
  BBBBBBBBBBBBBBBBBBB
    BCCCCCCCCCCCOOOB
    BWWBBBBWWWWWAABB
    BWWBAOBWBBBWABOB
    BWWBAOBWBYBWABOB
    BWWBAOBWBBBWAAAB
    BWWBAOBWWWWWAAAB
   BBBBBBBBBBBBBBBBBB",
        ),
        (GLINT, "     WW\n WWWW  WW\nW"),
        (GULL, "WW     WW\n  WW WW\n   WWW\n    B"),
    ] {
        for (row, line) in pattern.trim_matches('\n').lines().enumerate() {
            for (column, mark) in line.chars().enumerate() {
                let color = match mark {
                    'B' => 0x472637,
                    'O' => 0x9e4934,
                    'A' => 0xef994c,
                    'Y' => 0xffda53,
                    'W' => 0xfffcdf,
                    'C' => 0xffcd83,
                    'R' => 0xff4b37,
                    'r' => 0xad2934,
                    'G' => 0x075747,
                    'g' => 0x129655,
                    'l' => 0x8fe23d,
                    _ => continue,
                };
                put(tile[0] as usize + column, tile[1] as usize + row, color);
            }
        }
    }
    pixels
}
