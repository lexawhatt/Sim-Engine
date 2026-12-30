//! FFmpeg is needed only for --capture. Pass unmodified sRGB texels to the PNG encoder.
use super::{Example, Result};
use sim_engine::{CaptureCorrelation, RenderStatus, WgpuRenderer};
use std::{
    io::Write,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::Duration,
};

#[derive(Default)]
pub(super) struct Options {
    pub path: Option<PathBuf>,
    pub time: f32,
    pub frames: Option<usize>,
}

impl Options {
    pub fn parse() -> Result<Self> {
        let mut options = Self::default();
        let mut args = std::env::args().skip(1);
        let mut timed = false;
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--capture" => options.path = Some(args.next().ok_or("missing PNG path")?.into()),
                "--time" => {
                    timed = true;
                    options.time = args.next().ok_or("missing seconds")?.parse()?;
                }
                "--frames" => {
                    options.frames = Some(args.next().ok_or("missing frame count")?.parse()?)
                }
                _ => return Err(format!(
                    "Unknown option {arg}. Use --frames N or --capture FILE.png [--time SECONDS]"
                )
                .into()),
            }
        }
        if options.frames == Some(0)
            || (options.frames.is_some() && options.path.is_some())
            || (timed && options.path.is_none())
            || !options.time.is_finite()
            || options.time < 0.
        {
            return Err(
                "Use --frames N (N > 0) or --capture FILE.png [--time SECONDS] (SECONDS >= 0)"
                    .into(),
            );
        }
        Ok(options)
    }
}

pub(super) fn save(
    renderer: &mut WgpuRenderer,
    example: &mut impl Example,
    seconds: f32,
    path: &Path,
) -> Result<()> {
    let (width, height) = renderer.size();
    let output = renderer.create_render_target(width, height)?;
    if example.draw(renderer, seconds, Some(&output))? != RenderStatus::Drawn {
        return Err("offscreen frame was skipped".into());
    }
    let image = renderer.capture_render_target(
        &output,
        CaptureCorrelation {
            frame_id: 1,
            texture_revision: 1,
        },
        64 << 20,
        Duration::from_secs(10),
    )?;
    let format = match image.format() {
        wgpu::TextureFormat::Bgra8UnormSrgb => "bgra",
        wgpu::TextureFormat::Rgba8UnormSrgb => "rgba",
        other => return Err(format!("PNG export needs an sRGB target, got {other:?}").into()),
    };
    let mut encoder = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-nostdin",
            "-n",
            "-f",
            "rawvideo",
            "-pix_fmt",
            format,
            "-s",
            &format!("{width}x{height}"),
            "-i",
            "pipe:0",
            "-frames:v",
            "1",
            "-threads",
            "1",
            "-compression_level",
            "9",
            "-c:v",
            "png",
            "-f",
            "image2",
            "-update",
            "1",
        ])
        .arg(path)
        .stdin(Stdio::piped())
        .spawn()?;
    let written = encoder
        .stdin
        .take()
        .ok_or("missing FFmpeg stdin")?
        .write_all(image.pixels());
    if !encoder.wait()?.success() {
        return Err("PNG encoding failed (install FFmpeg and choose a new file)".into());
    }
    written?;
    println!(
        "{} {width}x{height} {:.3}s {} {}",
        path.display(),
        seconds,
        renderer.adapter_name(),
        renderer.adapter_pci_bus_id()
    );
    Ok(())
}
