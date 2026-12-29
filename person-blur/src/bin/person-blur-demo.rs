//! Renders a recorded clip through the blur and writes the result as a video.
//!
//!     person-blur-demo --input clip.mp4 --output out.mp4 [--config blur.toml]
//!         [--debug off|overlay|mask] [--backend gpu|cpu] [--model path.onnx]
//!         [--frames N] [--snapshot FRAME=path.png ...]
//!         [--background blur|color|image|transparent] [--background-color RRGGBB]
//!         [--background-image picture.png]
//!
//! With `--background transparent` the output keeps the mask as alpha, so it must be a
//! `.mov` (ProRes 4444) or `.webm` (VP9) file; snapshots are PNGs with alpha.

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use person_blur::video::{Decoder, Encoder};
use person_blur::{video, Backend, BackgroundMode, Blur, Config, DebugView};

struct Args {
    input: PathBuf,
    output: PathBuf,
    config: Config,
    frames: Option<usize>,
    snapshots: Vec<(usize, PathBuf)>,
}

fn parse() -> Result<Args> {
    let mut it = std::env::args().skip(1);
    let (mut input, mut output, mut config_path) = (None, None, None);
    let (mut debug, mut backend, mut model, mut frames) = (None, None, None, None);
    let mut snapshots = Vec::new();
    let (mut background, mut background_color, mut background_image) = (None, None, None);
    while let Some(flag) = it.next() {
        let mut value = || it.next().with_context(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--input" => input = Some(PathBuf::from(value()?)),
            "--output" => output = Some(PathBuf::from(value()?)),
            "--config" => config_path = Some(PathBuf::from(value()?)),
            "--model" => model = Some(PathBuf::from(value()?)),
            "--frames" => frames = Some(value()?.parse()?),
            "--debug" => {
                debug = Some(match value()?.as_str() {
                    "off" => DebugView::Off,
                    "overlay" => DebugView::Overlay,
                    "mask" => DebugView::Mask,
                    other => bail!("unknown debug view {other}"),
                })
            }
            "--backend" => {
                backend = Some(match value()?.as_str() {
                    "gpu" => Backend::Gpu,
                    "cpu" => Backend::Cpu,
                    other => bail!("unknown backend {other}"),
                })
            }
            "--background" => {
                background = Some(match value()?.as_str() {
                    "blur" => BackgroundMode::Blur,
                    "color" => BackgroundMode::Color,
                    "image" => BackgroundMode::Image,
                    "transparent" => BackgroundMode::Transparent,
                    other => bail!("unknown background {other}"),
                })
            }
            "--background-color" => background_color = Some(parse_hex(&value()?)?),
            "--background-image" => background_image = Some(PathBuf::from(value()?)),
            "--snapshot" => {
                let v = value()?;
                let (n, path) = v.split_once('=').context("--snapshot takes FRAME=path.png")?;
                snapshots.push((n.parse()?, PathBuf::from(path)));
            }
            other => bail!("unknown argument {other}"),
        }
    }
    let mut config = match config_path {
        Some(p) => Config::from_toml(&std::fs::read_to_string(&p).with_context(|| format!("reading {}", p.display()))?)?,
        None => Config::default(),
    };
    if let Some(d) = debug {
        config.debug = d;
    }
    if let Some(b) = backend {
        config.backend = b;
    }
    if let Some(m) = model {
        config.model_path = m;
    }
    if let Some(c) = background_color {
        config.background.color = c;
    }
    if let Some(p) = background_image {
        config.background.image = Some(p);
        // A picture on its own means the image mode.
        config.background.mode = BackgroundMode::Image;
    }
    if let Some(b) = background {
        config.background.mode = b;
    }
    Ok(Args {
        input: input.context("--input is required")?,
        output: output.context("--output is required")?,
        config,
        frames,
        snapshots,
    })
}

/// `RRGGBB`, with or without a leading `#`.
fn parse_hex(text: &str) -> Result<[u8; 3]> {
    let hex = text.trim_start_matches('#');
    if hex.len() != 6 {
        bail!("--background-color takes RRGGBB, got {text}");
    }
    let byte = |i: usize| u8::from_str_radix(&hex[i..i + 2], 16).with_context(|| format!("--background-color {text}"));
    Ok([byte(0)?, byte(2)?, byte(4)?])
}

fn main() -> Result<()> {
    let args = parse()?;
    let mut decoder = Decoder::open(&args.input)?;
    let info = decoder.info;
    eprintln!("input {}x{} at {:.2} fps", info.width, info.height, info.fps);
    let mut blur = Blur::new(args.config.clone())?;
    if let Some(g) = blur.gpu() {
        eprintln!("gpu adapter: {} ({:?})", g.adapter.name, g.adapter.backend);
    }
    let mut encoder = if args.config.background.mode == BackgroundMode::Transparent {
        Encoder::create_with_alpha(&args.output, info.width, info.height, info.fps)?
    } else {
        Encoder::create(&args.output, info.width, info.height, info.fps)?
    };
    let mut times = Vec::new();
    let mut n = 0;
    while args.frames.is_none_or(|limit| n < limit) {
        let Some(frame) = decoder.next_frame()? else { break };
        let t = Instant::now();
        let out = blur.process(&frame)?;
        times.push(t.elapsed().as_secs_f64() * 1000.0);
        for (_, path) in args.snapshots.iter().filter(|(i, _)| *i == n) {
            video::write_png(path, &out)?;
        }
        encoder.write(&out)?;
        n += 1;
    }
    encoder.finish()?;
    times.sort_by(f64::total_cmp);
    let pct = |p: f64| times[((times.len() - 1) as f64 * p).round() as usize];
    eprintln!(
        "wrote {} frames to {}; per-frame time with readback p50 {:.2} ms, p99 {:.2} ms",
        n,
        args.output.display(),
        pct(0.5),
        pct(0.99)
    );
    Ok(())
}
