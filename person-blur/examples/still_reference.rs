//! The CPU backend's reference for the OBS plugin check, and the comparison itself.
//!
//!   still_reference render in.ppm out.ppm [--frames N] [--config cfg.toml] [--model m.onnx]
//!   still_reference compare a.ppm b.ppm [--region x0,y0,x1,y1] [--max N] [--mean X]
//!
//! `render` feeds the same still to the CPU backend N times, so the temporal mask smoothing
//! settles, and writes the last frame. `compare` prints the largest and mean per-channel
//! difference in 8-bit levels, and fails when `--max` or `--mean` is exceeded.

use std::path::PathBuf;

use anyhow::{bail, ensure, Context, Result};
use person_blur::{Backend, Blur, Config, Frame};

fn read_ppm(path: &str) -> Result<Frame> {
    let data = std::fs::read(path).with_context(|| format!("reading {path}"))?;
    let mut fields = Vec::new();
    let mut pos = 0;
    while fields.len() < 4 {
        while data[pos].is_ascii_whitespace() {
            pos += 1;
        }
        let start = pos;
        while !data[pos].is_ascii_whitespace() {
            pos += 1;
        }
        fields.push(std::str::from_utf8(&data[start..pos])?.to_owned());
    }
    pos += 1;
    ensure!(fields[0] == "P6" && fields[3] == "255", "{path} is not an 8-bit binary PPM");
    Frame::from_rgb(fields[1].parse()?, fields[2].parse()?, &data[pos..])
}

fn write_ppm(path: &str, frame: &Frame) -> Result<()> {
    let mut out = format!("P6\n{} {}\n255\n", frame.width, frame.height).into_bytes();
    out.extend(frame.to_rgb());
    std::fs::write(path, out)?;
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1).cloned());
    match args.first().map(String::as_str) {
        Some("render") if args.len() >= 3 => {
            let mut config = match flag("--config") {
                Some(p) => Config::from_toml(&std::fs::read_to_string(p)?)?,
                None => Config::default(),
            };
            config.backend = Backend::Cpu;
            if let Some(m) = flag("--model") {
                config.model_path = PathBuf::from(m);
            }
            let frames: usize = flag("--frames").map_or(Ok(20), |v| v.parse())?;
            let frame = read_ppm(&args[1])?;
            let mut blur = Blur::new(config)?;
            let mut out = None;
            for _ in 0..frames {
                out = Some(blur.process(&frame)?);
            }
            write_ppm(&args[2], &out.context("no frames")?)
        }
        Some("compare") if args.len() >= 3 => {
            let (a, b) = (read_ppm(&args[1])?, read_ppm(&args[2])?);
            ensure!((a.width, a.height) == (b.width, b.height), "sizes differ");
            let (x0, y0, x1, y1) = match flag("--region") {
                Some(r) => {
                    let v: Vec<u32> = r.split(',').map(str::parse).collect::<Result<_, _>>()?;
                    (v[0], v[1], v[2], v[3])
                }
                None => (0, 0, a.width, a.height),
            };
            let (mut max, mut sum, mut n) = (0u8, 0u64, 0u64);
            for y in y0..y1 {
                for x in x0..x1 {
                    let (p, q) = (a.pixel(x, y), b.pixel(x, y));
                    for c in 0..3 {
                        let d = p[c].abs_diff(q[c]);
                        max = max.max(d);
                        sum += d as u64;
                        n += 1;
                    }
                }
            }
            let mean = sum as f64 / n as f64;
            println!("max {max} mean {mean:.4}");
            let max_ok = flag("--max").map_or(Ok(true), |v| v.parse::<u8>().map(|m| max <= m))?;
            let mean_ok = flag("--mean").map_or(Ok(true), |v| v.parse::<f64>().map(|m| mean <= m))?;
            ensure!(max_ok && mean_ok, "difference exceeds the stated tolerance");
            Ok(())
        }
        _ => bail!("usage: still_reference render|compare ... (see the file header)"),
    }
}
