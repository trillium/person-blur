//! Reading and writing video through the `ffmpeg` and `ffprobe` command-line tools, for the
//! demo and the measurement harness. Frames cross the pipe as raw RGBA.

use std::io::{Read, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use anyhow::{bail, Context, Result};

use crate::frame::Frame;

#[derive(Clone, Copy, Debug)]
pub struct VideoInfo {
    pub width: u32,
    pub height: u32,
    pub fps: f64,
}

pub fn probe(path: &Path) -> Result<VideoInfo> {
    let out = Command::new("ffprobe")
        .args(["-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,r_frame_rate", "-of", "json"])
        .arg(path)
        .output()
        .context("running ffprobe (is ffmpeg installed?)")?;
    if !out.status.success() {
        bail!("ffprobe failed: {}", String::from_utf8_lossy(&out.stderr));
    }
    let v: serde_json::Value = serde_json::from_slice(&out.stdout)?;
    let s = &v["streams"][0];
    let rate = s["r_frame_rate"].as_str().context("no frame rate")?;
    let fps = match rate.split_once('/') {
        Some((n, d)) => n.parse::<f64>()? / d.parse::<f64>()?,
        None => rate.parse()?,
    };
    Ok(VideoInfo {
        width: s["width"].as_u64().context("no width")? as u32,
        height: s["height"].as_u64().context("no height")? as u32,
        fps,
    })
}

pub struct Decoder {
    child: Child,
    stdout: ChildStdout,
    pub info: VideoInfo,
}

impl Decoder {
    pub fn open(path: &Path) -> Result<Decoder> {
        let info = probe(path)?;
        let mut child = Command::new("ffmpeg")
            .args(["-v", "error", "-i"])
            .arg(path)
            .args(["-f", "rawvideo", "-pix_fmt", "rgba", "-"])
            .stdout(Stdio::piped())
            .stdin(Stdio::null())
            .spawn()
            .context("starting ffmpeg decoder")?;
        let stdout = child.stdout.take().context("no decoder output")?;
        Ok(Decoder { child, stdout, info })
    }

    pub fn next_frame(&mut self) -> Result<Option<Frame>> {
        let mut buf = vec![0u8; self.info.width as usize * self.info.height as usize * 4];
        let mut filled = 0;
        while filled < buf.len() {
            let n = self.stdout.read(&mut buf[filled..])?;
            if n == 0 {
                if filled == 0 {
                    return Ok(None);
                }
                bail!("decoder stopped mid-frame");
            }
            filled += n;
        }
        Ok(Some(Frame::new(self.info.width, self.info.height, buf)?))
    }

    pub fn read_all(mut self, limit: Option<usize>) -> Result<Vec<Frame>> {
        let mut frames = Vec::new();
        while limit.is_none_or(|l| frames.len() < l) {
            match self.next_frame()? {
                Some(f) => frames.push(f),
                None => break,
            }
        }
        Ok(frames)
    }
}

impl Drop for Decoder {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Reads a still picture (PNG, JPEG or anything else ffmpeg opens) as RGBA.
pub fn read_image(path: &Path) -> Result<Frame> {
    Decoder::open(path)?.next_frame()?.context("the picture has no frames")
}

pub struct Encoder {
    child: Child,
    stdin: Option<ChildStdin>,
}

impl Encoder {
    /// H.264 at visually lossless quality, playable everywhere.
    pub fn create(path: &Path, width: u32, height: u32, fps: f64) -> Result<Encoder> {
        let mut child = Command::new("ffmpeg")
            .args(["-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba", "-s"])
            .arg(format!("{width}x{height}"))
            .arg("-r")
            .arg(format!("{fps}"))
            .args(["-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p"])
            .args(["-movflags", "+faststart"])
            .arg(path)
            .stdin(Stdio::piped())
            .spawn()
            .context("starting ffmpeg encoder")?;
        let stdin = child.stdin.take();
        Ok(Encoder { child, stdin })
    }

    /// A video that keeps the frames' alpha, for `background.mode = "transparent"`: ProRes
    /// 4444 for a `.mov` path, VP9 with alpha for a `.webm` path (ffmpeg reads that alpha back
    /// only through its libvpx decoder, `-c:v libvpx-vp9` before `-i`).
    pub fn create_with_alpha(path: &Path, width: u32, height: u32, fps: f64) -> Result<Encoder> {
        let codec: &[&str] = match path.extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase).as_deref() {
            Some("mov") => &["-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p10le"],
            Some("webm") => &["-c:v", "libvpx-vp9", "-crf", "20", "-b:v", "0", "-pix_fmt", "yuva420p"],
            _ => bail!("a video with alpha needs a .mov (ProRes 4444) or .webm (VP9) path, got {}", path.display()),
        };
        let mut child = Command::new("ffmpeg")
            .args(["-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba", "-s"])
            .arg(format!("{width}x{height}"))
            .arg("-r")
            .arg(format!("{fps}"))
            .args(["-i", "-"])
            .args(codec)
            .arg(path)
            .stdin(Stdio::piped())
            .spawn()
            .context("starting ffmpeg encoder")?;
        let stdin = child.stdin.take();
        Ok(Encoder { child, stdin })
    }

    pub fn write(&mut self, frame: &Frame) -> Result<()> {
        self.stdin.as_mut().context("encoder closed")?.write_all(&frame.rgba)?;
        Ok(())
    }

    pub fn finish(mut self) -> Result<()> {
        drop(self.stdin.take());
        let status = self.child.wait()?;
        if !status.success() {
            bail!("ffmpeg encoder failed with {status}");
        }
        Ok(())
    }
}

pub fn write_png(path: &Path, frame: &Frame) -> Result<()> {
    let mut child = Command::new("ffmpeg")
        .args(["-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba", "-s"])
        .arg(format!("{}x{}", frame.width, frame.height))
        .args(["-i", "-", "-frames:v", "1"])
        .arg(path)
        .stdin(Stdio::piped())
        .spawn()
        .context("starting ffmpeg for a PNG")?;
    child.stdin.take().context("no stdin")?.write_all(&frame.rgba)?;
    let status = child.wait()?;
    if !status.success() {
        bail!("ffmpeg could not write {}", path.display());
    }
    Ok(())
}
