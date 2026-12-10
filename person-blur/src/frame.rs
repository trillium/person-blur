use anyhow::{ensure, Result};

/// An 8-bit RGBA frame in row-major order, four bytes per pixel, no row padding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Frame {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

impl Frame {
    pub fn new(width: u32, height: u32, rgba: Vec<u8>) -> Result<Frame> {
        ensure!(width > 0 && height > 0, "frame must not be empty");
        ensure!(
            rgba.len() == width as usize * height as usize * 4,
            "frame of {width}x{height} needs {} bytes, got {}",
            width as usize * height as usize * 4,
            rgba.len()
        );
        Ok(Frame { width, height, rgba })
    }

    pub fn from_rgb(width: u32, height: u32, rgb: &[u8]) -> Result<Frame> {
        ensure!(rgb.len() == width as usize * height as usize * 3, "rgb buffer has the wrong size");
        let mut rgba = Vec::with_capacity(rgb.len() / 3 * 4);
        for px in rgb.as_chunks::<3>().0 {
            rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
        }
        Frame::new(width, height, rgba)
    }

    pub fn to_rgb(&self) -> Vec<u8> {
        let mut rgb = Vec::with_capacity(self.rgba.len() / 4 * 3);
        for px in self.rgba.as_chunks::<4>().0 {
            rgb.extend_from_slice(&px[..3]);
        }
        rgb
    }

    pub fn pixel(&self, x: u32, y: u32) -> [u8; 4] {
        let i = (y as usize * self.width as usize + x as usize) * 4;
        [self.rgba[i], self.rgba[i + 1], self.rgba[i + 2], self.rgba[i + 3]]
    }
}
