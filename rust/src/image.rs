use std::fs;
use std::io;
use std::path::Path;

use crate::layers::Tensor3D;

pub const TARGET_HEIGHT: usize = 64;

pub fn preprocess_grayscale(gray: &[u8], width: usize, height: usize) -> Tensor3D {
    let mut min_v = 255u8;
    let mut max_v = 0u8;
    for &p in gray {
        if p < min_v { min_v = p; }
        if p > max_v { max_v = p; }
    }
    let thresh = ((min_v as u16 + max_v as u16) / 2) as u8;

    let mut x0 = width;
    let mut y0 = height;
    let mut x1 = 0usize;
    let mut y1 = 0usize;
    let mut found_ink = false;

    for y in 0..height {
        for x in 0..width {
            if gray[y * width + x] < thresh {
                found_ink = true;
                if x < x0 { x0 = x; }
                if y < y0 { y0 = y; }
                if x > x1 { x1 = x; }
                if y > y1 { y1 = y; }
            }
        }
    }

    let (cx0, cy0, cx1, cy1) = if found_ink && x1 > x0 && y1 > y0 {
        let box_h = y1 - y0 + 1;
        let pad = (box_h / 6).max(6);
        (
            x0.saturating_sub(pad),
            y0.saturating_sub(pad),
            (x1 + pad + 1).min(width),
            (y1 + pad + 1).min(height),
        )
    } else {
        (0, 0, width, height)
    };

    let crop_w = (cx1 - cx0).max(1);
    let crop_h = (cy1 - cy0).max(1);

    let scale = TARGET_HEIGHT as f32 / crop_h as f32;
    let scaled_w = ((crop_w as f32 * scale).round() as usize).max(16);
    let padded_w = ((scaled_w + 3) / 4) * 4;

    let mut tensor = Tensor3D::zeros(1, TARGET_HEIGHT, padded_w);

    for dy in 0..TARGET_HEIGHT {
        let sy = (dy as f32 + 0.5) / scale - 0.5;
        let y_low = (sy.floor() as isize).clamp(0, crop_h as isize - 1) as usize;
        let y_high = (y_low + 1).min(crop_h - 1);
        let wy = (sy - y_low as f32).clamp(0.0, 1.0);

        for dx in 0..scaled_w {
            let sx = (dx as f32 + 0.5) / scale - 0.5;
            let x_low = (sx.floor() as isize).clamp(0, crop_w as isize - 1) as usize;
            let x_high = (x_low + 1).min(crop_w - 1);
            let wx = (sx - x_low as f32).clamp(0.0, 1.0);

            let p00 = gray[(cy0 + y_low) * width + (cx0 + x_low)] as f32;
            let p01 = gray[(cy0 + y_low) * width + (cx0 + x_high)] as f32;
            let p10 = gray[(cy0 + y_high) * width + (cx0 + x_low)] as f32;
            let p11 = gray[(cy0 + y_high) * width + (cx0 + x_high)] as f32;

            let top = p00 * (1.0 - wx) + p01 * wx;
            let bot = p10 * (1.0 - wx) + p11 * wx;
            let val = top * (1.0 - wy) + bot * wy;

            let norm = ((255.0 - val) / 255.0).clamp(0.0, 1.0);
            tensor.set(0, dy, dx, norm);
        }
    }

    tensor
}

pub fn load_pgm<P: AsRef<Path>>(path: P) -> io::Result<(Vec<u8>, usize, usize)> {
    let data = fs::read(path)?;
    let mut idx = 0;

    fn next_token(buf: &[u8], pos: &mut usize) -> Option<String> {
        while *pos < buf.len() {
            if buf[*pos] == b'#' {
                while *pos < buf.len() && buf[*pos] != b'\n' {
                    *pos += 1;
                }
            } else if buf[*pos].is_ascii_whitespace() {
                *pos += 1;
            } else {
                break;
            }
        }
        let start = *pos;
        while *pos < buf.len() && !buf[*pos].is_ascii_whitespace() {
            *pos += 1;
        }
        if start < *pos {
            Some(String::from_utf8_lossy(&buf[start..*pos]).into_owned())
        } else {
            None
        }
    }

    let magic = next_token(&data, &mut idx).ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "Empty PGM"))?;
    let w: usize = next_token(&data, &mut idx)
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "Invalid PGM width"))?;
    let h: usize = next_token(&data, &mut idx)
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "Invalid PGM height"))?;
    let _maxval: usize = next_token(&data, &mut idx)
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "Invalid PGM maxval"))?;

    if magic == "P5" {
        if idx < data.len() {
            idx += 1;
        }
        if idx + w * h > data.len() {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "Truncated P5 pixel buffer"));
        }
        Ok((data[idx..idx + w * h].to_vec(), w, h))
    } else if magic == "P2" {
        let mut pixels = Vec::with_capacity(w * h);
        for _ in 0..(w * h) {
            let v: u8 = next_token(&data, &mut idx)
                .and_then(|s| s.parse().ok())
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "Invalid P2 pixel"))?;
            pixels.push(v);
        }
        Ok((pixels, w, h))
    } else {
        Err(io::Error::new(io::ErrorKind::InvalidData, format!("Unsupported PGM format: {}", magic)))
    }
}
