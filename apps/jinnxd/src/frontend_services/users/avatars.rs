//! The 256 × 256 JPEG profile picture every avatar source saves: the centre
//! square of the picture, scaled, on an opaque background.
use std::{io::Cursor, path::Path};

pub(super) const SIZE: usize = 256;
const QUALITY: u8 = 90;
/// JPEG decodes at 1/8 steps down to at least twice the output size.
const DECODE_SIDE: usize = SIZE * 2;
/// Decoded pixels allowed; larger images are refused.
const MAX_DECODE_PIXELS: usize = 25_000_000;
const WHITE: u32 = 0xffffff;

/// Straight-alpha RGBA pictures, `width` × `height`.
pub(super) struct Rgba<'a> {
    pub pixels: &'a [u8],
    pub width: usize,
    pub height: usize,
}

/// `picture` over `background` (0xRRGGBB), centre-cropped, scaled and
/// encoded.
pub(super) fn from_rgba(picture: &Rgba<'_>, background: u32) -> Result<Vec<u8>, String> {
    let rgb = over(picture, background);
    encode(&square(&rgb, picture.width, picture.height))
}

/// A PNG or JPEG file turned upright by its EXIF orientation, transparency on
/// white. The error is the reason, for the log.
pub(super) fn from_file(path: &Path) -> Result<Vec<u8>, String> {
    let encoded = std::fs::read(path).map_err(|error| error.to_string())?;
    let (pixels, width, height) = if encoded.starts_with(b"\x89PNG\r\n\x1a\n") {
        png(Cursor::new(&encoded))?
    } else if encoded.starts_with(&[0xff, 0xd8]) {
        jpeg(Cursor::new(&encoded))?
    } else {
        return Err("neither PNG nor JPEG".into());
    };
    let picture = Rgba {
        pixels: &pixels,
        width,
        height,
    };
    from_rgba(&picture, WHITE)
}

fn png(reader: Cursor<&Vec<u8>>) -> Result<(Vec<u8>, usize, usize), String> {
    let mut decoder = png::Decoder::new(reader);
    decoder.set_transformations(png::Transformations::normalize_to_color8());
    let mut reader = decoder.read_info().map_err(|e| e.to_string())?;
    let info = reader.info();
    let (width, height) = (info.width as usize, info.height as usize);
    check_size(width, height)?;
    let mut buffer = vec![0; reader.output_buffer_size().ok_or("PNG size overflow")?];
    let frame = reader.next_frame(&mut buffer).map_err(|e| e.to_string())?;
    let samples = &buffer[..frame.buffer_size()];
    let mut rgba = Vec::with_capacity(width * height * 4);
    match frame.color_type {
        png::ColorType::Rgba => rgba.extend_from_slice(samples),
        png::ColorType::Rgb => {
            for p in samples.chunks_exact(3) {
                rgba.extend_from_slice(&[p[0], p[1], p[2], 255]);
            }
        }
        png::ColorType::GrayscaleAlpha => {
            for p in samples.chunks_exact(2) {
                rgba.extend_from_slice(&[p[0], p[0], p[0], p[1]]);
            }
        }
        png::ColorType::Grayscale => {
            for &v in samples {
                rgba.extend_from_slice(&[v, v, v, 255]);
            }
        }
        png::ColorType::Indexed => return Err("indexed PNG output".into()),
    }
    Ok((rgba, width, height))
}

fn jpeg(reader: Cursor<&Vec<u8>>) -> Result<(Vec<u8>, usize, usize), String> {
    let mut decoder = jpeg_decoder::Decoder::new(reader);
    decoder.read_info().map_err(|e| e.to_string())?;
    let info = decoder.info().ok_or("no JPEG frame")?;
    let (width, height) = (usize::from(info.width), usize::from(info.height));
    // Only a sequential JPEG decodes at a smaller scale: a progressive one
    // keeps its coefficients and a lossless one its samples at full size,
    // so their full size is held to the decode limit.
    if info.coding_process != jpeg_decoder::CodingProcess::DctSequential {
        check_size(width, height)?;
    }
    let side = width.min(height);
    let (width, height) = if side > DECODE_SIDE {
        let scaled = |length: usize| u16::try_from(length * DECODE_SIDE / side).unwrap_or(u16::MAX);
        let (width, height) = decoder
            .scale(scaled(width), scaled(height))
            .map_err(|e| e.to_string())?;
        (usize::from(width), usize::from(height))
    } else {
        (width, height)
    };
    // The size is refused before anything is decoded; the decoder's own
    // limit (four bytes a pixel) holds its output to the same size.
    check_size(width, height)?;
    decoder.set_max_decoding_buffer_size(MAX_DECODE_PIXELS * 4);
    let pixels = decoder.decode().map_err(|e| e.to_string())?;
    let info = decoder.info().ok_or("no JPEG frame")?;
    let (width, height) = (usize::from(info.width), usize::from(info.height));
    let mut rgba = Vec::with_capacity(width * height * 4);
    match info.pixel_format {
        jpeg_decoder::PixelFormat::L8 => {
            for &v in &pixels {
                rgba.extend_from_slice(&[v, v, v, 255]);
            }
        }
        jpeg_decoder::PixelFormat::L16 => {
            for p in pixels.chunks_exact(2) {
                rgba.extend_from_slice(&[p[0], p[0], p[0], 255]);
            }
        }
        jpeg_decoder::PixelFormat::RGB24 => {
            for p in pixels.chunks_exact(3) {
                rgba.extend_from_slice(&[p[0], p[1], p[2], 255]);
            }
        }
        // Adobe's inverted CMYK, as Photoshop writes it.
        jpeg_decoder::PixelFormat::CMYK32 => {
            for p in pixels.chunks_exact(4) {
                let ink = |c: u8| (u16::from(c) * u16::from(p[3]) / 255) as u8;
                rgba.extend_from_slice(&[ink(p[0]), ink(p[1]), ink(p[2]), 255]);
            }
        }
    }
    let orientation = decoder.exif_data().map_or(1, orientation);
    Ok(orient(rgba, width, height, orientation))
}

fn check_size(width: usize, height: usize) -> Result<(), String> {
    if width == 0 || height == 0 || width.saturating_mul(height) > MAX_DECODE_PIXELS {
        Err(format!("{width} × {height} pixels"))
    } else {
        Ok(())
    }
}

/// The EXIF orientation (1 to 8) in TIFF data, 1 when absent.
fn orientation(tiff: &[u8]) -> u16 {
    let little = match tiff.get(..2) {
        Some(b"II") => true,
        Some(b"MM") => false,
        _ => return 1,
    };
    let u16_at = |at: usize| {
        let bytes: [u8; 2] = tiff.get(at..at + 2)?.try_into().ok()?;
        Some(if little {
            u16::from_le_bytes(bytes)
        } else {
            u16::from_be_bytes(bytes)
        })
    };
    let u32_at = |at: usize| {
        let bytes: [u8; 4] = tiff.get(at..at + 4)?.try_into().ok()?;
        Some(if little {
            u32::from_le_bytes(bytes)
        } else {
            u32::from_be_bytes(bytes)
        })
    };
    let Some(directory) = u32_at(4).map(|offset| offset as usize) else {
        return 1;
    };
    let count = u16_at(directory).unwrap_or(0);
    (0..usize::from(count))
        .map(|index| directory + 2 + index * 12)
        .find(|&entry| u16_at(entry) == Some(0x0112))
        .and_then(|entry| u16_at(entry + 8))
        .filter(|value| (1..=8).contains(value))
        .unwrap_or(1)
}

/// The picture as it is meant to be seen: stored pixels turned by the EXIF
/// orientation.
fn orient(rgba: Vec<u8>, width: usize, height: usize, orientation: u16) -> (Vec<u8>, usize, usize) {
    if orientation == 1 {
        return (rgba, width, height);
    }
    let swap = orientation >= 5;
    let (out_width, out_height) = if swap {
        (height, width)
    } else {
        (width, height)
    };
    let mut out = vec![0; rgba.len()];
    for y in 0..out_height {
        for x in 0..out_width {
            // The stored pixel shown at (x, y).
            let (sx, sy) = match orientation {
                2 => (width - 1 - x, y),
                3 => (width - 1 - x, height - 1 - y),
                4 => (x, height - 1 - y),
                5 => (y, x),
                6 => (y, height - 1 - x),
                7 => (width - 1 - y, height - 1 - x),
                _ => (width - 1 - y, x),
            };
            let from = (sy * width + sx) * 4;
            let to = (y * out_width + x) * 4;
            out[to..to + 4].copy_from_slice(&rgba[from..from + 4]);
        }
    }
    (out, out_width, out_height)
}

/// Opaque RGB: the picture over the background colour.
fn over(picture: &Rgba<'_>, background: u32) -> Vec<u8> {
    let back = [
        (background >> 16) as u8,
        (background >> 8) as u8,
        background as u8,
    ];
    let mut rgb = Vec::with_capacity(picture.width * picture.height * 3);
    for p in picture.pixels[..picture.width * picture.height * 4].chunks_exact(4) {
        let alpha = u32::from(p[3]);
        for channel in 0..3 {
            let mixed = u32::from(p[channel]) * alpha + u32::from(back[channel]) * (255 - alpha);
            rgb.push(((mixed + 127) / 255) as u8);
        }
    }
    rgb
}

/// The centre square of `rgb`, scaled to SIZE × SIZE by area averaging.
fn square(rgb: &[u8], width: usize, height: usize) -> Vec<u8> {
    let side = width.min(height);
    let (left, top) = ((width - side) / 2, (height - side) / 2);
    let weights = weights(side);
    let mut columns = vec![0f32; SIZE * side * 3];
    for y in 0..side {
        let row = &rgb[((top + y) * width + left) * 3..];
        for (x, taps) in weights.iter().enumerate() {
            for &(source, weight) in taps {
                for channel in 0..3 {
                    columns[(y * SIZE + x) * 3 + channel] +=
                        row[source * 3 + channel] as f32 * weight;
                }
            }
        }
    }
    let mut out = vec![0; SIZE * SIZE * 3];
    for (y, taps) in weights.iter().enumerate() {
        for x in 0..SIZE {
            for channel in 0..3 {
                let value: f32 = taps
                    .iter()
                    .map(|&(source, weight)| columns[(source * SIZE + x) * 3 + channel] * weight)
                    .sum();
                out[(y * SIZE + x) * 3 + channel] = value.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

/// For each output index, the source indices it covers and their shares.
fn weights(side: usize) -> Vec<Vec<(usize, f32)>> {
    let scale = side as f32 / SIZE as f32;
    (0..SIZE)
        .map(|index| {
            let (start, end) = (index as f32 * scale, (index + 1) as f32 * scale);
            let first = start.floor() as usize;
            let last = (end.ceil() as usize).min(side);
            (first..last)
                .map(|source| {
                    let covered =
                        (end.min(source as f32 + 1.0) - start.max(source as f32)).max(0.0);
                    (source, covered / scale)
                })
                .collect()
        })
        .collect()
}

fn encode(rgb: &[u8]) -> Result<Vec<u8>, String> {
    let mut jpeg = Vec::new();
    jpeg_encoder::Encoder::new(&mut jpeg, QUALITY)
        .encode(rgb, SIZE as u16, SIZE as u16, jpeg_encoder::ColorType::Rgb)
        .map_err(|error| error.to_string())?;
    Ok(jpeg)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tall_picture_keeps_its_centre_on_the_background() {
        // 2 × 4: transparent top and bottom rows, red and blue in the centre.
        let mut pixels = vec![0; 2 * 4 * 4];
        pixels[8..16].copy_from_slice(&[255, 0, 0, 255, 255, 0, 0, 255]);
        pixels[16..24].copy_from_slice(&[0, 0, 255, 255, 0, 0, 255, 255]);
        let picture = Rgba {
            pixels: &pixels,
            width: 2,
            height: 4,
        };
        let rgb = square(&over(&picture, 0x00ff00), 2, 4);
        assert_eq!(&rgb[..3], &[255, 0, 0]);
        assert_eq!(&rgb[(SIZE * SIZE - 1) * 3..], &[0, 0, 255]);
        let jpeg = from_rgba(&picture, 0x00ff00).unwrap();
        assert_eq!(&jpeg[..2], &[0xff, 0xd8]);
    }

    #[test]
    fn the_exif_orientation_turns_the_picture_upright() {
        let mut tiff = b"MM\0\x2a\0\0\0\x08\0\x01".to_vec();
        tiff.extend([0x01, 0x12, 0, 3, 0, 0, 0, 1, 0, 6, 0, 0]);
        assert_eq!(orientation(&tiff), 6);
        assert_eq!(orientation(b"II*\0"), 1);
        // 2 × 1, stored left to right A B; orientation 6 shows it turned
        // clockwise: A above B.
        let (out, width, height) = orient(vec![1, 1, 1, 1, 2, 2, 2, 2], 2, 1, 6);
        assert_eq!((width, height), (1, 2));
        assert_eq!(out, [1, 1, 1, 1, 2, 2, 2, 2]);
        let (out, ..) = orient(vec![1, 1, 1, 1, 2, 2, 2, 2], 2, 1, 8);
        assert_eq!(out, [2, 2, 2, 2, 1, 1, 1, 1]);
    }

    /// A JPEG of only a frame header declaring `side` × `side` pixels.
    fn header(marker: u8, side: u16) -> Vec<u8> {
        let mut jpeg = vec![0xff, 0xd8, 0xff, marker, 0, 17, 8];
        jpeg.extend(side.to_be_bytes());
        jpeg.extend(side.to_be_bytes());
        jpeg.extend([3, 1, 0x11, 0, 2, 0x11, 0, 3, 0x11, 0]);
        jpeg.extend([0xff, 0xda, 0, 12, 3, 1, 0, 2, 0, 3, 0, 0, 63, 0]);
        jpeg
    }

    #[test]
    fn an_oversized_jpeg_is_refused_from_its_header() {
        // Baseline decodes at 1/8 size, still above the limit.
        let baseline = jpeg(Cursor::new(&header(0xc0, u16::MAX)));
        assert_eq!(baseline.unwrap_err(), "8192 × 8192 pixels");
        // Progressive keeps its coefficients at full size.
        let progressive = jpeg(Cursor::new(&header(0xc2, u16::MAX)));
        assert_eq!(progressive.unwrap_err(), "65535 × 65535 pixels");
        // Lossless ignores the scale.
        let lossless = jpeg(Cursor::new(&header(0xc3, u16::MAX)));
        assert_eq!(lossless.unwrap_err(), "65535 × 65535 pixels");
        let fits = jpeg(Cursor::new(&header(0xc2, 4000)));
        assert!(!fits.unwrap_err().ends_with("pixels"));
    }
}
