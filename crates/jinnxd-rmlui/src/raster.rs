//! Bounded decoding at the file-texture boundary. Pixels are top-origin,
//! premultiplied sRGB RGBA8, matching generated RmlUi textures.
use super::{Error, Result, Texture};
use std::io::Cursor;
const MAX_ENCODED: usize = 16 * 1024 * 1024;
const MAX_DIMENSION: u32 = 4096;
const MAX_PIXELS: usize = 16 * 1024 * 1024;
fn size(width: u32, height: u32) -> Result<usize> {
    if width == 0 || height == 0 || width > MAX_DIMENSION || height > MAX_DIMENSION {
        return Err(Error("raster dimensions outside 1..4096".into()));
    }
    (width as usize)
        .checked_mul(height as usize)
        .filter(|&n| n <= MAX_PIXELS)
        .ok_or_else(|| Error("raster pixel limit exceeded".into()))
}
impl Texture {
    /// Decode PNG, JPEG, or uncompressed 24/32-bit true-color TGA.
    pub fn decode(encoded: &[u8]) -> Result<Self> {
        if encoded.is_empty() || encoded.len() > MAX_ENCODED {
            return Err(Error("raster encoded size outside limit".into()));
        }
        let (width, height, mut rgba) = if encoded.starts_with(b"\x89PNG\r\n\x1a\n") {
            let mut decoder = png::Decoder::new(Cursor::new(encoded));
            decoder.set_limits(png::Limits {
                bytes: MAX_PIXELS * 8,
            });
            decoder
                .set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
            let mut reader = decoder.read_info().map_err(decode_error)?;
            let info = reader.info();
            let count = size(info.width, info.height)?;
            let mut pixels = vec![
                0;
                reader
                    .output_buffer_size()
                    .ok_or_else(|| Error("PNG size overflow".into()))?
            ];
            let info = reader.next_frame(&mut pixels).map_err(decode_error)?;
            let mut rgba = Vec::with_capacity(count * 4);
            match info.color_type {
                png::ColorType::Rgba => rgba.extend_from_slice(&pixels[..info.buffer_size()]),
                png::ColorType::Rgb => {
                    for p in pixels[..info.buffer_size()].chunks_exact(3) {
                        rgba.extend_from_slice(&[p[0], p[1], p[2], 255]);
                    }
                }
                png::ColorType::Grayscale => {
                    for &v in &pixels[..info.buffer_size()] {
                        rgba.extend_from_slice(&[v, v, v, 255]);
                    }
                }
                png::ColorType::GrayscaleAlpha => {
                    for p in pixels[..info.buffer_size()].chunks_exact(2) {
                        rgba.extend_from_slice(&[p[0], p[0], p[0], p[1]]);
                    }
                }
                _ => return Err(Error("unsupported PNG pixels".into())),
            }
            (info.width, info.height, rgba)
        } else if encoded.starts_with(&[0xff, 0xd8]) {
            let mut decoder = jpeg_decoder::Decoder::new(Cursor::new(encoded));
            decoder.read_info().map_err(decode_error)?;
            let info = decoder
                .info()
                .ok_or_else(|| Error("missing JPEG dimensions".into()))?;
            let count = size(u32::from(info.width), u32::from(info.height))?;
            let pixels = decoder.decode().map_err(decode_error)?;
            let mut rgba = Vec::with_capacity(count * 4);
            match info.pixel_format {
                jpeg_decoder::PixelFormat::L8 => {
                    for v in pixels {
                        rgba.extend_from_slice(&[v, v, v, 255]);
                    }
                }
                jpeg_decoder::PixelFormat::RGB24 => {
                    for p in pixels.chunks_exact(3) {
                        rgba.extend_from_slice(&[p[0], p[1], p[2], 255]);
                    }
                }
                jpeg_decoder::PixelFormat::CMYK32 => {
                    for p in pixels.chunks_exact(4) {
                        let c = |v: u8| {
                            ((u16::from(255 - v) * u16::from(255 - p[3]) + 127) / 255) as u8
                        };
                        rgba.extend_from_slice(&[c(p[0]), c(p[1]), c(p[2]), 255]);
                    }
                }
                _ => return Err(Error("unsupported JPEG pixels".into())),
            }
            (u32::from(info.width), u32::from(info.height), rgba)
        } else {
            if encoded.len() < 18
                || encoded[1] != 0
                || encoded[2] != 2
                || !matches!(encoded[16], 24 | 32)
                || encoded[17] & 0xc0 != 0
            {
                return Err(Error(
                    "unsupported raster format (PNG, JPEG, true-color TGA required)".into(),
                ));
            }
            let width = u32::from(u16::from_le_bytes([encoded[12], encoded[13]]));
            let height = u32::from(u16::from_le_bytes([encoded[14], encoded[15]]));
            let count = size(width, height)?;
            let channels = usize::from(encoded[16] / 8);
            let start = 18 + usize::from(encoded[0]);
            let pixels = encoded
                .get(start..start + count * channels)
                .ok_or_else(|| Error("truncated TGA pixels".into()))?;
            let mut rgba = vec![0; count * 4];
            for y in 0..height as usize {
                for x in 0..width as usize {
                    let sx = if encoded[17] & 0x10 != 0 {
                        width as usize - 1 - x
                    } else {
                        x
                    };
                    let sy = if encoded[17] & 0x20 != 0 {
                        y
                    } else {
                        height as usize - 1 - y
                    };
                    let p = &pixels[(sy * width as usize + sx) * channels..];
                    rgba[(y * width as usize + x) * 4..][..4].copy_from_slice(&[
                        p[2],
                        p[1],
                        p[0],
                        if channels == 4 { p[3] } else { 255 },
                    ]);
                }
            }
            (width, height, rgba)
        };
        if rgba.len() != size(width, height)? * 4 {
            return Err(Error("decoded raster size mismatch".into()));
        }
        for p in rgba.chunks_exact_mut(4) {
            for c in 0..3 {
                p[c] = ((u16::from(p[c]) * u16::from(p[3]) + 127) / 255) as u8;
            }
        }
        Ok(Self {
            width,
            height,
            rgba,
        })
    }
}
fn decode_error(error: impl std::fmt::Display) -> Error {
    Error(format!("raster decode: {error}"))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn jpeg_rgb_gray_and_cmyk_colors() {
        for (encoded, want) in [
            (
                include_bytes!("../tests/fixtures/raster-rgb.jpg").as_slice(),
                [120, 60, 30, 255],
            ),
            (
                include_bytes!("../tests/fixtures/raster-gray.jpg").as_slice(),
                [90, 90, 90, 255],
            ),
            (
                include_bytes!("../tests/fixtures/raster-cmyk.jpg").as_slice(),
                [255, 127, 0, 255],
            ),
        ] {
            let texture = Texture::decode(encoded).unwrap();
            assert_eq!((texture.width, texture.height), (2, 2));
            for pixel in texture.rgba.chunks_exact(4) {
                for i in 0..4 {
                    assert!(
                        (i16::from(pixel[i]) - want[i]).abs() <= 2,
                        "{pixel:?} != {want:?}"
                    );
                }
            }
        }
    }
    #[test]
    fn tga_origin_channels_and_premultiplication() {
        for descriptor in [0, 0x10, 0x20, 0x30] {
            let mut bytes = vec![0; 18];
            bytes[2] = 2;
            bytes[12] = 2;
            bytes[14] = 2;
            bytes[16] = 32;
            bytes[17] = descriptor;
            bytes
                .extend_from_slice(&[10, 20, 100, 128, 0, 255, 0, 255, 255, 0, 0, 255, 1, 2, 3, 0]);
            let t = Texture::decode(&bytes).unwrap();
            let x = if descriptor & 0x10 != 0 { 1 } else { 0 };
            let y = if descriptor & 0x20 != 0 { 0 } else { 1 };
            assert_eq!(&t.rgba[(y * 2 + x) * 4..][..4], &[50, 10, 5, 128]);
            assert!(t.rgba.chunks_exact(4).any(|p| p == [0, 0, 0, 0]));
            bytes.pop();
            assert!(Texture::decode(&bytes).is_err());
        }
    }
    #[test]
    fn png_gray_alpha_and_limits() {
        let mut encoded = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut encoded, 2, 1);
            encoder.set_color(png::ColorType::GrayscaleAlpha);
            encoder.set_depth(png::BitDepth::Eight);
            encoder
                .write_header()
                .unwrap()
                .write_image_data(&[200, 128, 100, 0])
                .unwrap();
        }
        assert_eq!(
            Texture::decode(&encoded).unwrap().rgba,
            [100, 100, 100, 128, 0, 0, 0, 0]
        );
        assert!(Texture::decode(&encoded[..encoded.len() / 2]).is_err());
        assert!(size(4097, 1).is_err());
        assert!(size(0, 1).is_err());
        assert!(Texture::decode(&vec![0; MAX_ENCODED + 1]).is_err());
    }
}
