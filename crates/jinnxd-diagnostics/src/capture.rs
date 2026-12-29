//! PNG screenshot output for the existing completed-game-frame capture callback.
mod worker;
use std::{
    fs::{self, File},
    io::{self, BufWriter},
    path::{Path, PathBuf},
};
pub use worker::{ScreenshotSink, ScreenshotWriter};
struct CapturePixels<'a> {
    pub width: u32,
    pub height: u32,
    pub data: &'a [u8],
    pub bgra: bool,
    pub flip_x: bool,
    pub flip_y: bool,
}
pub fn screenshot_path(directory: &Path, application_name: &str) -> PathBuf {
    let name = application_name
        .chars()
        .map(|c| {
            if matches!(c, '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|') || c.is_control() {
                '_'
            } else {
                c
            }
        })
        .collect::<String>();
    directory.join(format!(
        "{name}_{}.png",
        chrono::Local::now().format("%Y-%m-%d_%H-%M-%S")
    ))
}
fn save_png(path: &Path, pixels: CapturePixels<'_>) -> io::Result<()> {
    let width = pixels.width as usize;
    let height = pixels.height as usize;
    let size = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(4))
        .ok_or(io::ErrorKind::InvalidInput)?;
    if size == 0 || size != pixels.data.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "invalid game capture dimensions or byte count",
        ));
    }
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let mut rgba = Vec::new();
    rgba.try_reserve_exact(size).map_err(io::Error::other)?;
    rgba.resize(size, 0);
    for y in 0..height {
        for x in 0..width {
            let sx = if pixels.flip_x { width - x - 1 } else { x };
            let sy = if pixels.flip_y { height - y - 1 } else { y };
            let source = &pixels.data[(sy * width + sx) * 4..][..4];
            let target = &mut rgba[(y * width + x) * 4..][..4];
            // Premultiplied pixels are drawn over an opaque black canvas.
            target.copy_from_slice(&[
                source[if pixels.bgra { 2 } else { 0 }],
                source[1],
                source[if pixels.bgra { 0 } else { 2 }],
                255,
            ]);
        }
    }
    let mut encoder = png::Encoder::new(
        BufWriter::new(File::create(path)?),
        pixels.width,
        pixels.height,
    );
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header().map_err(io::Error::other)?;
    writer.write_image_data(&rgba).map_err(io::Error::other)?;
    writer.finish().map_err(io::Error::other)
}

/// Converts the packed game-frame formats before PNG encoding.
/// The capture's retained-copy reservation remains alive for the entire read.
fn save_guest_capture(path: &Path, capture: &jinnxd_vulkan::GameCapture) -> io::Result<()> {
    use ash::vk::Format;
    let bgra = matches!(
        capture.format,
        Format::B8G8R8A8_UNORM | Format::B8G8R8A8_SRGB
    );
    if bgra
        || matches!(
            capture.format,
            Format::R8G8B8A8_UNORM | Format::R8G8B8A8_SRGB
        )
    {
        return save_png(
            path,
            CapturePixels {
                width: capture.width,
                height: capture.height,
                data: capture.data(),
                bgra,
                flip_x: capture.flip_x,
                flip_y: capture.flip_y,
            },
        );
    }
    let pixels = unpack_pixels(
        capture.width,
        capture.height,
        capture.format,
        capture.data(),
    )?;
    save_png(
        path,
        CapturePixels {
            width: capture.width,
            height: capture.height,
            data: &pixels,
            bgra: false,
            flip_x: capture.flip_x,
            flip_y: capture.flip_y,
        },
    )
}
fn unpack_pixels(
    width: u32,
    height: u32,
    format: ash::vk::Format,
    data: &[u8],
) -> io::Result<Vec<u8>> {
    use ash::vk::Format;
    let count = (width as usize)
        .checked_mul(height as usize)
        .ok_or(io::ErrorKind::InvalidInput)?;
    if count == 0 || count.checked_mul(2) != Some(data.len()) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "invalid packed capture dimensions or byte count",
        ));
    }
    if !matches!(
        format,
        Format::R5G6B5_UNORM_PACK16
            | Format::B5G6R5_UNORM_PACK16
            | Format::R4G4B4A4_UNORM_PACK16
            | Format::B4G4R4A4_UNORM_PACK16
            | Format::A4B4G4R4_UNORM_PACK16_EXT
            | Format::A4R4G4B4_UNORM_PACK16_EXT
    ) {
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            format!("unsupported native screenshot format {format:?}"),
        ));
    }
    let mut pixels = Vec::new();
    pixels
        .try_reserve_exact(count.checked_mul(4).ok_or(io::ErrorKind::InvalidInput)?)
        .map_err(io::Error::other)?;
    for pixel in data.chunks_exact(2) {
        let value = u16::from_le_bytes(pixel.try_into().unwrap());
        let rgba = match format {
            Format::R5G6B5_UNORM_PACK16 => [
                expand5(value >> 11),
                expand6(value >> 5),
                expand5(value),
                255,
            ],
            Format::B5G6R5_UNORM_PACK16 => [
                expand5(value),
                expand6(value >> 5),
                expand5(value >> 11),
                255,
            ],
            Format::R4G4B4A4_UNORM_PACK16 => [
                expand4(value >> 12),
                expand4(value >> 8),
                expand4(value >> 4),
                expand4(value),
            ],
            Format::B4G4R4A4_UNORM_PACK16 => [
                expand4(value >> 4),
                expand4(value >> 8),
                expand4(value >> 12),
                expand4(value),
            ],
            Format::A4B4G4R4_UNORM_PACK16_EXT => [
                expand4(value),
                expand4(value >> 4),
                expand4(value >> 8),
                expand4(value >> 12),
            ],
            Format::A4R4G4B4_UNORM_PACK16_EXT => [
                expand4(value >> 8),
                expand4(value >> 4),
                expand4(value),
                expand4(value >> 12),
            ],
            _ => unreachable!("validated packed capture format"),
        };
        pixels.extend_from_slice(&rgba);
    }
    Ok(pixels)
}
fn expand4(value: u16) -> u8 {
    ((value & 15) * 17) as u8
}
fn expand5(value: u16) -> u8 {
    let value = (value & 31) as u8;
    (value << 3) | (value >> 2)
}
fn expand6(value: u16) -> u8 {
    let value = (value & 63) as u8;
    (value << 2) | (value >> 4)
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::io::BufReader;
    #[test]
    fn screenshot_preserves_bgra_flips_and_opaque_black_composition() {
        let dir = crate::test_support::Directory::new();
        let path = dir.0.join("capture.png");
        save_png(
            &path,
            CapturePixels {
                width: 2,
                height: 1,
                data: &[1, 2, 3, 128, 4, 5, 6, 255],
                bgra: true,
                flip_x: true,
                flip_y: false,
            },
        )
        .unwrap();
        let decoder = png::Decoder::new(BufReader::new(fs::File::open(path).unwrap()));
        let mut reader = decoder.read_info().unwrap();
        let mut bytes = vec![0; reader.output_buffer_size().unwrap()];
        let frame = reader.next_frame(&mut bytes).unwrap();
        assert_eq!(&bytes[..frame.buffer_size()], &[6, 5, 4, 255, 3, 2, 1, 255]);
    }

    #[test]
    fn native_pixels_keep_channel_order_and_alpha() {
        assert_eq!(
            unpack_pixels(
                1,
                1,
                ash::vk::Format::R5G6B5_UNORM_PACK16,
                &0xf800u16.to_le_bytes()
            )
            .unwrap(),
            [255, 0, 0, 255]
        );
        assert_eq!(
            unpack_pixels(
                1,
                1,
                ash::vk::Format::A4B4G4R4_UNORM_PACK16_EXT,
                &0x8421u16.to_le_bytes()
            )
            .unwrap(),
            [17, 34, 68, 136]
        );
    }
}
