//! The firmware's character avatars: every `chara*.szs` file in the RomFS of
//! system archive 0x010000000000080A, Yaz0-compressed 256 × 256 premultiplied
//! RGBA.
use super::avatars::SIZE;
use jinnxd_filesystem::{DirectoryMode, EntryType, FileSystem, OpenMode};
use std::sync::Arc;

pub(in crate::frontend_services) const ARCHIVE: u64 = 0x010000000000080A;
const PICTURE_BYTES: usize = SIZE * SIZE * 4;

/// A firmware avatar: straight-alpha RGBA, and the same as a TGA picture for
/// the screens.
pub(super) struct SwitchAvatar {
    pub rgba: Vec<u8>,
    pub tga: Arc<[u8]>,
}

/// The avatars of `romfs` in its enumeration order, depth first; files that
/// do not decode to a 256 × 256 picture are skipped.
pub(super) fn avatars(romfs: &dyn FileSystem) -> Vec<SwitchAvatar> {
    let mut files = Vec::new();
    walk(romfs, "/", &mut files);
    files
        .iter()
        .filter(|path| path.contains("chara") && path.contains("szs"))
        .filter_map(|path| read(romfs, path))
        .filter_map(|compressed| yaz0(&compressed))
        .filter(|rgba| rgba.len() == PICTURE_BYTES)
        .map(|rgba| {
            let rgba = unpremultiply(&rgba);
            let tga = tga(&rgba).into();
            SwitchAvatar { rgba, tga }
        })
        .collect()
}

fn walk(romfs: &dyn FileSystem, directory: &str, files: &mut Vec<String>) {
    let Ok(mut listing) = romfs.open_directory(directory, DirectoryMode::ALL) else {
        return;
    };
    let mut entries = Vec::new();
    while let Ok(batch) = listing.read(64)
        && !batch.is_empty()
    {
        entries.extend(batch);
    }
    for entry in entries {
        let name = String::from_utf8_lossy(&entry.name);
        let path = format!("{directory}{name}");
        match entry.kind {
            EntryType::File => files.push(path),
            EntryType::Directory => walk(romfs, &format!("{path}/"), files),
        }
    }
}

fn read(romfs: &dyn FileSystem, path: &str) -> Option<Vec<u8>> {
    let file = romfs.open_file(path, OpenMode::READ).ok()?;
    let mut bytes = vec![0; usize::try_from(file.size().ok()?).ok()?];
    let mut offset = 0;
    while offset < bytes.len() {
        match file.read(offset as i64, &mut bytes[offset..]).ok()? {
            0 => return None,
            count => offset += count,
        }
    }
    Some(bytes)
}

/// Decompresses Yaz0: a 16-byte header with the decoded length, then groups
/// of a flag byte and eight literals or back references.
fn yaz0(input: &[u8]) -> Option<Vec<u8>> {
    if input.get(..4)? != b"Yaz0" {
        return None;
    }
    let length = u32::from_be_bytes(input.get(4..8)?.try_into().ok()?) as usize;
    if length > PICTURE_BYTES {
        return None;
    }
    let mut output = Vec::with_capacity(length);
    let mut at = 16;
    let mut next = || {
        let byte = *input.get(at)?;
        at += 1;
        Some(byte)
    };
    while output.len() < length {
        let header = next()?;
        for bit in (0..8).rev() {
            if output.len() >= length {
                break;
            }
            if header >> bit & 1 != 0 {
                output.push(next()?);
                continue;
            }
            let (first, second) = (next()?, next()?);
            let distance = (usize::from(first & 0xf) << 8 | usize::from(second)) + 1;
            let count = match first >> 4 {
                0 => usize::from(next()?) + 0x12,
                short => usize::from(short) + 2,
            };
            let start = output.len().checked_sub(distance)?;
            for index in 0..count.min(length - output.len()) {
                output.push(output[start + index]);
            }
        }
    }
    Some(output)
}

/// Straight RGBA from premultiplied RGBA, rounded; a zero alpha channel gives
/// 0, 0, 0, 0.
fn unpremultiply(rgba: &[u8]) -> Vec<u8> {
    let mut straight = vec![0; rgba.len()];
    for (from, to) in rgba.chunks_exact(4).zip(straight.chunks_exact_mut(4)) {
        let alpha = u32::from(from[3]);
        if alpha == 0 {
            continue;
        }
        for channel in 0..3 {
            to[channel] = ((u32::from(from[channel]) * 255 + alpha / 2) / alpha).min(255) as u8;
        }
        to[3] = from[3];
    }
    straight
}

/// An uncompressed 32-bit top-left TGA of a SIZE × SIZE straight-alpha
/// picture, which the UI registers as a texture.
fn tga(rgba: &[u8]) -> Vec<u8> {
    let mut tga = Vec::with_capacity(18 + rgba.len());
    tga.extend([0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    tga.extend((SIZE as u16).to_le_bytes());
    tga.extend((SIZE as u16).to_le_bytes());
    tga.extend([32, 0x28]);
    for pixel in rgba.chunks_exact(4) {
        tga.extend([pixel[2], pixel[1], pixel[0], pixel[3]]);
    }
    tga
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn yaz0_copies_literals_and_overlapping_back_references() {
        let mut input = b"Yaz0".to_vec();
        input.extend(7u32.to_be_bytes());
        input.extend([0; 8]);
        // Two literals, then a reference two back for five bytes.
        input.extend([0b1100_0000, b'a', b'b', 0x30, 0x01]);
        assert_eq!(yaz0(&input).unwrap(), b"abababa");
        assert!(yaz0(b"Yaz1").is_none());
    }

    #[test]
    fn premultiplied_colour_comes_back_straight() {
        assert_eq!(
            unpremultiply(&[64, 32, 0, 128, 9, 9, 9, 0]),
            [128, 64, 0, 128, 0, 0, 0, 0]
        );
    }
}
