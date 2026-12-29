//! Bounded decompression and the SARC, NARC, Yaz0, gzip and U8 containers.
use super::scanner::{invalid, range, u16_at, u32_at};
use std::{collections::BTreeMap, io::Read};

fn u32_be(data: &[u8], offset: usize) -> Option<u32> {
    Some(u32::from_be_bytes(
        data.get(offset..offset.checked_add(4)?)?.try_into().ok()?,
    ))
}
fn u16_be(data: &[u8], offset: usize) -> Option<u16> {
    Some(u16::from_be_bytes(
        data.get(offset..offset.checked_add(2)?)?.try_into().ok()?,
    ))
}
pub(super) fn sarc(data: &[u8]) -> std::io::Result<Vec<&[u8]>> {
    if data.len() < 0x20 || data[6..8] != [0xff, 0xfe] {
        return Ok(vec![]);
    }
    let sfat = u16::from_le_bytes(data[4..6].try_into().unwrap()) as usize;
    if data.get(sfat..sfat + 4) != Some(b"SFAT") || sfat + 12 > data.len() {
        return Err(invalid("truncated SARC table"));
    }
    let count = u16::from_le_bytes(data[sfat + 6..sfat + 8].try_into().unwrap()) as usize;
    let nodes = sfat + u16::from_le_bytes(data[sfat + 4..sfat + 6].try_into().unwrap()) as usize;
    let base = u32_at(data, 12).unwrap() as u64;
    let mut files = Vec::new();
    for i in 0..count {
        let offset = nodes + i * 16;
        let Some((start, end)) = u32_at(data, offset + 8).zip(u32_at(data, offset + 12)) else {
            break;
        };
        if end >= start
            && let Some(file) = range(data, base + u64::from(start), u64::from(end - start))
        {
            files.push(file);
        }
    }
    Ok(files)
}

pub(super) fn yaz0(data: &[u8], maximum: usize) -> std::io::Result<Vec<u8>> {
    let size = usize::try_from(u32::from_be_bytes(
        data.get(4..8)
            .ok_or_else(|| invalid("Yaz0 header"))?
            .try_into()
            .unwrap(),
    ))
    .unwrap();
    if data.len() < 16 || size > maximum {
        return Err(invalid("Yaz0 size exceeds limit"));
    }
    let mut output = Vec::with_capacity(size);
    let mut source = 16;
    while output.len() < size {
        let header = *data
            .get(source)
            .ok_or_else(|| invalid("truncated Yaz0 group"))?;
        source += 1;
        for bit in (0..8).rev() {
            if output.len() == size {
                break;
            }
            let first = *data
                .get(source)
                .ok_or_else(|| invalid("truncated Yaz0 token"))?;
            source += 1;
            if header & (1 << bit) != 0 {
                output.push(first);
                continue;
            }
            let second = *data
                .get(source)
                .ok_or_else(|| invalid("truncated Yaz0 distance"))?;
            source += 1;
            let distance = (((first as usize & 15) << 8) | second as usize) + 1;
            let length = if first >> 4 == 0 {
                let extra = *data
                    .get(source)
                    .ok_or_else(|| invalid("truncated Yaz0 length"))?;
                source += 1;
                extra as usize + 0x12
            } else {
                (first >> 4) as usize + 2
            };
            if distance > output.len() {
                return Err(invalid("invalid Yaz0 distance"));
            }
            for _ in 0..length.min(size - output.len()) {
                output.push(output[output.len() - distance]);
            }
        }
    }
    Ok(output)
}

pub(super) fn decompress(
    data: &[u8],
    dictionaries: &BTreeMap<u32, Vec<u8>>,
    maximum: usize,
) -> std::io::Result<Vec<u8>> {
    use ruzstd::decoding::{Dictionary, FrameDecoder, StreamingDecoder};
    let mut frame = FrameDecoder::new();
    for dictionary in dictionaries.values() {
        frame
            .add_dict(
                Dictionary::decode_dict(dictionary)
                    .map_err(|_| invalid("invalid zstd dictionary"))?,
            )
            .map_err(|_| invalid("zstd dictionary"))?;
    }
    let decoder = StreamingDecoder::new_with_decoder(data, frame)
        .map_err(|_| invalid("invalid zstd frame"))?;
    let mut output = Vec::new();
    decoder.take(maximum as u64 + 1).read_to_end(&mut output)?;
    if output.len() > maximum {
        return Err(invalid("zstd output exceeds limit"));
    }
    Ok(output)
}

pub(super) fn read_bounded(stream: &mut impl Read, maximum: usize) -> std::io::Result<Vec<u8>> {
    let mut data = Vec::new();
    stream.take(maximum as u64 + 1).read_to_end(&mut data)?;
    if data.len() > maximum {
        return Err(invalid("shader scan file exceeds limit"));
    }
    Ok(data)
}

pub(super) fn gunzip(data: &[u8], maximum: usize) -> std::io::Result<Vec<u8>> {
    let mut decoder = flate2::read::MultiGzDecoder::new(data);
    let mut output = Vec::new();
    (&mut decoder)
        .take(maximum as u64 + 1)
        .read_to_end(&mut output)?;
    if output.len() > maximum {
        return Err(invalid("gzip output exceeds limit"));
    }
    Ok(output)
}

pub(super) fn u8_archive(data: &[u8]) -> std::io::Result<Vec<&[u8]>> {
    if data.len() < 0x20 || !data.starts_with(b"U\xaa8-") {
        return Ok(vec![]);
    }
    let root_off = u32_be(data, 4).unwrap() as usize;
    let header_size = u32_be(data, 8).unwrap() as usize;
    let data_off = u32_be(data, 12).unwrap() as usize;
    if root_off < 0x20
        || root_off.checked_add(12).is_none_or(|end| end > data.len())
        || root_off
            .checked_add(header_size)
            .is_none_or(|end| end > data.len())
        || data_off > data.len()
    {
        return Err(invalid("truncated U8 header"));
    }
    let total_nodes = u32_be(data, root_off + 8).unwrap() as usize;
    if total_nodes == 0
        || total_nodes > 1 << 20
        || total_nodes
            .checked_mul(12)
            .is_none_or(|bytes| bytes > header_size)
    {
        return Err(invalid("invalid U8 node table"));
    }
    let mut files = Vec::new();
    for i in 1..total_nodes {
        let node = root_off + i * 12;
        if data[node] != 0 {
            continue;
        }
        let offset = u32_be(data, node + 4).unwrap();
        let size = u32_be(data, node + 8).unwrap();
        if size > 0
            && let Some(file) = range(data, u64::from(offset), u64::from(size))
        {
            files.push(file);
        }
    }
    Ok(files)
}

/// Extracts entries from a Nintendo NARC (`NARC` + `BTAF`/`FATB` + `GMIF`/`FIMG`) archive.
pub(super) fn narc(data: &[u8]) -> std::io::Result<Vec<&[u8]>> {
    if data.len() < 0x1c || !data.starts_with(b"NARC") {
        return Ok(vec![]);
    }
    let big_endian = match data.get(4..6) {
        Some([0xfe, 0xff]) => false,
        Some([0xff, 0xfe]) => true,
        _ => return Ok(vec![]),
    };
    let read_u16 = |off: usize| -> Option<u16> {
        if big_endian {
            u16_be(data, off)
        } else {
            u16_at(data, off)
        }
    };
    let read_u32 = |off: usize| -> Option<u32> {
        if big_endian {
            u32_be(data, off)
        } else {
            u32_at(data, off)
        }
    };
    let header_size = read_u16(12).ok_or_else(|| invalid("truncated NARC header"))? as usize;
    let section_count = read_u16(14).ok_or_else(|| invalid("truncated NARC header"))? as usize;
    if header_size < 16 || header_size > data.len() || section_count == 0 || section_count > 16 {
        return Err(invalid("invalid NARC header"));
    }
    let mut pos = header_size;
    // The offset of the file allocation table's entries in `data`.
    let mut entries: Option<usize> = None;
    let mut entry_count = 0usize;
    let mut image_base: Option<usize> = None;
    let mut image_end = 0usize;
    for _ in 0..section_count {
        let Some(tag) = data.get(pos..pos + 4) else {
            return Err(invalid("truncated NARC section"));
        };
        let sec_size = read_u32(pos + 4).ok_or_else(|| invalid("truncated NARC section"))? as usize;
        if sec_size < 8 || pos.checked_add(sec_size).is_none_or(|end| end > data.len()) {
            return Err(invalid("invalid NARC section size"));
        }
        match tag {
            b"BTAF" | b"FATB" => {
                if sec_size < 12 {
                    return Err(invalid("truncated NARC FATB"));
                }
                let count = read_u32(pos + 8).unwrap_or(0) as usize;
                let table_bytes = count
                    .checked_mul(8)
                    .ok_or_else(|| invalid("NARC FATB overflow"))?;
                if 12usize
                    .checked_add(table_bytes)
                    .is_none_or(|n| n > sec_size)
                {
                    return Err(invalid("truncated NARC FATB table"));
                }
                entry_count = count;
                entries = Some(pos + 12);
            }
            b"GMIF" | b"FIMG" => {
                image_base = Some(pos + 8);
                image_end = pos + sec_size;
            }
            _ => {}
        }
        pos += sec_size;
    }
    let (Some(table), Some(base)) = (entries, image_base) else {
        return Ok(vec![]);
    };
    let mut files = Vec::with_capacity(entry_count.min(4096));
    for i in 0..entry_count {
        let start = read_u32(table + i * 8).unwrap_or(0) as usize;
        let end = read_u32(table + i * 8 + 4).unwrap_or(0) as usize;
        if end > start
            && let Some(abs_start) = base.checked_add(start)
            && let Some(abs_end) = base.checked_add(end)
            && abs_end <= image_end
        {
            files.push(&data[abs_start..abs_end]);
        }
    }
    Ok(files)
}
