//! Unreal Engine 4/5 `.pak` (v3-v11) and IoStore `.utoc`/`.ucas` readers.
//!
//! Detected purely by format signatures (UE Pak footer magic `0x5A6F12E1` and
//! IoStore TOC magic `"-==--==--==--==-"`). Supports uncompressed, Zlib, Zstd,
//! LZ4, and Oodle (Kraken/Mermaid/Selkie/Leviathan via `oozextract`) blocks.
use super::{
    containers::decompress,
    scanner::{ShaderScanner, invalid, u32_at, u64_at},
};
use std::{
    collections::BTreeMap,
    io::{Read, Seek, SeekFrom},
    panic::{AssertUnwindSafe, catch_unwind},
};

const UE_PAK_MAGIC: u32 = 0x5a6f_12e1;
const UE_PAK_FOOTER_OFFSETS: [u64; 3] = [44, 204, 221];
pub(super) const UTOC_MAGIC: &[u8; 16] = b"-==--==--==--==-";

const MAX_INDEX_BYTES: usize = 64 * 1024 * 1024;
const MAX_PAK_ENTRIES: usize = 512_000;
const MAX_COMPRESSION_METHODS: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum UeCodec {
    None,
    Zlib,
    Zstd,
    Lz4,
    Oodle,
    Unsupported,
}

impl UeCodec {
    fn from_name(name: &str) -> Self {
        let lower = name.trim_matches('\0').to_ascii_lowercase();
        match lower.as_str() {
            "" | "none" => Self::None,
            "zlib" => Self::Zlib,
            "zstd" => Self::Zstd,
            "lz4" => Self::Lz4,
            "oodle" => Self::Oodle,
            _ => Self::Unsupported,
        }
    }
}

/// Whether `tail` (at least the last 221 bytes of a stream) contains a UE Pak footer.
pub(super) fn has_ue_pak_footer(tail: &[u8]) -> bool {
    locate_pak_footer_in_tail(tail).is_some()
}

fn locate_pak_footer_in_tail(tail: &[u8]) -> Option<(usize, u32, u64, u64, Vec<UeCodec>)> {
    for &dist in &UE_PAK_FOOTER_OFFSETS {
        let dist = dist as usize;
        if tail.len() < dist {
            continue;
        }
        let pos = tail.len() - dist;
        if u32_at(tail, pos) != Some(UE_PAK_MAGIC) {
            continue;
        }
        let version = u32_at(tail, pos + 4)?;
        if !(3..=11).contains(&version) {
            continue;
        }
        let index_offset = u64_at(tail, pos + 8)?;
        let index_size = u64_at(tail, pos + 16)?;
        let mut codecs = vec![UeCodec::None];
        if dist >= 204 {
            let names_start = pos + 44;
            for i in 0..5 {
                let start = names_start + i * 32;
                let Some(slice) = tail.get(start..start + 32) else {
                    break;
                };
                let end = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
                let name = std::str::from_utf8(&slice[..end]).unwrap_or("");
                if name.is_empty() {
                    break;
                }
                codecs.push(UeCodec::from_name(name));
            }
        } else {
            codecs.push(UeCodec::Zlib);
        }
        return Some((pos, version, index_offset, index_size, codecs));
    }
    None
}

fn is_ue_shader_path(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    lower.ends_with(".ushaderbytecode")
        || lower.contains("globalshadercache")
        || lower.contains("shaderarchive")
        || ShaderScanner::is_candidate(path)
}

/// Streams a UE4/UE5 `.pak` (v3-v11) archive and passes shader-bearing entries to `visit`.
pub(super) fn read_pak(
    stream: &mut (impl Read + Seek),
    dictionaries: &BTreeMap<u32, Vec<u8>>,
    max_file_bytes: usize,
    mut visit: impl FnMut(&[u8]) -> std::io::Result<()>,
) -> std::io::Result<()> {
    let file_len = stream.seek(SeekFrom::End(0))?;
    let tail_len = file_len.min(256) as usize;
    let mut tail = vec![0u8; tail_len];
    stream.seek(SeekFrom::Start(file_len - tail_len as u64))?;
    stream.read_exact(&mut tail)?;
    let Some((_, version, index_offset, index_size, codecs)) = locate_pak_footer_in_tail(&tail)
    else {
        return Err(invalid("missing UE pak footer"));
    };
    if index_size > MAX_INDEX_BYTES as u64
        || index_offset
            .checked_add(index_size)
            .is_none_or(|e| e > file_len)
    {
        return Err(invalid("UE pak index exceeds limits"));
    }
    let mut index = vec![0u8; index_size as usize];
    stream.seek(SeekFrom::Start(index_offset))?;
    stream.read_exact(&mut index)?;
    let entries = if version >= 10 {
        parse_pak_v10_index(stream, &index, file_len)?
    } else {
        parse_pak_legacy_index(&index, version)?
    };
    let mut decoder = BlockDecoder::new(dictionaries, max_file_bytes);
    for entry in entries {
        if entry.uncomp_size == 0 || entry.uncomp_size > max_file_bytes as u64 {
            continue;
        }
        if let Some(payload) =
            read_pak_entry(stream, &entry, version, &codecs, file_len, &mut decoder)?
        {
            visit(&payload)?;
            scan_ue_shader_map_entries(&payload, &mut decoder, &mut visit)?;
        }
    }
    Ok(())
}

struct PakEntryInfo {
    data_offset: u64,
    uncomp_size: u64,
    codec_index: usize,
    block_size: u64,
    blocks: Vec<(u64, u64)>,
    encrypted: bool,
}

fn read_fstring(data: &[u8], pos: &mut usize) -> Option<String> {
    let raw_len = i32::from_le_bytes(data.get(*pos..*pos + 4)?.try_into().ok()?);
    *pos += 4;
    if raw_len == 0 {
        return Some(String::new());
    }
    if raw_len > 0 {
        let len = raw_len as usize;
        let bytes = data.get(*pos..*pos + len)?;
        *pos += len;
        let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
        Some(String::from_utf8_lossy(&bytes[..end]).into_owned())
    } else {
        let units = usize::try_from(raw_len.checked_neg()?).ok()?;
        let byte_len = units.checked_mul(2)?;
        let bytes = data.get(*pos..*pos + byte_len)?;
        *pos += byte_len;
        let u16s: Vec<u16> = bytes
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .take_while(|&c| c != 0)
            .collect();
        Some(String::from_utf16_lossy(&u16s))
    }
}

fn parse_pak_v10_index(
    stream: &mut (impl Read + Seek),
    index: &[u8],
    file_len: u64,
) -> std::io::Result<Vec<PakEntryInfo>> {
    let mut pos = 0usize;
    let _mount = read_fstring(index, &mut pos).ok_or_else(|| invalid("UE pak mount"))?;
    let _record_count = u32_at(index, pos).ok_or_else(|| invalid("UE pak record count"))?;
    pos += 4;
    pos = pos.checked_add(8).ok_or_else(|| invalid("UE pak seed"))?;
    let has_path_hash = u32_at(index, pos).ok_or_else(|| invalid("UE pak path hash flag"))?;
    pos += 4;
    if has_path_hash != 0 {
        pos = pos
            .checked_add(36)
            .ok_or_else(|| invalid("UE pak path hash"))?;
    }
    let has_fdi = u32_at(index, pos).ok_or_else(|| invalid("UE pak fdi flag"))?;
    pos += 4;
    if has_fdi == 0 {
        return Ok(Vec::new());
    }
    let fdi_offset = u64_at(index, pos).ok_or_else(|| invalid("UE pak fdi offset"))?;
    let fdi_size = u64_at(index, pos + 8).ok_or_else(|| invalid("UE pak fdi size"))?;
    pos += 36;
    let enc_size = u32_at(index, pos).ok_or_else(|| invalid("UE pak encoded size"))? as usize;
    pos += 4;
    let encoded = index
        .get(pos..pos.saturating_add(enc_size))
        .ok_or_else(|| invalid("UE pak encoded table"))?;
    if fdi_size > MAX_INDEX_BYTES as u64
        || fdi_offset
            .checked_add(fdi_size)
            .is_none_or(|e| e > file_len)
    {
        return Err(invalid("UE pak FDI exceeds limits"));
    }
    let mut fdi = vec![0u8; fdi_size as usize];
    stream.seek(SeekFrom::Start(fdi_offset))?;
    stream.read_exact(&mut fdi)?;
    let mut fpos = 0usize;
    let dir_count = u32_at(&fdi, fpos).ok_or_else(|| invalid("UE pak FDI dirs"))? as usize;
    fpos += 4;
    let mut out = Vec::new();
    for _ in 0..dir_count.min(MAX_PAK_ENTRIES) {
        let dir_name = read_fstring(&fdi, &mut fpos).ok_or_else(|| invalid("UE pak dir name"))?;
        let file_count = u32_at(&fdi, fpos).ok_or_else(|| invalid("UE pak file count"))? as usize;
        fpos += 4;
        for _ in 0..file_count.min(MAX_PAK_ENTRIES) {
            let file_name =
                read_fstring(&fdi, &mut fpos).ok_or_else(|| invalid("UE pak file name"))?;
            let enc_offset = i32::from_le_bytes(
                fdi.get(fpos..fpos + 4)
                    .ok_or_else(|| invalid("UE pak entry off"))?
                    .try_into()
                    .unwrap(),
            );
            fpos += 4;
            let full_path = format!("{dir_name}{file_name}");
            if enc_offset >= 0
                && is_ue_shader_path(&full_path)
                && let Some(entry) = decode_pak_encoded_entry(encoded, enc_offset as usize)
            {
                out.push(entry);
            }
        }
    }
    Ok(out)
}

fn decode_pak_encoded_entry(encoded: &[u8], offset: usize) -> Option<PakEntryInfo> {
    let flags = u32_at(encoded, offset)?;
    let mut p = offset + 4;
    let offset_32 = (flags >> 31) & 1 != 0;
    let usize_32 = (flags >> 30) & 1 != 0;
    let csize_32 = (flags >> 29) & 1 != 0;
    let codec_index = ((flags >> 23) & 0x3f) as usize;
    let encrypted = (flags >> 22) & 1 != 0;
    let block_count = ((flags >> 6) & 0xffff) as usize;
    let block_size_bits = flags & 0x3f;
    let data_offset = if offset_32 {
        let v = u64::from(u32_at(encoded, p)?);
        p += 4;
        v
    } else {
        let v = u64_at(encoded, p)?;
        p += 8;
        v
    };
    let uncomp_size = if usize_32 {
        let v = u64::from(u32_at(encoded, p)?);
        p += 4;
        v
    } else {
        let v = u64_at(encoded, p)?;
        p += 8;
        v
    };
    let comp_size = if codec_index != 0 {
        if csize_32 {
            let v = u64::from(u32_at(encoded, p)?);
            p += 4;
            v
        } else {
            let v = u64_at(encoded, p)?;
            p += 8;
            v
        }
    } else {
        uncomp_size
    };
    let block_size = if codec_index == 0 {
        0
    } else if block_size_bits == 0x3f {
        let v = u64::from(u32_at(encoded, p)?);
        p += 4;
        v
    } else if block_count == 1 {
        uncomp_size
    } else {
        u64::from(block_size_bits) << 11
    };
    let mut blocks = Vec::new();
    if codec_index != 0 && block_count > 0 {
        let header_size = 53u64 + 4 + (block_count as u64) * 16;
        if block_count == 1 && !encrypted {
            blocks.push((header_size, header_size.checked_add(comp_size)?));
        } else {
            let mut cur = header_size;
            for _ in 0..block_count {
                let bsz = u64::from(u32_at(encoded, p)?);
                p += 4;
                let end = cur.checked_add(bsz)?;
                blocks.push((cur, end));
                cur = if encrypted {
                    cur.checked_add(bsz.next_multiple_of(16))?
                } else {
                    end
                };
            }
        }
    }
    Some(PakEntryInfo {
        data_offset,
        uncomp_size,
        codec_index,
        block_size,
        blocks,
        encrypted,
    })
}

fn parse_pak_legacy_index(index: &[u8], version: u32) -> std::io::Result<Vec<PakEntryInfo>> {
    let mut pos = 0usize;
    let _mount = read_fstring(index, &mut pos).ok_or_else(|| invalid("UE pak mount"))?;
    let count = u32_at(index, pos).ok_or_else(|| invalid("UE pak count"))? as usize;
    pos += 4;
    let mut out = Vec::new();
    for _ in 0..count.min(MAX_PAK_ENTRIES) {
        let path = read_fstring(index, &mut pos).ok_or_else(|| invalid("UE pak entry path"))?;
        let data_offset = u64_at(index, pos).ok_or_else(|| invalid("UE pak entry offset"))?;
        let uncomp_size = u64_at(index, pos + 16).ok_or_else(|| invalid("UE pak entry usize"))?;
        let codec_index = u32_at(index, pos + 24).ok_or_else(|| invalid("UE pak codec"))? as usize;
        pos += 28 + 20; // offset(8) + csize(8) + usize(8) + codec(4) + sha1(20)
        let mut blocks = Vec::new();
        if version >= 3 && codec_index != 0 {
            let bcnt = u32_at(index, pos).ok_or_else(|| invalid("UE pak block count"))? as usize;
            pos += 4;
            for _ in 0..bcnt {
                let start = u64_at(index, pos).ok_or_else(|| invalid("UE pak block start"))?;
                let end = u64_at(index, pos + 8).ok_or_else(|| invalid("UE pak block end"))?;
                pos += 16;
                blocks.push((start, end));
            }
        }
        let encrypted = index.get(pos).copied().unwrap_or(0) != 0;
        let block_size = u64::from(u32_at(index, pos + 1).unwrap_or(0));
        pos += 5; // flags(1) + block_size(4)
        if is_ue_shader_path(&path) {
            out.push(PakEntryInfo {
                data_offset,
                uncomp_size,
                codec_index,
                block_size,
                blocks,
                encrypted,
            });
        }
    }
    Ok(out)
}

fn read_pak_entry(
    stream: &mut (impl Read + Seek),
    entry: &PakEntryInfo,
    version: u32,
    codecs: &[UeCodec],
    file_len: u64,
    decoder: &mut BlockDecoder<'_>,
) -> std::io::Result<Option<Vec<u8>>> {
    let max_file_bytes = decoder.max_file_bytes;
    if entry.encrypted {
        return Ok(None);
    }
    let codec = codecs
        .get(entry.codec_index)
        .copied()
        .unwrap_or(UeCodec::Unsupported);
    if codec == UeCodec::Unsupported {
        return Ok(None);
    }
    if codec == UeCodec::None {
        let header_size = 53u64;
        let payload_off = entry.data_offset.checked_add(header_size).filter(|&o| {
            o.checked_add(entry.uncomp_size)
                .is_some_and(|e| e <= file_len)
        });
        let Some(payload_off) = payload_off else {
            return Ok(None);
        };
        let mut out = vec![0u8; entry.uncomp_size as usize];
        stream.seek(SeekFrom::Start(payload_off))?;
        stream.read_exact(&mut out)?;
        return Ok(Some(out));
    }
    let mut out = Vec::with_capacity(entry.uncomp_size as usize);
    let mut remaining = entry.uncomp_size;
    for &(bstart, bend) in &entry.blocks {
        if bend <= bstart {
            return Ok(None);
        }
        let abs_start = if version >= 7 {
            entry.data_offset.saturating_add(bstart)
        } else {
            bstart
        };
        let blen = (bend - bstart) as usize;
        if abs_start
            .checked_add(blen as u64)
            .is_none_or(|e| e > file_len)
            || blen > max_file_bytes
        {
            return Ok(None);
        }
        let mut raw = vec![0u8; blen];
        stream.seek(SeekFrom::Start(abs_start))?;
        stream.read_exact(&mut raw)?;
        let expected = if entry.block_size > 0 {
            remaining.min(entry.block_size)
        } else {
            remaining
        } as usize;
        let Some(block) = decoder.decode(codec, &raw, expected)? else {
            return Ok(None);
        };
        if out.len().saturating_add(block.len()) > max_file_bytes {
            return Ok(None);
        }
        remaining = remaining.saturating_sub(block.len() as u64);
        out.extend_from_slice(&block);
    }
    Ok(Some(out))
}

struct UtocLayout {
    entry_count: usize,
    comp_block_count: usize,
    comp_block_size: u64,
    chunk_offsets_pos: usize,
    comp_blocks_pos: usize,
    dir_index_pos: usize,
    dir_index_size: usize,
    codecs: Vec<UeCodec>,
}

fn parse_utoc_layout(utoc: &[u8]) -> std::io::Result<Option<UtocLayout>> {
    if utoc.len() < 144 || &utoc[..16] != UTOC_MAGIC {
        return Err(invalid("invalid UE IoStore TOC header"));
    }
    let version = utoc[16];
    let header_size = u32_at(utoc, 20).unwrap_or(0) as usize;
    let entry_count = u32_at(utoc, 24).unwrap_or(0) as usize;
    let comp_block_count = u32_at(utoc, 28).unwrap_or(0) as usize;
    let comp_block_entry_size = u32_at(utoc, 32).unwrap_or(0) as usize;
    let comp_method_count = u32_at(utoc, 36).unwrap_or(0) as usize;
    let comp_method_name_len = u32_at(utoc, 40).unwrap_or(0) as usize;
    let comp_block_size = u32_at(utoc, 44).unwrap_or(0) as u64;
    let dir_index_size = u32_at(utoc, 48).unwrap_or(0) as usize;
    let container_flags = utoc[80];
    if version < 2
        || header_size < 144
        || header_size > utoc.len()
        || comp_block_entry_size != 12
        || comp_method_count > MAX_COMPRESSION_METHODS
        || comp_block_size == 0
        || (container_flags & 2) != 0
    {
        return Ok(None);
    }
    let chunk_ids_bytes = entry_count
        .checked_mul(12)
        .ok_or_else(|| invalid("utoc overflow"))?;
    let offset_lengths_bytes = entry_count
        .checked_mul(10)
        .ok_or_else(|| invalid("utoc overflow"))?;
    let comp_blocks_bytes = comp_block_count
        .checked_mul(12)
        .ok_or_else(|| invalid("utoc overflow"))?;
    let methods_bytes = comp_method_count
        .checked_mul(comp_method_name_len)
        .ok_or_else(|| invalid("utoc overflow"))?;
    let chunk_offsets_pos = header_size + chunk_ids_bytes;
    let mut cursor = chunk_offsets_pos + offset_lengths_bytes;
    if version >= 5 {
        let perfect_hash_seeds = u32_at(utoc, 84).unwrap_or(0) as usize;
        let chunks_without_hash = u32_at(utoc, 96).unwrap_or(0) as usize;
        cursor = cursor
            .checked_add(perfect_hash_seeds.saturating_mul(4))
            .and_then(|c| c.checked_add(chunks_without_hash.saturating_mul(4)))
            .ok_or_else(|| invalid("utoc hash overflow"))?;
    }
    let comp_blocks_pos = cursor;
    let methods_pos = comp_blocks_pos + comp_blocks_bytes;
    let mut dir_index_pos = methods_pos + methods_bytes;
    if (container_flags & 4) != 0 {
        let hash_size = u32_at(utoc, dir_index_pos).unwrap_or(0) as usize;
        dir_index_pos = dir_index_pos
            .saturating_add(4)
            .saturating_add(hash_size.saturating_mul(2))
            .saturating_add(comp_block_count.saturating_mul(20));
    }
    if dir_index_size == 0
        || dir_index_pos
            .checked_add(dir_index_size)
            .is_none_or(|e| e > utoc.len())
    {
        return Ok(None);
    }
    let mut codecs = vec![UeCodec::None];
    for i in 0..comp_method_count {
        let start = methods_pos + i * comp_method_name_len;
        let slice = &utoc[start..start + comp_method_name_len];
        let end = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
        codecs.push(UeCodec::from_name(
            std::str::from_utf8(&slice[..end]).unwrap_or(""),
        ));
    }
    Ok(Some(UtocLayout {
        entry_count,
        comp_block_count,
        comp_block_size,
        chunk_offsets_pos,
        comp_blocks_pos,
        dir_index_pos,
        dir_index_size,
        codecs,
    }))
}

/// Reads a paired Unreal Engine 5 IoStore `.utoc` + `.ucas` container.
pub(super) fn read_iostore(
    utoc_stream: &mut (impl Read + Seek),
    ucas_stream: &mut (impl Read + Seek),
    dictionaries: &BTreeMap<u32, Vec<u8>>,
    max_file_bytes: usize,
    mut visit: impl FnMut(&[u8]) -> std::io::Result<()>,
) -> std::io::Result<()> {
    let mut utoc = Vec::new();
    utoc_stream
        .take(MAX_INDEX_BYTES as u64 + 1)
        .read_to_end(&mut utoc)?;
    if utoc.len() > MAX_INDEX_BYTES {
        return Err(invalid("UE IoStore TOC exceeds limits"));
    }
    let Some(layout) = parse_utoc_layout(&utoc)? else {
        return Ok(());
    };
    let dir_entries = parse_utoc_directory_index(
        &utoc[layout.dir_index_pos..layout.dir_index_pos + layout.dir_index_size],
    );
    let ucas_len = ucas_stream.seek(SeekFrom::End(0))?;
    let mut decoder = BlockDecoder::new(dictionaries, max_file_bytes);
    for (path, user_data) in dir_entries {
        if !is_ue_shader_path(&path) || (user_data as usize) >= layout.entry_count {
            continue;
        }
        if let Some(bytes) = read_utoc_chunk(
            &utoc,
            &layout,
            user_data as usize,
            ucas_stream,
            ucas_len,
            &mut decoder,
        )? {
            visit(&bytes)?;
            scan_ue_shader_map_entries(&bytes, &mut decoder, &mut visit)?;
        }
    }
    Ok(())
}

fn read_utoc_chunk(
    utoc: &[u8],
    layout: &UtocLayout,
    entry_idx: usize,
    ucas_stream: &mut (impl Read + Seek),
    ucas_len: u64,
    decoder: &mut BlockDecoder<'_>,
) -> std::io::Result<Option<Vec<u8>>> {
    let max_file_bytes = decoder.max_file_bytes;
    let ol_pos = layout.chunk_offsets_pos + entry_idx * 10;
    let chunk_offset = read_be_u40(&utoc[ol_pos..ol_pos + 5]);
    let chunk_length = read_be_u40(&utoc[ol_pos + 5..ol_pos + 10]);
    if chunk_length == 0 || chunk_length > max_file_bytes as u64 {
        return Ok(None);
    }
    let first_block = (chunk_offset / layout.comp_block_size) as usize;
    let last_block = ((chunk_offset + chunk_length - 1) / layout.comp_block_size) as usize;
    let offset_in_first = (chunk_offset % layout.comp_block_size) as usize;
    if last_block >= layout.comp_block_count {
        return Ok(None);
    }
    let mut assembled = Vec::new();
    for blk in first_block..=last_block {
        let bpos = layout.comp_blocks_pos + blk * 12;
        let raw_off = read_le_u40(&utoc[bpos..bpos + 5]);
        let comp_sz = read_le_u24(&utoc[bpos + 5..bpos + 8]) as usize;
        let uncomp_sz = read_le_u24(&utoc[bpos + 8..bpos + 11]) as usize;
        let method = utoc[bpos + 11] as usize;
        let codec = layout
            .codecs
            .get(method)
            .copied()
            .unwrap_or(UeCodec::Unsupported);
        if codec == UeCodec::Unsupported
            || raw_off
                .checked_add(comp_sz as u64)
                .is_none_or(|e| e > ucas_len)
            || comp_sz > max_file_bytes
        {
            return Ok(None);
        }
        let mut raw = vec![0u8; comp_sz];
        ucas_stream.seek(SeekFrom::Start(raw_off))?;
        ucas_stream.read_exact(&mut raw)?;
        let Some(decoded) = decoder.decode(codec, &raw, uncomp_sz)? else {
            return Ok(None);
        };
        if assembled.len().saturating_add(decoded.len()) > max_file_bytes {
            return Ok(None);
        }
        assembled.extend_from_slice(&decoded);
    }
    Ok(assembled
        .get(offset_in_first..offset_in_first + chunk_length as usize)
        .map(<[u8]>::to_vec))
}

fn parse_utoc_directory_index(data: &[u8]) -> Vec<(String, u32)> {
    let mut pos = 0usize;
    let Some(_mount) = read_fstring(data, &mut pos) else {
        return Vec::new();
    };
    let Some(dir_count) = u32_at(data, pos).map(|n| n as usize) else {
        return Vec::new();
    };
    pos += 4;
    let mut dirs = Vec::with_capacity(dir_count.min(65536));
    for _ in 0..dir_count.min(MAX_PAK_ENTRIES) {
        let Some(name) = u32_at(data, pos) else {
            return Vec::new();
        };
        let Some(first_child) = u32_at(data, pos + 4) else {
            return Vec::new();
        };
        let Some(next_sibling) = u32_at(data, pos + 8) else {
            return Vec::new();
        };
        let Some(first_file) = u32_at(data, pos + 12) else {
            return Vec::new();
        };
        pos += 16;
        dirs.push((name, first_child, next_sibling, first_file));
    }
    let Some(file_count) = u32_at(data, pos).map(|n| n as usize) else {
        return Vec::new();
    };
    pos += 4;
    let mut files = Vec::with_capacity(file_count.min(65536));
    for _ in 0..file_count.min(MAX_PAK_ENTRIES) {
        let Some(name) = u32_at(data, pos) else {
            return Vec::new();
        };
        let Some(next_file) = u32_at(data, pos + 4) else {
            return Vec::new();
        };
        let Some(user_data) = u32_at(data, pos + 8) else {
            return Vec::new();
        };
        pos += 12;
        files.push((name, next_file, user_data));
    }
    let Some(str_count) = u32_at(data, pos).map(|n| n as usize) else {
        return Vec::new();
    };
    pos += 4;
    let mut strings = Vec::with_capacity(str_count.min(65536));
    for _ in 0..str_count.min(MAX_PAK_ENTRIES) {
        let Some(s) = read_fstring(data, &mut pos) else {
            return Vec::new();
        };
        strings.push(s);
    }
    if dirs.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut stack = vec![(0usize, String::new())];
    let mut visited = 0usize;
    while let Some((dir_idx, prefix)) = stack.pop() {
        if dir_idx >= dirs.len() || visited > MAX_PAK_ENTRIES {
            break;
        }
        visited += 1;
        let (name_idx, first_child, next_sibling, first_file) = dirs[dir_idx];
        if next_sibling != u32::MAX {
            stack.push((next_sibling as usize, prefix.clone()));
        }
        let dir_path = if dir_idx == 0 || name_idx == u32::MAX {
            prefix
        } else {
            let seg = strings.get(name_idx as usize).map_or("", String::as_str);
            if prefix.is_empty() {
                format!("{seg}/")
            } else {
                format!("{prefix}{seg}/")
            }
        };
        let mut fidx = first_file;
        let mut fsteps = 0usize;
        while fidx != u32::MAX && (fidx as usize) < files.len() && fsteps < MAX_PAK_ENTRIES {
            fsteps += 1;
            let (fname_idx, next_file, user_data) = files[fidx as usize];
            if let Some(fname) = strings.get(fname_idx as usize) {
                out.push((format!("{dir_path}{fname}"), user_data));
            }
            fidx = next_file;
        }
        if first_child != u32::MAX {
            stack.push((first_child as usize, dir_path));
        }
    }
    out
}

/// Decodes the compressed blocks of one archive.
struct BlockDecoder<'a> {
    dictionaries: &'a BTreeMap<u32, Vec<u8>>,
    max_file_bytes: usize,
    /// The Oodle decoder and its scratch buffers, created at the archive's first Oodle block.
    oodle: Option<Box<oozextract::Extractor>>,
}

impl<'a> BlockDecoder<'a> {
    fn new(dictionaries: &'a BTreeMap<u32, Vec<u8>>, max_file_bytes: usize) -> Self {
        Self {
            dictionaries,
            max_file_bytes,
            oodle: None,
        }
    }

    /// Decodes one block of `expected` bytes; `None` when the block does not decode.
    fn decode(
        &mut self,
        codec: UeCodec,
        raw: &[u8],
        expected: usize,
    ) -> std::io::Result<Option<Vec<u8>>> {
        match codec {
            UeCodec::None => Ok(Some(raw.to_vec())),
            UeCodec::Zlib => {
                let mut decoder = flate2::read::ZlibDecoder::new(raw);
                let mut out = Vec::new();
                let decoded = (&mut decoder)
                    .take(self.max_file_bytes as u64 + 1)
                    .read_to_end(&mut out);
                Ok((decoded.is_ok() && out.len() <= self.max_file_bytes).then_some(out))
            }
            UeCodec::Zstd => Ok(decompress(raw, self.dictionaries, self.max_file_bytes).ok()),
            UeCodec::Lz4 => Ok(self.lz4(raw, expected)),
            UeCodec::Oodle => Ok(self.oodle(raw, expected)),
            UeCodec::Unsupported => Ok(None),
        }
    }

    fn lz4(&self, raw: &[u8], expected: usize) -> Option<Vec<u8>> {
        if expected > self.max_file_bytes {
            return None;
        }
        lz4_flex::block::decompress(raw, expected).ok()
    }

    fn oodle(&mut self, raw: &[u8], expected: usize) -> Option<Vec<u8>> {
        if expected == 0 || expected > self.max_file_bytes {
            return None;
        }
        let mut out = vec![0u8; expected];
        let extractor = self
            .oodle
            .get_or_insert_with(|| Box::new(oozextract::Extractor::new()));
        // `oozextract` returns errors for the faults it checks, but panics on other malformed
        // blocks (out-of-range slices, `unwrap`, `unreachable!`). The unwind boundary turns such
        // a panic into an undecodable block, so one bad block does not end the scan. It relies
        // on the workspace profiles unwinding on panic; none sets `panic = "abort"`. A caught
        // panic leaves the decoder's state unknown, so the decoder is dropped.
        let result = catch_unwind(AssertUnwindSafe(|| {
            extractor.read_from_slice(raw, &mut out)
        }));
        if result.is_err() {
            self.oodle = None;
        }
        match result {
            Ok(Ok(written)) => {
                out.truncate(written);
                Some(out)
            }
            // UE stores incompressible blocks raw verbatim even when the entry codec is Oodle.
            _ if raw.len() == expected => Some(raw.to_vec()),
            _ => None,
        }
    }
}

/// Scans a UE4/UE5 shader archive (such as `GlobalShaderCache-*.bin` or a
/// `FShaderMapResourceCode` stream) for serialized `ShaderHashes` + `ShaderEntries`
/// tables (`[u32 N][N * 20B SHA1][u32 N][N * ([u32 comp][bytes][u32 uncomp][u8 freq])]`)
/// and passes each decompressed shader entry to `visit`.
fn scan_ue_shader_map_entries(
    data: &[u8],
    decoder: &mut BlockDecoder<'_>,
    visit: &mut impl FnMut(&[u8]) -> std::io::Result<()>,
) -> std::io::Result<()> {
    const MAX_TABLE_ENTRIES: usize = 65_536;
    let mut pos = 0usize;
    while pos + 28 <= data.len() {
        let count = u32_at(data, pos).unwrap_or(0) as usize;
        if (1..=MAX_TABLE_ENTRIES).contains(&count) {
            let entries_count_off = pos
                .checked_add(4)
                .and_then(|o| o.checked_add(count.checked_mul(20)?));
            if let Some(ec_off) = entries_count_off
                && u32_at(data, ec_off) == Some(count as u32)
                && let Some(end) =
                    try_read_shader_entry_table(data, ec_off + 4, count, decoder, visit)?
            {
                pos = end;
                continue;
            }
        }
        pos += 1;
    }
    Ok(())
}

fn try_read_shader_entry_table(
    data: &[u8],
    start: usize,
    count: usize,
    decoder: &mut BlockDecoder<'_>,
    visit: &mut impl FnMut(&[u8]) -> std::io::Result<()>,
) -> std::io::Result<Option<usize>> {
    let max_file_bytes = decoder.max_file_bytes;
    // First validate the entire table structurally before decompressing anything.
    let mut cur = start;
    let mut spans = Vec::with_capacity(count.min(256));
    for _ in 0..count {
        let Some(comp_len) = u32_at(data, cur).map(|n| n as usize) else {
            return Ok(None);
        };
        cur += 4;
        if comp_len < 4
            || comp_len > max_file_bytes
            || cur
                .checked_add(comp_len)
                .and_then(|o| o.checked_add(5))
                .is_none_or(|end| end > data.len())
        {
            return Ok(None);
        }
        let bytes_start = cur;
        cur += comp_len;
        let Some(uncomp_len) = u32_at(data, cur).map(|n| n as usize) else {
            return Ok(None);
        };
        cur += 4;
        let freq = data[cur];
        cur += 1;
        const MAX_SHADER_FREQ: u8 = 8;
        if uncomp_len < comp_len || uncomp_len > max_file_bytes || freq > MAX_SHADER_FREQ {
            return Ok(None);
        }
        spans.push((bytes_start, comp_len, uncomp_len));
    }
    for (bytes_start, comp_len, uncomp_len) in spans {
        let raw = &data[bytes_start..bytes_start + comp_len];
        if let Some(decoded) = decompress_ue_shader_entry(raw, uncomp_len, decoder)? {
            visit(&decoded)?;
        }
    }
    Ok(Some(cur))
}

fn decompress_ue_shader_entry(
    raw: &[u8],
    uncomp_len: usize,
    decoder: &mut BlockDecoder<'_>,
) -> std::io::Result<Option<Vec<u8>>> {
    if raw.len() == uncomp_len {
        return Ok(Some(raw.to_vec()));
    }
    if matches!(raw.first(), Some(0x8c | 0xcc | 0x4c))
        && let Some(out) = decoder.oodle(raw, uncomp_len)
    {
        return Ok(Some(out));
    }
    if raw.starts_with(&[0x78])
        && let Some(out) = decoder.decode(UeCodec::Zlib, raw, uncomp_len)?
    {
        return Ok(Some(out));
    }
    if raw.starts_with(&[0x28, 0xb5, 0x2f, 0xfd]) {
        return decoder.decode(UeCodec::Zstd, raw, uncomp_len);
    }
    decoder.decode(UeCodec::Lz4, raw, uncomp_len)
}

fn read_be_u40(b: &[u8]) -> u64 {
    (u64::from(b[0]) << 32)
        | (u64::from(b[1]) << 24)
        | (u64::from(b[2]) << 16)
        | (u64::from(b[3]) << 8)
        | u64::from(b[4])
}

fn read_le_u40(b: &[u8]) -> u64 {
    u64::from(b[0])
        | (u64::from(b[1]) << 8)
        | (u64::from(b[2]) << 16)
        | (u64::from(b[3]) << 24)
        | (u64::from(b[4]) << 32)
}

fn read_le_u24(b: &[u8]) -> u32 {
    u32::from(b[0]) | (u32::from(b[1]) << 8) | (u32::from(b[2]) << 16)
}
