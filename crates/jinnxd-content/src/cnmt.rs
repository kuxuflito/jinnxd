//! Packaged content meta tables. The caller selects applications and verifies content hashes.
use crate::metadata::{MetadataError, bytes, u16_at, u32_at, u64_at};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContentMetaType(pub u8);
impl ContentMetaType {
    pub const APPLICATION: Self = Self(0x80);
    pub const PATCH: Self = Self(0x81);
    pub const ADD_ON_CONTENT: Self = Self(0x82);
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContentType(pub u8);
impl ContentType {
    pub const PROGRAM: Self = Self(1);
    pub const CONTROL: Self = Self(3);
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContentEntry {
    pub hash: [u8; 32],
    pub id: [u8; 16],
    pub size: u64,
    pub content_type: ContentType,
    pub id_offset: u8,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MetaEntry {
    pub title_id: u64,
    pub version: u32,
    pub meta_type: ContentMetaType,
    pub attributes: u8,
}
#[derive(Debug)]
pub struct Cnmt<'a> {
    pub title_id: u64,
    pub version: u32,
    pub meta_type: ContentMetaType,
    pub attributes: u8,
    pub application_id: u64,
    pub patch_id: u64,
    pub minimum_system_version: u32,
    pub minimum_application_version: u32,
    content: &'a [u8],
    meta: &'a [u8],
    pub extended_header: &'a [u8],
    pub extended_data: &'a [u8],
    pub digest: &'a [u8; 32],
}
impl<'a> Cnmt<'a> {
    pub fn parse(data: &'a [u8], max_entries: usize) -> Result<Self, MetadataError> {
        bytes(data, 0, 0x20)?;
        let content_count = u16_at(data, 0x10) as usize;
        let meta_count = u16_at(data, 0x12) as usize;
        if content_count + meta_count > max_entries {
            return Err(MetadataError::ResourceLimit);
        }
        // Pre-release tables have an 0x18-byte header, recognised by a nonzero
        // word at 0x1c.
        let base = if u32_at(data, 0x1c) != 0 { 0x18 } else { 0x20 };
        let extended_size = u16_at(data, 0xe) as usize;
        let start = base + extended_size;
        let content = bytes(data, start, content_count * 0x38)?;
        let meta = bytes(data, start + content.len(), meta_count * 0x10)?;
        let extended_header = bytes(data, base, extended_size)?;
        let mut result = Self {
            title_id: u64_at(data, 0),
            version: u32_at(data, 8),
            meta_type: ContentMetaType(data[0xc]),
            attributes: data[0x14],
            application_id: 0,
            patch_id: 0,
            minimum_system_version: 0,
            minimum_application_version: 0,
            content,
            meta,
            extended_header,
            extended_data: &[],
            digest: bytes(
                data,
                data.len().checked_sub(32).ok_or(MetadataError::Truncated)?,
                32,
            )?
            .try_into()
            .unwrap(),
        };
        match result.meta_type {
            ContentMetaType::APPLICATION => {
                bytes(data, 0x20, 12)?;
                result.application_id = result.title_id;
                result.patch_id = u64_at(data, 0x20);
                result.minimum_system_version = u32_at(data, 0x28);
            }
            ContentMetaType::PATCH | ContentMetaType::ADD_ON_CONTENT => {
                bytes(data, 0x20, 12)?;
                result.application_id = u64_at(data, 0x20);
                if result.meta_type == ContentMetaType::PATCH {
                    result.minimum_system_version = u32_at(data, 0x28);
                } else {
                    result.minimum_application_version = u32_at(data, 0x28);
                }
            }
            _ => {}
        }
        let after = start + content.len() + meta.len();
        let mut extension_size = 0;
        if result.meta_type == ContentMetaType::PATCH {
            let extension = bytes(data, after, 0x1c)?;
            let sizes = [0x38, 0x28, 0x28, 0x34, 0x18, 0x38];
            extension_size = 0x1cusize;
            let mut counts = [0usize; 6];
            for i in 0..6 {
                counts[i] = u32_at(extension, i * 4) as usize;
                if counts[i] > max_entries {
                    return Err(MetadataError::ResourceLimit);
                }
                extension_size = extension_size
                    .checked_add(
                        counts[i]
                            .checked_mul(sizes[i])
                            .ok_or(MetadataError::InvalidLayout)?,
                    )
                    .ok_or(MetadataError::InvalidLayout)?;
            }
            let fragment_start =
                0x1c + counts[0] * sizes[0] + counts[1] * sizes[1] + counts[2] * sizes[2];
            let fragments = bytes(data, after + fragment_start, counts[3] * sizes[3])?;
            let mut fragment_count = 0usize;
            for fragment in fragments.chunks_exact(0x34) {
                let count = u16_at(fragment, 0x2c);
                if count > i16::MAX as u16 {
                    return Err(MetadataError::InvalidLayout);
                }
                fragment_count = fragment_count
                    .checked_add(count as usize)
                    .ok_or(MetadataError::InvalidLayout)?;
            }
            if fragment_count > max_entries {
                return Err(MetadataError::ResourceLimit);
            }
            extension_size = extension_size
                .checked_add(fragment_count * 4)
                .ok_or(MetadataError::InvalidLayout)?;
        }
        result.extended_data = bytes(data, after, extension_size)?;
        result.digest = bytes(data, after + extension_size, 32)?.try_into().unwrap();
        Ok(result)
    }
    pub fn content_entries(&self) -> impl ExactSizeIterator<Item = ContentEntry> + '_ {
        self.content.chunks_exact(0x38).map(|e| ContentEntry {
            hash: e[..32].try_into().unwrap(),
            id: e[32..48].try_into().unwrap(),
            size: u32_at(e, 48) as u64 | ((u16_at(e, 52) as u64) << 32),
            content_type: ContentType(e[54]),
            id_offset: e[55],
        })
    }
    pub fn meta_entries(&self) -> impl ExactSizeIterator<Item = MetaEntry> + '_ {
        self.meta.chunks_exact(0x10).map(|e| MetaEntry {
            title_id: u64_at(e, 0),
            version: u32_at(e, 8),
            meta_type: ContentMetaType(e[12]),
            attributes: e[13],
        })
    }
}
