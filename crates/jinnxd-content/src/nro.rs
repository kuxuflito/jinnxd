use crate::{ContentError, ExecutableImage, allocate_image, range, word};
use std::{
    fmt,
    io::{self, Read, Seek, SeekFrom},
    ops::Range,
};

/// Unexpected EOF is reported as truncated content. Other stream failures
/// retain their I/O error; malformed NROs use the slice parser's errors.
#[derive(Debug)]
pub enum NroReadError {
    Io(io::Error),
    Content(ContentError),
}
impl fmt::Display for NroReadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => e.fmt(f),
            Self::Content(e) => e.fmt(f),
        }
    }
}
impl std::error::Error for NroReadError {}
impl From<io::Error> for NroReadError {
    fn from(error: io::Error) -> Self {
        if error.kind() == io::ErrorKind::UnexpectedEof {
            Self::Content(ContentError::Truncated)
        } else {
            Self::Io(error)
        }
    }
}
impl From<ContentError> for NroReadError {
    fn from(error: ContentError) -> Self {
        Self::Content(error)
    }
}

fn executable_size(header: &[u8], length: u64) -> Result<u32, ContentError> {
    if header.len() < 0x80 {
        return Err(ContentError::Truncated);
    }
    if &header[0x10..0x14] != b"NRO0" {
        return Err(ContentError::InvalidMagic);
    }
    let size = word(header, 0x18);
    if size < 0x80 {
        return Err(ContentError::InvalidLayout);
    }
    if u64::from(size) > length {
        return Err(ContentError::Truncated);
    }
    Ok(size)
}

fn image_from_header(
    header: &[u8],
    length: u64,
    limit: u32,
) -> Result<ExecutableImage, ContentError> {
    let size = executable_size(header, length)?;
    let mut segments = [0..0, 0..0, 0..0];
    for (index, segment) in segments.iter_mut().enumerate() {
        let at = 0x20 + index * 8;
        *segment = range(word(header, at), word(header, at + 4))?;
    }
    allocate_image(
        size,
        limit,
        segments,
        word(header, 0x38),
        &header[0x40..0x60],
        Some(word(header, 4)),
    )
}

/// Owns a seekable NRO source. Only executable segments and fixed headers are
/// read during preparation; asset payloads remain in the source.
/// Offsets are relative to this source, including when it is a container view.
pub struct NroReader<R> {
    source: R,
    header: [u8; 0x80],
    length: u64,
}
impl<R: Read + Seek> NroReader<R> {
    pub fn open(mut source: R) -> Result<Self, NroReadError> {
        let length = source.seek(SeekFrom::End(0))?;
        source.seek(SeekFrom::Start(0))?;
        let mut header = [0; 0x80];
        source.read_exact(&mut header)?;
        executable_size(&header, length)?;
        Ok(Self {
            source,
            header,
            length,
        })
    }
    pub fn read_image(&mut self, max_image_size: u32) -> Result<ExecutableImage, NroReadError> {
        let mut image = image_from_header(&self.header, self.length, max_image_size)?;
        for segment in &image.segments {
            if !segment.is_empty() {
                self.source
                    .seek(SeekFrom::Start(u64::from(segment.start)))?;
                self.source
                    .read_exact(&mut image.program[segment.start as usize..segment.end as usize])?;
            }
        }
        Ok(image)
    }
    pub fn assets(&mut self) -> Result<Option<NroAssetRanges>, NroReadError> {
        let offset = u64::from(word(&self.header, 0x18));
        if offset == self.length {
            return Ok(None);
        }
        if self.length - offset < 0x38 {
            return Err(ContentError::Truncated.into());
        }
        self.source.seek(SeekFrom::Start(offset))?;
        let mut header = [0; 0x38];
        self.source.read_exact(&mut header)?;
        Ok(Some(NroAssetRanges::parse(&header, offset, self.length)?))
    }
    pub fn into_inner(self) -> R {
        self.source
    }
}

/// Validated asset extents relative to the NRO source. Empty descriptors do not
/// require their unused offset to be within the file.
pub struct NroAssetRanges {
    assets: [Range<u64>; 3],
    pub version: u32,
}
impl NroAssetRanges {
    fn parse(header: &[u8], offset: u64, length: u64) -> Result<Self, ContentError> {
        if header.len() < 0x38 {
            return Err(ContentError::Truncated);
        }
        if &header[..4] != b"ASET" {
            return Err(ContentError::InvalidMagic);
        }
        let mut assets = [0..0, 0..0, 0..0];
        for (i, asset) in assets.iter_mut().enumerate() {
            let at = 8 + i * 16;
            // Both 64-bit ASET fields are read as u32; their high halves are
            // ignored.
            let start = u64::from_le_bytes(header[at..at + 8].try_into().unwrap()) as u32;
            let size = u64::from_le_bytes(header[at + 8..at + 16].try_into().unwrap()) as u32;
            if size != 0 {
                let relative = range(start, size)?;
                let end = offset + u64::from(relative.end);
                if end > length {
                    return Err(ContentError::Truncated);
                }
                *asset = offset + u64::from(relative.start)..end;
            }
        }
        Ok(Self {
            assets,
            version: word(header, 4),
        })
    }
    pub fn section(&self, kind: NroAssetType) -> Range<u64> {
        self.assets[kind as usize].clone()
    }
}

/// Parses the NRO executable prefix, ignoring trailing container bytes (ASET).
/// Success does not validate assets or guest `ro` service policy.
/// `max_image_size` bounds program allocation, excluding unallocated BSS.
pub fn parse_nro(bytes: &[u8], max_image_size: u32) -> Result<ExecutableImage, ContentError> {
    let mut image = image_from_header(bytes, bytes.len() as u64, max_image_size)?;
    for segment in &image.segments {
        let start = segment.start as usize;
        let end = segment.end as usize;
        image.program[start..end].copy_from_slice(&bytes[start..end]);
    }
    Ok(image)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NroAssetType {
    Icon,
    Nacp,
    RomFs,
}
