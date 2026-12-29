//! Executable decoding, process metadata and read-only content archives.
//!
//! These parsers validate host input. Guest service registration, permissions,
//! page alignment and total mapped-memory limits are separate.

use std::{fmt, ops::Range};

pub mod cnmt;
pub mod keys;
pub mod metadata;
pub mod nacp;
pub mod nca;
pub mod ncz;
pub mod npdm;
pub mod nup;
pub mod partition;
pub mod romfs;
pub mod ticket;
pub mod xci;

mod nro;
pub mod nro_module;
mod nso;
pub use nro::{NroAssetRanges, NroAssetType, NroReadError, NroReader, parse_nro};
pub use nso::{ZbicError, parse_nso};

/// Guest architecture selected from validated executable metadata: the
/// console a game is made for. It shows as the console's name and is stored
/// under its [`key`](Self::key).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GuestTarget {
    Nx1,
    Nx2,
}

impl GuestTarget {
    pub const ALL: [Self; 2] = [Self::Nx1, Self::Nx2];

    /// The name settings files, catalogs and listings store the target under.
    pub const fn key(self) -> &'static str {
        match self {
            Self::Nx1 => "switch",
            Self::Nx2 => "switch2",
        }
    }
}

impl std::fmt::Display for GuestTarget {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Nx1 => "Switch",
            Self::Nx2 => "Switch 2",
        })
    }
}

impl serde::Serialize for GuestTarget {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.key())
    }
}

impl<'de> serde::Deserialize<'de> for GuestTarget {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let key = String::deserialize(deserializer)?;
        Self::ALL
            .into_iter()
            .find(|target| target.key() == key)
            .ok_or_else(|| serde::de::Error::custom(format_args!("unknown console {key:?}")))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SegmentKind {
    Text,
    Ro,
    Data,
}

impl SegmentKind {
    const ALL: [Self; 3] = [Self::Text, Self::Ro, Self::Data];
}

#[derive(Debug)]
pub enum ContentError {
    InvalidMagic,
    Truncated,
    InvalidLayout,
    SizeOverflow,
    ImageTooLarge,
    AllocationFailed,
    InvalidCompression,
    HashMismatch(SegmentKind),
    Zbic(SegmentKind, ZbicError),
}

impl fmt::Display for ContentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMagic => f.write_str("invalid executable magic"),
            Self::Truncated => f.write_str("executable data is truncated"),
            Self::InvalidLayout => f.write_str("invalid executable segment layout"),
            Self::SizeOverflow => f.write_str("executable range exceeds 32-bit offsets"),
            Self::ImageTooLarge => f.write_str("executable exceeds the image allocation limit"),
            Self::AllocationFailed => f.write_str("cannot allocate executable image"),
            Self::InvalidCompression => {
                f.write_str("invalid executable compression or decoded size")
            }
            Self::HashMismatch(kind) => write!(f, "{kind:?} segment SHA-256 mismatch"),
            Self::Zbic(kind, error) => write!(f, "{kind:?} segment: {error}"),
        }
    }
}

impl std::error::Error for ContentError {}

#[derive(Debug)]
pub struct Segment<'a> {
    pub memory_offset: u32,
    pub data: &'a [u8],
}

/// Owns program bytes while keeping the validated segment layout immutable.
/// BSS is described by its range and is not allocated here.
#[derive(Debug)]
pub struct ExecutableImage {
    program: Vec<u8>,
    segments: [Range<u32>; 3],
    bss: Range<u32>,
    build_id: [u8; 32],
    mod0_offset: Option<u32>,
}

impl ExecutableImage {
    pub fn program(&self) -> &[u8] {
        &self.program
    }

    /// Patches cannot resize the allocation or invalidate segment views.
    pub fn program_mut(&mut self) -> &mut [u8] {
        &mut self.program
    }

    pub fn segment(&self, kind: SegmentKind) -> Segment<'_> {
        let range = &self.segments[kind as usize];
        Segment {
            memory_offset: range.start,
            data: &self.program[range.start as usize..range.end as usize],
        }
    }

    pub fn bss_range(&self) -> Range<u32> {
        self.bss.clone()
    }

    pub fn build_id(&self) -> &[u8; 32] {
        &self.build_id
    }

    pub fn mod0_offset(&self) -> Option<u32> {
        self.mod0_offset
    }
}

fn word(bytes: &[u8], offset: usize) -> u32 {
    // Callers have checked the complete, fixed-size header before reading fields.
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

fn range(offset: u32, size: u32) -> Result<Range<u32>, ContentError> {
    Ok(offset..offset.checked_add(size).ok_or(ContentError::SizeOverflow)?)
}

fn source(bytes: &[u8], offset: u32, size: u32) -> Result<&[u8], ContentError> {
    let range = range(offset, size)?;
    bytes
        .get(range.start as usize..range.end as usize)
        .ok_or(ContentError::Truncated)
}

fn allocate_image(
    size: u32,
    limit: u32,
    segments: [Range<u32>; 3],
    bss_size: u32,
    build_id: &[u8],
    mod0_offset: Option<u32>,
) -> Result<ExecutableImage, ContentError> {
    let bss = range(segments[2].end, bss_size)?;
    for (index, segment) in segments.iter().enumerate() {
        if segment.end > size {
            return Err(ContentError::InvalidLayout);
        }
        for other in segments[index + 1..].iter().chain(std::iter::once(&bss)) {
            if !segment.is_empty()
                && !other.is_empty()
                && segment.start < other.end
                && other.start < segment.end
            {
                return Err(ContentError::InvalidLayout);
            }
        }
    }
    let program = allocate_program(size, limit)?;
    Ok(ExecutableImage {
        program,
        segments,
        bss,
        build_id: build_id.try_into().unwrap(),
        mod0_offset,
    })
}

fn allocate_program(size: u32, limit: u32) -> Result<Vec<u8>, ContentError> {
    if size > limit {
        return Err(ContentError::ImageTooLarge);
    }
    let mut program = Vec::new();
    program
        .try_reserve_exact(size as usize)
        .map_err(|_| ContentError::AllocationFailed)?;
    program.resize(size as usize, 0);
    Ok(program)
}

pub mod read_into;
