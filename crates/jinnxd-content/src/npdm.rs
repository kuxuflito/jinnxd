//! Bounded, borrowed NPDM metadata. Successful parsing establishes structural
//! access only: signatures, capabilities and filesystem/service permissions are
//! not verified or granted here.

use crate::GuestTarget;
use std::fmt;

pub const MAX_NPDM_SIZE: usize = 0x8000;
const META_SIZE: usize = 0x80;
const NX1_ACID_BODY: usize = 0x200;
const NX2_ACID_BODY: usize = 0x300;
const ACID_BODY_SIZE: usize = 0x40;
const ACI_SIZE: usize = 0x40;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NpdmError {
    TooLarge,
    Truncated,
    InvalidMagic,
    InvalidFlags,
    InvalidRegion,
    AmbiguousLayout,
}

impl fmt::Display for NpdmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::TooLarge => "NPDM exceeds the 32-KiB metadata limit",
            Self::Truncated => "NPDM header is truncated",
            Self::InvalidMagic => "invalid NPDM header magic",
            Self::InvalidFlags => "invalid NPDM META flags",
            Self::InvalidRegion => "invalid NPDM region extent",
            Self::AmbiguousLayout => "ambiguous NPDM ACID layout",
        })
    }
}

impl std::error::Error for NpdmError {}

/// Uninterpreted access-control bytes. These are not validated permissions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AccessControl<'a> {
    pub filesystem: &'a [u8],
    pub services: &'a [u8],
    pub kernel_capabilities: &'a [u8],
}

#[derive(Clone, Copy, Debug)]
pub struct Npdm<'a> {
    meta: &'a [u8],
    acid_body: &'a [u8],
    target: GuestTarget,
    aci: &'a [u8],
    descriptors: AccessControl<'a>,
    access_control: AccessControl<'a>,
}

impl<'a> Npdm<'a> {
    pub fn target(&self) -> GuestTarget {
        self.target
    }

    pub fn program_id(&self) -> u64 {
        double_word(self.aci, 0x10)
    }

    /// Raw bytes before the first NUL, or all 16 bytes when no NUL is present.
    /// This is the META program name, not a localized NACP display title.
    pub fn program_name(&self) -> &'a [u8] {
        let name = &self.meta[0x20..0x30];
        &name[..name.iter().position(|&b| b == 0).unwrap_or(name.len())]
    }

    pub fn flags(&self) -> u8 {
        self.meta[0xc]
    }
    pub fn is_64_bit(&self) -> bool {
        self.flags() & 1 != 0
    }
    pub fn main_thread_priority(&self) -> u8 {
        self.meta[0xe]
    }
    pub fn default_cpu_id(&self) -> u8 {
        self.meta[0xf]
    }
    pub fn system_resource_size(&self) -> u32 {
        crate::word(self.meta, 0x14)
    }
    pub fn version(&self) -> u32 {
        crate::word(self.meta, 0x18)
    }
    pub fn main_thread_stack_size(&self) -> u32 {
        crate::word(self.meta, 0x1c)
    }
    pub fn acid_flags(&self) -> u32 {
        crate::word(self.acid_body, 0xc)
    }

    pub fn descriptors(&self) -> AccessControl<'a> {
        self.descriptors
    }
    pub fn access_control(&self) -> AccessControl<'a> {
        self.access_control
    }
}

/// Parses without allocation. Declared regions must fit their parent; overlaps,
/// unaligned offsets, empty regions and odd capability lengths are permitted.
/// Extents outside the input are errors.
pub fn parse_npdm(bytes: &[u8]) -> Result<Npdm<'_>, NpdmError> {
    if bytes.len() > MAX_NPDM_SIZE {
        return Err(NpdmError::TooLarge);
    }
    if bytes.len() < META_SIZE {
        return Err(NpdmError::Truncated);
    }
    if &bytes[..4] != b"META" {
        return Err(NpdmError::InvalidMagic);
    }
    if bytes[0xc] & !0x3f != 0 {
        return Err(NpdmError::InvalidFlags);
    }
    let acid = region(bytes, META_SIZE, 0x78, NX1_ACID_BODY + ACID_BODY_SIZE)?;
    let aci = region(bytes, META_SIZE, 0x70, ACI_SIZE)?;
    // Signature data may contain the other layout's magic, so only a layout
    // whose header and descriptors are both valid counts.
    let (target, (acid_body, descriptors)) = match (
        acid_layout(acid, NX1_ACID_BODY),
        acid_layout(acid, NX2_ACID_BODY),
    ) {
        (Some(Ok(_)), Some(Ok(_))) => return Err(NpdmError::AmbiguousLayout),
        (Some(Ok(layout)), _) => (GuestTarget::Nx1, layout),
        (_, Some(Ok(layout))) => (GuestTarget::Nx2, layout),
        (Some(Err(error)), _) | (None, Some(Err(error))) => return Err(error),
        (None, None) => return Err(NpdmError::InvalidMagic),
    };
    if &aci[..4] != b"ACI0" {
        return Err(NpdmError::InvalidMagic);
    }
    let access_control = access_regions(aci, ACI_SIZE, 0x20)?;
    Ok(Npdm {
        meta: &bytes[..META_SIZE],
        acid_body,
        target,
        aci,
        descriptors,
        access_control,
    })
}

/// The ACID header body and descriptors at one layout's body offset, or `None`
/// when the magic is absent there.
fn acid_layout(
    acid: &[u8],
    body_offset: usize,
) -> Option<Result<(&[u8], AccessControl<'_>), NpdmError>> {
    if acid.get(body_offset..body_offset + 4) != Some(b"ACID") {
        return None;
    }
    let header_size = body_offset + ACID_BODY_SIZE;
    Some(
        acid.get(body_offset..header_size)
            .ok_or(NpdmError::Truncated)
            .and_then(|body| Ok((body, access_regions(acid, header_size, body_offset + 0x20)?))),
    )
}

/// The default NPDM for homebrew. Missing-file policy belongs to the loader;
/// callers remain responsible for permission enforcement.
pub fn homebrew_default() -> Npdm<'static> {
    parse_npdm(include_bytes!("npdm/homebrew.npdm")).expect("embedded homebrew NPDM is valid")
}

fn double_word(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap())
}

fn region(
    bytes: &[u8],
    header_size: usize,
    field: usize,
    minimum: usize,
) -> Result<&[u8], NpdmError> {
    let start = crate::word(bytes, field) as i32;
    let size = crate::word(bytes, field + 4) as i32;
    if start < 0 || size < 0 {
        return Err(NpdmError::InvalidRegion);
    }
    let end = start.checked_add(size).ok_or(NpdmError::InvalidRegion)? as usize;
    if (start as usize) < header_size || (size as usize) < minimum {
        return Err(NpdmError::InvalidRegion);
    }
    bytes
        .get(start as usize..end)
        .ok_or(NpdmError::InvalidRegion)
}

fn access_regions(
    bytes: &[u8],
    header_size: usize,
    field: usize,
) -> Result<AccessControl<'_>, NpdmError> {
    Ok(AccessControl {
        filesystem: region(bytes, header_size, field, 0)?,
        services: region(bytes, header_size, field + 8, 0)?,
        kernel_capabilities: region(bytes, header_size, field + 16, 0)?,
    })
}
