use crate::{KernelError, PreparationError};
use std::ops::Range;

const REGION_ALIGNMENT: u64 = 0x200000;

/// Addresses of the process's host functions (`jinnxd_cpu::guest::HostFunctions`). Every region of
/// every address-space mode starts at or above 0x200000, the lowest ASLR start, so the guest can
/// neither map nor allocate here: a read or write faults as unmapped memory, and a branch to an
/// address with no registered function faults as an instruction fetch from unmapped memory.
/// The first 8192 host functions, below 0x10000, fit in MOVZ's 16-bit immediate, so an
/// eight-byte driver export branches to one with MOVZ and BR.
pub(crate) const HOST_FUNCTIONS: Range<u64> = 0x8000..0x200000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AddressSpaceMode {
    Bit32,
    Bit36,
    Bit32WithoutAlias,
    Bit39,
}
impl AddressSpaceMode {
    pub fn address_bits(self) -> u32 {
        match self {
            Self::Bit32 | Self::Bit32WithoutAlias => 32,
            Self::Bit36 => 36,
            Self::Bit39 => 39,
        }
    }
    /// The lowest address of the ASLR region, below which no code, alias or
    /// heap mapping goes.
    pub fn aslr_start(self) -> u64 {
        match self {
            Self::Bit32 | Self::Bit32WithoutAlias => 0x200000,
            Self::Bit36 | Self::Bit39 => 0x8000000,
        }
    }
    pub(crate) fn from_flags(flags: u8) -> Result<Self, KernelError> {
        match (flags >> 1) & 7 {
            0 => Ok(Self::Bit32),
            1 => Ok(Self::Bit36),
            2 => Ok(Self::Bit32WithoutAlias),
            3 => Ok(Self::Bit39),
            _ => Err(KernelError::InvalidEnumValue),
        }
    }
}

/// Whether an address space has a Switch 2 remote region, which processes
/// get when their memory pools have a remote memory pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RemoteRegion {
    Absent,
    /// The upper half of the TLS and I/O region of a 39-bit address space.
    Reserved,
}

/// Virtual region geometry for the selected address space and ASLR policy.
/// Ranges are virtual reservations; only prepared code pages are backed here.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AddressSpaceLayout {
    pub mode: AddressSpaceMode,
    pub address_space: Range<u64>,
    pub code: Range<u64>,
    pub alias: Range<u64>,
    pub heap: Range<u64>,
    pub stack: Range<u64>,
    pub tls_io: Range<u64>,
    /// The Switch 2 remote region, which only remote memory maps into; empty
    /// without one.
    pub remote: Range<u64>,
}

#[cfg(test)]
pub(crate) fn layout(
    mode: AddressSpaceMode,
    image: Range<u64>,
) -> Result<AddressSpaceLayout, PreparationError> {
    layout_with_options(mode, image, false, 0, false, false)
}

#[cfg(test)]
pub(crate) fn layout_with_options(
    mode: AddressSpaceMode,
    image: Range<u64>,
    aslr: bool,
    seed: u32,
    large_memory: bool,
    extra_alias: bool,
) -> Result<AddressSpaceLayout, PreparationError> {
    let mut random = crate::random::AddressRandom::new(seed);
    layout_with_random(
        mode,
        image,
        aslr,
        &mut random,
        large_memory,
        extra_alias,
        RemoteRegion::Absent,
    )
}

pub(crate) fn layout_with_random(
    mode: AddressSpaceMode,
    image: Range<u64>,
    aslr: bool,
    random: &mut crate::random::AddressRandom,
    large_memory: bool,
    extra_alias: bool,
    remote: RemoteRegion,
) -> Result<AddressSpaceLayout, PreparationError> {
    let end = 1u64 << mode.address_bits();
    let (code, mut alias_size, mut heap_size, stack_size, tls_size, fallback) = match mode {
        AddressSpaceMode::Bit32 => (
            0x200000..0x40000000,
            0x40000000,
            0x40000000,
            0,
            0,
            0x200000..0x40000000,
        ),
        AddressSpaceMode::Bit32WithoutAlias => (
            0x200000..0x40000000,
            0,
            0x80000000,
            0,
            0,
            0x200000..0x40000000,
        ),
        AddressSpaceMode::Bit36 => (
            0x8000000..0x80000000,
            0x180000000,
            0x180000000,
            0,
            0,
            0x8000000..0x80000000,
        ),
        AddressSpaceMode::Bit39 => (
            (image.start & !(REGION_ALIGNMENT - 1))..round_up(image.end, REGION_ALIGNMENT)?,
            0x1000000000,
            0x180000000,
            0x80000000,
            0x1000000000,
            0..0,
        ),
    };
    let aslr_start = mode.aslr_start();
    if code.end > end || image.start >= image.end || image.end > end {
        return Err(KernelError::InvalidAddress.into());
    }
    // Unsigned subtraction here: A32 instructions in a 39-bit space place code below `aslr_start`
    // and select the preceding side via wraparound; the resulting reserved regions still fit the
    // virtual space.
    let before = code.start.wrapping_sub(aslr_start);
    let map_base = if before >= end - code.end {
        aslr_start
    } else {
        code.end
    };
    let available = if map_base == aslr_start {
        before
    } else {
        end - code.end
    };
    if large_memory && matches!(mode, AddressSpaceMode::Bit36 | AddressSpaceMode::Bit39) {
        heap_size = 0x300000000;
    }
    if extra_alias && mode == AddressSpaceMode::Bit39 {
        alias_size += end / 8;
    }
    let total = alias_size + heap_size + stack_size + tls_size;
    if total > available {
        return Err(KernelError::OutOfMemory.into());
    }
    let max_offset = (available - total) / REGION_ALIGNMENT;
    let offsets: [u64; 4] = std::array::from_fn(|_| {
        if aslr {
            random.inclusive(max_offset) * REGION_ALIGNMENT
        } else {
            0
        }
    });
    let sizes = [alias_size, heap_size, stack_size, tls_size];
    let mut starts = offsets.map(|offset| map_base + offset);
    fn sort(
        starts: &mut [u64; 4],
        sizes: &[u64; 4],
        offsets: &[u64; 4],
        left: usize,
        right: usize,
        equality: bool,
    ) {
        if offsets[left] < offsets[right] || equality && offsets[left] == offsets[right] {
            starts[right] += sizes[left];
        } else {
            starts[left] += sizes[right];
        }
    }
    sort(&mut starts, &sizes, &offsets, 0, 1, true);
    if stack_size != 0 {
        sort(&mut starts, &sizes, &offsets, 0, 2, false);
        sort(&mut starts, &sizes, &offsets, 1, 2, false);
    }
    if tls_size != 0 {
        sort(&mut starts, &sizes, &offsets, 0, 3, false);
        sort(&mut starts, &sizes, &offsets, 1, 3, false);
        if stack_size != 0 {
            sort(&mut starts, &sizes, &offsets, 2, 3, false);
        }
    }
    let alias = starts[0]..starts[0] + alias_size;
    let heap = starts[1]..starts[1] + heap_size;
    let stack = if stack_size == 0 {
        fallback.clone()
    } else {
        starts[2]..starts[2] + stack_size
    };
    let mut tls_io = if tls_size == 0 {
        fallback
    } else {
        starts[3]..starts[3] + tls_size
    };
    let remote = remote_region(remote, &mut tls_io, tls_size);
    Ok(AddressSpaceLayout {
        mode,
        address_space: 0..end,
        code,
        alias,
        heap,
        stack,
        tls_io,
        remote,
    })
}

/// Takes the remote region, if there is one, from the upper half of a TLS
/// and I/O region of `tls_size` bytes; an empty range otherwise.
fn remote_region(remote: RemoteRegion, tls_io: &mut Range<u64>, tls_size: u64) -> Range<u64> {
    if remote == RemoteRegion::Absent || tls_size == 0 {
        return 0..0;
    }
    let start = tls_io.start + tls_size / 2;
    tls_io.end = start;
    start..start + tls_size / 2
}

pub(crate) fn round_up(value: u64, alignment: u64) -> Result<u64, PreparationError> {
    value
        .checked_add(alignment - 1)
        .map(|value| value & !(alignment - 1))
        .ok_or(PreparationError::SizeOverflow)
}
