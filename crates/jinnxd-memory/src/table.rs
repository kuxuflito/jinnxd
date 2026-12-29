//! Stable native u64 entry layouts for translated function and page lookup.

use std::{
    io,
    sync::{
        Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

/// One group of guest address bits, traversed from the root toward the leaf.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AddressTableLevel {
    pub shift: u32,
    pub bits: u32,
}
impl AddressTableLevel {
    pub const fn new(shift: u32, bits: u32) -> Self {
        Self { shift, bits }
    }
    pub fn mask(self) -> u64 {
        ((1u64 << self.bits) - 1) << self.shift
    }
    fn index(self, address: u64) -> usize {
        ((address & self.mask()) >> self.shift) as usize
    }
}

/// A radix tree of native eight-byte atomic entries with stable page addresses.
///
/// Branch entries are pointers to child pages; null branches mean no leaf has
/// been allocated. Leaf entries are caller-owned u64 values. Pages never move or
/// retire until the table drops. Allocation is serialized; value accesses are
/// atomic and do not take the allocation mutex. Generated x86-64 readers must
/// use aligned atomic loads and retain the table throughout execution. Executable
/// target retirement and translation invalidation belong to the CPU owner.
/// Changing fill initializes future leaves only, preserving existing values.
pub struct AddressTable {
    levels: Vec<AddressTableLevel>,
    mask: u64,
    root: Box<[AtomicU64]>,
    pages: Mutex<Vec<Box<[AtomicU64]>>>,
    fill: AtomicU64,
}

impl AddressTable {
    pub fn new(levels: &[AddressTableLevel], fill: u64) -> io::Result<Self> {
        if levels.is_empty() {
            return Err(invalid("address table needs a level"));
        }
        let mut mask = 0;
        let mut previous_shift = 64;
        for level in levels {
            // Native radix pages are bounded; split wider address indexes into several
            // levels to keep native pages bounded.
            if level.bits == 0
                || level.bits > 20
                || level.shift >= 64
                || level.bits > 64 - level.shift
                || level.shift + level.bits > previous_shift
            {
                return Err(invalid("invalid or overlapping address table levels"));
            }
            mask |= level.mask();
            previous_shift = level.shift;
        }
        let mut owned_levels = Vec::new();
        owned_levels
            .try_reserve_exact(levels.len())
            .map_err(io::Error::other)?;
        owned_levels.extend_from_slice(levels);
        let root = atomic_page(
            1 << levels[0].bits,
            if levels.len() == 1 { fill } else { 0 },
        )?;
        Ok(Self {
            levels: owned_levels,
            mask,
            root,
            pages: Mutex::new(Vec::new()),
            fill: AtomicU64::new(fill),
        })
    }

    /// Baseline layouts admit 48 address bits; A64 indexes words and A32/Thumb
    /// indexes halfwords. A32 state policy may constrain addresses separately.
    pub fn for_arm(a64: bool, fill: u64) -> io::Result<Self> {
        Self::new(
            &[
                AddressTableLevel::new(31, 17),
                AddressTableLevel::new(23, 8),
                AddressTableLevel::new(15, 8),
                AddressTableLevel::new(7, 8),
                AddressTableLevel::new(if a64 { 2 } else { 1 }, if a64 { 5 } else { 6 }),
            ],
            fill,
        )
    }
    pub fn levels(&self) -> &[AddressTableLevel] {
        &self.levels
    }
    pub fn mask(&self) -> u64 {
        self.mask
    }
    pub fn is_valid(&self, address: u64) -> bool {
        address & !self.mask == 0
    }
    pub fn set_fill(&self, fill: u64) {
        self.fill.store(fill, Ordering::Release);
    }

    /// Root pointer remains valid while the owner lives. Native readers must
    /// implement the documented null checks and acquire-equivalent atomic loads.
    pub fn as_ptr(&self) -> *const AtomicU64 {
        self.root.as_ptr()
    }

    /// Returns the default for an unallocated leaf without allocating metadata.
    pub fn get(&self, address: u64) -> io::Result<u64> {
        self.validate(address)?;
        let mut page = self.root.as_ptr();
        for (depth, level) in self.levels.iter().enumerate() {
            // SAFETY: page pointers are published only after full initialization
            // and retained until self drops. This borrow prevents owner release.
            let entry = unsafe { &*page.add(level.index(address)) };
            let value = entry.load(Ordering::Acquire);
            if depth + 1 == self.levels.len() {
                return Ok(value);
            }
            if value == 0 {
                return Ok(self.fill.load(Ordering::Acquire));
            }
            page = value as usize as *const AtomicU64;
        }
        unreachable!()
    }

    /// Allocates missing pages and borrows a stable atomic leaf entry. No mutable
    /// storage reference escapes. Allocation failures preserve existing values;
    /// already-published empty branches may remain for subsequent calls.
    pub fn entry(&self, address: u64) -> io::Result<&AtomicU64> {
        self.validate(address)?;
        let mut pages = self
            .pages
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let mut page = self.root.as_ptr();
        for (depth, level) in self.levels.iter().enumerate() {
            // SAFETY: initialized root or published immutable-sized child page.
            let entry = unsafe { &*page.add(level.index(address)) };
            if depth + 1 == self.levels.len() {
                return Ok(entry);
            }
            let mut next = entry.load(Ordering::Acquire);
            if next == 0 {
                pages.try_reserve(1).map_err(io::Error::other)?;
                let fill = if depth + 2 == self.levels.len() {
                    self.fill.load(Ordering::Acquire)
                } else {
                    0
                };
                let child = atomic_page(1 << self.levels[depth + 1].bits, fill)?;
                next = child.as_ptr() as usize as u64;
                pages.push(child);
                entry.store(next, Ordering::Release);
            }
            page = next as usize as *const AtomicU64;
        }
        unreachable!()
    }
    fn validate(&self, address: u64) -> io::Result<()> {
        if self.is_valid(address) {
            Ok(())
        } else {
            Err(invalid("address is not represented by table levels"))
        }
    }
}

fn atomic_page(count: usize, fill: u64) -> io::Result<Box<[AtomicU64]>> {
    let mut values = Vec::new();
    values.try_reserve_exact(count).map_err(io::Error::other)?;
    values.resize_with(count, || AtomicU64::new(fill));
    Ok(values.into_boxed_slice())
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}
