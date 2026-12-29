//! Guest address spaces: host views of physical memory plus their mapping
//! metadata. Guest permissions, tracking and CPU exception delivery belong to
//! the owners of these spaces.

use crate::{
    FixedMemory, GuestBacking, Protection, copy,
    dram::{aligned, checked_end},
};
use std::{collections::TryReserveError, fmt, io};

/// Failures from guest access policy, address translation or physical storage.
#[derive(Debug)]
pub enum GuestMemoryError {
    InvalidAddressBits(u32),
    /// This owner does not implement the requested access contract.
    UnsupportedAccess,
    ResourceTrackingInUse,
    ResourceRegistrationExhausted,
    InvalidAtomicWidth(u8),
    Unaligned,
    OutOfRange,
    /// First physical byte whose reserved storage has not been committed.
    Uncommitted {
        offset: u64,
    },
    /// The first byte in the requested guest range with no mapping.
    Unmapped {
        address: u64,
    },
    PermissionDenied {
        address: u64,
        access: crate::AccessKind,
    },
    Allocation(TryReserveError),
    Host(io::Error),
    /// A synchronous tracking action failed before guest data was accessed.
    Tracking(Box<dyn std::error::Error + Send + Sync>),
}

/// Who a failed guest data access is attributed to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AccessFailure {
    /// The guest named an address or access the memory owner rejects.
    Guest,
    /// A synchronous tracking action failed before guest data was accessed.
    Tracking,
    /// The memory owner or host failed; no guest behaviour explains it.
    Host,
}

impl GuestMemoryError {
    /// Attributes this error, when a CPU data access returns it, to the guest,
    /// a tracking action or the host.
    pub fn access_failure(&self) -> AccessFailure {
        match self {
            Self::Unmapped { .. }
            | Self::PermissionDenied { .. }
            | Self::Unaligned
            | Self::OutOfRange
            | Self::InvalidAddressBits(_)
            | Self::Uncommitted { .. } => AccessFailure::Guest,
            Self::Tracking(_) => AccessFailure::Tracking,
            Self::UnsupportedAccess
            | Self::ResourceTrackingInUse
            | Self::ResourceRegistrationExhausted
            | Self::InvalidAtomicWidth(_)
            | Self::Allocation(_)
            | Self::Host(_) => AccessFailure::Host,
        }
    }
}

impl fmt::Display for GuestMemoryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ResourceRegistrationExhausted => {
                f.write_str("precise resource registration IDs exhausted")
            }
            Self::ResourceTrackingInUse => {
                f.write_str("precise resource tracking already has an owner")
            }
            Self::UnsupportedAccess => f.write_str("memory owner does not support this access"),
            Self::InvalidAtomicWidth(bytes) => write!(f, "unsupported atomic width: {bytes}"),
            Self::InvalidAddressBits(bits) => write!(f, "unsupported guest address width: {bits}"),
            Self::Unaligned => f.write_str("mapping range is not guest-page aligned"),
            Self::OutOfRange => f.write_str("memory range exceeds its address space or backing"),
            Self::Uncommitted { offset } => write!(f, "uncommitted physical byte: {offset:#x}"),
            Self::Unmapped { address } => write!(f, "unmapped guest address: {address:#x}"),
            Self::PermissionDenied { address, access } => {
                write!(f, "{access:?} denied at guest byte {address:#x}")
            }
            Self::Allocation(error) => write!(f, "memory metadata allocation failed: {error}"),
            Self::Host(error) => write!(f, "host memory operation failed: {error}"),
            Self::Tracking(error) => write!(f, "guest memory tracking failed: {error}"),
        }
    }
}

impl std::error::Error for GuestMemoryError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Allocation(error) => Some(error),
            Self::Host(error) => Some(error),
            Self::Tracking(error) => Some(&**error),
            _ => None,
        }
    }
}

/// Unmapped bytes after the base view, so that an inline access of up to 64
/// bytes at the last guest address faults inside the reservation. The native
/// view's fault registration covers them, so the tracker resolves such a
/// fault; they are the start of `UPPER_GUARD`.
pub(crate) const BASE_GUARD: u64 = 0x10000;

/// Inaccessible bytes reserved below guest address zero in the base view.
/// Generated code reaches guest address `a` at host address `base + a`
/// modulo 2^64, so a small negative address, such as a null pointer with a
/// negative offset or a negative 32-bit index, lands here and faults instead
/// of reaching host memory below the view. 4 GiB covers every negative
/// 32-bit offset; it costs only address space, as the whole reservation does
/// (no memory or commit charge on Linux or for a Windows placeholder).
///
/// Not run on Windows: there, guest address zero sits 4 GiB into the
/// placeholder and every guest map splits the placeholder at that offset, a
/// path every game takes. This layout, the fault handler's recovery of
/// accesses outside the view, and its reading of the access-violation address
/// `usize::MAX` as a general protection fault (from documentation only) are
/// compiled and linted for the Windows target but have not been executed.
/// Run first on a Windows machine: the jinnxd-memory and jinnxd-cpu suites and
/// one game boot.
const LOWER_GUARD: u64 = 1 << 32;

/// Inaccessible bytes reserved after the base view's last guest address, of
/// which `BASE_GUARD` is registered: an address up to 4 GiB past the space,
/// such as an in-range base plus a 32-bit offset, faults instead of reaching
/// host memory. A fault past the registration reaches the fault handler as an
/// unregistered fault of a generated guest access (`fault::landing`).
const UPPER_GUARD: u64 = 1 << 32;

#[derive(Clone)]
struct Mapping {
    backing: GuestBacking,
    start: u64,
    end: u64,
    offset: u64,
}

impl Mapping {
    fn physical_at(&self, address: u64) -> u64 {
        self.offset + (address - self.start)
    }
}

/// A retained physical slice resolved from GuestAddressSpace mapping metadata.
///
/// The backing identifies storage independently of its physical offset; compare
/// it with GuestBacking::shares_storage_with together with offsets. Copies use
/// GuestBacking::read/write at `offset`; page-aligned segments can be supplied
/// to GuestAddressSpace::map_backing to create aliases. Clones retain the
/// storage after the source mapping is replaced or dropped. This snapshots
/// mapping metadata; writes through aliases remain visible. Guest permission
/// and IPC policy checks remain the caller's responsibility.
#[derive(Clone)]
pub struct GuestPhysicalSegment {
    backing: GuestBacking,
    offset: u64,
    size: u64,
}
impl GuestPhysicalSegment {
    pub fn backing(&self) -> &GuestBacking {
        &self.backing
    }
    pub fn offset(&self) -> u64 {
        self.offset
    }
    pub fn size(&self) -> u64 {
        self.size
    }
    /// Reads a little-endian word within this retained, prevalidated segment.
    /// Mapping admission checked backing bounds and commitment; commitment never
    /// shrinks. Only the segment bounds need checking again. Uses an ordinary
    /// native load: aligned x86-64 reads are indivisible, unaligned reads may tear.
    #[inline]
    pub fn read_u32(&self, offset: u64) -> Result<u32, GuestMemoryError> {
        checked_end(offset, 4, self.size)?;
        // SAFETY: segments originate from admitted mappings (or narrower slices),
        // and this owner keeps their committed physical view alive after unmap.
        Ok(unsafe { self.backing.read_u32_validated(self.offset + offset) })
    }
    /// The part of this segment from `offset` for `size` bytes, retaining the
    /// same storage; None when it does not fit.
    pub fn slice(&self, offset: u64, size: u64) -> Option<Self> {
        (offset.checked_add(size)? <= self.size).then(|| Self {
            backing: self.backing.clone(),
            offset: self.offset + offset,
            size,
        })
    }
}

/// A guest address space: host views of physical memory and the mapping
/// metadata that describes them.
///
/// The mirror view is a host reservation the size of the address space,
/// readable and writable wherever guest memory is mapped. Host-side copies,
/// fills and atomics use it at `mirror + address`, so a range crossing several
/// mappings is one contiguous host range. It is created on the first mapping.
/// Spaces that run guest code also get a base view of the same mappings,
/// followed by an unmapped guard; it is for generated code, which reaches it
/// through its own protocol, and is read-write wherever mapped.
///
/// Mapping metadata is a sorted interval list edited in place. A mapping change
/// reserves everything it needs before it changes the first view, so an error
/// leaves mappings and bytes unchanged. A host failure while a view changes
/// (possible on Windows only; Linux aborts) poisons the space: every later
/// copy, fill, atomic and mapping change fails until `reset`, since the views
/// may no longer match the metadata. Metadata queries keep answering for the
/// mappings before the failed change; the physical segments they return stay
/// valid because they do not use the views.
///
/// Changes need `&mut self`; owners exclude readers during a change, for
/// example with a lock. Copies validate their full range first and leave
/// output and memory unchanged on error. They are not transactions against
/// concurrent writers; atomics are atomic across every alias.
pub struct GuestAddressSpace {
    backing: GuestBacking,
    size: u64,
    mappings: Vec<Mapping>,
    mirror: Option<FixedMemory>,
    base: Option<FixedMemory>,
    poisoned: bool,
}

// SAFETY: shared references only read metadata and access guest bytes through
// `copy` at addresses inside the mirror's mapped ranges; view pointers are
// stable for the lifetime of the space, and every view change takes `&mut`.
unsafe impl Sync for GuestAddressSpace {}

impl GuestAddressSpace {
    /// Supports 12..=39 address bits with 4 KiB guest pages. No host
    /// reservation is made until the first mapping. `map` uses `backing`.
    pub fn new(backing: GuestBacking, address_bits: u32) -> Result<Self, GuestMemoryError> {
        Self::with_size(backing, address_size(address_bits)?, false)
    }

    /// As `new`, for a space that runs guest code: reserves the mirror and the
    /// base view now, so a host without the address space fails here. The base
    /// view's reservation adds the inaccessible guards below and above the
    /// space (`LOWER_GUARD`, `UPPER_GUARD`).
    pub fn with_base_view(
        backing: GuestBacking,
        address_bits: u32,
    ) -> Result<Self, GuestMemoryError> {
        Self::with_size(backing, address_size(address_bits)?, true)
    }

    fn with_size(backing: GuestBacking, size: u64, base: bool) -> Result<Self, GuestMemoryError> {
        let mut space = Self {
            backing,
            size,
            mappings: Vec::new(),
            mirror: None,
            base: None,
            poisoned: false,
        };
        if base {
            let guarded = size
                .checked_add(LOWER_GUARD + UPPER_GUARD)
                .ok_or(GuestMemoryError::OutOfRange)?;
            space.base = Some(reserve_view(guarded)?);
            space.mirror = Some(reserve_view(size)?);
        }
        Ok(space)
    }

    pub fn size(&self) -> u64 {
        self.size
    }

    /// Host address of guest address zero in the base view, for spaces created
    /// with one. Generated code may access mapped pages through it while the
    /// owner excludes mapping changes; nothing else may dereference it.
    pub fn base_view(&self) -> Option<*mut u8> {
        // SAFETY: the reservation starts `LOWER_GUARD` bytes below guest
        // address zero.
        self.base
            .as_ref()
            .map(|view| unsafe { view.as_ptr().add(LOWER_GUARD as usize) })
    }

    /// Reserves the stable mirror before a shared mapping owner is published.
    pub fn ensure_mirror(&mut self) -> Result<*mut u8, GuestMemoryError> {
        if self.mirror.is_none() {
            self.mirror = Some(reserve_view(self.size)?);
        }
        Ok(self.mirror.as_ref().unwrap().as_ptr())
    }

    pub fn is_poisoned(&self) -> bool {
        self.poisoned
    }

    /// Replaces mappings in the guest range, without clearing physical bytes.
    /// All arguments must be page aligned and fit their respective spaces.
    /// Empty ranges validate endpoints. Errors leave existing mappings intact.
    pub fn map(&mut self, address: u64, offset: u64, size: u64) -> Result<(), GuestMemoryError> {
        self.map_backing(address, self.backing.clone(), offset, size)
    }

    /// Replaces mappings with another backing. Aliases share bytes with every
    /// mapping of the same backing offsets. Ranges must be page aligned and fit
    /// the guest space and the backing's committed storage; empty ranges
    /// validate endpoints. Errors leave mappings and bytes unchanged.
    pub fn map_backing(
        &mut self,
        address: u64,
        backing: GuestBacking,
        offset: u64,
        size: u64,
    ) -> Result<(), GuestMemoryError> {
        self.map_runs(std::iter::once((address, &backing, offset, size)))
    }

    /// Maps several `(address, backing, offset, size)` runs as one change,
    /// each as `map_backing` would. Every run is validated and room for all of
    /// them reserved before the first view changes, so an error leaves
    /// mappings unchanged. A later run replaces an earlier one where they
    /// overlap.
    pub fn map_runs<'a, I>(&mut self, runs: I) -> Result<(), GuestMemoryError>
    where
        I: Iterator<Item = (u64, &'a GuestBacking, u64, u64)> + Clone,
    {
        self.map_runs_after_prepare(runs, || Ok(()))
    }

    /// Runs a tracking invalidation after validation and allocation, before
    /// replacing any base or mirror view.
    pub fn map_runs_after_prepare<'a, I>(
        &mut self,
        runs: I,
        before: impl FnOnce() -> Result<(), GuestMemoryError>,
    ) -> Result<(), GuestMemoryError>
    where
        I: Iterator<Item = (u64, &'a GuestBacking, u64, u64)> + Clone,
    {
        let mut changes = 0;
        for (address, backing, offset, size) in runs.clone() {
            self.validate_run(address, backing, offset, size)?;
            changes += usize::from(size != 0);
        }
        if changes == 0 {
            return Ok(());
        }
        self.prepare_change(changes)?;
        before()?;
        for (address, backing, offset, size) in runs {
            let end = self.validate_run(address, backing, offset, size)?;
            if size == 0 {
                continue;
            }
            // Both views map read-write. The owner's tracking notification
            // then reprotects tracked regions.
            self.change_views(|view, zero| {
                view.map(
                    zero + address as usize,
                    backing.shared(),
                    offset as usize,
                    size as usize,
                    Protection::ReadWrite,
                )
            })?;
            self.replace(
                address,
                end,
                Some(Mapping {
                    backing: backing.clone(),
                    start: address,
                    end,
                    offset,
                }),
            );
        }
        Ok(())
    }

    fn validate_run(
        &self,
        address: u64,
        backing: &GuestBacking,
        offset: u64,
        size: u64,
    ) -> Result<u64, GuestMemoryError> {
        aligned(address | offset | size)?;
        let end = checked_end(address, size, self.size)?;
        backing.validate_range(offset, size)?;
        Ok(end)
    }

    /// Removes mapped pages, keeping the surviving parts of split mappings.
    /// Holes are accepted. Address and size must be page aligned and within
    /// the space; empty ranges validate endpoints. Errors leave all mappings
    /// intact.
    pub fn unmap(&mut self, address: u64, size: u64) -> Result<(), GuestMemoryError> {
        aligned(address | size)?;
        let end = checked_end(address, size, self.size)?;
        if size == 0 || self.intersections(address, end).is_empty() {
            return Ok(());
        }
        self.prepare_change(1)?;
        self.change_views(|view, zero| view.unmap(zero + address as usize, size as usize))?;
        self.replace(address, end, None);
        Ok(())
    }

    /// Unmaps every page from both views and clears the metadata, also
    /// clearing a poisoned state when the host calls succeed.
    pub fn reset(&mut self) -> Result<(), GuestMemoryError> {
        self.poisoned = true;
        for view in [&mut self.base, &mut self.mirror].into_iter().flatten() {
            view.reset().map_err(GuestMemoryError::Host)?;
        }
        self.mappings.clear();
        self.poisoned = false;
        Ok(())
    }

    /// Reserves metadata for `changes` map or unmap calls, each of which adds
    /// at most two mapping entries, and creates the mirror on the first mapping.
    fn prepare_change(&mut self, changes: usize) -> Result<(), GuestMemoryError> {
        if self.poisoned {
            return Err(GuestMemoryError::Host(poisoned()));
        }
        self.mappings
            .try_reserve(2 * changes)
            .map_err(GuestMemoryError::Allocation)?;
        if self.mirror.is_none() {
            self.mirror = Some(reserve_view(self.size)?);
        }
        for view in [&mut self.base, &mut self.mirror].into_iter().flatten() {
            view.reserve_transitions(changes)
                .map_err(GuestMemoryError::Allocation)?;
        }
        Ok(())
    }

    /// Applies `change` to each view with the view offset of guest address
    /// zero.
    fn change_views(
        &mut self,
        change: impl Fn(&mut FixedMemory, usize) -> io::Result<()>,
    ) -> Result<(), GuestMemoryError> {
        let views = [
            (self.base.as_mut(), LOWER_GUARD as usize),
            (self.mirror.as_mut(), 0),
        ];
        for (view, zero) in views {
            let Some(view) = view else { continue };
            if let Err(error) = change(view, zero) {
                self.poisoned = true;
                return Err(GuestMemoryError::Host(error));
            }
        }
        Ok(())
    }

    /// Edits the metadata in place. The caller reserved room for two more
    /// entries, so this does not allocate.
    fn replace(&mut self, start: u64, end: u64, replacement: Option<Mapping>) {
        let first = self
            .mappings
            .partition_point(|mapping| mapping.end <= start);
        let last = first + self.mappings[first..].partition_point(|mapping| mapping.start < end);
        let mut head = None;
        let mut tail = None;
        if first < last {
            let old = &self.mappings[first];
            if old.start < start {
                head = Some(Mapping {
                    end: start,
                    ..old.clone()
                });
            }
            let old = &self.mappings[last - 1];
            if old.end > end {
                tail = Some(Mapping {
                    start: end,
                    offset: old.physical_at(end),
                    ..old.clone()
                });
            }
        }
        // Reuse the slots of the replaced entries, insert past them, then drop
        // the slots left over.
        let mut position = first;
        let mut removed = last;
        for piece in [head, replacement, tail].into_iter().flatten() {
            if position < removed {
                self.mappings[position] = piece;
            } else {
                self.mappings.insert(position, piece);
                removed = position + 1;
            }
            position += 1;
        }
        self.mappings.drain(position..removed);
        // Join the edited window with its neighbors where storage continues.
        let mut index = first.saturating_sub(1);
        let mut limit = position;
        while index < limit && index + 1 < self.mappings.len() {
            let (left, right) = (&self.mappings[index], &self.mappings[index + 1]);
            if left.end == right.start
                && left.backing.shares_storage_with(&right.backing)
                && left.physical_at(right.start) == right.offset
            {
                self.mappings[index].end = self.mappings.remove(index + 1).end;
                limit -= 1;
            } else {
                index += 1;
            }
        }
    }

    /// Current virtual mapping intervals, without exposing physical storage.
    pub fn mapped_ranges(&self) -> impl Iterator<Item = std::ops::Range<u64>> + '_ {
        self.mappings
            .iter()
            .map(|mapping| mapping.start..mapping.end)
    }

    /// Mapping intervals clipped to `range`, in address order.
    pub fn mapped_ranges_in(
        &self,
        range: std::ops::Range<u64>,
    ) -> impl Iterator<Item = std::ops::Range<u64>> + '_ {
        let end = range.end.max(range.start);
        self.intersections(range.start, end)
            .iter()
            .map(move |mapping| mapping.start.max(range.start)..mapping.end.min(end))
    }

    /// Returns the contiguous mapped prefix without reading or protecting memory.
    pub fn mapped_size(&self, address: u64, maximum: u64) -> u64 {
        if self.is_poisoned() || address >= self.size {
            return 0;
        }
        let end = address + maximum.min(self.size - address);
        let mut cursor = address;
        let first = self
            .mappings
            .partition_point(|mapping| mapping.end <= address);
        for mapping in &self.mappings[first..] {
            if mapping.start > cursor || cursor == end {
                break;
            }
            cursor = mapping.end.min(end);
        }
        cursor - address
    }

    pub fn is_mapped(&self, address: u64) -> bool {
        address < self.size && self.validate(address, 1).is_ok()
    }

    /// Empty ranges at or below the space limit are mapped vacuously.
    pub fn is_range_mapped(&self, address: u64, size: u64) -> bool {
        self.validate(address, size).is_ok()
    }

    /// Checks the complete mapped range without copying bytes or retaining storage.
    /// Empty ranges validate endpoints; holes report the first unmapped byte.
    pub fn validate_mapped_range(&self, address: u64, size: u64) -> Result<(), GuestMemoryError> {
        self.validate(address, size).map(|_| ())
    }

    /// Retains one physically contiguous mapped range without allocating metadata.
    /// Empty, fragmented, unmapped or overflowing ranges return None. This is
    /// physical mapping metadata, not a guest memory-manager span policy.
    pub fn resolve_contiguous(&self, address: u64, size: u64) -> Option<GuestPhysicalSegment> {
        if size == 0 {
            return None;
        }
        let end = address.checked_add(size).filter(|end| *end <= self.size)?;
        let index = self
            .mappings
            .partition_point(|mapping| mapping.end <= address);
        let mapping = self.mappings.get(index)?;
        if address < mapping.start || end > mapping.end {
            return None;
        }
        Some(GuestPhysicalSegment {
            backing: mapping.backing.clone(),
            offset: mapping.physical_at(address),
            size,
        })
    }

    /// Resolves the complete mapped range into retained physical segments in
    /// increasing guest-address order, clipping the first and last segments.
    /// The full range is checked before any result is built; holes, overflow or
    /// allocation failure return no usable partial segments. Empty valid ranges
    /// return an empty vector, including an endpoint at the address-space limit.
    /// Segments retain the resolved storage across later mapping changes.
    /// Guest permissions and IPC/device policy remain the caller's responsibility.
    pub fn resolve(
        &self,
        address: u64,
        size: u64,
    ) -> Result<Vec<GuestPhysicalSegment>, GuestMemoryError> {
        let retained = self.physical_segments(address, size)?;
        let mut segments = Vec::new();
        segments
            .try_reserve_exact(retained.len())
            .map_err(GuestMemoryError::Allocation)?;
        segments.extend(retained);
        Ok(segments)
    }

    /// Validates a complete range before iterating its retained storage owners.
    /// The iterator allocates no metadata; a device capture can admit all runs
    /// before allocating its combined owner list.
    pub fn physical_segments(
        &self,
        address: u64,
        size: u64,
    ) -> Result<impl ExactSizeIterator<Item = GuestPhysicalSegment> + '_, GuestMemoryError> {
        let end = self.validate(address, size)?;
        Ok(self.intersections(address, end).iter().map(move |mapping| {
            let start = address.max(mapping.start);
            GuestPhysicalSegment {
                backing: mapping.backing.clone(),
                offset: mapping.physical_at(start),
                size: mapping.end.min(end) - start,
            }
        }))
    }

    /// The mapped parts of `address..address + size` with their guest addresses, in increasing
    /// address order; unmapped pages have none.
    pub fn mapped_segments(
        &self,
        address: u64,
        size: u64,
    ) -> impl Iterator<Item = (u64, GuestPhysicalSegment)> + '_ {
        let end = address.saturating_add(size).min(self.size).max(address);
        self.intersections(address, end).iter().map(move |mapping| {
            let start = address.max(mapping.start);
            let segment = GuestPhysicalSegment {
                backing: mapping.backing.clone(),
                offset: mapping.physical_at(start),
                size: mapping.end.min(end) - start,
            };
            (start, segment)
        })
    }

    /// Copies bytes into output after validating every mapping in the range.
    /// Callers decode scalar/instruction values with explicit byte order.
    pub fn read(&self, address: u64, output: &mut [u8]) -> Result<(), GuestMemoryError> {
        if let Some((source, _)) = self.mirror_range(address, output.len() as u64)? {
            // SAFETY: the validated range is mapped in the mirror.
            unsafe { copy::read(source, output) };
        }
        Ok(())
    }

    /// Copies bytes after validating every mapping. Aliased destinations are
    /// written in increasing guest-address order, one copy per mapping.
    pub fn write(&self, address: u64, input: &[u8]) -> Result<(), GuestMemoryError> {
        let Some((destination, first)) = self.mirror_range(address, input.len() as u64)? else {
            return Ok(());
        };
        let end = address + input.len() as u64;
        let mut start = address;
        for mapping in &self.mappings[first..] {
            if start == end {
                break;
            }
            let stop = mapping.end.min(end);
            let offset = (start - address) as usize;
            // SAFETY: the validated range is mapped writable in the mirror.
            // Two mappings can alias one physical page, so a later mapping's
            // bytes are copied after an earlier one's.
            unsafe {
                copy::write(
                    destination.add(offset),
                    &input[offset..(stop - address) as usize],
                )
            };
            start = stop;
        }
        Ok(())
    }

    pub fn atomic_read(&self, address: u64, bytes: u8) -> Result<u128, GuestMemoryError> {
        crate::access::validate_atomic_access(address, bytes)?;
        let (source, _) = self
            .mirror_range(address, u64::from(bytes))?
            .expect("atomic widths are nonzero");
        // SAFETY: the validated range is mapped readable and writable.
        unsafe { copy::load(source, bytes) }
    }

    pub fn compare_exchange(
        &self,
        address: u64,
        bytes: u8,
        expected: u128,
        value: u128,
    ) -> Result<u128, GuestMemoryError> {
        crate::access::validate_atomic_access(address, bytes)?;
        let (destination, _) = self
            .mirror_range(address, u64::from(bytes))?
            .expect("atomic widths are nonzero");
        // SAFETY: the validated range is mapped readable and writable.
        unsafe { copy::compare_exchange(destination, bytes, expected, value) }
    }

    /// Fills a fully mapped range with one host fill.
    pub fn fill(&self, address: u64, size: u64, value: u8) -> Result<(), GuestMemoryError> {
        if let Some((destination, _)) = self.mirror_range(address, size)? {
            // SAFETY: the validated range is mapped writable in the mirror.
            unsafe { copy::fill(destination, size as usize, value) };
        }
        Ok(())
    }

    /// Fills mapped words with a little-endian value. Address and size must
    /// be multiples of four.
    pub fn fill_u32(&self, address: u64, size: u64, value: u32) -> Result<(), GuestMemoryError> {
        if address & 3 != 0 || size & 3 != 0 {
            return Err(GuestMemoryError::Unaligned);
        }
        if let Some((destination, _)) = self.mirror_range(address, size)? {
            // SAFETY: the validated range is mapped writable in the mirror.
            unsafe { copy::fill_u32(destination, size as usize, value) };
        }
        Ok(())
    }

    /// Validates a range and returns its mirror address with the index of the
    /// mapping holding its first byte, or None when the range is empty.
    fn mirror_range(
        &self,
        address: u64,
        size: u64,
    ) -> Result<Option<(*mut u8, usize)>, GuestMemoryError> {
        let (first, _) = self.locate(address, size)?;
        if size == 0 {
            return Ok(None);
        }
        if self.poisoned {
            return Err(GuestMemoryError::Host(poisoned()));
        }
        let mirror = self.mirror.as_ref().expect("a mapped range has a mirror");
        // SAFETY: the validated range lies inside the reservation.
        Ok(Some((
            unsafe { mirror.as_ptr().add(address as usize) },
            first,
        )))
    }

    fn intersections(&self, address: u64, end: u64) -> &[Mapping] {
        let first = self
            .mappings
            .partition_point(|mapping| mapping.end <= address);
        if address == end {
            return &self.mappings[first..first];
        }
        let count = self.mappings[first..].partition_point(|mapping| mapping.start < end);
        &self.mappings[first..first + count]
    }

    /// Returns the end of a completely mapped range; a hole reports its first byte.
    fn validate(&self, address: u64, size: u64) -> Result<u64, GuestMemoryError> {
        self.locate(address, size).map(|(_, end)| end)
    }

    /// Validates a range, returning the index of the mapping that holds its
    /// first byte and the range's end.
    fn locate(&self, address: u64, size: u64) -> Result<(usize, u64), GuestMemoryError> {
        let end = checked_end(address, size, self.size)?;
        if size == 0 {
            return Ok((0, end));
        }
        let first = self
            .mappings
            .partition_point(|mapping| mapping.end <= address);
        let mut index = first;
        let mut next = address;
        while let Some(mapping) = self.mappings.get(index) {
            if mapping.start > next {
                break;
            }
            next = mapping.end.min(end);
            if next == end {
                return Ok((first, end));
            }
            index += 1;
        }
        Err(GuestMemoryError::Unmapped { address: next })
    }
}

fn address_size(address_bits: u32) -> Result<u64, GuestMemoryError> {
    if !(12..=39).contains(&address_bits) {
        return Err(GuestMemoryError::InvalidAddressBits(address_bits));
    }
    Ok(1u64 << address_bits)
}

fn reserve_view(size: u64) -> Result<FixedMemory, GuestMemoryError> {
    let size = usize::try_from(size).map_err(|_| GuestMemoryError::OutOfRange)?;
    FixedMemory::new(size).map_err(GuestMemoryError::Host)
}

fn poisoned() -> io::Error {
    io::Error::other("guest address space is poisoned by a failed view change; reset it")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PAGE_SIZE;
    use std::sync::Arc;

    #[test]
    fn mappings_release_independent_storage_after_the_last_alias() {
        let default = GuestBacking::new(PAGE_SIZE as usize).unwrap();
        let default_owner = Arc::downgrade(&default.0);
        let mut space = GuestAddressSpace::new(default, 32).unwrap();
        let backing = GuestBacking::new(3 * PAGE_SIZE as usize).unwrap();
        let owner = Arc::downgrade(&backing.0);
        space
            .map_backing(PAGE_SIZE, backing.clone(), 0, 3 * PAGE_SIZE)
            .unwrap();
        space
            .map_backing(8 * PAGE_SIZE, backing.clone(), PAGE_SIZE, PAGE_SIZE)
            .unwrap();
        drop(backing);
        space.write(2 * PAGE_SIZE, &[37]).unwrap();
        space.unmap(2 * PAGE_SIZE, PAGE_SIZE).unwrap();
        let mut output = [0];
        space.read(8 * PAGE_SIZE, &mut output).unwrap();
        assert_eq!(output, [37]);
        space.unmap(PAGE_SIZE, 3 * PAGE_SIZE).unwrap();
        assert!(owner.upgrade().is_some());
        space.map(8 * PAGE_SIZE, 0, PAGE_SIZE).unwrap();
        assert!(owner.upgrade().is_none());
        space.unmap(8 * PAGE_SIZE, PAGE_SIZE).unwrap();
        assert!(default_owner.upgrade().is_some());
        space.map(PAGE_SIZE, 0, PAGE_SIZE).unwrap();
        space.write(PAGE_SIZE, &[59]).unwrap();
        space.read(PAGE_SIZE, &mut output).unwrap();
        assert_eq!(output, [59]);
        drop(space);
        assert!(default_owner.upgrade().is_none());
    }

    #[test]
    fn rejected_backing_replacement_releases_the_supplied_owner() {
        let default = GuestBacking::new(PAGE_SIZE as usize).unwrap();
        let mut space = GuestAddressSpace::new(default, 32).unwrap();
        space.map(PAGE_SIZE, 0, PAGE_SIZE).unwrap();
        space.write(PAGE_SIZE, &[17]).unwrap();
        let backing = GuestBacking::new(PAGE_SIZE as usize).unwrap();
        let owner = Arc::downgrade(&backing.0);
        assert!(matches!(
            space.map_backing(PAGE_SIZE, backing, PAGE_SIZE, PAGE_SIZE),
            Err(GuestMemoryError::OutOfRange)
        ));
        assert!(owner.upgrade().is_none());
        let mut output = [0];
        space.read(PAGE_SIZE, &mut output).unwrap();
        assert_eq!(output, [17]);
    }

    #[test]
    fn poisoned_space_rejects_access_and_changes_until_reset() {
        let backing = GuestBacking::new(2 * PAGE_SIZE as usize).unwrap();
        let mut space = GuestAddressSpace::with_base_view(backing.clone(), 32).unwrap();
        space.map(PAGE_SIZE, 0, PAGE_SIZE).unwrap();
        space.write(PAGE_SIZE, &[5]).unwrap();
        // A failed view change sets this; Linux aborts instead of failing.
        space.poisoned = true;
        let host = |result| matches!(result, Err(GuestMemoryError::Host(_)));
        let mut byte = [9];
        assert!(host(space.read(PAGE_SIZE, &mut byte)));
        assert_eq!(byte, [9]);
        assert!(host(space.write(PAGE_SIZE, &[6])));
        assert!(host(space.fill(PAGE_SIZE, 1, 6)));
        assert!(host(space.fill_u32(PAGE_SIZE, 4, 6).map(|_| ())));
        assert!(host(space.atomic_read(PAGE_SIZE, 8).map(|_| ())));
        assert!(host(space.compare_exchange(PAGE_SIZE, 8, 5, 6).map(|_| ())));
        assert!(host(space.map(2 * PAGE_SIZE, PAGE_SIZE, PAGE_SIZE)));
        assert!(host(space.unmap(PAGE_SIZE, PAGE_SIZE)));
        // Metadata still describes the mappings before the failure, and the
        // physical memory it resolves does not depend on the views.
        assert!(space.is_mapped(PAGE_SIZE));
        let segment = space.resolve_contiguous(PAGE_SIZE, 1).unwrap();
        segment.backing().read(segment.offset(), &mut byte).unwrap();
        assert_eq!(byte, [5]);
        space.reset().unwrap();
        assert!(!space.is_poisoned());
        assert!(!space.is_mapped(PAGE_SIZE));
        space.map(PAGE_SIZE, 0, PAGE_SIZE).unwrap();
        space.read(PAGE_SIZE, &mut byte).unwrap();
        assert_eq!(byte, [5]);
    }

    #[test]
    fn metadata_joins_storage_and_splits_around_replacements() {
        let ranges = |space: &GuestAddressSpace| {
            space
                .mapped_ranges()
                .map(|range| (range.start, range.end))
                .collect::<Vec<_>>()
        };
        let backing = GuestBacking::new(8 * PAGE_SIZE as usize).unwrap();
        let mut space = GuestAddressSpace::new(backing, 32).unwrap();
        for page in 0..4 {
            space
                .map(page * PAGE_SIZE, page * PAGE_SIZE, PAGE_SIZE)
                .unwrap();
        }
        assert_eq!(ranges(&space), [(0, 4 * PAGE_SIZE)]);
        space.map(PAGE_SIZE, 6 * PAGE_SIZE, PAGE_SIZE).unwrap();
        assert_eq!(
            ranges(&space),
            [
                (0, PAGE_SIZE),
                (PAGE_SIZE, 2 * PAGE_SIZE),
                (2 * PAGE_SIZE, 4 * PAGE_SIZE)
            ]
        );
        space.map(PAGE_SIZE, PAGE_SIZE, PAGE_SIZE).unwrap();
        assert_eq!(ranges(&space), [(0, 4 * PAGE_SIZE)]);
        space.unmap(PAGE_SIZE, 2 * PAGE_SIZE).unwrap();
        assert_eq!(
            ranges(&space),
            [(0, PAGE_SIZE), (3 * PAGE_SIZE, 4 * PAGE_SIZE)]
        );
    }
}
