use crate::RetainedProcessMemory;
use jinnxd_memory::{
    AccessEvent, AccessKind, GuestMemory, GuestMemoryError, GuestPhysicalSegment,
    MultiRegionHandle, RegionFlags, RegionHandle, RegionTarget,
};

/// Device copies use the current process-VA mirror, independently of guest permissions.
pub struct DeviceMemoryView<'a>(&'a RetainedProcessMemory);
impl RetainedProcessMemory {
    pub fn device_view(&self) -> DeviceMemoryView<'_> {
        DeviceMemoryView(self)
    }
}
impl<'a> DeviceMemoryView<'a> {
    pub fn retain(&self) -> RetainedProcessMemory {
        self.0.clone()
    }

    pub fn validate_mapped_range(&self, address: u64, size: u64) -> Result<(), GuestMemoryError> {
        self.0.0.tracker.validate_mapped_range(address, size)
    }
    pub fn begin_tracking(
        &self,
        address: u64,
        size: u64,
        id: i32,
        flags: RegionFlags,
    ) -> Result<RegionHandle, GuestMemoryError> {
        self.0.begin_tracking(address, size, id, flags)
    }
    pub fn begin_granular_tracking(
        &self,
        address: u64,
        size: u64,
        inherited: Vec<RegionHandle>,
        granularity: u64,
        id: i32,
        flags: RegionFlags,
    ) -> Result<MultiRegionHandle, GuestMemoryError> {
        self.0
            .begin_granular_tracking(address, size, inherited, granularity, id, flags)
    }
    /// Calls `visit` with the guest range of each group of pages whose noticed stores may have
    /// marked them written, in time proportional to the marked groups. As
    /// `MemoryTracker::written_groups`, for one owner at a time that takes no marks meanwhile.
    pub fn written_groups(&self, visit: impl FnMut(std::ops::Range<u64>)) {
        self.0.0.tracker.written_groups(visit);
    }
    pub fn is_mapped(&self, address: u64) -> bool {
        self.0.0.tracker.is_range_mapped(address, 1)
    }
    /// Validates an untracked source before the caller waits for its destination.
    pub fn prepare_read(
        &self,
        address: u64,
        size: usize,
    ) -> Result<DeviceMemoryRead<'a>, GuestMemoryError> {
        super::native_memory::CpuMemoryView(&self.0.0)
            .prepare_read(address, size)
            .map(DeviceMemoryRead)
    }
    pub fn read_untracked(&self, address: u64, output: &mut [u8]) -> Result<(), GuestMemoryError> {
        super::native_memory::CpuMemoryView(&self.0.0).read_with_tracking(
            address,
            output,
            crate::native_memory::ReadTracking::Untracked,
        )
    }
    pub fn read_tracked(&self, address: u64, output: &mut [u8]) -> Result<(), GuestMemoryError> {
        super::native_memory::CpuMemoryView(&self.0.0).read(address, output)
    }
    /// Whether a tracked read of the range would signal tracking, which runs
    /// the actions of the resources that hold newer data for it.
    pub fn read_signals_tracking(&self, address: u64, size: u64) -> Result<bool, GuestMemoryError> {
        self.0.0.tracker.reads_signal(address, size)
    }
    /// The bytes of a mapped contiguous range, read in place while the view
    /// lives. Read tracking is signalled before the bytes are returned.
    pub fn tracked_bytes(
        &self,
        address: u64,
        size: usize,
    ) -> Result<jinnxd_memory::copy::SharedBytes<'a>, GuestMemoryError> {
        super::native_memory::CpuMemoryView(&self.0.0).shared_bytes(
            address,
            size,
            crate::native_memory::ReadTracking::Tracked,
        )
    }
    /// As [`Self::tracked_bytes`], without tracking.
    pub fn untracked_bytes(
        &self,
        address: u64,
        size: usize,
    ) -> Result<jinnxd_memory::copy::SharedBytes<'a>, GuestMemoryError> {
        super::native_memory::CpuMemoryView(&self.0.0).shared_bytes(
            address,
            size,
            crate::native_memory::ReadTracking::Untracked,
        )
    }
    /// Whether the mirror holds `expected` at `address`, compared in place.
    pub fn matches_untracked(
        &self,
        address: u64,
        expected: &[u8],
    ) -> Result<bool, GuestMemoryError> {
        jinnxd_memory::UntrackedMemory::matches_untracked(&*self.0.0, address, expected)
    }
    /// Signals a read of the range, then writes `input` untracked where it
    /// differs from the mirror, compared in place. True when it differed.
    /// The write signals no tracking: the writer marks the handles that must
    /// see it, as for `write_untracked`.
    pub fn write_with_redundancy_check(
        &self,
        address: u64,
        input: &[u8],
    ) -> Result<bool, GuestMemoryError> {
        self.0
            .0
            .tracker
            .signal_memory_tracking(address, input.len() as u64, false)?;
        let changed = !self.matches_untracked(address, input)?;
        if changed {
            self.write_untracked(address, input)?;
        }
        Ok(changed)
    }
    pub fn write(&self, address: u64, input: &[u8]) -> Result<(), GuestMemoryError> {
        super::native_memory::CpuMemoryView(&self.0.0).write(address, input)
    }
    /// Atomically reads four or eight naturally aligned bytes through the
    /// device mirror, after signalling a tracked read of them.
    pub fn atomic_read(&self, address: u64, bytes: u8) -> Result<u64, GuestMemoryError> {
        if !matches!(bytes, 4 | 8) {
            return Err(GuestMemoryError::InvalidAtomicWidth(bytes));
        }
        let view = super::native_memory::CpuMemoryView(&self.0.0);
        // The width bounds the value to 64 bits.
        Ok(view.atomic_read(address, bytes)? as u64)
    }
    /// Atomically reads four or eight naturally aligned bytes through the
    /// device mirror without signalling tracking.
    pub fn atomic_read_untracked(&self, address: u64, bytes: u8) -> Result<u64, GuestMemoryError> {
        if !matches!(bytes, 4 | 8) {
            return Err(GuestMemoryError::InvalidAtomicWidth(bytes));
        }
        let view = super::native_memory::CpuMemoryView(&self.0.0);
        // The width bounds the value to 64 bits.
        Ok(view.atomic_read_untracked(address, bytes)? as u64)
    }
    /// Atomically replaces four or eight naturally aligned bytes with
    /// `update` of their value, through the device mirror, and returns the
    /// value replaced. `update` may run more than once when another writer
    /// changes the bytes meanwhile; it receives the value zero-extended and
    /// its result is truncated to the width. CPU permissions do not restrict
    /// device access. Mapping and tracking failures propagate before a
    /// successful store.
    pub fn atomic_update(
        &self,
        address: u64,
        bytes: u8,
        mut update: impl FnMut(u64) -> u64,
    ) -> Result<u64, GuestMemoryError> {
        if !matches!(bytes, 4 | 8) {
            return Err(GuestMemoryError::InvalidAtomicWidth(bytes));
        }
        let mask = u64::MAX >> (64 - 8 * u32::from(bytes));
        let view = super::native_memory::CpuMemoryView(&self.0.0);
        // The first exchange assumes zero, which saves a read when it holds.
        let mut expected = 0;
        loop {
            let value = u128::from(update(expected as u64) & mask);
            let observed = view.compare_exchange(address, bytes, expected, value)?;
            if observed == expected {
                return Ok(observed as u64);
            }
            expected = observed;
        }
    }
    /// Announces a write of the range before its bytes land; the writer reports them with
    /// [`Self::landed`] once they are in memory.
    pub fn notify_write(&self, address: u64, size: u64) -> Result<(), GuestMemoryError> {
        self.0.0.tracker.signal_memory_tracking(address, size, true)
    }
    /// Reports that the bytes of a write announced with [`Self::notify_write`] are in memory
    /// ([`jinnxd_memory::MemoryTracker::landed`]).
    pub fn landed(&self, address: u64, size: u64) -> Result<(), GuestMemoryError> {
        self.0.0.tracker.landed(address, size)
    }
    /// Marks the tracking handles of `id` in a range that was written
    /// without signalling tracking.
    pub fn signal_untracked_write(
        &self,
        address: u64,
        size: u64,
        id: i32,
    ) -> Result<(), GuestMemoryError> {
        self.0.0.tracker.signal_untracked_write(address, size, id)
    }
    /// The unsaved GPU writes to a range ([`jinnxd_memory::MemoryTracker::unsaved_writes_below`]).
    pub fn unsaved_writes_below(
        &self,
        address: u64,
        size: u64,
        id: i32,
    ) -> jinnxd_memory::UnsavedWritesBelow {
        self.0.0.tracker.unsaved_writes_below(address, size, id)
    }
    pub fn write_if(
        &self,
        address: u64,
        input: &[u8],
        valid: impl FnOnce() -> bool,
    ) -> Result<bool, GuestMemoryError> {
        self.notify_write(address, input.len() as u64)?;
        if !valid() {
            return Ok(false);
        }
        self.write_untracked(address, input)?;
        self.landed(address, input.len() as u64)?;
        Ok(true)
    }
    /// The tracker's count of unmappings that reached a tracking handle.
    pub fn unmap_count(&self) -> u64 {
        self.0.0.tracker.unmap_count()
    }
    /// Writes without signalling tracking. The handles of other owners on
    /// the range stay clean: the writer marks those that must see the write
    /// with `signal_untracked_write`.
    pub fn write_untracked(&self, address: u64, input: &[u8]) -> Result<(), GuestMemoryError> {
        super::native_memory::CpuMemoryView(&self.0.0).write_untracked(address, input)
    }
    /// As `write_untracked`, from bytes other threads may change meanwhile.
    pub fn write_untracked_shared(
        &self,
        address: u64,
        input: jinnxd_memory::copy::SharedBytes<'_>,
    ) -> Result<(), GuestMemoryError> {
        super::native_memory::CpuMemoryView(&self.0.0).write_untracked_shared(address, input)
    }
    pub fn acquire_write_backing(
        &self,
        address: u64,
        size: u64,
    ) -> Result<Vec<GuestPhysicalSegment>, GuestMemoryError> {
        self.notify_write(address, size)?;
        self.resolve_physical(address, size)
    }
    /// Physical metadata capture ends before callbacks or GPU waits begin.
    pub fn resolve_physical(
        &self,
        address: u64,
        size: u64,
    ) -> Result<Vec<GuestPhysicalSegment>, GuestMemoryError> {
        self.0.0.read().memory.resolve(address, size)
    }
    /// The mapped parts of a range with their guest addresses, in increasing address order;
    /// unmapped pages have none.
    pub fn resolve_mapped(&self, address: u64, size: u64) -> Vec<(u64, GuestPhysicalSegment)> {
        self.0
            .0
            .read()
            .memory
            .mapped_segments(address, size)
            .collect()
    }
    pub fn capture_mappings(&self) -> DeviceMappingCapture<'_> {
        DeviceMappingCapture(self.0.0.read())
    }
}

/// A short mapping guard for physical metadata, without guest-byte access.
pub struct DeviceMappingCapture<'a>(std::sync::RwLockReadGuard<'a, crate::process::MemoryInner>);
impl DeviceMappingCapture<'_> {
    pub fn physical_segments(
        &self,
        address: u64,
        size: u64,
    ) -> Result<impl ExactSizeIterator<Item = GuestPhysicalSegment> + '_, GuestMemoryError> {
        self.0.memory.physical_segments(address, size)
    }
}

/// Process resource writes belong to the GPU executor's exclusive graph.
/// Ordinary retained memory views cannot invoke precise resource callbacks.
pub struct ResourceWriter {
    // Retire callbacks while the process mapping owner is retained.
    tracking: jinnxd_memory::ResourceTrackingOwner,
    memory: RetainedProcessMemory,
}
impl RetainedProcessMemory {
    pub fn claim_resource_writer(&self) -> Result<ResourceWriter, GuestMemoryError> {
        Ok(ResourceWriter {
            memory: self.clone(),
            tracking: self.0.tracker.claim_resource_tracking()?,
        })
    }
}
impl ResourceWriter {
    pub fn memory(&self) -> &RetainedProcessMemory {
        &self.memory
    }
    pub fn prepare_precise_tracking(
        &mut self,
        address: u64,
        size: u64,
        inherited: Vec<RegionHandle>,
        granularity: Option<u64>,
        id: i32,
        flags: RegionFlags,
    ) -> Result<
        (
            jinnxd_memory::PreciseQuery,
            jinnxd_memory::PreciseRegistration<'_>,
        ),
        GuestMemoryError,
    > {
        self.tracking
            .prepare_precise_tracking(address, size, inherited, granularity, id, flags)
    }
    pub fn write_tracked_resource(
        &self,
        address: u64,
        input: &[u8],
        exempt_id: Option<i32>,
    ) -> Result<(), GuestMemoryError> {
        self.resource_event(address, input.len() as u64, exempt_id)?;
        let view = self.memory.device_view();
        view.write_untracked(address, input)?;
        view.landed(address, input.len() as u64)
    }
    pub fn fill_tracked_resource(
        &self,
        address: u64,
        size: u64,
        value: u32,
        exempt_id: Option<i32>,
    ) -> Result<(), GuestMemoryError> {
        self.resource_event(address, size, exempt_id)?;
        super::native_memory::CpuMemoryView(&self.memory.0).fill_untracked(address, size, value)?;
        self.memory.device_view().landed(address, size)
    }
    fn resource_event(
        &self,
        address: u64,
        size: u64,
        exempt_id: Option<i32>,
    ) -> Result<(), GuestMemoryError> {
        let tracker = &self.memory.0.tracker;
        if address
            .checked_sub(tracker.address())
            .and_then(|offset| offset.checked_add(size))
            .is_none_or(|end| end > tracker.size())
        {
            return Err(GuestMemoryError::OutOfRange);
        }
        self.tracking.virtual_memory_event(
            AccessEvent {
                address,
                size,
                access: AccessKind::Write,
            },
            RegionTarget::Managed,
            exempt_id,
        )?;
        Ok(())
    }
}

/// A bounded source validated when prepared, retaining its mirror reservation.
/// Concurrent unmap/remap can invalidate the native access; this does not pin
/// mappings or create a Rust reference to guest bytes.
pub struct DeviceMemoryRead<'a>(pub(super) super::native_memory::PreparedRead<'a>);
