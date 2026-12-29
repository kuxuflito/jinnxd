use crate::{KernelError, PreparationError};
use jinnxd_memory::{GuestAddressSpace, GuestBacking, GuestMemoryError, PAGE_MASK};

#[derive(Clone)]
struct Segment {
    backing: Option<GuestBacking>,
    offset: u64,
    size: u64,
    lease: Option<crate::physical_pools::PhysicalLease>,
    physical: Option<crate::physical_pools::PhysicalDescriptor>,
}

/// Physical pages as offset ranges of their backing: the kernel's DRAM, or a
/// private backing for each allocation of a pool-less (test) process. The
/// backing survives unmapping; pool references belong to allocations and
/// mappings.
#[derive(Clone)]
pub struct MemoryPages {
    segments: Vec<Segment>,
    size: u64,
}
impl MemoryPages {
    pub fn new(size: u64) -> Result<Self, PreparationError> {
        if size == 0 || size & PAGE_MASK != 0 {
            return Err(KernelError::InvalidSize.into());
        }
        let host_size = usize::try_from(size)
            .ok()
            .filter(|size| *size <= isize::MAX as usize)
            .ok_or(PreparationError::SizeOverflow)?;
        Ok(Self {
            segments: vec![Segment {
                backing: Some(GuestBacking::new(host_size)?),
                offset: 0,
                size,
                lease: None,
                physical: None,
            }],
            size,
        })
    }
    pub(crate) fn empty() -> Self {
        Self {
            segments: Vec::new(),
            size: 0,
        }
    }
    pub(crate) fn reserve_segments(&mut self, count: usize) -> Result<(), PreparationError> {
        self.segments.try_reserve(count)?;
        Ok(())
    }
    pub(crate) fn push_physical(
        &mut self,
        backing: GuestBacking,
        offset: u64,
        size: u64,
        lease: crate::physical_pools::PhysicalLease,
    ) {
        self.segments.push(Segment {
            backing: Some(backing),
            offset,
            size,
            physical: Some(lease.descriptor()),
            lease: Some(lease),
        });
        self.size += size;
    }
    pub(crate) fn push_descriptor(
        &mut self,
        backing: GuestBacking,
        offset: u64,
        size: u64,
        physical: crate::physical_pools::PhysicalDescriptor,
    ) {
        self.segments.push(Segment {
            backing: Some(backing),
            offset,
            size,
            lease: None,
            physical: Some(physical),
        });
        self.size += size;
    }
    /// An unmapped software PTE still contributes a physical page-list entry.
    /// It has no usable host backing and acquires no physical-pool reference.
    pub(crate) fn push_zero_pte(&mut self) {
        self.segments.push(Segment {
            backing: None,
            offset: 0,
            size: 0x1000,
            lease: None,
            physical: None,
        });
        self.size += 0x1000;
    }
    pub(crate) fn append(&mut self, pages: Self) -> Result<(), PreparationError> {
        self.segments.try_reserve(pages.segments.len())?;
        self.size += pages.size;
        self.segments.extend(pages.segments);
        Ok(())
    }
    fn slice_impl(
        &self,
        offset: u64,
        size: u64,
        retain_reference: bool,
    ) -> Result<Self, PreparationError> {
        if (offset | size) & PAGE_MASK != 0
            || size == 0
            || offset.checked_add(size).is_none_or(|end| end > self.size)
        {
            return Err(KernelError::InvalidMemoryRange.into());
        }
        let mut result = Self::empty();
        result.reserve_segments(self.segments.len())?;
        let mut position = 0;
        for segment in &self.segments {
            let start = offset.max(position);
            let end = (offset + size).min(position + segment.size);
            if start < end {
                result.segments.push(Segment {
                    backing: segment.backing.clone(),
                    offset: segment.offset + start - position,
                    size: end - start,
                    physical: segment
                        .physical
                        .as_ref()
                        .map(|physical| physical.slice(start - position, end - start)),
                    lease: if retain_reference {
                        segment
                            .lease
                            .as_ref()
                            .map(|lease| lease.slice(start - position, end - start))
                            .transpose()?
                    } else {
                        None
                    },
                });
            }
            position += segment.size;
        }
        result.size = size;
        Ok(result)
    }
    pub(crate) fn slice(&self, offset: u64, size: u64) -> Result<Self, PreparationError> {
        self.slice_impl(offset, size, true)
    }
    pub(crate) fn descriptor_slice(
        &self,
        offset: u64,
        size: u64,
    ) -> Result<Self, PreparationError> {
        self.slice_impl(offset, size, false)
    }
    /// Takes a mapping reference on every physical page, as `KScopedPageList`
    /// does.
    ///
    /// # Panics
    /// Callers map only pages whose memory state allows the mapping, and
    /// neither unmapped nor thread-local memory has such a state. So every
    /// segment has backing, and no physical page comes from the TLS slab,
    /// which no region manager counts. Either failing is a kernel defect.
    pub(crate) fn acquire_mapping(&self) -> Result<Self, PreparationError> {
        let mut segments: Vec<Segment> = Vec::new();
        segments.try_reserve_exact(self.segments.len())?;
        for segment in &self.segments {
            assert!(
                segment.backing.is_some()
                    && !segment
                        .physical
                        .as_ref()
                        .is_some_and(|physical| physical.is_slab()),
                "mapped pages have backing outside the TLS slab"
            );
            segments.push(Segment {
                backing: segment.backing.clone(),
                offset: segment.offset,
                size: segment.size,
                physical: segment.physical.clone(),
                lease: match &segment.physical {
                    Some(physical) => Some(physical.acquire()?),
                    None => None,
                },
            });
        }
        Ok(Self {
            segments,
            size: self.size,
        })
    }
    pub(crate) fn activate_references(&self) {
        for segment in &self.segments {
            if let Some(lease) = &segment.lease {
                lease.activate();
            }
        }
    }
    pub(crate) fn abandon_mapping(&self) {
        for segment in &self.segments {
            if let Some(lease) = &segment.lease {
                lease.abandon();
            }
        }
    }
    /// Fills every page, one host fill per physically contiguous segment.
    /// As [`Self::write`], it signals no tracking.
    pub fn fill(&self, value: u8) -> Result<(), PreparationError> {
        self.validate_backing()?;
        for segment in &self.segments {
            let backing = segment.backing.as_ref().expect("checked above");
            backing.fill(segment.offset, segment.size, value)?;
        }
        Ok(())
    }
    /// Zeroes every page without taking host memory for it where the host
    /// allows ([`GuestBacking::zero`](jinnxd_memory::GuestBacking::zero)).
    pub(crate) fn zero(&self) -> Result<(), PreparationError> {
        self.validate_backing()?;
        for segment in &self.segments {
            let backing = segment.backing.as_ref().expect("checked above");
            backing.zero(segment.offset, segment.size)?;
        }
        Ok(())
    }
    /// Checks that every segment has committed backing, so a change applies
    /// to all pages or none.
    fn validate_backing(&self) -> Result<(), PreparationError> {
        let mut position = 0;
        for segment in &self.segments {
            segment
                .backing
                .as_ref()
                .ok_or(GuestMemoryError::Unmapped { address: position })?
                .validate_range(segment.offset, segment.size)?;
            position += segment.size;
        }
        Ok(())
    }
    pub fn physical_address(&self, offset: u64) -> Option<u64> {
        let mut position = 0;
        for segment in &self.segments {
            if offset < position + segment.size {
                return segment
                    .physical
                    .as_ref()
                    .map(|physical| physical.address() + offset - position);
            }
            position += segment.size;
        }
        None
    }
    pub fn size(&self) -> u64 {
        self.size
    }
    pub(crate) fn resolve(
        memory: &GuestAddressSpace,
        address: u64,
        size: u64,
    ) -> Result<Self, PreparationError> {
        let physical = memory.resolve(address, size)?;
        let mut segments = Vec::new();
        segments.try_reserve_exact(physical.len())?;
        for segment in physical {
            segments.push(Segment {
                backing: Some(segment.backing().clone()),
                offset: segment.offset(),
                size: segment.size(),
                lease: None,
                physical: None,
            });
        }
        Ok(Self { segments, size })
    }
    /// The physical runs of these pages placed from `address`, as
    /// `GuestAddressSpace::map_runs` takes them. Fails when a page has no
    /// storage (a zero PTE).
    pub(crate) fn runs(
        &self,
        address: u64,
    ) -> Result<impl Iterator<Item = (u64, &GuestBacking, u64, u64)> + Clone, PreparationError>
    {
        let mut position = address;
        for segment in &self.segments {
            if segment.backing.is_none() {
                return Err(GuestMemoryError::Unmapped { address: position }.into());
            }
            position = position.wrapping_add(segment.size);
        }
        Ok(self.segments.iter().scan(address, |position, segment| {
            let start = *position;
            *position = position.wrapping_add(segment.size);
            let backing = segment.backing.as_ref().expect("checked above");
            Some((start, backing, segment.offset, segment.size))
        }))
    }
    pub(crate) fn same_pages(&self, other: &Self) -> bool {
        if self.size != other.size {
            return false;
        }
        let (mut left, mut right, mut left_offset, mut right_offset) = (0, 0, 0, 0);
        while left < self.segments.len() && right < other.segments.len() {
            let a = &self.segments[left];
            let b = &other.segments[right];
            let same_storage = match (&a.backing, &b.backing) {
                (Some(a), Some(b)) => a.shares_storage_with(b),
                (None, None) => true,
                _ => false,
            };
            if !same_storage || a.offset + left_offset != b.offset + right_offset {
                return false;
            }
            let size = (a.size - left_offset).min(b.size - right_offset);
            left_offset += size;
            right_offset += size;
            if left_offset == a.size {
                left += 1;
                left_offset = 0;
            }
            if right_offset == b.size {
                right += 1;
                right_offset = 0;
            }
        }
        left == self.segments.len() && right == other.segments.len()
    }
    pub fn read(&self, offset: u64, output: &mut [u8]) -> Result<(), PreparationError> {
        if offset
            .checked_add(output.len() as u64)
            .is_none_or(|end| end > self.size)
        {
            return Err(KernelError::InvalidMemoryRange.into());
        }
        let mut position = 0;
        for segment in &self.segments {
            let start = offset.max(position);
            let end = (offset + output.len() as u64).min(position + segment.size);
            if start < end {
                segment
                    .backing
                    .as_ref()
                    .ok_or(GuestMemoryError::Unmapped { address: start })?
                    .read(
                        segment.offset + start - position,
                        &mut output[(start - offset) as usize..(end - offset) as usize],
                    )?;
            }
            position += segment.size;
        }
        Ok(())
    }
    /// Writes `input` at byte `offset` of the pages without signalling
    /// memory tracking at any mapping: cached GPU copies and write watches,
    /// such as those on hole pages, miss it. A writer must not use it on
    /// pages the GPU can reach; a memory object's own write signals its
    /// mappings.
    pub fn write(&self, offset: u64, input: &[u8]) -> Result<(), PreparationError> {
        if offset
            .checked_add(input.len() as u64)
            .is_none_or(|end| end > self.size)
        {
            return Err(KernelError::InvalidMemoryRange.into());
        }
        let mut position = 0;
        for segment in &self.segments {
            let start = offset.max(position);
            let end = (offset + input.len() as u64).min(position + segment.size);
            if start < end {
                segment
                    .backing
                    .as_ref()
                    .ok_or(GuestMemoryError::Unmapped { address: start })?
                    .write(
                        segment.offset + start - position,
                        &input[(start - offset) as usize..(end - offset) as usize],
                    )?;
            }
            position += segment.size;
        }
        Ok(())
    }
}
