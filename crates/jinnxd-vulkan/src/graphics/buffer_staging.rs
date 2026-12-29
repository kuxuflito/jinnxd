use super::{BufferMemoryClass, BufferRange, MemoryAllocationDomain, NativeBuffer};
use crate::{Error, Result, resources::CommandBufferUse};
use std::{
    collections::VecDeque,
    sync::{Arc, Weak},
};

const BUFFER_SIZE: u64 = 32 * 1024 * 1024;

#[derive(Default)]
pub(super) struct BufferStaging {
    rings: Vec<Ring>,
    /// Background queues, one per thread, use temporary buffers instead of a
    /// ring. Sharing the render ring would require synchronization, while a
    /// ring per thread would reserve another 32 MiB per thread.
    temporary_only: bool,
}
impl BufferStaging {
    pub(super) fn temporary_only() -> Self {
        Self {
            rings: Vec::new(),
            temporary_only: true,
        }
    }
    /// No rings, with this owner's ring policy.
    pub(super) fn empty_like(&self) -> Self {
        Self {
            rings: Vec::new(),
            temporary_only: self.temporary_only,
        }
    }
    /// Reserves staging owned by `command`, using a temporary upload when the
    /// ring has no space.
    pub(super) fn reserve_or_create(
        &mut self,
        staging: &Arc<MemoryAllocationDomain>,
        command: &Arc<CommandBufferUse>,
        size: u64,
        fill: impl Fn(&mut [u8]),
    ) -> Result<BufferRange> {
        if let Some(range) = self.reserve_with(staging, command, size, |out| {
            fill(out);
            Ok(())
        })? {
            return Ok(range);
        }
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(size as usize)
            .map_err(|_| Error::Unsupported("staging fallback allocation"))?;
        bytes.resize(size as usize, 0);
        fill(&mut bytes);
        BufferRange::new(staging.upload(&bytes)?, 0, size)
    }
    fn ring(&mut self, staging: &Arc<MemoryAllocationDomain>) -> Result<usize> {
        if self.temporary_only {
            return Err(Error::Unsupported("staging ring on a temporary-only owner"));
        }
        if let Some(index) = self
            .rings
            .iter()
            .position(|ring| Arc::ptr_eq(&ring.staging, staging))
        {
            return Ok(index);
        }
        if staging.class() != super::MemoryPoolClass::Buffer {
            return Err(Error::Unsupported("buffer staging allocation domain"));
        }
        let buffer = staging.allocate(BUFFER_SIZE, BufferMemoryClass::HostMapped)?;
        self.rings
            .try_reserve(1)
            .map_err(|_| Error::Unsupported("staging ring metadata"))?;
        let index = self.rings.len();
        self.rings.push(Ring {
            staging: staging.clone(),
            buffer,
            free_offset: 0,
            free_size: BUFFER_SIZE,
            pending: VecDeque::new(),
        });
        Ok(index)
    }
    pub(super) fn reserve_with(
        &mut self,
        staging: &Arc<MemoryAllocationDomain>,
        command: &Arc<CommandBufferUse>,
        size: u64,
        fill: impl FnOnce(&mut [u8]) -> Result<()>,
    ) -> Result<Option<BufferRange>> {
        if self.temporary_only || size > BUFFER_SIZE {
            return Ok(None);
        }
        let index = self.ring(staging)?;
        let limits = staging.device().limits();
        let alignment = limits
            .min_uniform_buffer_offset_alignment
            .max(limits.min_storage_buffer_offset_alignment)
            .max(limits.min_texel_buffer_offset_alignment)
            .max(1);
        let ring = &mut self.rings[index];
        let reservation = match ring.reservation(size, alignment) {
            Some(reservation) => Some(reservation),
            None => {
                ring.free_completed()?;
                ring.reservation(size, alignment)
            }
        };
        let Some((offset, consumed)) = reservation else {
            log::debug!(target: "Gpu", "Staging buffer out of space to reserve data of size {size}.");
            return Ok(None);
        };
        ring.initialize(command, offset, consumed, size, fill)
            .map(Some)
    }
    pub(super) fn push(
        &mut self,
        staging: &Arc<MemoryAllocationDomain>,
        command: &Arc<CommandBufferUse>,
        bytes: &[u8],
    ) -> Result<Option<BufferRange>> {
        let index = self.ring(staging)?;
        let ring = &mut self.rings[index];
        if ring.free_size < bytes.len() as u64 {
            ring.free_completed()?;
        }
        let size = ring
            .free_size
            .min(BUFFER_SIZE - ring.free_offset)
            .min(bytes.len() as u64);
        if size == 0 {
            return Ok(None);
        }
        ring.initialize(command, ring.free_offset, size, size, |output| {
            output.copy_from_slice(&bytes[..size as usize]);
            Ok(())
        })
        .map(Some)
    }
    pub(super) fn try_push(
        &mut self,
        staging: &Arc<MemoryAllocationDomain>,
        command: &Arc<CommandBufferUse>,
        bytes: &[u8],
    ) -> Result<Option<[Option<BufferRange>; 2]>> {
        if self.temporary_only {
            return Ok(None);
        }
        let index = self.ring(staging)?;
        if self.rings[index].free_size < bytes.len() as u64 {
            self.rings[index].free_completed()?;
        }
        if self.rings[index].free_size < bytes.len() as u64 {
            return Ok(None);
        }
        let first = self.push(staging, command, bytes)?.unwrap();
        let copied = first.size as usize;
        let second = if copied < bytes.len() {
            self.push(staging, command, &bytes[copied..])?
        } else {
            None
        };
        Ok(Some([Some(first), second]))
    }
    /// An unsubmitted oldest use requires the recording owner to flush first.
    pub(super) fn wait_free(&mut self, staging: &Arc<MemoryAllocationDomain>) -> Result<bool> {
        let index = self.ring(staging)?;
        let ring = &mut self.rings[index];
        ring.free_completed()?;
        if ring.free_size != 0 {
            return Ok(true);
        }
        let Some(command) = ring
            .pending
            .front()
            .and_then(|pending| pending.command.upgrade())
        else {
            ring.free_completed()?;
            return Ok(true);
        };
        let Some(fence) = command.fence() else {
            return Ok(false);
        };
        if !fence.failed_before_submit() {
            fence.wait()?;
        }
        ring.free_completed()?;
        Ok(true)
    }
}
struct PendingRange {
    command: Weak<CommandBufferUse>,
    size: u64,
}
struct Ring {
    staging: Arc<MemoryAllocationDomain>,
    buffer: Arc<NativeBuffer>,
    free_offset: u64,
    free_size: u64,
    pending: VecDeque<PendingRange>,
}
impl Ring {
    fn reservation(&self, size: u64, alignment: u64) -> Option<(u64, u64)> {
        let offset = self.free_offset.checked_add(alignment - 1)? / alignment * alignment;
        if offset <= BUFFER_SIZE && size <= BUFFER_SIZE - offset {
            let consumed = offset - self.free_offset + size;
            if consumed <= self.free_size {
                return Some((offset, consumed));
            }
        }
        let consumed = BUFFER_SIZE - self.free_offset + size;
        (consumed <= self.free_size).then_some((0, consumed))
    }
    fn initialize(
        &mut self,
        command: &Arc<CommandBufferUse>,
        offset: u64,
        consumed: u64,
        size: u64,
        fill: impl FnOnce(&mut [u8]) -> Result<()>,
    ) -> Result<BufferRange> {
        self.pending
            .try_reserve(1)
            .map_err(|_| Error::Unsupported("staging reservation metadata"))?;
        // SAFETY: FIFO reservations exclude every unreclaimed range, and the
        // ring initializes each range before handing it out, so no CPU or
        // native user references these bytes while it writes them.
        unsafe {
            self.buffer
                .inner
                .with_owned_mapped_range_mut(offset, size, fill)?
        }?;
        self.buffer.uses.record(command, offset, size)?;
        self.free_offset = (self.free_offset + consumed) % BUFFER_SIZE;
        self.free_size -= consumed;
        self.pending.push_back(PendingRange {
            command: Arc::downgrade(command),
            size: consumed,
        });
        BufferRange::new(self.buffer.clone(), offset, size)
    }
    fn free_completed(&mut self) -> Result<()> {
        let mut completed_fence = None;
        while let Some(pending) = self.pending.front() {
            if let Some(command) = pending.command.upgrade() {
                let Some(fence) = command.fence() else {
                    break;
                };
                if completed_fence
                    .as_ref()
                    .is_none_or(|completed| !Arc::ptr_eq(completed, &fence))
                {
                    if !fence.failed_before_submit() && !fence.ready()? {
                        break;
                    }
                    completed_fence = Some(fence);
                }
            }
            self.free_size += self.pending.pop_front().unwrap().size;
        }
        Ok(())
    }
}
