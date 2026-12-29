use super::kernel_fault;
use crate::{KernelError, RetainedProcessMemory};
use jinnxd_ipc::ServiceFault;
use jinnxd_memory::{GuestMemoryError, GuestPhysicalSegment};

/// Retained receiving-process input runs. Mapping changes do not retarget them,
/// while writes to their physical backing remain visible until each read.
pub struct ReceivingReadOnlySequence {
    storage: Storage,
    size: usize,
}
enum Storage {
    Empty,
    Direct(GuestPhysicalSegment),
    Segments(Vec<GuestPhysicalSegment>),
}
impl ReceivingReadOnlySequence {
    pub(super) fn acquire(
        owner: &RetainedProcessMemory,
        address: u64,
        size: usize,
    ) -> Result<Self, ServiceFault> {
        if size == 0 {
            return Ok(Self {
                storage: Storage::Empty,
                size,
            });
        }
        let memory = owner.lock();
        let storage = if let Some(segment) = memory.memory.resolve_contiguous(address, size as u64)
        {
            Storage::Direct(segment)
        } else {
            Storage::Segments(
                memory
                    .memory
                    .resolve(address, size as u64)
                    .map_err(|error| match error {
                        GuestMemoryError::Allocation(error) => {
                            ServiceFault::Native(Box::new(error))
                        }
                        _ => kernel_fault(KernelError::InvalidMemoryState),
                    })?,
            )
        };
        Ok(Self { storage, size })
    }
    pub fn size(&self) -> usize {
        self.size
    }
    fn contains(&self, offset: usize, size: usize) -> bool {
        offset.checked_add(size).is_some_and(|end| end <= self.size)
    }
    /// Struct access keeps a reference when all its bytes share one run.
    /// Adjacent retained segments with contiguous storage form the same run.
    pub fn is_contiguous(&self, offset: usize, size: usize) -> bool {
        if !self.contains(offset, size) {
            return false;
        }
        if size == 0 {
            return true;
        }
        match &self.storage {
            Storage::Empty => false,
            Storage::Direct(_) => true,
            Storage::Segments(segments) => {
                let mut skip = offset;
                let mut remaining = size;
                let mut previous = None;
                let mut previous_end = 0;
                for segment in segments {
                    let length = segment.size() as usize;
                    if skip >= length {
                        skip -= length;
                        continue;
                    }
                    let begin = segment.offset() + skip as u64;
                    if let Some(backing) = previous
                        && (!segment.backing().shares_storage_with(backing)
                            || begin != previous_end)
                    {
                        return false;
                    }
                    let count = remaining.min(length - skip);
                    remaining -= count;
                    if remaining == 0 {
                        return true;
                    }
                    previous = Some(segment.backing());
                    previous_end = begin + count as u64;
                    skip = 0;
                }
                false
            }
        }
    }
    pub fn read(&self, offset: usize, output: &mut [u8]) -> Result<(), ServiceFault> {
        if !self.contains(offset, output.len()) {
            return Err(ServiceFault::Native(Box::new(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "Receiving input sequence slice out of range",
            ))));
        }
        if output.is_empty() {
            return Ok(());
        }
        match &self.storage {
            Storage::Empty => Ok(()),
            Storage::Direct(segment) => segment
                .backing()
                .read(segment.offset() + offset as u64, output)
                .map_err(|_| kernel_fault(KernelError::InvalidMemoryState)),
            Storage::Segments(segments) => {
                let mut skip = offset;
                let mut copied = 0;
                for segment in segments {
                    let length = segment.size() as usize;
                    if skip >= length {
                        skip -= length;
                        continue;
                    }
                    let count = (output.len() - copied).min(length - skip);
                    segment
                        .backing()
                        .read(
                            segment.offset() + skip as u64,
                            &mut output[copied..copied + count],
                        )
                        .map_err(|_| kernel_fault(KernelError::InvalidMemoryState))?;
                    copied += count;
                    if copied == output.len() {
                        break;
                    }
                    skip = 0;
                }
                Ok(())
            }
        }
    }
}
