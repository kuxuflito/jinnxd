use super::kernel_fault;
use crate::{KernelError, RetainedProcessMemory};
use jinnxd_ipc::ServiceFault;
use jinnxd_memory::GuestPhysicalSegment;

/// A receiving process's acquired base-memory writable region.
/// Direct views retain physical storage across remaps without retaining pool-page
/// leases. Staged views retain the process memory for current-VA writeback.
/// Dropping a view never commits: each caller commits on its own disposal path.
pub struct ReceivingWritableRegion {
    storage: Storage,
    size: usize,
}
enum Storage {
    Empty,
    Direct(GuestPhysicalSegment),
    Staged {
        owner: RetainedProcessMemory,
        address: u64,
        bytes: Vec<u8>,
    },
}
impl ReceivingWritableRegion {
    pub(super) fn try_acquire(
        owner: &RetainedProcessMemory,
        address: u64,
        size: usize,
    ) -> Option<Self> {
        let storage = if size == 0 {
            Storage::Empty
        } else {
            Storage::Direct(
                owner
                    .lock()
                    .memory
                    .resolve_contiguous(address, size as u64)?,
            )
        };
        Some(Self { storage, size })
    }

    pub(super) fn copy_to(
        &self,
        owner: &RetainedProcessMemory,
        address: u64,
    ) -> Result<(), ServiceFault> {
        match &self.storage {
            Storage::Empty => Ok(()),
            Storage::Staged { bytes, .. } => owner.ipc_write(address, bytes).map_err(kernel_fault),
            Storage::Direct(source) => {
                // A contiguous region is the guest memory itself: writing it back
                // to the VA it maps only signals tracking.
                let unmoved = owner
                    .lock()
                    .memory
                    .resolve_contiguous(address, self.size as u64)
                    .is_some_and(|destination| {
                        destination.backing().shares_storage_with(source.backing())
                            && destination.offset() == source.offset()
                    });
                if unmoved {
                    return owner
                        .device_view()
                        .notify_write(address, self.size as u64)
                        .map_err(|_| kernel_fault(KernelError::InvalidMemoryState));
                }
                // Another VA or a remapped page can alias the acquired backing
                // at an unrelated host address. An owned snapshot preserves the
                // source while writing the receiving process's current VA.
                let mut bytes = Vec::new();
                bytes
                    .try_reserve_exact(self.size)
                    .map_err(|error| ServiceFault::Native(Box::new(error)))?;
                bytes.resize(self.size, 0);
                self.read(0, &mut bytes)?;
                owner
                    .device_view()
                    .write(address, &bytes)
                    .map_err(|_| kernel_fault(KernelError::InvalidMemoryState))
            }
        }
    }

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
            // Base acquisition rents staging storage before the complete mapped read.
            let mut bytes = Vec::new();
            bytes
                .try_reserve_exact(size)
                .map_err(|e| ServiceFault::Native(Box::new(e)))?;
            bytes.resize(size, 0);
            memory
                .memory
                .read(address, &mut bytes)
                .map_err(|_| kernel_fault(KernelError::InvalidMemoryState))?;
            Storage::Staged {
                owner: owner.clone(),
                address,
                bytes,
            }
        };
        Ok(Self { storage, size })
    }
    pub fn size(&self) -> usize {
        self.size
    }
    fn end(&self, offset: usize, size: usize) -> Result<usize, ServiceFault> {
        offset
            .checked_add(size)
            .filter(|end| *end <= self.size)
            .ok_or_else(|| {
                ServiceFault::Native(Box::new(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "Receiving region slice out of range",
                )))
            })
    }
    /// Copies from the acquired view, including its retained bytes after a remap.
    pub fn read(&self, offset: usize, output: &mut [u8]) -> Result<(), ServiceFault> {
        let end = self.end(offset, output.len())?;
        match &self.storage {
            Storage::Empty => Ok(()),
            Storage::Direct(segment) => segment
                .backing()
                .read(segment.offset() + offset as u64, output)
                .map_err(|_| kernel_fault(KernelError::InvalidMemoryState)),
            Storage::Staged { bytes, .. } => {
                output.copy_from_slice(&bytes[offset..end]);
                Ok(())
            }
        }
    }
    /// Direct writes are immediately visible; staged writes await explicit commit.
    pub fn write(&mut self, offset: usize, input: &[u8]) -> Result<(), ServiceFault> {
        let end = self.end(offset, input.len())?;
        match &mut self.storage {
            Storage::Empty => Ok(()),
            Storage::Direct(segment) => segment
                .backing()
                .write(segment.offset() + offset as u64, input)
                .map_err(|_| kernel_fault(KernelError::InvalidMemoryState)),
            Storage::Staged { bytes, .. } => {
                bytes[offset..end].copy_from_slice(input);
                Ok(())
            }
        }
    }
    /// Exposes only the private staging allocation, never direct guest bytes.
    pub fn owned_bytes(&mut self) -> Option<&mut [u8]> {
        match &mut self.storage {
            Storage::Empty => Some(&mut []),
            Storage::Staged { bytes, .. } => Some(bytes),
            Storage::Direct(_) => None,
        }
    }
    pub fn read_file(
        &mut self,
        offset: usize,
        size: usize,
        file: &mut std::fs::File,
    ) -> std::io::Result<usize> {
        use std::io::Read;
        let end = self
            .end(offset, size)
            .map_err(|e| std::io::Error::other(format!("{e:?}")))?;
        match &mut self.storage {
            Storage::Empty => file.read(&mut []),
            Storage::Staged { bytes, .. } => file.read(&mut bytes[offset..end]),
            Storage::Direct(segment) => {
                segment
                    .backing()
                    .read_file(segment.offset() + offset as u64, size, file)
            }
        }
    }
    pub fn fill(&mut self, offset: usize, size: usize, value: u8) -> Result<(), ServiceFault> {
        let end = self.end(offset, size)?;
        match &mut self.storage {
            Storage::Empty => Ok(()),
            Storage::Staged { bytes, .. } => {
                bytes[offset..end].fill(value);
                Ok(())
            }
            Storage::Direct(segment) => segment
                .backing()
                .fill(segment.offset() + offset as u64, size as u64, value)
                .map_err(|_| kernel_fault(KernelError::InvalidMemoryState)),
        }
    }
    /// Copies acquired bytes without exposing guest storage as Rust references.
    /// Direct physical overlap follows memmove; staged bytes remain private.
    pub fn copy_from(
        &mut self,
        offset: usize,
        source: &Self,
        source_offset: usize,
        size: usize,
    ) -> Result<(), ServiceFault> {
        let end = self.end(offset, size)?;
        let source_end = source.end(source_offset, size)?;
        match (&mut self.storage, &source.storage) {
            (_, Storage::Empty) | (Storage::Empty, _) => Ok(()),
            (Storage::Direct(destination), Storage::Direct(source)) => destination
                .backing()
                .copy_from(
                    source.backing(),
                    source.offset() + source_offset as u64,
                    destination.offset() + offset as u64,
                    size as u64,
                )
                .map_err(|_| kernel_fault(KernelError::InvalidMemoryState)),
            (Storage::Direct(destination), Storage::Staged { bytes, .. }) => destination
                .backing()
                .write(
                    destination.offset() + offset as u64,
                    &bytes[source_offset..source_end],
                )
                .map_err(|_| kernel_fault(KernelError::InvalidMemoryState)),
            (Storage::Staged { bytes, .. }, Storage::Direct(source)) => source
                .backing()
                .read(
                    source.offset() + source_offset as u64,
                    &mut bytes[offset..end],
                )
                .map_err(|_| kernel_fault(KernelError::InvalidMemoryState)),
            (Storage::Staged { bytes, .. }, Storage::Staged { bytes: source, .. }) => {
                bytes[offset..end].copy_from_slice(&source[source_offset..source_end]);
                Ok(())
            }
        }
    }
    pub fn clear(&mut self) -> Result<(), ServiceFault> {
        match &mut self.storage {
            Storage::Empty => Ok(()),
            Storage::Staged { bytes, .. } => {
                bytes.fill(0);
                Ok(())
            }
            Storage::Direct(segment) => segment
                .backing()
                .fill(segment.offset(), self.size as u64, 0)
                .map_err(|_| kernel_fault(KernelError::InvalidMemoryState)),
        }
    }
    /// Completes disposal. Staging writes back through the current VA;
    /// direct and empty views have no deferred writeback.
    pub fn commit(self) -> Result<(), ServiceFault> {
        match self.storage {
            Storage::Staged {
                owner,
                address,
                bytes,
            } => {
                let memory = owner.lock();
                address
                    .checked_add(bytes.len() as u64)
                    .filter(|end| *end <= memory.memory.size())
                    .ok_or_else(|| kernel_fault(KernelError::InvalidMemoryState))?;
                // An untracked write validates VA bounds first, then translates
                // each page. A later hole preserves the already-written prefix.
                let mut offset = 0;
                while offset < bytes.len() {
                    let current = address + offset as u64;
                    let size = (bytes.len() - offset).min(
                        (jinnxd_memory::PAGE_SIZE - (current & jinnxd_memory::PAGE_MASK)) as usize,
                    );
                    memory
                        .memory
                        .write(current, &bytes[offset..offset + size])
                        .map_err(|_| kernel_fault(KernelError::InvalidMemoryState))?;
                    offset += size;
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }
}
