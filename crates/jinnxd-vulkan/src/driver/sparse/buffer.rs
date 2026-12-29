use super::SparseChange;
use crate::{
    Result,
    driver::{BufferIndex, DriverRange, DriverRecorder, Recorder},
    graphics::{
        NativeBuffer,
        sparse::{BindMemory, SparseBinding, SparseSubmission},
    },
    guest_memory::sparse_buffers::native_sparse_alias_usage,
    resources::Buffer,
};
use ash::vk;

/// One range of an immutable sparse buffer alias.
#[derive(Clone, Copy, Debug)]
pub struct SparseBufferBinding {
    /// Where the range starts in the alias.
    pub destination_offset: u64,
    /// The driver buffer range the alias shows there.
    pub source: DriverRange,
}

/// The memory of each driver buffer that can back a sparse alias's range, by buffer index. A
/// buffer's memory is fixed for its life, so the executor decides an alias's admission from
/// these facts without asking the recorder thread, which owns the buffers themselves.
#[derive(Default)]
pub(in crate::driver) struct AliasSources(Vec<Option<BindMemory>>);
impl AliasSources {
    /// Records the memory of `buffer`, added at `index`.
    pub(in crate::driver) fn added(&mut self, index: BufferIndex, buffer: &NativeBuffer) {
        let index = index.index() as usize;
        if self.0.len() <= index {
            self.0.resize(index + 1, None);
        }
        self.0[index] = BindMemory::of(buffer);
    }
    /// Forgets the memory at `index`, released.
    pub(in crate::driver) fn released(&mut self, index: BufferIndex) {
        if let Some(entry) = self.0.get_mut(index.index() as usize) {
            *entry = None;
        }
    }
    pub(in crate::driver) fn get(&self, index: BufferIndex) -> Option<&BindMemory> {
        self.0.get(index.index() as usize)?.as_ref()
    }
}

impl DriverRecorder {
    /// Registers a sparse alias whose bindings cover the buffer in ascending order.
    /// `None` selects the caller's copy path when native sparse requirements cannot be met.
    /// The alias retains its sources until its last use completes. Release its index with
    /// [`Self::release_buffer`] when it is no longer needed.
    ///
    /// # Errors
    /// Returns Vulkan resource creation errors.
    pub fn sparse_buffer(
        &mut self,
        size: u64,
        bindings: Vec<SparseBufferBinding>,
    ) -> Result<Option<DriverRange>> {
        let Some(first) = bindings
            .first()
            .and_then(|binding| self.alias_sources.get(binding.source.buffer))
        else {
            return Ok(None);
        };
        let imported = first.is_imported();
        if bindings.iter().any(|binding| {
            self.alias_sources
                .get(binding.source.buffer)
                .is_none_or(|mem| mem.is_imported() != imported)
        }) {
            return Ok(None);
        }
        let alias = if imported {
            let Some(capability) = &self.device.imported_sparse_buffers else {
                return Ok(None);
            };
            if size > capability.max_size || !size.is_multiple_of(capability.alignment) {
                return Ok(None);
            }
            Buffer::sparse_with_external_memory(
                self.device.clone(),
                size,
                crate::guest_memory::sparse_buffers::imported_sparse_alias_usage(&self.device),
                capability.handle_type,
            )?
        } else {
            let Some(capability) = &self.device.native_sparse_buffers else {
                return Ok(None);
            };
            if size > self.device.limits().sparse_address_space_size
                || !size.is_multiple_of(capability.alignment)
            {
                return Ok(None);
            }
            let usage = native_sparse_alias_usage(&self.device);
            Buffer::sparse(self.device.clone(), size, usage)?
        };
        // SAFETY: The alias belongs to this device and is live.
        let requirements = unsafe { self.device.raw.get_buffer_memory_requirements(alias.handle) };
        if requirements.size != size {
            return Ok(None);
        }
        let binds = bindings
            .iter()
            .map(|binding| {
                let source = binding.source;
                self.alias_sources.get(source.buffer)?.bind(
                    source.offset,
                    source.size,
                    binding.destination_offset,
                    requirements,
                )
            })
            .collect::<Option<Vec<_>>>();
        let Some(binds) = binds else {
            return Ok(None);
        };
        let index = BufferIndex::new(self.buffers.allocate());
        let alias = Box::new(alias);
        self.send(move |recorder| {
            let native = recorder.sparse_alias(*alias, &bindings, binds);
            // The open part can contain commands using earlier aliases. Their mappings stay
            // fixed. Its submission waits for this bind before any use of the new buffer.
            let submission = SparseSubmission::new(native.clone());
            submission.publish_queue_ordered();
            recorder
                .submitter
                .sparse(Box::new(SparseChange::Buffer(submission)));
            recorder.add_buffer(index, native);
            Ok(())
        });
        Ok(Some(DriverRange {
            buffer: index,
            offset: 0,
            size,
        }))
    }

    /// Allocates imported-compatible storage that can back an unmapped sparse unit. The caller
    /// initializes the block before using it and releases its index with [`Self::release_buffer`].
    ///
    /// # Errors
    /// Returns an allocation failure, or `Unsupported` when the device has no sparse aliases of
    /// imported memory.
    pub fn sparse_hole_buffer(&mut self, size: u64) -> Result<DriverRange> {
        let capability =
            self.device
                .imported_sparse_buffers
                .as_ref()
                .ok_or(crate::Error::Unsupported(
                    "sparse imported buffer capability",
                ))?;
        self.allocate_sparse_hole(size, capability.alignment, capability.memory_types)
    }

    /// Allocates native device-local storage that can back an unmapped sparse unit. The caller
    /// initializes the block before using it and releases its index with [`Self::release_buffer`].
    ///
    /// # Errors
    /// Returns an allocation failure, or `Unsupported` when the device has no native sparse
    /// buffer aliases.
    pub fn native_sparse_hole_buffer(&mut self, size: u64) -> Result<DriverRange> {
        let capability = self
            .device
            .native_sparse_buffers
            .as_ref()
            .ok_or(crate::Error::Unsupported("native sparse buffer capability"))?;
        self.allocate_sparse_hole(size, capability.alignment, capability.memory_types)
    }

    fn allocate_sparse_hole(
        &mut self,
        size: u64,
        alignment: u64,
        memory_types: u32,
    ) -> Result<DriverRange> {
        let usage = vk::BufferUsageFlags::TRANSFER_DST;
        // Padding the allocation to the alias alignment lets one block back every unit.
        let buffer = self
            .renderer
            .driver_shared()
            .buffers
            .allocate_sparse_backing(size, usage, alignment, memory_types)?;
        let native = NativeBuffer::destination_owner(buffer, usage);
        let index = BufferIndex::new(self.buffers.allocate());
        self.alias_sources.added(index, &native);
        self.send(move |recorder| {
            recorder.add_buffer(index, native);
            Ok(())
        });
        Ok(DriverRange {
            buffer: index,
            offset: 0,
            size,
        })
    }
}

impl Recorder {
    /// The alias `buffer` over the sources of `bindings`, which `binds` bind in order. The alias
    /// retains its sources.
    fn sparse_alias(
        &self,
        buffer: Buffer,
        bindings: &[SparseBufferBinding],
        binds: Vec<vk::SparseMemoryBind>,
    ) -> std::sync::Arc<NativeBuffer> {
        let ranges = bindings
            .iter()
            .map(|binding| SparseBinding {
                buffer: self.buffers.get(binding.source.buffer.index()).clone(),
                offset: binding.source.offset,
                size: binding.source.size,
            })
            .collect();
        NativeBuffer::with_sparse_backing(buffer, ranges, binds)
    }
}
