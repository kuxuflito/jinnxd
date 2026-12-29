use super::{BufferAccess, allocations::Allocations};
use crate::device::QueueTarget;
use crate::{
    Queue, Result,
    graphics::{BufferRange, NativeBuffer, QueueRecording, RenderBatch, RenderCommand},
};
use std::{
    cell::UnsafeCell,
    collections::{HashMap, VecDeque},
    sync::{Arc, Mutex, Weak},
    thread::ThreadId,
};

thread_local! { static ALIVE: Arc<()> = Arc::new(()); }
struct Entry {
    alive: Weak<()>,
    resource: Arc<ThreadResource>,
}
/// One dictionary entry's state belongs exclusively to its keyed live thread.
/// The dictionary owns lifetime only; operations borrow it after unlocking.
struct ThreadResource(UnsafeCell<BackgroundResource>);
// SAFETY: Only with_current projects this cell, after selecting the current
// thread's entry. Its internal operations invoke no user/GAL callbacks or nested
// background lookup while the mutable projection is live. Other threads only
// clone/drop dictionary Arcs. Dead-thread cleanup, a producer's retirement and
// renderer destruction drop the value only after the operation's local Arc has
// released its projection.
unsafe impl Send for ThreadResource {}
// SAFETY: The same current-thread-only projection invariant excludes shared
// or concurrent access to the queue/flush state; Arc sharing is lifetime only.
unsafe impl Sync for ThreadResource {}
pub(super) struct BackgroundResources {
    entries: Mutex<HashMap<ThreadId, Entry>>,
    allocations: Arc<Allocations>,
}
pub(super) struct BackgroundResource {
    /// Dropped before the queue, whose command pool these submissions keep: the pool then
    /// completes its commands before the queue's descriptor sets go.
    pending: VecDeque<crate::graphics::RenderSubmission>,
    pub(super) queue: Queue,
    pub(super) flush: PersistentFlushBuffer,
}
#[derive(Default)]
pub(super) struct PersistentFlushBuffer {
    storage: Option<Arc<NativeBuffer>>,
    stencil: Vec<u8>,
}

/// Buffer data for a reader: the source's mapping, or a flush copy of it.
pub(super) enum ReadbackData {
    Empty,
    Mapped {
        buffer: Arc<NativeBuffer>,
        offset: u64,
        size: u64,
    },
}
impl ReadbackData {
    pub(super) fn mapped(buffer: Arc<NativeBuffer>, offset: u64, size: u64) -> Self {
        Self::Mapped {
            buffer,
            offset,
            size,
        }
    }
    /// Copies the data into an equally sized `output`. The shared mapping
    /// permits concurrent writes from other threads.
    pub(super) fn read_into(self, output: &mut [u8]) -> Result<()> {
        match self {
            Self::Empty if output.is_empty() => Ok(()),
            Self::Mapped {
                buffer,
                offset,
                size,
            } if size == output.len() as u64 => buffer.read_host_mapped(offset, output),
            _ => Err(crate::Error::Unsupported("GAL buffer read output size")),
        }
    }
    /// Lends the mapped data for reading in place.
    pub(super) fn with_bytes<R>(
        self,
        action: impl FnOnce(jinnxd_memory::copy::SharedBytes<'_>) -> R,
    ) -> Result<R> {
        match self {
            Self::Empty => Ok(action((&[][..]).into())),
            Self::Mapped {
                buffer,
                offset,
                size,
            } => Ok(action(buffer.host_mapped_bytes(offset, size)?)),
        }
    }
}
/// Texture data converted in flush storage that only this reader holds:
/// `PersistentFlushBuffer::resize` reuses storage nobody else holds.
pub(super) struct FlushData {
    storage: Arc<NativeBuffer>,
    size: u64,
    slices: Vec<FlushSlice>,
}
/// The layers of one level in a read, one after another.
pub(super) struct FlushSlice {
    pub(super) level: u32,
    pub(super) layers: u32,
    pub(super) layer_bytes: usize,
}
impl FlushData {
    /// Gives `slice` the bytes of each layer and level read, as `[layer, level]`.
    pub(super) fn with_slices<E>(
        self,
        mut slice: impl FnMut([u32; 2], &[u8]) -> std::result::Result<(), E>,
    ) -> Result<std::result::Result<(), E>> {
        let Self {
            storage,
            size,
            slices,
        } = self;
        let data = Self {
            storage,
            size,
            slices: Vec::new(),
        };
        data.with(|bytes| {
            let mut offset = 0;
            for read in &slices {
                for layer in 0..read.layers {
                    let end = offset + read.layer_bytes;
                    slice([layer, read.level], &bytes[offset..end])?;
                    offset = end;
                }
            }
            Ok(())
        })
    }
    pub(super) fn with<R>(self, action: impl FnOnce(&[u8]) -> R) -> Result<R> {
        // SAFETY: the completed copy released every native reference, and the
        // flush buffer reuses storage only once this reader dropped it.
        unsafe {
            self.storage
                .inner
                .with_owned_mapped_range_mut(0, self.size, |bytes| action(bytes))
        }
    }
}
impl BackgroundResources {
    pub(super) fn new(allocations: Arc<Allocations>) -> Self {
        Self {
            entries: Mutex::new(HashMap::new()),
            allocations,
        }
    }
    /// Drops every thread's queue and readback buffer once their submissions complete. A thread
    /// that uses the renderer again creates its own anew.
    pub(super) fn release(&self) {
        let released = std::mem::take(&mut *self.entries.lock().unwrap());
        drop(released);
    }
    fn current(&self, queue: &QueueTarget) -> Result<Arc<ThreadResource>> {
        let thread = std::thread::current().id();
        let alive = ALIVE.with(Arc::downgrade);
        let mut entries = self.entries.lock().unwrap();
        if let Some(entry) = entries.get(&thread) {
            return Ok(entry.resource.clone());
        }
        let dead: Vec<_> = entries
            .iter()
            .filter_map(|(id, entry)| (entry.alive.strong_count() == 0).then_some(*id))
            .collect();
        let retired: Vec<_> = dead
            .into_iter()
            .filter_map(|id| entries.remove(&id))
            .collect();
        drop(entries);
        drop(retired);
        let resource = Arc::new(ThreadResource(UnsafeCell::new(BackgroundResource {
            pending: VecDeque::new(),
            queue: queue.background()?,
            flush: PersistentFlushBuffer::default(),
        })));
        self.entries.lock().unwrap().insert(
            thread,
            Entry {
                alive,
                resource: resource.clone(),
            },
        );
        Ok(resource)
    }
    fn with_current<T>(
        &self,
        queue: &QueueTarget,
        action: impl FnOnce(&mut BackgroundResource) -> Result<T>,
    ) -> Result<T> {
        let resource = self.current(queue)?;
        // SAFETY: current selected this thread's entry. These private closures
        // execute native operations without reentering background lookup; the
        // local Arc keeps the cell alive after dictionary unlock/teardown.
        action(unsafe { &mut *resource.0.get() })
    }
    pub(super) fn buffer_data(
        &self,
        queue: &QueueTarget,
        source: Arc<NativeBuffer>,
        offset: u64,
        size: u64,
    ) -> Result<ReadbackData> {
        if size == 0 {
            if offset > source.size() {
                return Err(crate::Error::Unsupported("empty GAL buffer read offset"));
            }
            return Ok(ReadbackData::Empty);
        }
        // CPU reads of an uncached mapping bypass the CPU cache load by load,
        // so they read a flush copy in cached memory instead.
        if source.is_host_cached() {
            return Ok(ReadbackData::mapped(source, offset, size));
        }
        source.sparse_binding_submitted()?;
        self.with_current(queue, |resource| {
            let BackgroundResource { queue, flush, .. } = resource;
            flush.buffer_data(&self.allocations, queue, source, offset, size)
        })
    }
}
impl BackgroundResources {
    pub(super) fn create_texture(
        &self,
        target: &QueueTarget,
        info: crate::graphics::ImageInfo,
        formats: &[ash::vk::Format],
        mutable: bool,
    ) -> Result<Arc<crate::graphics::NativeImage>> {
        self.with_current(target, |resource| {
            if mutable {
                self.allocations
                    .images
                    .allocate_mutable_image(&resource.queue, info, formats)
            } else {
                self.allocations
                    .images
                    .allocate_image(&resource.queue, info, formats)
            }
        })
    }
    pub(super) fn record_texture_copy(
        &self,
        queue: &QueueTarget,
        command: crate::graphics::NativeCopy,
    ) -> Result<()> {
        self.with_current(queue, |resource| {
            while let Some(submission) = resource.pending.front_mut() {
                if submission.try_complete()?.is_none() {
                    break;
                }
                resource.pending.pop_front();
            }
            let BackgroundResource { queue, pending, .. } = resource;
            let mut recording = QueueRecording::new(queue, &self.allocations.buffers);
            command.record(&mut recording)?;
            pending.extend(recording.finish()?);
            Ok(())
        })
    }
}

impl PersistentFlushBuffer {
    fn resize(&mut self, allocations: &Allocations, size: u64) -> Result<Arc<NativeBuffer>> {
        if let Some(storage) = &self.storage
            && storage.size() >= size
            && Arc::strong_count(storage) == 1
        {
            return Ok(storage.clone());
        }
        self.storage = None;
        let storage = allocations
            .buffers
            .allocate_gal_buffer(size, BufferAccess::HOST_MEMORY)?;
        self.storage = Some(storage.clone());
        Ok(storage)
    }
    pub(super) fn buffer_data(
        &mut self,
        allocations: &Allocations,
        queue: &mut Queue,
        source: Arc<NativeBuffer>,
        offset: u64,
        size: u64,
    ) -> Result<ReadbackData> {
        let source = BufferRange::new(source, offset, size)?;
        let storage = self.resize(allocations, size)?;
        let destination = BufferRange::new(storage.clone(), 0, size)?;
        let mut copy = RenderBatch::new(queue.device().clone());
        copy.commands.push(RenderCommand::CopyBuffer {
            source,
            destination,
        });
        copy.submit(queue)?.wait()?;
        Ok(ReadbackData::mapped(storage, 0, size))
    }
}

impl BackgroundResources {
    pub(super) fn image_regions(
        &self,
        target: &QueueTarget,
        regions: &[crate::driver::ImageRegionRead],
    ) -> Result<Vec<u8>> {
        let Some(size) = regions.iter().map(|r| r.destination.end).max() else {
            return Ok(Vec::new());
        };
        self.with_current(target, |resource| {
            let BackgroundResource { queue, flush, .. } = resource;
            let storage = flush.resize(&self.allocations, size as u64)?;
            let mut copy = RenderBatch::new(queue.device().clone());
            for r in regions {
                copy.commands.push(RenderCommand::CopyImageToBuffer {
                    source: r.view.clone(),
                    destination: BufferRange::new(
                        storage.clone(),
                        r.destination.start as u64,
                        r.destination.len() as u64,
                    )?,
                    source_offset: r.offset,
                    extent: r.extent,
                    row_length: 0,
                    image_height: 0,
                });
            }
            copy.submit(queue)?.wait()?;
            let mut result = vec![0; size];
            storage.read_host_mapped(0, &mut result)?;
            Ok(result)
        })
    }

    pub(super) fn texture_data(
        &self,
        queue: &QueueTarget,
        source: Arc<crate::graphics::ImageView>,
        info: &super::TextureInfo,
        selection: Option<[u32; 2]>,
    ) -> Result<FlushData> {
        self.with_current(queue, |resource| {
            let BackgroundResource { queue, flush, .. } = resource;
            flush.texture_data(&self.allocations, queue, source, info, selection)
        })
    }
}
impl PersistentFlushBuffer {
    pub(super) fn texture_data(
        &mut self,
        allocations: &Allocations,
        queue: &mut Queue,
        source: Arc<crate::graphics::ImageView>,
        info: &super::TextureInfo,
        selection: Option<[u32; 2]>,
    ) -> Result<FlushData> {
        let layout = super::texture_data::TextureData::new(source, info, selection)?;
        let storage = self.resize(allocations, layout.host_size)?;
        let mut copy = RenderBatch::new(queue.device().clone());
        for region in &layout.copies {
            copy.commands.push(RenderCommand::CopyImageToBuffer {
                source: region.view.clone(),
                destination: BufferRange::new(storage.clone(), region.offset, region.size)?,
                source_offset: region.source_offset,
                extent: region.extent,
                row_length: region.row_length,
                image_height: 0,
            });
        }
        copy.submit(queue)?.wait()?;
        // SAFETY: Scratch is private to this caller's locked resource. resize
        // replaces storage retained by an earlier callback; the completed copy
        // has released all native references before this exclusive CPU access.
        let size = unsafe {
            storage
                .inner
                .with_owned_mapped_range_mut(0, layout.host_size, |bytes| {
                    layout.convert(bytes, &mut self.stencil)
                })
        }??;
        Ok(FlushData {
            storage,
            size: size as u64,
            slices: layout.slices(),
        })
    }
}
