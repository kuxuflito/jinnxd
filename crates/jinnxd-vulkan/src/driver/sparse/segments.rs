//! Address segments: sparse buffers with device addresses whose units the executor binds to
//! the memory of driver buffers, imported guest pages or device memory, in command order, so
//! that shaders reach the GPU address space through the device's own translation.
use super::SparseChange;
use crate::{
    Error, Queue, Result,
    device::TimelineWait,
    driver::{BufferIndex, DriverPoolBuffer, DriverRecorder},
    graphics::NativeBuffer,
    resources::Buffer,
};
use ash::vk;
use std::sync::Arc;

/// The most unit binds one queue call takes, and the most bytes they place. A call holds the
/// queue, which the render thread also submits to. Measured on RADV with imported guest memory, a
/// bind costs a third of a millisecond and each of its mebibytes another half.
const UNIT_BINDS_PER_CALL: usize = 32;
const UNIT_BYTES_PER_CALL: u64 = 32 << 20;

/// A segment and the binds of its units.
pub(super) type SegmentBinds = (Arc<NativeBuffer>, Vec<vk::SparseMemoryBind>);

/// Queues the binds of `segments` in order, the first after `after`, in calls bounded by
/// [`UNIT_BINDS_PER_CALL`] and [`UNIT_BYTES_PER_CALL`]: a loading game binds gigabytes in
/// thousands of runs at once. Between two calls the render thread can submit, and a stop of the
/// game ends the rest.
///
/// # Errors
/// Returns `Stopped` when the game stops before the last call, and Vulkan errors.
pub(super) fn submit_units(
    queue: &Queue,
    segments: &[SegmentBinds],
    mut after: Option<TimelineWait>,
) -> Result<()> {
    // Every call follows the one before it, so only the first waits for `after`.
    let mut submit = |segment: &NativeBuffer, binds: &[vk::SparseMemoryBind]| {
        let binds = vk::SparseBufferMemoryBindInfo::default()
            .buffer(segment.inner.handle)
            .binds(binds);
        queue.bind_segments(&[binds], after.take())
    };
    let mut call = Vec::with_capacity(UNIT_BINDS_PER_CALL);
    for (segment, binds) in segments {
        let mut room = UNIT_BYTES_PER_CALL;
        for &bind in binds {
            let mut rest = bind;
            while rest.size != 0 {
                if room == 0 || call.len() == UNIT_BINDS_PER_CALL {
                    submit(segment, &call)?;
                    call.clear();
                    room = UNIT_BYTES_PER_CALL;
                }
                let size = rest.size.min(room);
                call.push(rest.size(size));
                room -= size;
                rest.size -= size;
                rest.resource_offset += size;
                // An unbind names no memory to advance in.
                if rest.memory != vk::DeviceMemory::null() {
                    rest.memory_offset += size;
                }
            }
        }
        if !call.is_empty() {
            submit(segment, &call)?;
            call.clear();
        }
    }
    Ok(())
}

/// An address segment: its buffer in the driver's table and its device address.
#[derive(Clone)]
pub struct AddressSegment {
    pub buffer: BufferIndex,
    pub device_address: u64,
    native: Arc<NativeBuffer>,
}

impl AddressSegment {
    /// The bytes `offset..offset + size` of the segment as a pool chunk's buffer, on a device
    /// whose units bind device memory only: the chunk's bytes are those its units show, and the
    /// buffer is the segment's, which the chunk does not release.
    pub fn chunk_view(&self, offset: u64, size: u64) -> DriverPoolBuffer {
        DriverPoolBuffer::in_segment(
            self.native.clone(),
            self.buffer,
            self.device_address + offset,
            offset,
            size,
        )
    }
}

/// What a batch of unit binds waits for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BindOrder {
    /// The binds only place memory in units nothing showed, so they wait for no submitted
    /// work; the work submitted after them waits for them.
    BeforeLaterWork,
    /// The binds change or remove what bound units show, so they also wait for the work
    /// submitted before them, which reads the bytes the units showed then.
    AfterSubmittedWork,
}

/// The pools a segment's units show, which decides what a transfer through it orders against.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SegmentShows {
    /// Physical pools' storage at its own address: one offset per byte.
    PhysicalPools,
    /// Virtual pools' mappings, which can show one physical page at several offsets.
    VirtualPools,
}

/// The memory a run of a segment's units shows: that of a driver buffer that can back sparse
/// ranges, from an offset in the buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnitMemory {
    pub buffer: BufferIndex,
    pub offset: u64,
}

/// One run of a segment's units and the memory it shows; none unbinds the run, whose accesses
/// then reach no memory.
#[derive(Clone, Copy, Debug)]
pub struct UnitBind {
    pub segment_offset: u64,
    pub size: u64,
    pub source: Option<UnitMemory>,
}

impl DriverRecorder {
    /// Whether the device has address segments.
    pub fn address_segments(&self) -> bool {
        self.device.address_segments.is_some()
    }

    /// A new address segment with nothing bound. It lives as long as the driver.
    ///
    /// # Errors
    /// Returns `Unsupported` on a device without address segments, and Vulkan creation errors.
    pub fn address_segment(&mut self, shows: SegmentShows) -> Result<AddressSegment> {
        let support = self
            .device
            .address_segments
            .as_ref()
            .ok_or(Error::Unsupported("address segments"))?;
        let buffer =
            Buffer::address_segment(self.device.clone(), support.imports.unwrap_or_default())?;
        let device_address = buffer.device_address()?;
        let usage = buffer.usage;
        let native = NativeBuffer::destination_owner(buffer, usage);
        let index = BufferIndex::new(self.buffers.allocate());
        let table = native.clone();
        self.send(move |recorder| {
            recorder.add_buffer(index, table);
            if shows == SegmentShows::VirtualPools {
                let at = recorder
                    .virtual_segments
                    .partition_point(|&segment| segment < index);
                recorder.virtual_segments.insert(at, index);
            }
            Ok(())
        });
        Ok(AddressSegment {
            buffer: index,
            device_address,
            native,
        })
    }

    fn buffer_unit_bind(
        &self,
        buffer: BufferIndex,
        offset: u64,
        size: u64,
        segment_offset: u64,
    ) -> Option<vk::SparseMemoryBind> {
        let support = self.device.address_segments.as_ref()?;
        self.alias_sources
            .get(buffer)?
            .bind(offset, size, segment_offset, support.requirements)
    }

    /// Binds runs of segments' units in command order, as one batch: the submissions after the
    /// call wait for the binds, and with `order` the binds wait for the work submitted before.
    ///
    /// # Errors
    /// Returns `Unsupported` for a buffer source whose memory is its own allocation, has a type
    /// segments do not bind, or lies off the unit alignment.
    pub fn bind_units(
        &mut self,
        segments: Vec<(AddressSegment, Vec<UnitBind>)>,
        order: BindOrder,
    ) -> Result<()> {
        // The memory of a buffer is fixed for its life, and its owner unbinds it before the
        // buffer's release, so the executor resolves buffer sources now.
        let mut resolved = Vec::with_capacity(segments.len());
        for (segment, binds) in segments {
            let mut native = Vec::with_capacity(binds.len());
            for bind in binds {
                native.push(match bind.source {
                    Some(UnitMemory { buffer, offset }) => self
                        .buffer_unit_bind(buffer, offset, bind.size, bind.segment_offset)
                        .ok_or(Error::Unsupported(
                            "segment units over a buffer whose memory cannot back them",
                        ))?,
                    None => vk::SparseMemoryBind::default()
                        .resource_offset(bind.segment_offset)
                        .size(bind.size),
                });
            }
            resolved.push((segment, native));
        }
        self.send(move |recorder| {
            let segments = resolved
                .into_iter()
                .map(|(segment, binds)| {
                    (recorder.buffers.get(segment.buffer.index()).clone(), binds)
                })
                .collect();
            recorder
                .submitter
                .sparse(Box::new(SparseChange::Units { segments, order }));
            Ok(())
        });
        Ok(())
    }

    /// Releases `buffer`, whose memory segment units showed, after the binds that move every
    /// unit off it: units read the memory without naming the buffer, so it is freed once the
    /// work submitted after those binds completes.
    pub fn release_unit_memory(&mut self, buffer: BufferIndex) {
        self.free_buffer_index(buffer);
        self.send(move |recorder| {
            recorder.release_buffer_after(buffer, recorder.handed + 1);
            Ok(())
        });
    }
}
