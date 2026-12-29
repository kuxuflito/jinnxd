//! Admission of address segments: sparse buffers with residency and device addresses whose units
//! bind pool chunks' device memory and, where the device imports them, guest pages, in which the
//! host driver lays out the GPU address space.
mod shader_load;

use super::sparse_buffers::{importable_sparse_size, sparse_buffer_limit, wait_for_probe};
use crate::{
    Device, Error, GuestMemoryPages, GuestMemoryUse, Result,
    device::NativeSparseBuffers,
    gal::BufferAccess,
    graphics::{AllocationSettings, NativeBuffer, sparse::BindMemory},
    resources::{Buffer, Commands, Fence, FencePurpose},
};
use ash::vk;
use jinnxd_memory::{GuestBacking, PAGE_SIZE};
use jinnxd_shader::device_address::{SEGMENT_BYTES, SEGMENT_UNIT_BYTES};
use std::sync::Arc;

/// What the device's address segments bind: memory of a type in `requirements`' types at its
/// alignment, and imports of guest pages of `imports` where no pool chunk holds the pages; none
/// on a device whose units bind device memory only.
pub(crate) struct AddressSegmentSupport {
    pub(crate) imports: Option<vk::ExternalMemoryHandleTypeFlags>,
    pub(crate) requirements: vk::MemoryRequirements,
}

impl AddressSegmentSupport {
    /// Checks the device's limits for a segment and verifies, before the queue is published,
    /// that the memory bound into a segment holds its bytes and an unbound unit beside it reads
    /// zero, through transfers and through a program's loads at device addresses. Units take
    /// imports of guest pages where the device declares them importable into a segment and a
    /// unit imported from pages of two backings, as the host driver's imports mix process pages
    /// with zero pages, passes the same checks; otherwise they take device memory only.
    /// Logs whether the device uses address segments, which memory their units take and, where
    /// it is not the import or not a segment, the requirement the device fails.
    /// `native` holds the memory types a resident chunk can take.
    pub(crate) fn probe(
        device: &Arc<Device>,
        queue: vk::Queue,
        native: Option<&NativeSparseBuffers>,
    ) -> Result<Option<Self>> {
        if !device.capabilities().address_segments {
            return Ok(Self::refused(
                "the device lacks sparse residency buffers with device addresses",
            ));
        }
        let refusal = match Self::import_handle_type(device) {
            Err(reason) => reason.to_owned(),
            Ok(handle_type) => match Self::bind_probe(device, queue, native, Some(handle_type))? {
                Ok(support) => {
                    log::info!(target: "Gpu", "Shader addresses translate through address segments");
                    return Ok(Some(support));
                }
                Err(reason) => reason,
            },
        };
        Ok(match Self::bind_probe(device, queue, native, None)? {
            Ok(support) => {
                log::info!(
                    target: "Gpu",
                    "Shader addresses translate through address segments of device memory: {refusal}"
                );
                Some(support)
            }
            Err(reason) => Self::refused(reason),
        })
    }

    fn refused(reason: impl std::fmt::Display) -> Option<Self> {
        log::info!(target: "Gpu", "Shader addresses translate through address tables: {reason}");
        None
    }

    /// The handle type of the guest page imports a segment's units can bind, or why there is
    /// none.
    fn import_handle_type(
        device: &Device,
    ) -> std::result::Result<vk::ExternalMemoryHandleTypeFlags, &'static str> {
        let Some(api) = device.guest_import.as_ref() else {
            return Err("the device imports no guest pages");
        };
        if !api.binds_segment_units() {
            return Err("guest pages import through no dma-buf list");
        }
        if !device.capabilities().guest_memory_bindings {
            return Err("the device cannot bind guest memory");
        }
        let handle_type = api.handle_type();
        if importable_sparse_size(
            device,
            Buffer::SEGMENT_FLAGS,
            Buffer::SEGMENT_USAGE,
            handle_type,
        ) < SEGMENT_BYTES
        {
            return Err("a sparse buffer that imports guest pages holds less than a segment");
        }
        Ok(handle_type)
    }

    /// Binds a pool chunk's device memory and, with `imports`, an import of guest pages, or else
    /// a second unit of device memory, into a segment beside an unbound unit, and checks their
    /// bytes. A device-lost error fails the probe; any other error refuses it with its reason.
    fn bind_probe(
        device: &Arc<Device>,
        queue: vk::Queue,
        native: Option<&NativeSparseBuffers>,
        imports: Option<vk::ExternalMemoryHandleTypeFlags>,
    ) -> Result<std::result::Result<Self, String>> {
        match Self::bind_units(device, queue, native, imports) {
            Err(error) if error.is_device_lost() => Err(error),
            Err(error) => Ok(Err(format!("the segment probe failed: {error}"))),
            Ok(result) => Ok(result.map_err(String::from)),
        }
    }

    fn bind_units(
        device: &Arc<Device>,
        queue: vk::Queue,
        native: Option<&NativeSparseBuffers>,
        imports: Option<vk::ExternalMemoryHandleTypeFlags>,
    ) -> Result<std::result::Result<Self, &'static str>> {
        if sparse_buffer_limit(device) < SEGMENT_BYTES {
            return Ok(Err("a sparse buffer holds less than a segment"));
        }
        let segment = Buffer::address_segment(device.clone(), imports.unwrap_or_default())?;
        // SAFETY: The segment belongs to this device and remains live through the probe.
        let requirements = unsafe { device.raw.get_buffer_memory_requirements(segment.handle) };
        if requirements.size != SEGMENT_BYTES
            || !SEGMENT_UNIT_BYTES.is_multiple_of(requirements.alignment)
            || segment.device_address()? == 0
        {
            return Ok(Err(
                "a segment's memory requirements do not fit 64 KiB units",
            ));
        }
        // A resident chunk is device-local memory that a segment's units bind.
        let Some(native) = native else {
            return Ok(Err("pool chunks cannot be sparse pool buffers"));
        };
        let chunk_types = native.memory_types & requirements.memory_type_bits;
        let device_local = (0..device.memory.memory_type_count).any(|index| {
            chunk_types & (1 << index) != 0
                && device.memory.memory_types[index as usize]
                    .property_flags
                    .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
        });
        if !device_local {
            return Ok(Err(
                "no device-local memory type both segments and sparse pool buffers bind",
            ));
        }
        // A chunk's memory, allocated as `PoolBufferPlacement::Units` allocates it.
        let chunk_memory = || {
            NativeBuffer::allocate_gal_sparse(
                device.clone(),
                SEGMENT_UNIT_BYTES,
                requirements.alignment.max(native.alignment),
                BufferAccess::DEVICE_MEMORY | BufferAccess::DEVICE_ADDRESS,
                &AllocationSettings::default(),
                chunk_types,
            )
        };
        let chunk = chunk_memory()?;
        let Some(chunk_bind) = BindMemory::of(&chunk)
            .and_then(|memory| memory.bind(0, SEGMENT_UNIT_BYTES, CHUNK_UNIT_OFFSET, requirements))
        else {
            return Ok(Err("a pool chunk's memory cannot back a segment unit"));
        };
        let shown = match imports {
            Some(_) => {
                let import = device.capabilities().device_addresses.import()?;
                let new_backing = |size: u64| {
                    GuestBacking::new(size as usize)
                        .map_err(|_| Error::Unsupported("guest memory backing for a segment probe"))
                };
                let backing = new_backing(2 * SEGMENT_UNIT_BYTES)?;
                let second = new_backing(SEGMENT_UNIT_BYTES)?;
                // The unit's first page comes from `backing` and the rest from `second`, and the
                // output is the second unit of `backing`. Units show imports of guest pages
                // through the buffers over them, as the host driver's imports are.
                let unit_pages = GuestMemoryPages::of_backings(
                    vec![backing.clone(), second.clone()],
                    vec![(0, 0..PAGE_SIZE), (1, 0..SEGMENT_UNIT_BYTES - PAGE_SIZE)],
                    import,
                )?;
                let output_range = SEGMENT_UNIT_BYTES..2 * SEGMENT_UNIT_BYTES;
                let output_pages = GuestMemoryPages::new(&backing, vec![output_range], import)?;
                ShownUnit::Imported {
                    unit: NativeBuffer::import_guest(
                        device.clone(),
                        unit_pages,
                        GuestMemoryUse::Bindings,
                    )?,
                    output: Buffer::import_guest(
                        device.clone(),
                        output_pages,
                        GuestMemoryUse::Bindings,
                    )?,
                    backing,
                    second,
                }
            }
            None => ShownUnit::Device {
                unit: chunk_memory()?,
                output: Buffer::new(
                    device.clone(),
                    DEVICE_OUTPUT_BYTES,
                    vk::BufferUsageFlags::TRANSFER_DST,
                )?,
            },
        };
        let Some(unit_bind) = BindMemory::of(shown.unit())
            .and_then(|memory| memory.bind(0, SEGMENT_UNIT_BYTES, SHOWN_UNIT_OFFSET, requirements))
        else {
            return Ok(Err(match shown {
                ShownUnit::Imported { .. } => "an import of guest pages cannot back a segment unit",
                ShownUnit::Device { .. } => "a pool chunk's memory cannot back a segment unit",
            }));
        };
        let binds = [unit_bind, chunk_bind];
        let buffers = [vk::SparseBufferMemoryBindInfo::default()
            .buffer(segment.handle)
            .binds(&binds)];
        let info = vk::BindSparseInfo::default().buffer_binds(&buffers);
        let fence = Fence::new(device.clone(), false, FencePurpose::Render)?;
        // SAFETY: The queue has sparse binding and has no other users yet. The units' memory
        // has a type the segment allows and lives through the fence wait.
        unsafe { device.raw.queue_bind_sparse(queue, &[info], fence.handle)? };
        wait_for_probe(&fence)?;
        let failure = check_segment_bytes(
            device,
            queue,
            SegmentProbe {
                segment: &segment,
                chunk: &chunk.inner,
                shown: &shown,
            },
            &fence,
        )?;
        // The segment goes before the memory bound in it.
        drop(segment);
        drop(shown);
        drop(chunk);
        Ok(match failure {
            None => Ok(Self {
                imports,
                requirements,
            }),
            Some(reason) => Err(reason),
        })
    }
}

/// The memory the probe binds one unit in: an import of the first page of `backing` followed
/// by pages of `second`, with `output` an import of the second unit of `backing`; or device
/// memory, which a host-visible `output` reads back.
enum ShownUnit {
    Imported {
        unit: Arc<NativeBuffer>,
        output: Buffer,
        backing: GuestBacking,
        second: GuestBacking,
    },
    Device {
        unit: Arc<NativeBuffer>,
        output: Buffer,
    },
}

impl ShownUnit {
    fn unit(&self) -> &Arc<NativeBuffer> {
        match self {
            Self::Imported { unit, .. } | Self::Device { unit, .. } => unit,
        }
    }

    fn output(&self) -> &Buffer {
        match self {
            Self::Imported { output, .. } | Self::Device { output, .. } => output,
        }
    }

    /// The word at `offset` of the unit's first page, as the probe's last commands left it.
    fn read_unit(&self, offset: u64) -> Result<u32> {
        match self {
            Self::Imported { backing, .. } => read_backing(backing, offset),
            Self::Device { output, .. } => read_word(output, UNIT_COPY_OFFSET + offset),
        }
    }

    /// The word at `offset` of the output.
    fn read_output(&self, offset: u64) -> Result<u32> {
        match self {
            Self::Imported { backing, .. } => read_backing(backing, SEGMENT_UNIT_BYTES + offset),
            Self::Device { output, .. } => read_word(output, offset),
        }
    }
}

fn read_backing(backing: &GuestBacking, offset: u64) -> Result<u32> {
    let mut word = [0; WORD_BYTES as usize];
    backing
        .read(offset, &mut word)
        .map_err(|_| Error::Unsupported("reading the segment probe output"))?;
    Ok(u32::from_le_bytes(word))
}

fn read_word(buffer: &Buffer, offset: u64) -> Result<u32> {
    let mut word = [0; WORD_BYTES as usize];
    buffer.read_range_into(offset, &mut word)?;
    Ok(u32::from_le_bytes(word))
}

/// Where the probe binds the unit it checks guest-style accesses in: one unit in, with an
/// unbound unit before it.
const SHOWN_UNIT_OFFSET: u64 = SEGMENT_UNIT_BYTES;
/// Where the probe binds a chunk's device memory: after the shown unit.
const CHUNK_UNIT_OFFSET: u64 = 2 * SEGMENT_UNIT_BYTES;

/// What the probe's commands access: the segment, the chunk bound in it, and the shown unit
/// with its output.
struct SegmentProbe<'probe> {
    segment: &'probe Buffer,
    chunk: &'probe Buffer,
    shown: &'probe ShownUnit,
}

const WORD_BYTES: u64 = size_of::<u32>() as u64;
/// The words the program stores in the shown unit: what it loaded from the shown unit, the
/// unbound unit and the chunk unit.
const LOADED_WORDS: u64 = 4 * WORD_BYTES;
/// The bytes of the shown unit the checks read: its two first words, then what the program
/// stored after `LOADED_WORDS`.
const CHECKED_UNIT_BYTES: u64 = LOADED_WORDS + 3 * WORD_BYTES;
/// The words the copies through the segment write in the output: a word of the shown unit's
/// first page, of the unbound unit, of the chunk unit and of the shown unit's second page.
const COPIED_WORDS: u64 = 4;
/// Where a device-memory unit's checked bytes are copied in its output, after the copied words.
const UNIT_COPY_OFFSET: u64 = COPIED_WORDS * WORD_BYTES;
/// The bytes of a device-memory unit's output.
const DEVICE_OUTPUT_BYTES: u64 = UNIT_COPY_OFFSET + CHECKED_UNIT_BYTES;

const READ_WORD: u32 = 0x3c69_a2f1;
const CHUNK_WORD: u32 = 0x5d17_c08e;
const WRITE_WORD: u32 = 0x9e05_47bd;
const SECOND_PAGE_WORD: u32 = 0x27b4_f963;
const UNREAD_WORD: u32 = 0xffff_ffff;

/// Fills a word of the chunk, then copies a word of the shown, the unbound and the chunk unit and
/// of the shown unit's second page through the segment into the output and fills a word of the
/// shown unit through the segment, then loads the first three of those words through the
/// segment's device address in a program and stores them in the shown unit. Returns the first
/// check the bytes fail.
fn check_segment_bytes(
    device: &Arc<Device>,
    queue: vk::Queue,
    probe: SegmentProbe<'_>,
    fence: &Fence,
) -> Result<Option<&'static str>> {
    let SegmentProbe {
        segment,
        chunk,
        shown,
    } = probe;
    let unread = [UNREAD_WORD.to_le_bytes(); COPIED_WORDS as usize].concat();
    let unread_loads = &unread[..3 * WORD_BYTES as usize];
    if let ShownUnit::Imported {
        backing, second, ..
    } = shown
    {
        let write = |backing: &GuestBacking, offset: u64, bytes: &[u8]| {
            backing
                .write(offset, bytes)
                .map_err(|_| Error::Unsupported("initializing the segment probe"))
        };
        write(backing, 0, &READ_WORD.to_le_bytes())?;
        write(backing, WORD_BYTES, &0u32.to_le_bytes())?;
        write(backing, LOADED_WORDS, unread_loads)?;
        write(backing, SEGMENT_UNIT_BYTES, &unread)?;
        write(second, 0, &SECOND_PAGE_WORD.to_le_bytes())?;
    } else {
        shown.output().write_at(0, &unread)?;
    }
    let second_page = SHOWN_UNIT_OFFSET + PAGE_SIZE;
    let copies = [SHOWN_UNIT_OFFSET, 0, CHUNK_UNIT_OFFSET, second_page]
        .into_iter()
        .zip(0..)
        .map(|(source, word)| {
            vk::BufferCopy::default()
                .src_offset(source)
                .dst_offset(word * WORD_BYTES)
                .size(WORD_BYTES)
        })
        .collect::<Vec<_>>();
    let loads: Vec<(u64, u64)> = [SHOWN_UNIT_OFFSET, 0, CHUNK_UNIT_OFFSET]
        .into_iter()
        .zip(0..)
        .map(|(source, word)| (source, SHOWN_UNIT_OFFSET + LOADED_WORDS + word * WORD_BYTES))
        .collect();
    let program = shader_load::LoadProgram::new(device, &loads)?;
    let segment_address = segment.device_address()?;
    let commands = Commands::light(device)?;
    let command = commands.buffers[0];
    let unit = shown.unit().inner.handle;
    let output = shown.output().handle;
    fence.reset()?;
    // SAFETY: The unpublished queue and the command lease are exclusive to the probe. The binds
    // completed. The fills write the chunk's first word, and a device-memory shown unit's
    // initial words, through their own buffers; after a barrier the copies read the shown unit's
    // two pages and the unbound and chunk units through the segment into the output, and the
    // fill writes the shown unit's second word through the segment; after another, the program
    // loads the first three of those words and stores them past them in the shown unit, which a
    // device-memory unit then copies into its output after a third. Accesses between barriers
    // are disjoint, and all owners survive the fence wait.
    unsafe {
        device.raw.begin_command_buffer(
            command,
            &vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
        )?;
        device
            .raw
            .cmd_fill_buffer(command, chunk.handle, 0, WORD_BYTES, CHUNK_WORD);
        if let ShownUnit::Device { .. } = shown {
            device
                .raw
                .cmd_fill_buffer(command, unit, 0, WORD_BYTES, READ_WORD);
            device
                .raw
                .cmd_fill_buffer(command, unit, WORD_BYTES, WORD_BYTES, 0);
            device
                .raw
                .cmd_fill_buffer(command, unit, LOADED_WORDS, 3 * WORD_BYTES, UNREAD_WORD);
            device
                .raw
                .cmd_fill_buffer(command, unit, PAGE_SIZE, WORD_BYTES, SECOND_PAGE_WORD);
        }
        crate::graphics::memory_barrier(device, command);
        device
            .raw
            .cmd_copy_buffer(command, segment.handle, output, &copies);
        device.raw.cmd_fill_buffer(
            command,
            segment.handle,
            SHOWN_UNIT_OFFSET + WORD_BYTES,
            WORD_BYTES,
            WRITE_WORD,
        );
        crate::graphics::memory_barrier(device, command);
        program.record(command, segment_address);
        crate::graphics::memory_barrier(device, command);
        if let ShownUnit::Device { .. } = shown {
            let copy = [vk::BufferCopy::default()
                .dst_offset(UNIT_COPY_OFFSET)
                .size(CHECKED_UNIT_BYTES)];
            device.raw.cmd_copy_buffer(command, unit, output, &copy);
            crate::graphics::memory_barrier(device, command);
        }
        device.raw.end_command_buffer(command)?;
        let buffers = [command];
        device.raw.queue_submit(
            queue,
            &[vk::SubmitInfo::default().command_buffers(&buffers)],
            fence.handle,
        )?;
    }
    wait_for_probe(fence)?;
    let expected = [READ_WORD, 0, CHUNK_WORD];
    let mut copied = [0; COPIED_WORDS as usize];
    let mut loaded = [0; 3];
    for (word, copy) in copied.iter_mut().enumerate() {
        *copy = shown.read_output(word as u64 * WORD_BYTES)?;
    }
    for (word, load) in loaded.iter_mut().enumerate() {
        *load = shown.read_unit(LOADED_WORDS + word as u64 * WORD_BYTES)?;
    }
    Ok(if copied[..2] != expected[..2] {
        Some("a unit bound in a segment does not read its bytes")
    } else if shown.read_unit(WORD_BYTES)? != WRITE_WORD {
        Some("a write through a segment does not reach its unit's bytes")
    } else if copied[2] != expected[2] {
        Some("a pool chunk's memory bound in a segment does not read its bytes")
    } else if copied[3] != SECOND_PAGE_WORD {
        Some("a unit bound in a segment does not read its second page")
    } else if loaded != expected {
        Some("a program's loads through a segment do not read its units")
    } else {
        None
    })
}
