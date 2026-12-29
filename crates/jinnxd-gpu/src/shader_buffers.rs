use crate::buffers::{BufferCacheErrorKind, BufferSelection, BufferStage};
use crate::{BufferBounds, BufferCache, BufferCacheError, GpuAddressSpace};
use jinnxd_kernel::RetainedProcessMemory;
use jinnxd_memory::MultiRange;
use jinnxd_shader::Stage;
use jinnxd_vulkan::gal::GalProducer;
use jinnxd_vulkan::{
    gal::{Binding, DescriptorBinding},
    graphics::ProgramMetadata,
};
use std::cell::Cell;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BufferAddress {
    pub address: u64,
    pub size: u64,
}

#[derive(Clone, Debug)]
pub struct CapturedUniform {
    pub binding: BufferAddress,
    pub(crate) bounds: BufferBounds,
    pub cpu_address: Option<u64>,
    pub(crate) selection: Cell<BufferSelection>,
}

/// Translates the uniform binding and creates its backing buffer, starting
/// from the binding slot's `selection`.
pub(crate) fn capture_uniform(
    cache: &mut BufferCache,
    gal: &mut GalProducer,
    maps: &GpuAddressSpace,
    binding: BufferAddress,
    mut selection: BufferSelection,
) -> Result<CapturedUniform, BufferCacheError> {
    let range = cache.translate_and_create_buffer(
        gal,
        maps,
        binding.address,
        binding.size,
        BufferStage::default(),
        Some(&mut selection),
    )?;
    let capture = uniform_bounds(binding, range);
    capture.selection.set(selection);
    Ok(capture)
}

/// A uniform binding translated without creating its buffer.
pub(crate) fn capture_uniform_deferred(
    maps: &GpuAddressSpace,
    binding: BufferAddress,
) -> Result<CapturedUniform, BufferCacheError> {
    let range = BufferCache::translate_buffer(maps, binding.address, binding.size)?;
    Ok(uniform_bounds(binding, range))
}

fn uniform_bounds(binding: BufferAddress, range: MultiRange) -> CapturedUniform {
    let bounds = BufferBounds::new(range);
    CapturedUniform {
        binding,
        cpu_address: bounds.first_cpu_address(),
        selection: Cell::default(),
        bounds,
    }
}

fn aligned_storage_binding(
    cache: &BufferCache,
    binding: BufferAddress,
) -> Result<BufferAddress, BufferCacheError> {
    let offset = binding.address & (cache.storage_offset_alignment() - 1);
    Ok(BufferAddress {
        address: binding.address - offset,
        size: binding
            .size
            .checked_add(offset)
            .ok_or(BufferCacheErrorKind::InvalidRange)?,
    })
}

/// Storage slot bounds and usage, retained by the channel's buffer manager
/// across shader selection and binding commits.
pub(crate) struct StorageBinding {
    bounds: BufferBounds,
    write: bool,
    selection: Cell<BufferSelection>,
    resolved: Option<StorageResolution>,
}
#[derive(Clone, Copy, PartialEq, Eq)]
struct StorageResolution {
    words: [u32; 4],
    source: (u64, u8, u16),
    mapping: (u64, u64),
    owner: (u64, u64),
    alignment: u64,
    stage: Stage,
    unaligned: bool,
}

pub(crate) type StorageBindings = [Option<StorageBinding>; 16];

/// Whether a buffer group needs binding or only synchronization.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum BufferBindingMode {
    Bind,
    Update,
}

/// Storage descriptors outside constant buffer 0 use the mapped size, capped at one MiB.
const MAX_STORAGE_MAPPED_SIZE: u64 = 0x10_0000;

fn decode_storage_descriptor(
    maps: &GpuAddressSpace,
    slot: u8,
    words: [u32; 4],
) -> Result<BufferAddress, BufferCacheError> {
    let address = u64::from(words[0]) | (u64::from(words[1]) << 32);
    let size = if slot == 0 {
        u64::from(words[2])
    } else {
        maps.mapped_size(address, MAX_STORAGE_MAPPED_SIZE)?
    };
    Ok(BufferAddress { address, size })
}

/// Reads all four words of the storage descriptor from its uniform buffer.
/// The read is untracked: data the GPU wrote is not flushed.
fn read_storage_descriptor(
    memory: &RetainedProcessMemory,
    uniform_address: u64,
    descriptor: &jinnxd_shader::BufferDescriptor,
) -> Result<[u32; 4], BufferCacheError> {
    let mut bytes = [0u8; 16];
    let address = uniform_address.wrapping_add(u64::from(descriptor.constant_buffer_offset) * 4);
    memory
        .device_view()
        .read_untracked(address, &mut bytes)
        .inspect_err(|_error| {
            jinnxd_memory::log_invalid_access(address);
        })?;
    Ok(std::array::from_fn(|i| {
        u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap())
    }))
}

/// Commits one stage's storage buffers. With `bind`, appends their bindings;
/// without it, synchronizes each selected range. Every commit records the GPU
/// write of each range the shader writes, so a CPU access after the draw's
/// sync waits for the draw and flushes its data.
pub(crate) fn commit_storage_buffers(
    cache: &BufferCache,
    gal: &mut GalProducer,
    program: &ProgramMetadata,
    stage: Stage,
    storage: &StorageBindings,
    mut bind: Option<&mut Vec<DescriptorBinding>>,
) -> Result<(), BufferCacheError> {
    let metadata = program
        .guest_metadata(stage)
        .ok_or(BufferCacheErrorKind::InvalidRange)?;
    for descriptor in &metadata.storage_buffers {
        let Some(selected) = storage[usize::from(descriptor.slot)]
            .as_ref()
            .filter(|selected| !selected.bounds.is_unmapped())
        else {
            continue;
        };
        let bounds = &selected.bounds;
        // Keep coordinates on the stack across synchronization callbacks.
        let mut selection = selected.selection.get();
        if bind.is_none() && !selected.write {
            cache.synchronize_selected_buffer_range(gal, &bounds.range, Some(&mut selection))?;
            selected.selection.set(selection);
            continue;
        }
        let range = cache.get_selected_buffer_range_aligned(
            gal,
            &bounds.range,
            storage_stage(stage, selected.write),
            selected.write,
            Some(&mut selection),
        )?;
        selected.selection.set(selection);
        if let Some(bindings) = bind.as_deref_mut() {
            push_buffer(bindings, descriptor.binding, range)?;
        }
    }
    Ok(())
}

/// Commits one stage's uniform buffers. With `bind`, appends their bindings;
/// without it, synchronizes each selected range. A bank of `root_tables` is
/// looked up in both modes: the draw's first lookup copies the tables, which
/// a binding kept from an earlier draw reads too.
pub(crate) fn commit_uniform_buffers(
    cache: &BufferCache,
    gal: &mut GalProducer,
    program: &ProgramMetadata,
    stage: Stage,
    uniforms: &[Option<CapturedUniform>],
    mut root_tables: Option<&mut crate::root_table_buffer::DrawRootTables<'_>>,
    mut bind: Option<&mut Vec<DescriptorBinding>>,
) -> Result<(), BufferCacheError> {
    let metadata = program
        .guest_metadata(stage)
        .ok_or(BufferCacheErrorKind::InvalidRange)?;
    for descriptor in &metadata.constant_buffers {
        let table = match root_tables.as_deref_mut() {
            Some(tables) => tables.bank(descriptor.slot, gal)?,
            None => None,
        };
        if let Some(table) = table {
            if let Some(bindings) = bind.as_deref_mut() {
                push_buffer(bindings, descriptor.binding, table)?;
            }
            continue;
        }
        let Some(uniform) = uniforms
            .get(usize::from(descriptor.slot))
            .and_then(Option::as_ref)
            .filter(|uniform| !uniform.bounds.is_unmapped())
        else {
            continue;
        };
        let mut selection = uniform.selection.get();
        let Some(bindings) = bind.as_deref_mut() else {
            cache.synchronize_selected_buffer_range(
                gal,
                &uniform.bounds.range,
                Some(&mut selection),
            )?;
            uniform.selection.set(selection);
            continue;
        };
        let range = cache.get_selected_buffer_range(
            gal,
            &uniform.bounds.range,
            BufferStage::default(),
            false,
            Some(&mut selection),
        )?;
        uniform.selection.set(selection);
        push_buffer(bindings, descriptor.binding, range)?;
    }
    Ok(())
}

fn push_buffer(
    bindings: &mut Vec<DescriptorBinding>,
    binding: jinnxd_shader::Binding,
    range: jinnxd_vulkan::gal::BufferRange,
) -> Result<(), BufferCacheError> {
    bindings.try_reserve(1)?;
    bindings.push(DescriptorBinding {
        set: binding.set,
        binding: binding.binding,
        elements: smallvec::smallvec![Binding::Buffer(range)],
    });
    Ok(())
}

pub(crate) fn storage_stage(stage: Stage, write: bool) -> BufferStage {
    BufferStage::storage(stage == Stage::Fragment, write)
}

/// Reads each storage descriptor into its retained slot, records alignment,
/// and dirties the group only when the selected range or usage differs.
pub(crate) fn create_shader_storage(
    resources: &mut crate::GuestResources,
    maps: &GpuAddressSpace,
    metadata: &jinnxd_shader::spirv::ShaderMetadata,
    owner_stage: Stage,
    uniforms: &[Option<CapturedUniform>],
    storage: &mut StorageBindings,
) -> Result<bool, BufferCacheError> {
    let cache = &mut *resources.buffers;
    let gal = &mut resources.renderer_resources.gal;
    let mut changed = false;
    for descriptor in &metadata.storage_buffers {
        let cpu = uniforms
            .get(usize::from(descriptor.constant_buffer_slot))
            .and_then(Option::as_ref)
            .and_then(|uniform| uniform.cpu_address)
            .unwrap_or(jinnxd_memory::INVALID_ADDRESS);
        let words = read_storage_descriptor(&resources.channel.memory, cpu, descriptor)?;
        let source = (
            cpu,
            descriptor.constant_buffer_slot,
            descriptor.constant_buffer_offset,
        );
        let mapping = maps.buffer_mapping_generation();
        let owner = cache.storage_range_generation();
        let alignment = cache.storage_offset_alignment();
        let slot = &mut storage[usize::from(descriptor.slot)];
        if let Some(previous) = slot.as_ref()
            && let Some(resolved) = previous.resolved
            && resolved.words == words
            && resolved.source == source
            && Some(resolved.mapping) == mapping
            && Some(resolved.owner) == owner
            && resolved.alignment == alignment
            && resolved.stage == owner_stage
            && previous.write == descriptor.write
        {
            resources.channel.record_storage_alignment(
                owner_stage,
                descriptor.slot,
                resolved.unaligned,
            );
            continue;
        }
        let binding = decode_storage_descriptor(maps, descriptor.constant_buffer_slot, words)?;
        let aligned = aligned_storage_binding(cache, binding)?;
        let unaligned = binding.address != aligned.address;
        resources
            .channel
            .record_storage_alignment(owner_stage, descriptor.slot, unaligned);
        let range = cache.translate_and_create_multi_buffers(
            gal,
            maps,
            aligned.address,
            aligned.size,
            storage_stage(owner_stage, descriptor.write),
        )?;
        // Multi-range creation can copy or rebuild virtual buffers on each call.
        // Retain only one nonempty mapped range with a complete publication.
        let resolved = mapping
            .zip(maps.buffer_mapping_generation())
            .filter(|(before, after)| before == after)
            .and_then(|(mapping, _)| {
                cache
                    .storage_range_generation()
                    .map(|owner| (mapping, owner))
            })
            .filter(|_| range.count() == 1 && !range.is_unmapped() && aligned.size != 0)
            .map(|(mapping, owner)| StorageResolution {
                words,
                source,
                mapping,
                owner,
                alignment,
                stage: owner_stage,
                unaligned,
            });
        if slot.as_ref().is_none_or(|previous| {
            previous.bounds.range != range || previous.write != descriptor.write
        }) {
            let selection = slot
                .as_ref()
                .map(|previous| previous.selection.get())
                .unwrap_or_default();
            *slot = Some(StorageBinding {
                bounds: BufferBounds::new(range),
                write: descriptor.write,
                selection: Cell::new(selection),
                resolved,
            });
            changed = true;
        } else {
            slot.as_mut().unwrap().resolved = resolved;
        }
    }
    Ok(changed)
}
