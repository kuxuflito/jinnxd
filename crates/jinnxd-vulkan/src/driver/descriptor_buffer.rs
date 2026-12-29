//! The recorder's `VK_EXT_descriptor_buffer` ring, the cache of the descriptor bytes it wrote,
//! and the descriptor buffers its command buffers bind.
//!
//! On a device with `VK_EXT_descriptor_buffer`, the sets of programs with
//! `UniformSet::DescriptorBuffer` are raw descriptors the recorder writes into host-mapped
//! ring buffers, and a draw binds them with `vkCmdSetDescriptorBufferOffsetsEXT`.
use super::{
    DriverBinding, DriverDescriptor, DriverRange, Recorder,
    draw::{
        BindingElements, BindingIndex, BoundDescriptorBufferPoint, BoundDescriptorBuffers, element,
    },
    set_cache::{PartSetCache, WordMap},
};
use crate::{
    Device, Error, Result,
    capabilities::MAX_DESCRIPTOR_BYTES,
    graphics::{
        DescriptorDefaults, MemoryAllocationDomain, ShaderProgram,
        descriptor::{check_buffer_range, resolve_driver_element},
    },
    resources::Buffer,
};
use ash::vk;
use smallvec::SmallVec;
use std::{collections::VecDeque, ops::Range, sync::Arc};

/// Maximum buffer descriptor byte size cached inline in `buffer_descs`.
const MAX_BUFFER_DESC_BYTES: usize = 32;
/// Maximum entries kept in each persistent descriptor byte map before a part boundary resets it.
const MAX_CACHED_DESCS: usize = 8192;

/// Size of one descriptor ring chunk (4 MiB holds tens of thousands of per-draw sets).
const RING_CHUNK_BYTES: u64 = 4 << 20;

const RING_USAGE: vk::BufferUsageFlags = vk::BufferUsageFlags::from_raw(
    vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT.as_raw()
        | vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT.as_raw(),
);

/// A chunk of the descriptor ring and the last part that reads it.
struct RingChunk {
    buffer: Buffer,
    address: u64,
    last_part: u64,
}

/// Persistently mapped linear descriptor ring owned by the recorder thread. A chunk returns to
/// the free chunks once the last part that read it completed; the recorder drops the ring after
/// every part completed.
#[derive(Default)]
pub(super) struct DescriptorBufferRing {
    /// The chunk the sets are written to and the bytes of it used.
    current: Option<(RingChunk, u64)>,
    /// Full chunks that parts not yet completed may read, oldest first.
    retired: VecDeque<RingChunk>,
    free: Vec<RingChunk>,
}
impl DescriptorBufferRing {
    /// A part starts after the parts through `completed` completed.
    pub(super) fn part_started(&mut self, completed: u64) {
        while let Some(chunk) = self.retired.front()
            && chunk.last_part <= completed
        {
            let chunk = self.retired.pop_front().expect("checked above");
            self.free.push(chunk);
        }
    }

    /// Writes `bytes` as a set read by part `part`, and returns the chunk's address and the
    /// set's offset in it.
    fn write_set(
        &mut self,
        domain: &MemoryAllocationDomain,
        alignment: u64,
        bytes: &[u8],
        part: u64,
    ) -> Result<(u64, u64)> {
        let size = (bytes.len() as u64)
            .max(alignment)
            .next_multiple_of(alignment);
        let fits = self.current.as_ref().is_some_and(|(chunk, used)| {
            used.next_multiple_of(alignment) + size <= chunk.buffer.size
        });
        if !fits {
            self.next_chunk(domain, size)?;
        }
        let (chunk, used) = self.current.as_mut().expect("descriptor ring chunk exists");
        let start = used.next_multiple_of(alignment);
        *used = start + size;
        chunk.buffer.write_at(start, bytes)?;
        chunk.last_part = part;
        Ok((chunk.address, start))
    }

    /// Retires the current chunk and takes a free or a new one that holds `size` bytes.
    #[cold]
    fn next_chunk(&mut self, domain: &MemoryAllocationDomain, size: u64) -> Result<()> {
        if let Some((chunk, _)) = self.current.take() {
            self.retired.push_back(chunk);
        }
        let chunk_size = RING_CHUNK_BYTES.max(size);
        let reused = if chunk_size <= RING_CHUNK_BYTES {
            self.free.pop()
        } else {
            None
        };
        let chunk = match reused {
            Some(chunk) => chunk,
            None => {
                let buffer = domain.descriptor_buffer(chunk_size, RING_USAGE)?;
                let address = buffer.device_address()?;
                RingChunk {
                    buffer,
                    address,
                    last_part: 0,
                }
            }
        };
        self.current = Some((chunk, 0));
        Ok(())
    }
}

/// Cache for `VK_EXT_descriptor_buffer`: deduplicates whole non-heap descriptor sets within the
/// open part before calling `vkGetDescriptorEXT`, and caches individual buffer and image/sampler
/// descriptor bytes across parts until capacity resets or retired handles invalidate image entries.
#[derive(Default)]
pub(super) struct DescriptorSetByteCache {
    /// The ring chunk address and offset of each set written in the open part.
    sets: PartSetCache<(u64, u64)>,
    buffer_descs: WordMap<(i32, u64, u64), [u8; MAX_BUFFER_DESC_BYTES]>,
    image_descs: WordMap<(i32, u64, u64, i32), [u8; MAX_DESCRIPTOR_BYTES]>,
}
impl DescriptorSetByteCache {
    /// Drops all cached sets and descriptor bytes after a recording failure.
    pub(super) fn clear(&mut self) {
        self.sets.clear();
        self.buffer_descs.clear();
        self.image_descs.clear();
    }

    /// Drops the open part's set deduplication table and bounds persistent descriptor caches.
    pub(super) fn part_ended(&mut self) {
        self.sets.clear();
        if self.buffer_descs.len() > MAX_CACHED_DESCS {
            self.buffer_descs.clear();
        }
        if self.image_descs.len() > MAX_CACHED_DESCS {
            self.image_descs.clear();
        }
    }

    /// Drops cached image and sampler descriptor bytes after a retired view or sampler handle may
    /// be reused by the Vulkan driver.
    pub(super) fn invalidate_images(&mut self) {
        self.image_descs.clear();
    }

    #[inline]
    fn write_buffer_cached(
        &mut self,
        device: &Device,
        kind: vk::DescriptorType,
        address_range: Option<(u64, u64)>,
        dst: &mut [u8],
    ) {
        if dst.len() <= MAX_BUFFER_DESC_BYTES {
            let (addr, range) = address_range.unwrap_or((0, 0));
            let key = (kind.as_raw(), addr, range);
            if let Some(cached) = self.buffer_descs.get(&key) {
                dst.copy_from_slice(&cached[..dst.len()]);
                return;
            }
            let mut raw = [0u8; MAX_BUFFER_DESC_BYTES];
            write_buffer_descriptor(device, kind, address_range, &mut raw[..dst.len()]);
            dst.copy_from_slice(&raw[..dst.len()]);
            self.buffer_descs.insert(key, raw);
        } else {
            write_buffer_descriptor(device, kind, address_range, dst);
        }
    }

    #[inline]
    fn write_image_cached(
        &mut self,
        device: &Device,
        kind: vk::DescriptorType,
        info: &vk::DescriptorImageInfo,
        dst: &mut [u8],
    ) {
        use ash::vk::Handle;
        let key = (
            kind.as_raw(),
            info.image_view.as_raw(),
            info.sampler.as_raw(),
            info.image_layout.as_raw(),
        );
        if let Some(cached) = self.image_descs.get(&key) {
            dst.copy_from_slice(&cached[..dst.len()]);
            return;
        }
        let mut raw = [0u8; MAX_DESCRIPTOR_BYTES];
        write_image_descriptor(device, kind, info, &mut raw[..dst.len()]);
        dst.copy_from_slice(&raw[..dst.len()]);
        self.image_descs.insert(key, raw);
    }
}

/// Writes one descriptor of `kind` for `image_info` into `dst`.
pub(super) fn write_image_descriptor(
    device: &Device,
    kind: vk::DescriptorType,
    info: &vk::DescriptorImageInfo,
    dst: &mut [u8],
) {
    let db = device
        .descriptor_buffer
        .as_ref()
        .expect("VK_EXT_descriptor_buffer enabled");
    let data = match kind {
        vk::DescriptorType::SAMPLER => vk::DescriptorDataEXT {
            p_sampler: &info.sampler,
        },
        vk::DescriptorType::SAMPLED_IMAGE => {
            if info.image_view == vk::ImageView::null() {
                vk::DescriptorDataEXT {
                    p_sampled_image: std::ptr::null(),
                }
            } else {
                vk::DescriptorDataEXT {
                    p_sampled_image: info,
                }
            }
        }
        vk::DescriptorType::STORAGE_IMAGE => {
            if info.image_view == vk::ImageView::null() {
                vk::DescriptorDataEXT {
                    p_storage_image: std::ptr::null(),
                }
            } else {
                vk::DescriptorDataEXT {
                    p_storage_image: info,
                }
            }
        }
        vk::DescriptorType::COMBINED_IMAGE_SAMPLER => {
            if info.image_view == vk::ImageView::null() && info.sampler == vk::Sampler::null() {
                vk::DescriptorDataEXT {
                    p_combined_image_sampler: std::ptr::null(),
                }
            } else {
                vk::DescriptorDataEXT {
                    p_combined_image_sampler: info,
                }
            }
        }
        _ => unreachable!("non-image descriptor type passed to write_image_descriptor"),
    };
    let get_info = vk::DescriptorGetInfoEXT::default().ty(kind).data(data);
    // SAFETY: `dst` has the exact descriptor size queried for `kind` on `device`, and `info`
    // outlives the synchronous `vkGetDescriptorEXT` call.
    unsafe { db.get_descriptor(&get_info, dst) };
}

fn write_buffer_descriptor(
    device: &Device,
    kind: vk::DescriptorType,
    address_range: Option<(u64, u64)>,
    dst: &mut [u8],
) {
    let range = address_range.map(|(address, range)| (address, range, vk::Format::UNDEFINED));
    write_address_descriptor(device, kind, range, dst);
}

/// Writes one buffer or texel buffer descriptor of `kind` for the bytes `range` names, an
/// address, a size and the texel format, into `dst`; a null descriptor for none.
pub(super) fn write_address_descriptor(
    device: &Device,
    kind: vk::DescriptorType,
    range: Option<(u64, u64, vk::Format)>,
    dst: &mut [u8],
) {
    let db = device
        .descriptor_buffer
        .as_ref()
        .expect("VK_EXT_descriptor_buffer enabled");
    let addr_info = range.map(|(address, range, format)| {
        vk::DescriptorAddressInfoEXT::default()
            .address(address)
            .range(range)
            .format(format)
    });
    let ptr = addr_info
        .as_ref()
        .map_or(std::ptr::null(), |info| info as *const _);
    let data = match kind {
        vk::DescriptorType::UNIFORM_BUFFER => vk::DescriptorDataEXT {
            p_uniform_buffer: ptr,
        },
        vk::DescriptorType::STORAGE_BUFFER => vk::DescriptorDataEXT {
            p_storage_buffer: ptr,
        },
        vk::DescriptorType::UNIFORM_TEXEL_BUFFER => vk::DescriptorDataEXT {
            p_uniform_texel_buffer: ptr,
        },
        vk::DescriptorType::STORAGE_TEXEL_BUFFER => vk::DescriptorDataEXT {
            p_storage_texel_buffer: ptr,
        },
        _ => unreachable!("non-buffer descriptor type passed to write_address_descriptor"),
    };
    let get_info = vk::DescriptorGetInfoEXT::default().ty(kind).data(data);
    // SAFETY: `dst` has the exact descriptor size queried for `kind` on `device`, and
    // `addr_info`, when non-null, outlives the synchronous `vkGetDescriptorEXT` call.
    unsafe { db.get_descriptor(&get_info, dst) };
}

/// The pool heap that `descriptors` bind for pool array set `set`, or none inside for an unbound
/// pool; none for a set that holds a descriptor array of constant-buffer handles, which is
/// written to the ring.
fn pool_heap(descriptors: &[DriverDescriptor], set: u32) -> Option<Option<super::HeapIndex>> {
    let descriptor = descriptors
        .iter()
        .find(|descriptor| descriptor.set == set)?;
    match descriptor.value {
        DriverBinding::Heap(heap) => Some(Some(heap)),
        DriverBinding::Missing => Some(None),
        _ => None,
    }
}

/// The ring chunk or heap buffer address, its usage and the set's offset in it, of a set a draw
/// binds; none for a set the program does not use.
type SetTarget = Option<(u64, vk::BufferUsageFlags, u64)>;
/// One entry per set of a program, in place for every program the set masks describe.
type PerSet<T> = SmallVec<[T; ShaderProgram::MAX_MASKED_DESCRIPTOR_SETS]>;
type SetTargets = PerSet<SetTarget>;

/// What the writes of one bind's descriptor sets read: the program and the draw's descriptors,
/// the defaults, and the device's buffer range limits.
struct SetInputs<'a> {
    program: &'a Arc<ShaderProgram>,
    descriptors: &'a [DriverDescriptor],
    /// The elements of the draw's array bindings.
    elements: &'a [DriverBinding],
    defaults: &'a DescriptorDefaults,
    /// The largest range of a uniform buffer descriptor.
    uniform_range: u32,
    /// The largest range of a storage buffer descriptor.
    storage_range: u32,
    robust: bool,
    part: u64,
    absent_buffer_addr: Option<(u64, u64)>,
}

impl Recorder {
    /// Binds all descriptor sets of a `VK_EXT_descriptor_buffer` program using mapped descriptor
    /// buffers and `vkCmdSetDescriptorBufferOffsetsEXT`. Returns whether every active set used
    /// only persistent pool heaps.
    pub(super) fn bind_descriptor_buffers(
        &mut self,
        command: vk::CommandBuffer,
        program: &Arc<ShaderProgram>,
        (descriptors, elements): (&[DriverDescriptor], &[DriverBinding]),
        point: vk::PipelineBindPoint,
        defaults: &DescriptorDefaults,
    ) -> Result<bool> {
        self.bound.invalidate_descriptor_sets(point);
        let summary = program.descriptor_summary;
        if summary.all_persistent {
            if summary.active_sets == 0 {
                return Ok(true);
            }
            return self.bind_persistent_descriptor_buffers(
                command,
                program,
                (descriptors, elements),
                point,
                defaults,
            );
        }
        self.bind_descriptor_buffers_general(
            command,
            program,
            (descriptors, elements),
            point,
            defaults,
        )?;
        Ok(false)
    }

    /// Binds a program whose active sets are all persistent pool-heap arrays: each set's target
    /// is its heap's buffer at offset zero, resolved in one pass over `descriptors` without set
    /// keys or ring writes. Falls back to [`Self::bind_descriptor_buffers_general`] when an
    /// active set carries another binding.
    fn bind_persistent_descriptor_buffers(
        &mut self,
        command: vk::CommandBuffer,
        program: &Arc<ShaderProgram>,
        (descriptors, elements): (&[DriverDescriptor], &[DriverBinding]),
        point: vk::PipelineBindPoint,
        defaults: &DescriptorDefaults,
    ) -> Result<bool> {
        let summary = program.descriptor_summary;
        let set_count = usize::from(summary.set_count);
        let part = self.epoch;
        let part_value = self.cuts.open_part_value(part);
        let mut targets: SetTargets = smallvec::smallvec![None; set_count];
        let mut resolved = 0u16;
        for descriptor in descriptors {
            let set = descriptor.set as usize;
            if set >= set_count {
                continue;
            }
            let bit = 1u16 << set;
            if summary.active_sets & bit == 0 || resolved & bit != 0 {
                continue;
            }
            let (address, usage) = match descriptor.value {
                DriverBinding::Heap(heap) => {
                    self.heaps.used(heap.index(), part).bind_buffer(part_value)
                }
                DriverBinding::Missing => self
                    .missing_heap(program, descriptor.set, defaults)?
                    .bind_buffer(part_value),
                _ => {
                    self.bind_descriptor_buffers_general(
                        command,
                        program,
                        (descriptors, elements),
                        point,
                        defaults,
                    )?;
                    return Ok(false);
                }
            };
            targets[set] = Some((address, usage, 0));
            resolved |= bit;
        }
        if resolved != 0 {
            self.bind_set_targets(command, program, point, &targets)?;
        }
        Ok(true)
    }

    fn bind_descriptor_buffers_general(
        &mut self,
        command: vk::CommandBuffer,
        program: &Arc<ShaderProgram>,
        (descriptors, elements): (&[DriverDescriptor], &[DriverBinding]),
        point: vk::PipelineBindPoint,
        defaults: &DescriptorDefaults,
    ) -> Result<()> {
        let absent_buffer_addr = match defaults.buffer() {
            Some(buf) => Some((buf.inner.device_address()?, buf.size())),
            None => None,
        };
        let limits = self.device.limits();
        let inputs = SetInputs {
            program,
            descriptors,
            elements,
            defaults,
            uniform_range: limits.max_uniform_buffer_range,
            storage_range: limits.max_storage_buffer_range,
            robust: self.device.enabled_features().robust_buffer_access,
            part: self.epoch,
            absent_buffer_addr,
        };
        let set_count = program.templates.set_count() as usize;

        // Collect `(buffer_addr, buffer_usage, set_offset)` for each set `0..set_count`.
        let mut set_targets = SetTargets::with_capacity(set_count);
        let mut set_bytes = std::mem::take(&mut self.scratch.set_bytes);
        let mut by_binding = std::mem::take(&mut self.scratch.by_binding);
        let result =
            self.collect_set_targets(&inputs, (&mut set_bytes, &mut by_binding), &mut set_targets);
        by_binding.clear_all(descriptors);
        self.scratch.set_bytes = set_bytes;
        self.scratch.by_binding = by_binding;
        result?;

        if set_targets.iter().all(Option::is_none) {
            return Ok(());
        }
        self.bind_set_targets(command, program, point, &set_targets)
    }

    /// The all-missing heap of pool array set `set` of `program`'s layout.
    #[cold]
    pub(super) fn missing_heap(
        &mut self,
        program: &ShaderProgram,
        set: u32,
        defaults: &DescriptorDefaults,
    ) -> Result<&mut super::heap::PoolHeap> {
        let layout = ash::vk::Handle::as_raw(program.descriptors.set_layout(set));
        Ok(match self.missing_heaps.entry(layout) {
            std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::hash_map::Entry::Vacant(entry) => {
                entry.insert(super::heap::PoolHeap::all_missing(
                    &self.domain,
                    &program.descriptors,
                    set,
                    defaults,
                )?)
            }
        })
    }

    /// The target of each set of the program: its pool heap's buffer for a pool array set, the
    /// layout's all-missing heap where the pool is unbound, otherwise the ring chunk and offset
    /// of its descriptors, written unless the part already wrote them.
    fn collect_set_targets(
        &mut self,
        inputs: &SetInputs<'_>,
        (set_bytes, by_binding): (&mut Vec<u8>, &mut BindingIndex),
        set_targets: &mut SetTargets,
    ) -> Result<()> {
        let SetInputs {
            program,
            descriptors,
            part,
            ..
        } = *inputs;
        let part_value = self.cuts.open_part_value(self.epoch);
        let templates = &program.templates;
        let allocator = &program.descriptors;
        let set_count = templates.set_count() as usize;
        let mut set_key: SmallVec<[[u64; 3]; 16]> = SmallVec::new();
        for set in 0..set_count {
            let set_u32 = set as u32;
            let range = templates.set_bindings(set_u32);
            if range.is_empty() {
                set_targets.push(None);
                continue;
            }
            let persistent = allocator.persistent_array(set_u32);
            if persistent
                && !descriptors
                    .iter()
                    .any(|descriptor| descriptor.set == set_u32)
            {
                // A pool heap set the program does not read.
                set_targets.push(None);
                continue;
            }
            if persistent && let Some(heap) = pool_heap(descriptors, set_u32) {
                let (addr, usage) = match heap {
                    Some(heap) => self.heaps.used(heap.index(), part).bind_buffer(part_value),
                    None => self
                        .missing_heap(program, set_u32, inputs.defaults)?
                        .bind_buffer(part_value),
                };
                set_targets.push(Some((addr, usage, 0)));
                continue;
            }

            by_binding.index(descriptors, set_u32);
            self.descriptor_set_key(inputs, by_binding, range.clone(), &mut set_key)?;

            let layout = ash::vk::Handle::as_raw(program.layout);
            let hash = PartSetCache::<(u64, u64)>::hash(layout, set_u32, &set_key);
            let (ring_addr, ring_offset) = if let Some(hit) = self
                .descriptor_byte_cache
                .sets
                .get(layout, set_u32, &set_key, hash)
            {
                hit
            } else {
                let (addr, offset) = self.write_descriptor_set(
                    inputs,
                    by_binding,
                    (set_u32, range),
                    &set_key,
                    set_bytes,
                )?;
                self.descriptor_byte_cache.sets.insert(
                    (layout, set_u32),
                    &set_key,
                    hash,
                    (addr, offset),
                );
                (addr, offset)
            };

            by_binding.clear(descriptors, set_u32);
            set_targets.push(Some((ring_addr, RING_USAGE, ring_offset)));
        }
        Ok(())
    }

    /// Builds the input key of the set whose template bindings are `range` from resolved
    /// addresses/handles before calling `vkGetDescriptorEXT`, so cache hits skip all descriptor
    /// FFI and buffer writes. Each binding takes one entry, and an array binding one more for each
    /// element after its first.
    fn descriptor_set_key(
        &mut self,
        inputs: &SetInputs<'_>,
        by_binding: &BindingIndex,
        range: Range<usize>,
        set_key: &mut SmallVec<[[u64; 3]; 16]>,
    ) -> Result<()> {
        let SetInputs {
            program,
            descriptors,
            elements,
            part,
            absent_buffer_addr,
            uniform_range,
            storage_range,
            ..
        } = *inputs;
        let templates = &program.templates;
        set_key.clear();
        for template in &templates.bindings()[range] {
            let declaration = &template.declaration;
            if declaration.count == 0 {
                continue;
            }
            let tag = u64::from(declaration.binding)
                | ((declaration.kind.as_raw() as u32 as u64) << 16)
                | (u64::from(declaration.count) << 32);
            let value = by_binding.get(descriptors, declaration.binding);
            if let vk::DescriptorType::UNIFORM_BUFFER | vk::DescriptorType::STORAGE_BUFFER =
                declaration.kind
            {
                let entry = match value {
                    Some(&DriverBinding::Buffer(DriverRange {
                        buffer,
                        offset,
                        size,
                    })) => {
                        let limit = match declaration.kind {
                            vk::DescriptorType::UNIFORM_BUFFER => uniform_range,
                            _ => storage_range,
                        };
                        check_buffer_range(Some(limit), size)?;
                        let base = self.buffers.address_used(buffer.index(), part)?;
                        [tag, base + offset, size]
                    }
                    _ => {
                        let (addr, size) = absent_buffer_addr.unwrap_or((u64::MAX, 0));
                        [tag, addr, size]
                    }
                };
                set_key.push(entry);
                continue;
            }
            let values = BindingElements::of(value, elements)?;
            for index in 0..values.key_entries() {
                let [a, b] = self.element_key(values.get(index), part);
                set_key.push([if index == 0 { tag } else { 0 }, a, b]);
            }
        }
        Ok(())
    }

    /// The key words of an image, sampler or texel buffer element `value`, whose view the part
    /// uses.
    fn element_key(&mut self, value: Option<&DriverBinding>, part: u64) -> [u64; 2] {
        use ash::vk::Handle;
        match value {
            None
            | Some(DriverBinding::Missing | DriverBinding::Heap(_) | DriverBinding::Array { .. }) => {
                [u64::MAX, 0]
            }
            Some(DriverBinding::Buffer(r)) => {
                let buf = self.buffers.used(r.buffer.index(), part);
                [buf.inner.handle.as_raw(), r.offset ^ (r.size << 32)]
            }
            Some(DriverBinding::TexelBuffer(view)) => [
                self.buffer_views.used(view.index(), part).handle.as_raw(),
                0,
            ],
            Some(DriverBinding::Image { view, sampler }) => {
                let v = self.views.used(view.index(), part).handle.as_raw();
                let s = sampler.map_or(0, |s| self.samplers.get(s.index()).handle.as_raw());
                [v, s]
            }
            Some(DriverBinding::Sampler(sampler)) => {
                [0, self.samplers.get(sampler.index()).handle.as_raw()]
            }
        }
    }

    /// Writes the descriptors of set `set`, whose template bindings are `range` and whose input
    /// key is `set_key`, into the ring, and returns the chunk's address and the set's offset in
    /// it.
    fn write_descriptor_set(
        &mut self,
        inputs: &SetInputs<'_>,
        by_binding: &BindingIndex,
        (set, range): (u32, Range<usize>),
        set_key: &[[u64; 3]],
        set_bytes: &mut Vec<u8>,
    ) -> Result<(u64, u64)> {
        let SetInputs {
            program,
            descriptors,
            elements,
            defaults,
            robust,
            part,
            absent_buffer_addr,
            ..
        } = *inputs;
        let offset_alignment = self
            .device
            .descriptor_buffer_properties()
            .expect("descriptor buffer properties present")
            .offset_alignment
            .max(1);
        let templates = &program.templates;
        let db_layout = program
            .descriptors
            .descriptor_buffer_layout(set)
            .expect("descriptor buffer set layout queried");
        let set_size = db_layout.size as usize;
        set_bytes.clear();
        set_bytes.resize(set_size, 0);

        let mut key_idx = 0usize;
        for template in &templates.bindings()[range] {
            let declaration = &template.declaration;
            if declaration.count == 0 {
                continue;
            }
            let key_entry = set_key[key_idx];
            let values =
                BindingElements::of(by_binding.get(descriptors, declaration.binding), elements)?;
            key_idx += match declaration.kind {
                vk::DescriptorType::UNIFORM_BUFFER | vk::DescriptorType::STORAGE_BUFFER => 1,
                _ => values.key_entries(),
            };
            let Some(binding_offset) = db_layout.binding_offset(declaration.binding) else {
                continue;
            };
            let desc_size = self
                .device
                .descriptor_buffer_properties()
                .expect("descriptor buffer properties present")
                .descriptor_size(declaration.kind, robust)
                .ok_or(Error::Unsupported("descriptor buffer descriptor kind"))?;
            let descriptor_bytes = |index: u32| {
                let dst_off = binding_offset as usize + index as usize * desc_size;
                dst_off..dst_off + desc_size
            };

            match declaration.kind {
                vk::DescriptorType::UNIFORM_BUFFER | vk::DescriptorType::STORAGE_BUFFER => {
                    let first_addr =
                        (key_entry[1] != u64::MAX).then_some((key_entry[1], key_entry[2]));
                    for index in 0..declaration.count {
                        let addr_range = if index == 0 {
                            first_addr
                        } else {
                            absent_buffer_addr
                        };
                        self.descriptor_byte_cache.write_buffer_cached(
                            &self.device,
                            declaration.kind,
                            addr_range,
                            &mut set_bytes[descriptor_bytes(index)],
                        );
                    }
                }
                vk::DescriptorType::UNIFORM_TEXEL_BUFFER
                | vk::DescriptorType::STORAGE_TEXEL_BUFFER => {
                    for index in 0..declaration.count {
                        let dst = &mut set_bytes[descriptor_bytes(index)];
                        let Some(DriverBinding::TexelBuffer(view)) = values.get(index as usize)
                        else {
                            self.descriptor_byte_cache.write_buffer_cached(
                                &self.device,
                                declaration.kind,
                                None,
                                dst,
                            );
                            continue;
                        };
                        let view = self.buffer_views.used(view.index(), part);
                        let address = view.buffer().device_address()? + view.offset();
                        write_address_descriptor(
                            &self.device,
                            declaration.kind,
                            Some((address, view.size(), view.format())),
                            dst,
                        );
                    }
                }
                _ => {
                    for index in 0..declaration.count {
                        let driver_element = element(
                            &mut self.buffers,
                            &mut self.buffer_views,
                            &mut self.views,
                            &self.samplers,
                            part,
                            values.get(index as usize),
                        );
                        let resolved =
                            resolve_driver_element(program, template, driver_element, defaults)?;
                        // SAFETY: `resolve_driver_element` initialized `resolved` for image/sampler
                        // `declaration.kind`.
                        let img_info = unsafe { resolved.image_info() };
                        self.descriptor_byte_cache.write_image_cached(
                            &self.device,
                            declaration.kind,
                            &img_info,
                            &mut set_bytes[descriptor_bytes(index)],
                        );
                    }
                }
            }
        }

        self.descriptor_ring
            .write_set(&self.domain, offset_alignment, set_bytes, part)
    }

    /// Binds the buffers of `set_targets` that `command` does not bind yet and sets the offsets
    /// of the sets whose target changed.
    fn bind_set_targets(
        &mut self,
        command: vk::CommandBuffer,
        program: &Arc<ShaderProgram>,
        point: vk::PipelineBindPoint,
        set_targets: &[SetTarget],
    ) -> Result<()> {
        let set_count = set_targets.len();
        let mut buffer_indices: PerSet<u32> = SmallVec::with_capacity(set_count);
        let mut offsets: PerSet<u64> = SmallVec::with_capacity(set_count);
        let bound_buffers = &self.bound.descriptor_buffers;
        let mut all_found = bound_buffers.command == command && !bound_buffers.buffers.is_empty();
        if all_found {
            for target in set_targets {
                let (index, offset) = match *target {
                    Some((address, usage, offset)) => {
                        match bound_buffers.index_of(address, usage) {
                            Some(index) => (index as u32, offset),
                            None => {
                                all_found = false;
                                break;
                            }
                        }
                    }
                    None => (0, 0),
                };
                buffer_indices.push(index);
                offsets.push(offset);
            }
        }
        if !all_found {
            self.rebind_set_buffers(command, set_targets, &mut buffer_indices, &mut offsets);
        }

        let Some((first_set, last_set)) = self.bound.descriptor_buffers.diff_and_record(
            point,
            program.layout,
            program.descriptors.set_compat_ids(),
            &program.push_ranges,
            set_targets,
            (&buffer_indices, &offsets),
        ) else {
            return Ok(());
        };

        let descriptor_buffer = self
            .device
            .descriptor_buffer
            .as_ref()
            .expect("VK_EXT_descriptor_buffer enabled");
        // SAFETY: All sets in `first_set..=last_set` match `program.layout` (created with
        // `DESCRIPTOR_BUFFER_EXT`), every buffer index references an active bound descriptor
        // buffer with matching usage, and every offset is aligned to `offset_alignment`.
        unsafe {
            descriptor_buffer.cmd_set_descriptor_buffer_offsets(
                command,
                point,
                program.layout,
                first_set as u32,
                &buffer_indices[first_set..=last_set],
                &offsets[first_set..=last_set],
            );
        }
        Ok(())
    }

    /// Binds the buffers `command` binds with those `set_targets` names that it does not bind
    /// yet, starting over when they would exceed the device's limit, and fills the sets' buffer
    /// indices and offsets.
    #[cold]
    fn rebind_set_buffers(
        &mut self,
        command: vk::CommandBuffer,
        set_targets: &[SetTarget],
        buffer_indices: &mut PerSet<u32>,
        offsets: &mut PerSet<u64>,
    ) {
        buffer_indices.clear();
        offsets.clear();
        let properties = self
            .device
            .descriptor_buffer_properties()
            .expect("descriptor buffer properties present");
        let max_bindings = properties
            .max_bindings
            .min(properties.max_resource_bindings)
            .min(properties.max_sampler_bindings) as usize;
        let bound_buffers = &mut self.bound.descriptor_buffers;
        if bound_buffers.command != command {
            bound_buffers.reset_for_command(command);
        }
        let unbound = set_targets
            .iter()
            .flatten()
            .filter(|&&(address, usage, _)| bound_buffers.index_of(address, usage).is_none())
            .count();
        if bound_buffers.buffers.len() + unbound > max_bindings {
            bound_buffers.buffers.clear();
        }
        for target in set_targets {
            // A set without a target takes index 0, which is valid inside the offsets' span.
            let (index, offset) = match *target {
                Some((address, usage, offset)) => {
                    let index = bound_buffers.index_of(address, usage).unwrap_or_else(|| {
                        bound_buffers.buffers.push((address, usage));
                        bound_buffers.buffers.len() - 1
                    });
                    (index as u32, offset)
                }
                None => (0, 0),
            };
            buffer_indices.push(index);
            offsets.push(offset);
        }
        let infos: SmallVec<[vk::DescriptorBufferBindingInfoEXT<'_>; 16]> = bound_buffers
            .buffers
            .iter()
            .map(|&(address, usage)| {
                vk::DescriptorBufferBindingInfoEXT::default()
                    .address(address)
                    .usage(usage)
            })
            .collect();
        let descriptor_buffer = self
            .device
            .descriptor_buffer
            .as_ref()
            .expect("VK_EXT_descriptor_buffer enabled");
        // SAFETY: Every address belongs to a live host-mapped descriptor buffer kept until this
        // part completes: a ring chunk the part wrote, or a pool heap's version it used.
        unsafe { descriptor_buffer.cmd_bind_descriptor_buffers(command, &infos) };
        self.bound.descriptor_buffers_rebound();
    }
}

impl BoundDescriptorBufferPoint {
    fn update_layout(
        &mut self,
        layout: vk::PipelineLayout,
        set_ids: &[u32],
        push_constants: &[(u32, u32, u32)],
    ) {
        if self.layout == layout {
            return;
        }
        self.layout = layout;
        if self.push_constants.as_slice() != push_constants {
            self.push_constants.clear();
            self.push_constants.extend_from_slice(push_constants);
            self.set_ids.clear();
            self.set_ids.extend_from_slice(set_ids);
            self.sets.clear();
        } else if self.set_ids.as_slice() != set_ids {
            let compatible_prefix = super::draw::compatible_prefix(
                (&self.set_ids, &self.push_constants),
                (set_ids, push_constants),
            );
            self.set_ids.clear();
            self.set_ids.extend_from_slice(set_ids);
            self.sets.truncate(compatible_prefix);
        }
    }
}

impl BoundDescriptorBuffers {
    pub(super) fn reset_for_command(&mut self, command: vk::CommandBuffer) {
        self.command = command;
        self.buffers.clear();
        self.invalidate_points();
    }

    pub(super) fn invalidate_points(&mut self) {
        for point in &mut self.points {
            point.layout = vk::PipelineLayout::null();
            point.push_constants.clear();
            point.set_ids.clear();
            point.sets.clear();
        }
    }

    /// The index among the bound buffers of one at `address` with every bit of `usage`.
    fn index_of(&self, address: u64, usage: vk::BufferUsageFlags) -> Option<usize> {
        self.buffers
            .iter()
            .position(|&(bound, bound_usage)| bound == address && bound_usage.contains(usage))
    }

    /// Records the buffer index and offset of each set of `set_targets` with a target at
    /// `point`, and returns the span of sets whose binding changed; the sets without a target
    /// inside that span lose their binding.
    fn diff_and_record(
        &mut self,
        point: vk::PipelineBindPoint,
        layout: vk::PipelineLayout,
        set_ids: &[u32],
        push_constants: &[(u32, u32, u32)],
        set_targets: &[SetTarget],
        (buffer_indices, offsets): (&[u32], &[u64]),
    ) -> Option<(usize, usize)> {
        let state = &mut self.points[usize::from(point == vk::PipelineBindPoint::COMPUTE)];
        state.update_layout(layout, set_ids, push_constants);
        if state.sets.len() < set_targets.len() {
            state.sets.resize(set_targets.len(), None);
        }
        let mut first = None;
        let mut last = 0usize;
        for (set, target) in set_targets.iter().enumerate() {
            if target.is_none() {
                continue;
            }
            let next = Some((buffer_indices[set], offsets[set]));
            if state.sets[set] != next {
                first.get_or_insert(set);
                last = set;
                state.sets[set] = next;
            }
        }
        let first = first?;
        for (set, target) in set_targets.iter().enumerate().take(last + 1).skip(first) {
            if target.is_none() {
                state.sets[set] = None;
            }
        }
        Some((first, last))
    }
}
