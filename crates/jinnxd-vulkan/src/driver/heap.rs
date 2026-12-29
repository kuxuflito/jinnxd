//! Pool heaps: update-after-bind descriptor sets or descriptor buffers that mirror an NVN texture
//! or sampler pool, index for index, which pool-indexed programs read by the game's handle.
//! Registration writes one element; draws bind the set or buffer whole. Heaps sit in the
//! recorder's table, named by index like the other objects its commands use.
use super::{DriverBinding, Recorder, parts};
use crate::{
    Device, Error, Result,
    descriptor_pool::DescriptorAllocator,
    gal::Program,
    graphics::{DescriptorDefaults, MemoryAllocationDomain},
};
use ash::vk;
use std::{ops::Range, sync::Arc};

mod storage;
mod versions;
use storage::{BufferStorage, HeapBinding, HeapStorage, SetDescriptors, SetStorage};
pub(super) use storage::{HeapDescriptor, TexelBufferDescriptor};
use versions::HeapVersion;

/// A heap in the driver's table.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct HeapIndex(u32);
impl HeapIndex {
    pub(super) fn new(index: u32) -> Self {
        Self(index)
    }
    pub(super) fn index(self) -> u32 {
        self.0
    }
}

/// A heap's storage and its versions: the one draws bind now, and those parts bound before,
/// kept for reuse.
struct Versions<S: HeapStorage> {
    current: HeapVersion<S::Version>,
    previous: Vec<HeapVersion<S::Version>>,
    storage: S,
}

#[expect(
    clippy::large_enum_variant,
    reason = "there is one per pool heap, and every bind reads it"
)]
enum HeapBacking {
    DescriptorSets(Versions<SetStorage>),
    DescriptorBuffer(Versions<BufferStorage>),
}

/// A pool heap: either update-after-bind descriptor sets or host-mapped `VK_EXT_descriptor_buffer`
/// buffers, and the type and count of its one binding.
pub(super) struct PoolHeap {
    backing: HeapBacking,
    /// Whether the heap wrote each descriptor. The sets hold nothing a draw may read at one it
    /// never wrote, whatever the shadow holds there.
    written: Vec<bool>,
    binding: HeapBinding,
    /// The sampler comparison the heap's samplers take, if its binding sets one.
    comparison: Option<bool>,
}
/// Epochs a heap set may stay idle before it is dropped. A heap's pattern of writes between
/// draws repeats every frame and a frame spans a few epochs, so the sets a frame needs come back
/// to use well within this; a set idle longer is left over from a burst of writes.
const IDLE_EPOCHS: u64 = 64;
/// The descriptors that all versions of a heap hold together before a write waits for the GPU to
/// free one: 15 versions of Mario Kart World's texture heap, about 120 MiB. That game's area
/// changes replace textures between draws more than 200 times in one frame, each time with the
/// version before in use.
const MAX_VERSION_DESCRIPTORS: u32 = 1 << 21;
/// The versions a heap has at least before a write waits. A heap of more than 2^19 descriptors
/// goes past `MAX_VERSION_DESCRIPTORS` with them, the longest texture pool to 2^22.
const MIN_VERSIONS: usize = 4;
/// The versions a short heap has at most before a write waits: every write visits all of them.
const MAX_VERSIONS: usize = 256;
/// A part ends once it bound one of this many equal shares of the versions a heap may have.
const VERSION_SHARES: usize = 4;

impl PoolHeap {
    /// Keeps idle versions for the next writes that need one, and drops those idle for longer
    /// than `IDLE_EPOCHS`.
    pub(super) fn retire_versions(&mut self, completed: u64) {
        match &mut self.backing {
            HeapBacking::DescriptorSets(versions) => versions.retire(completed),
            HeapBacking::DescriptorBuffer(versions) => versions.retire(completed),
        }
    }

    /// How parts use the heap's versions, while the part with timeline value `part_value` records.
    fn version_use(&self, part_value: u64) -> VersionUse {
        match &self.backing {
            HeapBacking::DescriptorSets(versions) => versions.version_use(part_value),
            HeapBacking::DescriptorBuffer(versions) => versions.version_use(part_value),
        }
    }
    /// The versions the heap has before a write waits for one.
    fn version_limit(&self) -> usize {
        ((MAX_VERSION_DESCRIPTORS / self.binding.count.max(1)) as usize)
            .clamp(MIN_VERSIONS, MAX_VERSIONS)
    }

    /// The set of the current version, which the part with timeline value `part_value` binds.
    pub(super) fn bind(&mut self, part_value: u64) -> vk::DescriptorSet {
        let HeapBacking::DescriptorSets(versions) = &mut self.backing else {
            unreachable!("descriptor-set bind called on a descriptor-buffer heap");
        };
        versions.current.last_used = part_value;
        versions.current.inner.handle
    }

    /// The address and usage of the current version, which the part with timeline value
    /// `part_value` binds.
    pub(super) fn bind_buffer(&mut self, part_value: u64) -> (u64, vk::BufferUsageFlags) {
        let HeapBacking::DescriptorBuffer(versions) = &mut self.backing else {
            unreachable!("descriptor-buffer bind called on a descriptor-set heap");
        };
        versions.current.last_used = part_value;
        (versions.current.inner.address, versions.storage.usage)
    }

    /// Whether the heap's descriptors are kept in descriptor buffers, whose texel buffer
    /// descriptors name device addresses.
    pub(super) fn uses_descriptor_buffer(&self) -> bool {
        matches!(self.backing, HeapBacking::DescriptorBuffer(_))
    }
}

impl PoolHeap {
    /// A heap of `length` elements, its pool's, for set `set` of `program`'s layout, a pool
    /// array set; its samplers take `comparison` when it is set. Every element starts missing.
    /// The executor creates it; the recorder thread writes, binds and drops it.
    pub(super) fn new(
        domain: &MemoryAllocationDomain,
        program: &Program,
        (set, length): (u32, u32),
        comparison: Option<bool>,
    ) -> Result<Self> {
        let native = program.wait_native()?;
        Self::of_layout(domain, &native.descriptors, (set, length), comparison)
    }

    /// A heap whose one element is missing, for pool array set `set` of `allocator`'s layout,
    /// which a draw without the pool binds. It is never written, and a draw that reads a heap
    /// binds its pool.
    pub(super) fn all_missing(
        domain: &MemoryAllocationDomain,
        allocator: &Arc<DescriptorAllocator>,
        set: u32,
        defaults: &DescriptorDefaults,
    ) -> Result<Self> {
        let mut heap = Self::of_layout(domain, allocator, (set, 1), None)?;
        heap.fill_missing(
            domain.device(),
            missing_descriptor(heap.binding.kind, defaults),
        )?;
        Ok(heap)
    }

    fn of_layout(
        domain: &MemoryAllocationDomain,
        allocator: &Arc<DescriptorAllocator>,
        (set, length): (u32, u32),
        comparison: Option<bool>,
    ) -> Result<Self> {
        let device = domain.device();
        if !allocator.persistent_array(set) {
            return Err(Error::Unsupported(
                "a pool heap of a set that is no pool array",
            ));
        }
        let layout_binding = allocator
            .key()
            .set_bindings(set)
            .next()
            .copied()
            .ok_or(Error::Unsupported("a pool heap of an empty set"))?;
        if !allocator.pool_heaps() || length > layout_binding.count {
            return Err(Error::Unsupported(
                "a pool longer than the pool heaps of the device",
            ));
        }
        let binding = HeapBinding {
            kind: layout_binding.kind,
            count: length,
        };
        let backing = if allocator.uses_descriptor_buffer() {
            let props = device
                .descriptor_buffer_properties()
                .expect("descriptor buffer properties present");
            let robust = device.enabled_features().robust_buffer_access;
            let stride = props
                .descriptor_size(binding.kind, robust)
                .ok_or(Error::Unsupported("pool heap descriptor buffer kind"))?;
            let usage = if binding.kind == vk::DescriptorType::SAMPLER {
                vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT
            } else {
                vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT
            };
            let storage = BufferStorage {
                raw: Vec::new(),
                stride,
                usage,
            };
            HeapBacking::DescriptorBuffer(Versions::new(storage, domain, binding)?)
        } else {
            let storage = SetStorage {
                descriptors: SetDescriptors::of(binding.kind, binding.count),
                layout: allocator.clone(),
                set_number: set,
            };
            HeapBacking::DescriptorSets(Versions::new(storage, domain, binding)?)
        };
        Ok(Self {
            backing,
            written: Vec::with_capacity(binding.count as usize),
            binding,
            comparison,
        })
    }

    /// Stores `descriptors` at `first` of the shadow, and the runs of those that changed in `runs`,
    /// which `write_in_place` or `write_next_version` then writes. Returns whether one of them
    /// replaces a descriptor the heap wrote, a missing one included.
    fn store(
        &mut self,
        device: &Device,
        elements: (usize, &[HeapDescriptor]),
        missing: HeapDescriptor,
        runs: &mut Vec<Range<usize>>,
    ) -> bool {
        let shadow = (&mut self.written, runs);
        match &mut self.backing {
            HeapBacking::DescriptorSets(versions) => {
                versions.store(device, self.binding, elements, missing, shadow)
            }
            HeapBacking::DescriptorBuffer(versions) => {
                versions.store(device, self.binding, elements, missing, shadow)
            }
        }
    }

    /// Whether a part past timeline value `completed` bound the current version.
    fn current_in_use(&self, completed: u64) -> bool {
        let last_used = match &self.backing {
            HeapBacking::DescriptorSets(versions) => versions.current.last_used,
            HeapBacking::DescriptorBuffer(versions) => versions.current.last_used,
        };
        last_used > completed
    }

    /// Writes the stored `runs` into the current version, which following draws go on to bind. No
    /// part that may still run reads the descriptors they replace.
    fn write_in_place(&mut self, device: &Device, runs: &[Range<usize>]) -> Result<()> {
        match &mut self.backing {
            HeapBacking::DescriptorSets(versions) => {
                versions.write_in_place(device, self.binding, runs)
            }
            HeapBacking::DescriptorBuffer(versions) => {
                versions.write_in_place(device, self.binding, runs)
            }
        }
    }

    /// Writes the stored `runs` into another version, which following draws bind: one whose parts
    /// completed by timeline value `completed`, or a new one. A draw recorded before reads the
    /// descriptors the heap held when it was recorded.
    fn write_next_version(
        &mut self,
        domain: &MemoryAllocationDomain,
        completed: u64,
        runs: &[Range<usize>],
    ) -> Result<()> {
        let len = self.written.len();
        match &mut self.backing {
            HeapBacking::DescriptorSets(versions) => {
                versions.write_next_version(domain, self.binding, completed, (runs, len))
            }
            HeapBacking::DescriptorBuffer(versions) => {
                versions.write_next_version(domain, self.binding, completed, (runs, len))
            }
        }
    }

    /// Fills a descriptor-buffer heap's every slot with `missing`. Descriptor buffers have no
    /// partially bound slots, so a shader that indexes a slot the heap never wrote reads this
    /// descriptor instead of uninitialised memory. Heaps of descriptor sets are left as they are.
    fn fill_missing(&mut self, device: &Device, missing: HeapDescriptor) -> Result<()> {
        let HeapBacking::DescriptorBuffer(versions) = &mut self.backing else {
            return Ok(());
        };
        versions
            .storage
            .fill_missing(device, self.binding, &versions.current.inner, missing)
    }
}

/// How parts use a heap's versions.
struct VersionUse {
    count: usize,
    /// The timeline value of the first part to complete of those that last bound a version other
    /// than the current one, `u64::MAX` with no other version.
    oldest: u64,
    /// The versions the open part bound.
    in_open_part: usize,
}

impl<S: HeapStorage> Versions<S> {
    fn version_use(&self, part_value: u64) -> VersionUse {
        let mut versions = VersionUse {
            count: 1 + self.previous.len(),
            oldest: u64::MAX,
            in_open_part: usize::from(self.current.last_used == part_value),
        };
        for version in &self.previous {
            versions.oldest = versions.oldest.min(version.last_used);
            versions.in_open_part += usize::from(version.last_used == part_value);
        }
        versions
    }
    fn new(storage: S, domain: &MemoryAllocationDomain, binding: HeapBinding) -> Result<Self> {
        let current = HeapVersion::new(storage.create(domain, binding)?, binding.count);
        Ok(Self {
            current,
            previous: Vec::new(),
            storage,
        })
    }

    fn retire(&mut self, completed: u64) {
        self.previous
            .retain(|version| parts::epoch_of(version.last_used) + IDLE_EPOCHS > completed);
    }

    /// `PoolHeap::store` into this storage, with the heap's `written` flags.
    fn store(
        &mut self,
        device: &Device,
        binding: HeapBinding,
        (first, descriptors): (usize, &[HeapDescriptor]),
        missing: HeapDescriptor,
        (written, runs): (&mut Vec<bool>, &mut Vec<Range<usize>>),
    ) -> bool {
        let end = first + descriptors.len();
        if end > written.len() {
            self.storage.reserve(end, missing);
            written.resize(end, false);
        }
        runs.clear();
        let mut replaces = false;
        for (index, descriptor) in (first..).zip(descriptors) {
            let was_written = std::mem::replace(&mut written[index], true);
            if !self
                .storage
                .store(device, binding, (index, descriptor), was_written)
            {
                continue;
            }
            replaces |= was_written;
            match runs.last_mut() {
                Some(run) if run.end == index => run.end += 1,
                _ => runs.push(index..index + 1),
            }
        }
        replaces
    }

    /// `PoolHeap::write_in_place`.
    fn write_in_place(
        &mut self,
        device: &Device,
        binding: HeapBinding,
        runs: &[Range<usize>],
    ) -> Result<()> {
        self.mark_previous(runs);
        runs.iter().try_for_each(|run| {
            self.storage
                .write(device, binding, &self.current.inner, run.clone())
        })
    }

    /// `PoolHeap::write_next_version`, for a heap that wrote descriptors before `len`.
    fn write_next_version(
        &mut self,
        domain: &MemoryAllocationDomain,
        binding: HeapBinding,
        completed: u64,
        (runs, len): (&[Range<usize>], usize),
    ) -> Result<()> {
        let device = domain.device();
        let free = self
            .previous
            .iter()
            .rposition(|version| version.last_used <= completed);
        let Some(free) = free else {
            let new = HeapVersion::new(self.storage.create(domain, binding)?, binding.count);
            self.previous
                .push(std::mem::replace(&mut self.current, new));
            self.mark_previous(runs);
            return self
                .storage
                .write_all(device, binding, &self.current.inner, len);
        };
        let mut next = self.previous.swap_remove(free);
        next.last_used = 0;
        for run in runs {
            next.mark(run);
        }
        self.previous
            .push(std::mem::replace(&mut self.current, next));
        self.mark_previous(runs);
        let Self {
            current, storage, ..
        } = self;
        HeapVersion::<S::Version>::drain_blocks(&mut current.changed_blocks, len, |range| {
            storage.write(device, binding, &current.inner, range)
        })
    }

    /// The versions bound before need `runs` written before their reuse.
    fn mark_previous(&mut self, runs: &[Range<usize>]) {
        for version in &mut self.previous {
            for run in runs {
                version.mark(run);
            }
        }
    }
}

/// The descriptor a heap of `kind` holds where it shows no view, buffer or sampler.
fn missing_descriptor(kind: vk::DescriptorType, defaults: &DescriptorDefaults) -> HeapDescriptor {
    match kind {
        vk::DescriptorType::SAMPLER => HeapDescriptor::Image(
            vk::DescriptorImageInfo::default().sampler(defaults.sampler().handle),
        ),
        vk::DescriptorType::UNIFORM_TEXEL_BUFFER | vk::DescriptorType::STORAGE_TEXEL_BUFFER => {
            HeapDescriptor::TexelBuffer(TexelBufferDescriptor::NULL)
        }
        _ => HeapDescriptor::Image(
            vk::DescriptorImageInfo::default().image_layout(vk::ImageLayout::GENERAL),
        ),
    }
}

impl Recorder {
    pub(super) fn add_heap(&mut self, index: HeapIndex, mut heap: PoolHeap) -> Result<()> {
        let defaults = self.take_defaults();
        let missing = missing_descriptor(heap.binding.kind, &defaults);
        self.defaults = Some(defaults);
        heap.fill_missing(&self.device, missing)?;
        self.heaps.insert(index.0, heap);
        self.bound.forget_stage_bindings();
        Ok(())
    }
    /// Drops heap `heap` from the table once the parts that bound it completed.
    pub(super) fn release_heap(&mut self, heap: HeapIndex) {
        self.heaps.release(heap.0);
        self.bound.forget_stage_bindings();
    }
    /// Writes elements `first..` of `heap`. The caller keeps the elements' previous views, buffer
    /// views and samplers until the parts that may read them complete (`retire`).
    pub(super) fn write_heap(
        &mut self,
        heap: HeapIndex,
        first: u32,
        elements: &[DriverBinding],
    ) -> Result<()> {
        if elements.is_empty() {
            return Ok(());
        }
        // The write can move draws to another version of the heap.
        self.bound.forget_stage_bindings();
        let index = heap.0;
        if first as usize + elements.len() > self.heaps.get(index).binding.count as usize {
            return Err(Error::Unsupported("pool heap elements beyond the heap"));
        }
        let defaults = self.take_defaults();
        let mut descriptors = std::mem::take(&mut self.heap_descriptors);
        descriptors.clear();
        let heap = self.heaps.get(index);
        let described = self.heap_descriptors_of(heap, elements, &defaults, &mut descriptors);
        let missing = missing_descriptor(heap.binding.kind, &defaults);
        self.defaults = Some(defaults);
        described?;
        let mut runs = std::mem::take(&mut self.heap_runs);
        let replaces = self.heaps.get_mut(index).store(
            &self.device,
            (first as usize, &descriptors),
            missing,
            &mut runs,
        );
        self.heap_descriptors = descriptors;
        if replaces
            && self
                .heaps
                .get(index)
                .current_in_use(self.completed_through())
        {
            self.free_heap_version(index)?;
            let completed = self.completed_through();
            self.heaps
                .get_mut(index)
                .write_next_version(&self.domain, completed, &runs)?;
        } else {
            self.heaps
                .get_mut(index)
                .write_in_place(&self.device, &runs)?;
        }
        self.heap_runs = runs;
        Ok(())
    }
    /// Keeps the versions of heap `index` within its limit before a write takes another one. A
    /// part that bound its share of them ends, so that the GPU frees some while later parts record.
    /// With all of them in use this waits for the oldest. The heap goes past the limit only in an
    /// epoch's last part, which no part follows.
    fn free_heap_version(&mut self, index: u32) -> Result<()> {
        let heap = self.heaps.get(index);
        let limit = heap.version_limit();
        let share = limit / VERSION_SHARES;
        let versions = heap.version_use(self.cuts.open_part_value(self.epoch));
        if versions.count < share || versions.oldest <= self.completed_through() {
            return Ok(());
        }
        if self.open.is_some() && !self.cuts.at_last_place() && versions.in_open_part >= share {
            self.cut()?;
        }
        let reached = self.submitter.parts.reached()?;
        self.free_parts_through(reached);
        if versions.count >= limit
            && versions.oldest > self.completed_through()
            && versions.oldest <= self.cuts.last_handed()
        {
            self.submitter.parts.wait_through(versions.oldest)?;
            self.free_parts_through(versions.oldest);
        }
        Ok(())
    }
    /// The descriptors of `elements` in `heap`, into `descriptors`.
    fn heap_descriptors_of(
        &self,
        heap: &PoolHeap,
        elements: &[DriverBinding],
        defaults: &DescriptorDefaults,
        descriptors: &mut Vec<HeapDescriptor>,
    ) -> Result<()> {
        for element in elements {
            let descriptor = match (element, heap.binding.kind) {
                (
                    DriverBinding::Image { view, .. },
                    vk::DescriptorType::SAMPLED_IMAGE | vk::DescriptorType::STORAGE_IMAGE,
                ) => HeapDescriptor::Image(
                    vk::DescriptorImageInfo::default()
                        .image_view(self.views.get(view.index()).handle)
                        .image_layout(vk::ImageLayout::GENERAL),
                ),
                (DriverBinding::Sampler(sampler), vk::DescriptorType::SAMPLER) => {
                    let sampler = self.samplers.get(sampler.index());
                    HeapDescriptor::Image(
                        vk::DescriptorImageInfo::default()
                            .sampler(sampler.comparison_handle(heap.comparison)?),
                    )
                }
                (
                    DriverBinding::TexelBuffer(view),
                    vk::DescriptorType::UNIFORM_TEXEL_BUFFER
                    | vk::DescriptorType::STORAGE_TEXEL_BUFFER,
                ) => {
                    let view = self.buffer_views.get(view.index());
                    let address = if heap.uses_descriptor_buffer() {
                        view.buffer().device_address()? + view.offset()
                    } else {
                        0
                    };
                    HeapDescriptor::TexelBuffer(TexelBufferDescriptor {
                        view: view.handle,
                        address,
                        size: view.size(),
                        format: view.format(),
                    })
                }
                (_, kind) => missing_descriptor(kind, defaults),
            };
            descriptors.push(descriptor);
        }
        Ok(())
    }
    /// Releases the views and buffer views heap elements showed before a write, dropped once the
    /// parts recorded so far complete. Samplers stay for the recorder's life.
    pub(super) fn retire(&mut self, elements: impl IntoIterator<Item = DriverBinding>) {
        for element in elements {
            match element {
                DriverBinding::Image { view, .. } => {
                    self.views.release_after(view.index(), self.epoch);
                }
                DriverBinding::TexelBuffer(view) => {
                    self.buffer_views.release_after(view.index(), self.epoch);
                }
                _ => {}
            }
        }
    }
}
