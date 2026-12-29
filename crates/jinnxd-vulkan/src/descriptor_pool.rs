use crate::{
    Device, Error, Result,
    resources::{CommandBufferUse, CommandPool, Commands},
};
use ash::vk;
use std::{
    collections::{HashMap, HashSet, VecDeque},
    sync::{Arc, Mutex, Weak},
};

/// The uniform buffer set, the only set that push descriptors update.
pub(crate) const UNIFORM_SET: u32 = 0;
/// The storage buffer set.
pub(crate) const STORAGE_SET: u32 = 1;
/// The texture set.
pub(crate) const TEXTURE_SET: u32 = 2;
/// The storage image set.
const IMAGE_SET: u32 = 3;
/// The first set holding one resource array.
pub(crate) const EXTRA_SET_BASE: u32 = 4;
/// Maximum sets allocated from one descriptor pool.
const MAX_SETS: u32 = 8;

/// Uniform binding numbers through 191, including all stage banks, root tables and
/// indirect draw parameters. Each update touches one word without allocating.
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
pub(crate) struct UniformPushMask([u64; 3]);
impl UniformPushMask {
    pub(crate) const BINDINGS: u32 = 3 * u64::BITS;
    pub(crate) fn contains(self, binding: u32) -> bool {
        self.0
            .get((binding / u64::BITS) as usize)
            .is_some_and(|word| word & (1 << (binding % u64::BITS)) != 0)
    }
    /// Sets the binding and returns whether it was already set.
    pub(crate) fn insert(&mut self, binding: u32) -> Result<bool> {
        let word = self
            .0
            .get_mut((binding / u64::BITS) as usize)
            .ok_or(Error::Unsupported("uniform push binding number"))?;
        let bit = 1 << (binding % u64::BITS);
        let present = *word & bit != 0;
        *word |= bit;
        Ok(present)
    }
    pub(crate) fn remove(&mut self, binding: u32) {
        if let Some(word) = self.0.get_mut((binding / u64::BITS) as usize) {
            *word &= !(1 << (binding % u64::BITS));
        }
    }
    pub(crate) fn is_empty(self) -> bool {
        self.0 == [0; 3]
    }
}

/// How a layout updates its uniform set. The discriminant is the mode's tag in program cache
/// keys.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub(crate) enum UniformSet {
    /// Sets from the layout's pools, like every other set.
    Allocated = 0,
    /// Push descriptors recorded into the command buffer; the set layout has
    /// the push descriptor flag and is never allocated.
    Pushed = 1,
    /// Descriptor buffers (`VK_EXT_descriptor_buffer`) for all sets of a program in the block
    /// form, which has no uniform set: raw descriptors are written directly to mapped buffers
    /// and bound with `vkCmdSetDescriptorBufferOffsetsEXT`.
    DescriptorBuffer = 3,
}

/// One binding of a native descriptor set layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct LayoutBinding {
    pub(crate) set: u32,
    pub(crate) binding: u32,
    pub(crate) kind: vk::DescriptorType,
    pub(crate) count: u32,
    pub(crate) stages: vk::ShaderStageFlags,
}

/// The layout-cache key: the declared bindings of every set and whether the
/// uniform set is pushed.
#[derive(Clone, PartialEq, Eq, Hash)]
pub(crate) struct DescriptorLayoutKey {
    bindings: Vec<LayoutBinding>,
    uniform_set: UniformSet,
    /// The pool array sets are pool heaps of a program in the block form: the shared heap sets
    /// below the texture set are among them, and each heap holds its pool's length of the
    /// elements its layout declares.
    pool_heaps: bool,
}
/// A binding as raw Vulkan values: set, binding, descriptor type, count and
/// stage flags.
type EncodedBinding = (u32, u32, i32, u32, u32);

impl DescriptorLayoutKey {
    pub(crate) fn new(
        bindings: impl IntoIterator<Item = LayoutBinding>,
        uniform_set: UniformSet,
    ) -> Self {
        let mut bindings: Vec<_> = bindings.into_iter().collect();
        bindings.sort_unstable();
        Self {
            bindings,
            uniform_set,
            pool_heaps: false,
        }
    }
    /// The key of a layout whose pool array sets are pool heaps of the block form.
    pub(crate) fn with_pool_heaps(mut self) -> Self {
        self.pool_heaps = true;
        self
    }
    /// The declared bindings of `set`, in ascending binding order.
    pub(crate) fn set_bindings(&self, set: u32) -> impl Iterator<Item = &LayoutBinding> {
        self.bindings
            .iter()
            .filter(move |binding| binding.set == set)
    }
    /// The bindings as raw Vulkan values and the uniform-set binding mode tag.
    pub(crate) fn encoded(&self) -> (Vec<EncodedBinding>, u8) {
        let bindings = self
            .bindings
            .iter()
            .map(|binding| {
                (
                    binding.set,
                    binding.binding,
                    binding.kind.as_raw(),
                    binding.count,
                    binding.stages.as_raw(),
                )
            })
            .collect();
        (bindings, self.uniform_set as u8)
    }
    /// The number of sets up to the last declared one.
    pub(crate) fn set_count(&self) -> u32 {
        self.bindings
            .iter()
            .map(|binding| binding.set + 1)
            .max()
            .unwrap_or(0)
    }
}

/// Compatible program layouts share native set layouts, pool sizes and
/// initialization segments, all created with the entry and immutable.
///
/// A recording owner's `DescriptorSetCache` holds its pools, cached sets
/// and push templates. Leases for compute submissions come from `leases`.
pub(crate) struct DescriptorAllocator {
    key: DescriptorLayoutKey,
    /// The entry's number among its device's entries, which indexes the entry's
    /// sets in a `DescriptorSetCache`. Another entry takes it only once this
    /// one is dropped, so a set cache's entry, which owns its layout, keeps it.
    id: usize,
    device: ash::Device,
    sets: Box<[SetLayout]>,
    /// Interned compatibility IDs per set index; two layouts with the same ID have identical
    /// Vulkan descriptor set layout definitions.
    set_compat_ids: Box<[u32]>,
    /// The pipeline layout of the pushed uniform set, for push templates;
    /// null when the uniform set is allocated. Guest layouts have no push
    /// constants, so it is compatible for the uniform set with each program
    /// on this entry.
    push_layout: vk::PipelineLayout,
    /// Per set, the declared buffer bindings grouped into runs written
    /// together when a new set is initialized.
    clear_segments: Vec<Vec<ClearSegment>>,
    /// Sets leased by compute submissions, which end on other threads.
    leases: Mutex<Vec<LeasedSets>>,
    /// Pools and templates of dropped caches. Commands may still use them;
    /// they are destroyed with the entry, or before it once those commands
    /// completed (`DescriptorLayoutCache::release_unused`).
    retired: Mutex<Retired>,
}
/// Byte layout of a descriptor-buffer set, queried once from `VK_EXT_descriptor_buffer`.
pub(crate) struct DescriptorBufferSetLayout {
    pub(crate) size: u64,
    /// `(binding_number, byte_offset)` in ascending binding order.
    pub(crate) binding_offsets: Box<[(u32, u64)]>,
}
impl DescriptorBufferSetLayout {
    pub(crate) fn binding_offset(&self, binding: u32) -> Option<u64> {
        self.binding_offsets
            .binary_search_by_key(&binding, |&(b, _)| b)
            .ok()
            .map(|idx| self.binding_offsets[idx].1)
    }
}
/// One native set layout of an entry.
struct SetLayout {
    layout: vk::DescriptorSetLayout,
    /// Whether this layout and its pools use update-after-bind flags.
    update_after_bind: bool,
    /// Whether the set is a persistent array set (`persistent_array_set`).
    persistent: bool,
    /// The count of the set's one binding where its count is variable: a leased set of the
    /// layout holds all of it.
    variable_count: Option<u32>,
    pool_sizes: Box<[vk::DescriptorPoolSize]>,
    /// Descriptors one set takes from a pool.
    consumed_descriptors: u32,
    /// Queried descriptor-buffer byte layout when `UniformSet::DescriptorBuffer` is active.
    descriptor_buffer: Option<DescriptorBufferSetLayout>,
}
/// Consecutive single-descriptor buffer bindings of one type and stage set,
/// or one array binding.
struct ClearSegment {
    binding: u32,
    count: u32,
    kind: vk::DescriptorType,
    array: bool,
}
/// Descriptors written per initialization write; longer segments are split.
const CLEAR_WRITE_DESCRIPTORS: usize = 32;
/// The pools of one set index.
#[derive(Default)]
struct SetPools {
    /// The pool new sets come from.
    current: Option<PoolHolder>,
    /// Every pool, destroyed with the entry.
    pools: Vec<vk::DescriptorPool>,
}
/// The remaining capacity of the current pool.
struct PoolHolder {
    handle: vk::DescriptorPool,
    free_descriptors: u64,
    total_sets: u32,
}
#[derive(Default)]
struct LeasedSets {
    pools: SetPools,
    /// Sets returned by ended leases.
    free: Vec<vk::DescriptorSet>,
}
#[derive(Default)]
struct Retired {
    pools: Vec<vk::DescriptorPool>,
    templates: Vec<vk::DescriptorUpdateTemplate>,
}
/// A set leased for a compute submission; it returns to the entry when
/// dropped.
pub(crate) struct DescriptorSet {
    owner: Arc<DescriptorAllocator>,
    set: usize,
    pub(crate) handle: vk::DescriptorSet,
    // Leases prevent device/cache destruction while native commands use them.
    _device: Arc<Device>,
}
#[derive(Default)]
pub(crate) struct DescriptorSets {
    sets: Vec<vk::DescriptorSet>,
    _leases: Vec<DescriptorSet>,
}
impl std::ops::Deref for DescriptorSets {
    type Target = [vk::DescriptorSet];
    fn deref(&self) -> &Self::Target {
        &self.sets
    }
}
impl DescriptorAllocator {
    /// The entry of `key` with its native layouts; `id` is its number in the
    /// device's cache, whose `set_layouts` name the entry's set layouts.
    fn new(
        device: &Device,
        key: DescriptorLayoutKey,
        id: usize,
        set_layouts: &mut SetLayoutIds,
    ) -> Result<Self> {
        let set_count = key.set_count();
        let mut allocator = Self {
            clear_segments: (0..set_count)
                .map(|set| clear_segments(&key, set))
                .collect(),
            key,
            id,
            device: device.raw.clone(),
            sets: Box::default(),
            set_compat_ids: Box::default(),
            push_layout: vk::PipelineLayout::null(),
            leases: Mutex::default(),
            retired: Mutex::default(),
        };
        // `Drop` destroys the layouts created so far when one fails.
        let mut sets = Vec::with_capacity(set_count as usize);
        let mut set_compat_ids = Vec::with_capacity(set_count as usize);
        for set in 0..set_count {
            match allocator.create_set_layout(device, set, set_layouts) {
                Ok((layout, compat_id)) => {
                    sets.push(layout);
                    set_compat_ids.push(compat_id);
                }
                Err(error) => {
                    allocator.sets = sets.into();
                    return Err(error);
                }
            }
        }
        allocator.sets = sets.into();
        allocator.set_compat_ids = set_compat_ids.into();
        if allocator.pushes(UNIFORM_SET) {
            // SAFETY: The push set layout is valid and owned by this entry,
            // which destroys the pipeline layout before it.
            allocator.push_layout = unsafe {
                device.raw.create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&[allocator.sets[UNIFORM_SET as usize].layout]),
                    None,
                )?
            };
        }
        Ok(allocator)
    }
    fn create_set_layout(
        &self,
        device: &Device,
        set: u32,
        set_layouts: &mut SetLayoutIds,
    ) -> Result<(SetLayout, u32)> {
        let persistent = persistent_array_set(
            device,
            (set, self.key.pool_heaps),
            self.key.set_bindings(set),
        );
        let bindings: Vec<_> = self
            .key
            .set_bindings(set)
            .map(|binding| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(binding.binding)
                    .descriptor_type(binding.kind)
                    .descriptor_count(binding.count)
                    .stage_flags(if persistent {
                        vk::ShaderStageFlags::ALL
                    } else {
                        binding.stages
                    })
            })
            .collect();
        let descriptor_buffer = self.uses_descriptor_buffer();
        // A persistent array set's one binding is written while bound and may hold unwritten
        // elements in descriptor sets; a pool heap holds its pool's length of elements.
        let mut binding_flags = [vk::DescriptorBindingFlags::empty()];
        if persistent && !descriptor_buffer {
            binding_flags[0] |= vk::DescriptorBindingFlags::UPDATE_AFTER_BIND
                | vk::DescriptorBindingFlags::UPDATE_UNUSED_WHILE_PENDING
                | vk::DescriptorBindingFlags::PARTIALLY_BOUND;
        }
        let variable_count = (persistent && !descriptor_buffer && self.key.pool_heaps)
            .then(|| bindings[0].descriptor_count);
        if variable_count.is_some() {
            binding_flags[0] |= vk::DescriptorBindingFlags::VARIABLE_DESCRIPTOR_COUNT;
        }
        let mut binding_flags_info =
            vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&binding_flags);
        // Intel layouts containing arrays request update-after-bind pools.
        let update_after_bind = !descriptor_buffer
            && (persistent
                || (device.capabilities().vendor == crate::Vendor::Intel
                    && self.key.set_bindings(set).any(|binding| binding.count > 1)));
        let mut flags = vk::DescriptorSetLayoutCreateFlags::empty();
        if descriptor_buffer {
            flags |= vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT;
        } else {
            if self.pushes(set) {
                flags |= vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR;
            }
            if update_after_bind {
                flags |= vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL;
            }
        }
        let mut info = vk::DescriptorSetLayoutCreateInfo::default()
            .flags(flags)
            .bindings(&bindings);
        if !binding_flags[0].is_empty() {
            info = info.push_next(&mut binding_flags_info);
        }
        let compat_id = set_layouts.id(
            flags.as_raw(),
            binding_flags[0].as_raw(),
            bindings.iter().map(|b| {
                (
                    b.binding,
                    b.descriptor_type.as_raw(),
                    b.descriptor_count,
                    b.stage_flags.as_raw(),
                )
            }),
        );
        // SAFETY: The key is the program's validated immutable native layout, and the binding
        // flags, when chained, name one flag set for its one binding. The entry destroys the
        // layout before the device.
        let layout = unsafe { device.raw.create_descriptor_set_layout(&info, None)? };
        let db_layout = descriptor_buffer.then(|| {
            let db = device
                .descriptor_buffer
                .as_ref()
                .expect("descriptor buffer layout requires VK_EXT_descriptor_buffer");
            let alignment = device
                .descriptor_buffer_properties()
                .expect("descriptor buffer properties present")
                .offset_alignment
                .max(1);
            // SAFETY: `layout` was created with `DESCRIPTOR_BUFFER_EXT` on this device.
            let raw_size = unsafe { db.get_descriptor_set_layout_size(layout) };
            let size = raw_size.next_multiple_of(alignment);
            let binding_offsets: Box<[(u32, u64)]> = bindings
                .iter()
                .map(|b| {
                    // SAFETY: `b.binding` is a declared binding of `layout`.
                    let offset =
                        unsafe { db.get_descriptor_set_layout_binding_offset(layout, b.binding) };
                    (b.binding, offset)
                })
                .collect();
            DescriptorBufferSetLayout {
                size,
                binding_offsets,
            }
        });
        Ok((
            SetLayout {
                layout,
                update_after_bind,
                persistent,
                variable_count,
                pool_sizes: pool_sizes(self.key.set_bindings(set)).into(),
                consumed_descriptors: self
                    .key
                    .set_bindings(set)
                    .map(|binding| binding.count)
                    .sum(),
                descriptor_buffer: db_layout,
            },
            compat_id,
        ))
    }
    /// Interned compatibility IDs for sets `0..set_count`.
    pub(crate) fn set_compat_ids(&self) -> &[u32] {
        &self.set_compat_ids
    }
    pub(crate) fn key(&self) -> &DescriptorLayoutKey {
        &self.key
    }
    /// Whether the layout's pool array sets are pool heaps of the block form, whose binding's
    /// count is variable.
    pub(crate) fn pool_heaps(&self) -> bool {
        self.key.pool_heaps
    }
    /// Whether `set` is a persistent array set, the same in every program.
    pub(crate) fn persistent_array(&self, set: u32) -> bool {
        self.sets
            .get(set as usize)
            .is_some_and(|layout| layout.persistent)
    }
    /// The native layout of `set`, shared by every program on this entry.
    pub(crate) fn set_layout(&self, set: u32) -> vk::DescriptorSetLayout {
        self.sets[set as usize].layout
    }
    /// Whether `set` is updated with push descriptors.
    pub(crate) fn pushes(&self, set: u32) -> bool {
        set == UNIFORM_SET && self.key.uniform_set == UniformSet::Pushed
    }
    /// Whether this layout uses `VK_EXT_descriptor_buffer` for all of its sets.
    pub(crate) fn uses_descriptor_buffer(&self) -> bool {
        self.key.uniform_set == UniformSet::DescriptorBuffer
    }
    /// Queried descriptor-buffer byte layout of `set`, when `uses_descriptor_buffer()` is true.
    pub(crate) fn descriptor_buffer_layout(&self, set: u32) -> Option<&DescriptorBufferSetLayout> {
        self.sets
            .get(set as usize)
            .and_then(|layout| layout.descriptor_buffer.as_ref())
    }
    /// Leases one set per layout for a compute submission.
    pub(crate) fn allocate(
        self: &Arc<Self>,
        device: &Arc<Device>,
        layouts: &[vk::DescriptorSetLayout],
    ) -> Result<DescriptorSets> {
        let leases = (0..layouts.len())
            .map(|set| self.allocate_set(device, set as u32))
            .collect::<Result<Vec<_>>>()?;
        Ok(DescriptorSets {
            sets: leases.iter().map(|lease| lease.handle).collect(),
            _leases: leases,
        })
    }
    /// Leases a set of `set` until the lease is dropped.
    pub(crate) fn lease_set(
        self: &Arc<Self>,
        device: &Arc<Device>,
        set: u32,
    ) -> Result<DescriptorSet> {
        self.allocate_set(device, set)
    }
    /// Leases a set until the lease is dropped.
    fn allocate_set(self: &Arc<Self>, device: &Arc<Device>, set: u32) -> Result<DescriptorSet> {
        let mut leases = self.leases.lock().unwrap();
        if leases.len() <= set as usize {
            leases.resize_with(set as usize + 1, LeasedSets::default);
        }
        let leased = &mut leases[set as usize];
        let handle = match leased.free.pop() {
            Some(handle) => handle,
            None => leased
                .pools
                .allocate(&self.device, &self.sets[set as usize])?,
        };
        Ok(DescriptorSet {
            owner: self.clone(),
            set: set as usize,
            handle,
            _device: device.clone(),
        })
    }
    /// Writes `buffer` to every declared buffer binding of `handle`, a new
    /// set of `set`, so unused bindings hold valid descriptors. A null
    /// `buffer` requires the null descriptor feature.
    ///
    /// # Safety
    /// `handle` was allocated for `set` of this entry and no recorded
    /// command references it yet.
    pub(crate) unsafe fn initialize_buffers(
        &self,
        set: u32,
        handle: vk::DescriptorSet,
        buffer: vk::Buffer,
    ) {
        let infos = [vk::DescriptorBufferInfo::default()
            .buffer(buffer)
            .offset(0)
            .range(vk::WHOLE_SIZE); CLEAR_WRITE_DESCRIPTORS];
        for segment in &self.clear_segments[set as usize] {
            let mut written = 0;
            while written < segment.count {
                let count = (segment.count - written).min(CLEAR_WRITE_DESCRIPTORS as u32);
                // A write past the end of a binding continues into the next
                // consecutive binding, which the segment guarantees has the
                // same type and stages.
                let (binding, element) = if segment.array {
                    (segment.binding, written)
                } else {
                    (segment.binding + written, 0)
                };
                let write = vk::WriteDescriptorSet::default()
                    .dst_set(handle)
                    .dst_binding(binding)
                    .dst_array_element(element)
                    .descriptor_type(segment.kind)
                    .buffer_info(&infos[..count as usize]);
                // SAFETY: The write covers declared buffer bindings of this
                // new set, which no recorded command references yet.
                unsafe {
                    self.device.update_descriptor_sets(&[write], &[]);
                }
                written += count;
            }
        }
    }
}

/// The descriptor sets of one recording owner: per layout entry, its pools,
/// sets cached per command buffer and push templates. A queue's recording
/// state owns one, so its sets need no lock.
#[derive(Default)]
pub(crate) struct DescriptorSetCache {
    /// Indexed by `DescriptorAllocator::id`.
    entries: Vec<Option<EntrySets>>,
}
struct EntrySets {
    layout: Arc<DescriptorAllocator>,
    /// Keeps the device, and so the entry's native objects, alive while
    /// this owner's commands may use them.
    _device: Arc<Device>,
    sets: Vec<SetPools>,
    /// Sets used by the command buffers of each command pool.
    command_pools: Vec<CommandPoolSets>,
    /// Push templates of a pushed uniform set, one per update mask.
    push_templates: HashMap<UniformPushMask, vk::DescriptorUpdateTemplate>,
    /// Reuses the last template when the binding mask is unchanged.
    last_push: Option<(UniformPushMask, vk::DescriptorUpdateTemplate)>,
    /// Sets of resource arrays, per set index.
    manual: Vec<ManualSets>,
    /// Command buffer uses of manual sets, in recording order.
    pending_manual: VecDeque<PendingManualUse>,
}
#[derive(Default)]
struct ManualSets {
    entries: Vec<ManualSet>,
    free: VecDeque<usize>,
}
/// A resource array's set and its pending command buffer uses.
struct ManualSet {
    handle: vk::DescriptorSet,
    /// Number of pending command buffers using the set.
    uses: u32,
    /// The command buffer that used the set last; a later use by the same
    /// command buffer is not counted again.
    last: Weak<CommandBufferUse>,
    /// Held by a resource array.
    in_use: bool,
}
/// One command buffer use of a resource array's set.
struct PendingManualUse {
    command: Weak<CommandBufferUse>,
    set: u32,
    index: usize,
}
/// A manual set held by a resource array, with its layout entry and cache index.
#[derive(Clone, Copy)]
pub(crate) struct ManualSetRef {
    entry: usize,
    set: u32,
    index: usize,
    pub(crate) handle: vk::DescriptorSet,
}
impl ManualSetRef {
    /// Whether the set is a `set` of `layout`'s entry.
    pub(crate) fn belongs_to(&self, layout: &DescriptorAllocator, set: u32) -> bool {
        self.entry == layout.id && self.set == set
    }
}
struct CommandPoolSets {
    pool: Weak<CommandPool>,
    slots: Vec<SlotSets>,
}
/// The sets of one command buffer slot, per set index.
#[derive(Default)]
struct SlotSets {
    /// The lease generation the cursors belong to.
    generation: u64,
    sets: Vec<CachedSets>,
}
#[derive(Default)]
struct CachedSets {
    cursor: usize,
    sets: Vec<CachedSet>,
}
/// A set cached for a command buffer slot. Programs sharing a layout entry
/// declare different bindings, so a reused set can hold descriptors written
/// for an earlier command buffer in bindings the current program does not
/// declare.
pub(crate) struct CachedSet {
    pub(crate) handle: vk::DescriptorSet,
    /// The bindings written by the last program to update the set, one bit
    /// per binding number; empty for a new set.
    pub(crate) written: Vec<u64>,
}
/// The sets of one layout entry for one command buffer, found by
/// `DescriptorSetCache::command_buffer`.
#[derive(Clone, Copy)]
pub(crate) struct CommandBufferSets {
    entry: usize,
    pool: usize,
    slot: usize,
}
impl DescriptorSetCache {
    /// The sets of `layout` for the command buffer of `commands`. A slot's
    /// cached sets are taken again once its command buffer is leased anew,
    /// after its previous submission completed.
    pub(crate) fn command_buffer(
        &mut self,
        device: &Arc<Device>,
        layout: &Arc<DescriptorAllocator>,
        commands: &Commands,
    ) -> Result<CommandBufferSets> {
        let entry = self.entry(device, layout)?;
        let (pool, slot, generation) = commands.slot();
        let pools = &mut entry.command_pools;
        let index = match pools
            .iter()
            .position(|sets| std::ptr::eq(sets.pool.as_ptr(), Arc::as_ptr(pool)))
        {
            Some(index) => index,
            None => {
                // The sets of a dropped command pool are idle: its command
                // buffers completed before the pool could drop.
                let sets = CommandPoolSets {
                    pool: Arc::downgrade(pool),
                    slots: Vec::new(),
                };
                match pools.iter().position(|sets| sets.pool.strong_count() == 0) {
                    Some(index) => {
                        pools[index].pool = sets.pool;
                        index
                    }
                    None => {
                        pools
                            .try_reserve(1)
                            .map_err(|_| Error::Unsupported("descriptor set cache metadata"))?;
                        pools.push(sets);
                        pools.len() - 1
                    }
                }
            }
        };
        let slots = &mut pools[index].slots;
        if slots.len() <= slot {
            slots.resize_with(slot + 1, SlotSets::default);
        }
        let sets = &mut slots[slot];
        if sets.generation != generation {
            sets.generation = generation;
            for cached in &mut sets.sets {
                cached.cursor = 0;
            }
        }
        Ok(CommandBufferSets {
            entry: layout.id,
            pool: index,
            slot,
        })
    }
    /// The next unused set of `set` in the command buffer of `sets`, and
    /// whether it is new. A reused set has no pending command references.
    pub(crate) fn next(
        &mut self,
        sets: CommandBufferSets,
        set: u32,
    ) -> Result<(&mut CachedSet, bool)> {
        let entry = self.entries[sets.entry].as_mut().unwrap();
        let slot = &mut entry.command_pools[sets.pool].slots[sets.slot];
        if slot.sets.len() <= set as usize {
            slot.sets.resize_with(set as usize + 1, CachedSets::default);
        }
        let cached = &mut slot.sets[set as usize];
        let index = cached.cursor;
        cached.cursor += 1;
        if index < cached.sets.len() {
            return Ok((&mut cached.sets[index], false));
        }
        cached
            .sets
            .try_reserve(1)
            .map_err(|_| Error::Unsupported("descriptor set cache metadata"))?;
        let layout = &entry.layout;
        let handle =
            entry.sets[set as usize].allocate(&layout.device, &layout.sets[set as usize])?;
        cached.sets.push(CachedSet {
            handle,
            written: Vec::new(),
        });
        Ok((&mut cached.sets[index], true))
    }
    /// The push template of `layout` writing the uniform bindings set in
    /// `mask`, in ascending binding order, from consecutive
    /// `DescriptorBufferInfo`s. The layout must push its uniform set.
    pub(crate) fn push_template(
        &mut self,
        device: &Arc<Device>,
        layout: &Arc<DescriptorAllocator>,
        mask: UniformPushMask,
    ) -> Result<vk::DescriptorUpdateTemplate> {
        let entry = self.entry(device, layout)?;
        if let Some((last, template)) = entry.last_push
            && last == mask
        {
            return Ok(template);
        }
        let template = match entry.push_templates.get(&mask) {
            Some(&template) => template,
            None => {
                entry
                    .push_templates
                    .try_reserve(1)
                    .map_err(|_| Error::Unsupported("descriptor push template metadata"))?;
                let template = create_push_template(layout, mask)?;
                entry.push_templates.insert(mask, template);
                template
            }
        };
        entry.last_push = Some((mask, template));
        Ok(template)
    }
    fn entry(
        &mut self,
        device: &Arc<Device>,
        layout: &Arc<DescriptorAllocator>,
    ) -> Result<&mut EntrySets> {
        if self.entries.len() <= layout.id {
            self.entries
                .try_reserve(layout.id + 1 - self.entries.len())
                .map_err(|_| Error::Unsupported("descriptor set cache metadata"))?;
            self.entries.resize_with(layout.id + 1, || None);
        }
        Ok(self.entries[layout.id].get_or_insert_with(|| EntrySets {
            layout: layout.clone(),
            _device: device.clone(),
            sets: (0..layout.sets.len())
                .map(|_| SetPools::default())
                .collect(),
            command_pools: Vec::new(),
            push_templates: HashMap::new(),
            last_push: None,
            manual: Vec::new(),
            pending_manual: VecDeque::new(),
        }))
    }
    /// A set of `set` held by a resource array and used by the command buffer
    /// of `commands`: a freed set or a new one.
    pub(crate) fn manual_set(
        &mut self,
        device: &Arc<Device>,
        layout: &Arc<DescriptorAllocator>,
        set: u32,
        commands: &Commands,
    ) -> Result<ManualSetRef> {
        let entry = self.entry(device, layout)?;
        entry.free_completed_manual_sets()?;
        if entry.manual.len() <= set as usize {
            entry
                .manual
                .try_reserve(set as usize + 1 - entry.manual.len())
                .map_err(|_| Error::Unsupported("descriptor set cache metadata"))?;
            entry
                .manual
                .resize_with(set as usize + 1, ManualSets::default);
        }
        entry
            .pending_manual
            .try_reserve(1)
            .map_err(|_| Error::Unsupported("descriptor set cache metadata"))?;
        let command = commands.command_use();
        let manual = &mut entry.manual[set as usize];
        let index = match manual.free.pop_front() {
            Some(index) => {
                let free = &mut manual.entries[index];
                free.in_use = true;
                free.uses = 1;
                free.last = Arc::downgrade(command);
                index
            }
            None => {
                manual
                    .entries
                    .try_reserve(1)
                    .map_err(|_| Error::Unsupported("descriptor set cache metadata"))?;
                let handle = entry.sets[set as usize]
                    .allocate(&layout.device, &layout.sets[set as usize])?;
                manual.entries.push(ManualSet {
                    handle,
                    uses: 1,
                    last: Arc::downgrade(command),
                    in_use: true,
                });
                manual.entries.len() - 1
            }
        };
        entry.pending_manual.push_back(PendingManualUse {
            command: Arc::downgrade(command),
            set,
            index,
        });
        Ok(ManualSetRef {
            entry: layout.id,
            set,
            index,
            handle: entry.manual[set as usize].entries[index].handle,
        })
    }
    /// Records the use of `set` by the command buffer of `commands`.
    pub(crate) fn use_manual_set(&mut self, set: ManualSetRef, commands: &Commands) -> Result<()> {
        let entry = self.entries[set.entry].as_mut().unwrap();
        entry.free_completed_manual_sets()?;
        let command = commands.command_use();
        let manual = &mut entry.manual[set.set as usize].entries[set.index];
        if std::ptr::eq(manual.last.as_ptr(), Arc::as_ptr(command)) {
            return Ok(());
        }
        entry
            .pending_manual
            .try_reserve(1)
            .map_err(|_| Error::Unsupported("descriptor set cache metadata"))?;
        manual.uses += 1;
        manual.last = Arc::downgrade(command);
        entry.pending_manual.push_back(PendingManualUse {
            command: Arc::downgrade(command),
            set: set.set,
            index: set.index,
        });
        Ok(())
    }
    /// Returns `set` from its resource array; it is reused once no pending
    /// command buffer uses it.
    pub(crate) fn release_manual_set(&mut self, set: ManualSetRef) -> Result<()> {
        let entry = self.entries[set.entry].as_mut().unwrap();
        let manual = &mut entry.manual[set.set as usize];
        let released = &mut manual.entries[set.index];
        released.in_use = false;
        if released.uses == 0 {
            manual
                .free
                .try_reserve(1)
                .map_err(|_| Error::Unsupported("descriptor set cache metadata"))?;
            manual.free.push_back(set.index);
        }
        Ok(())
    }
}
impl EntrySets {
    /// Ends the uses of manual sets whose command buffers completed, freeing
    /// the sets no array holds.
    fn free_completed_manual_sets(&mut self) -> Result<()> {
        let mut completed: Option<*const CommandBufferUse> = None;
        while let Some(pending) = self.pending_manual.front() {
            let command = pending.command.as_ptr();
            if completed != Some(command) && !command_completed(&pending.command)? {
                break;
            }
            completed = Some(command);
            let PendingManualUse { set, index, .. } = self.pending_manual.pop_front().unwrap();
            let manual = &mut self.manual[set as usize];
            let entry = &mut manual.entries[index];
            entry.uses -= 1;
            if !entry.in_use && entry.uses == 0 {
                manual
                    .free
                    .try_reserve(1)
                    .map_err(|_| Error::Unsupported("descriptor set cache metadata"))?;
                manual.free.push_back(index);
            }
        }
        Ok(())
    }
}
/// Whether the command buffer of `command` completed: it was released, or
/// its submission's fence signaled.
fn command_completed(command: &Weak<CommandBufferUse>) -> Result<bool> {
    match command.upgrade() {
        None => Ok(true),
        Some(command) => match command.fence() {
            Some(fence) => fence.ready(),
            None => Ok(false),
        },
    }
}
impl Drop for EntrySets {
    fn drop(&mut self) {
        // Commands recorded with these sets may still be pending.
        let mut retired = self.layout.retired.lock().unwrap();
        for sets in &mut self.sets {
            retired.pools.append(&mut sets.pools);
        }
        retired
            .templates
            .extend(self.push_templates.drain().map(|(_, template)| template));
    }
}
impl SetPools {
    /// A new set from the current pool, replacing a pool that cannot fit it.
    fn allocate(&mut self, device: &ash::Device, layout: &SetLayout) -> Result<vk::DescriptorSet> {
        if let Some(handle) = self.try_allocate(device, layout)? {
            return Ok(handle);
        }
        self.try_allocate(device, layout)?
            .ok_or(Error::Vulkan(vk::Result::ERROR_OUT_OF_POOL_MEMORY))
    }
    /// `None` when the current pool ran out of memory; the next call uses a
    /// new pool.
    fn try_allocate(
        &mut self,
        device: &ash::Device,
        layout: &SetLayout,
    ) -> Result<Option<vk::DescriptorSet>> {
        let pool = self.pool(device, layout)?;
        let counts = layout.variable_count.map(|count| [count]);
        let mut variable_count = counts.as_ref().map(|counts| {
            vk::DescriptorSetVariableDescriptorCountAllocateInfo::default()
                .descriptor_counts(counts)
        });
        let layouts = [layout.layout];
        let mut allocate = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(pool)
            .set_layouts(&layouts);
        if let Some(variable_count) = &mut variable_count {
            allocate = allocate.push_next(variable_count);
        }
        // SAFETY: The pool and compatible layout belong to this owner, which
        // has exclusive access to the pool.
        let allocated = unsafe { device.allocate_descriptor_sets(&allocate) };
        let current = self.current.as_mut().unwrap();
        match allocated {
            Ok(sets) => {
                current.free_descriptors = current
                    .free_descriptors
                    .saturating_sub(u64::from(layout.consumed_descriptors));
                current.total_sets += 1;
                Ok(Some(sets[0]))
            }
            Err(vk::Result::ERROR_OUT_OF_POOL_MEMORY) => {
                self.current = None;
                Ok(None)
            }
            Err(error) => Err(error.into()),
        }
    }
    /// The current pool, or a new one when it cannot fit another set.
    fn pool(&mut self, device: &ash::Device, layout: &SetLayout) -> Result<vk::DescriptorPool> {
        let consumed = u64::from(layout.consumed_descriptors);
        if let Some(current) = &self.current
            && current.total_sets < MAX_SETS
            && current.free_descriptors >= consumed
        {
            return Ok(current.handle);
        }
        self.pools
            .try_reserve(1)
            .map_err(|_| Error::Unsupported("descriptor pool metadata"))?;
        let flags = if layout.update_after_bind {
            vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND
        } else {
            vk::DescriptorPoolCreateFlags::empty()
        };
        // SAFETY: The sizes describe this set's layout; the entry destroys
        // the pool after every set allocated from it is unused.
        let handle = unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .flags(flags)
                    .pool_sizes(&layout.pool_sizes)
                    .max_sets(MAX_SETS),
                None,
            )?
        };
        self.pools.push(handle);
        self.current = Some(PoolHolder {
            handle,
            free_descriptors: layout
                .pool_sizes
                .iter()
                .map(|size| u64::from(size.descriptor_count))
                .sum(),
            total_sets: 0,
        });
        Ok(handle)
    }
}
/// The first binding of each type contributes its count; later bindings of
/// that type contribute their count times `MAX_SETS`. Allocation retries
/// with a new pool if these sizes cannot fit the next set.
fn pool_sizes<'a>(
    bindings: impl Iterator<Item = &'a LayoutBinding>,
) -> Vec<vk::DescriptorPoolSize> {
    let mut sizes: Vec<vk::DescriptorPoolSize> = Vec::new();
    for binding in bindings {
        match sizes.iter_mut().find(|size| size.ty == binding.kind) {
            Some(size) => size.descriptor_count += binding.count * MAX_SETS,
            None => sizes.push(
                vk::DescriptorPoolSize::default()
                    .ty(binding.kind)
                    .descriptor_count(binding.count),
            ),
        }
    }
    sizes
}
fn create_push_template(
    layout: &DescriptorAllocator,
    mask: UniformPushMask,
) -> Result<vk::DescriptorUpdateTemplate> {
    // Each template entry writes one uniform-buffer binding, including
    // when consecutive bindings could be combined.
    let entries: Vec<_> = layout
        .key
        .set_bindings(UNIFORM_SET)
        .filter(|binding| mask.contains(binding.binding))
        .enumerate()
        .map(|(index, binding)| {
            vk::DescriptorUpdateTemplateEntry::default()
                .dst_binding(binding.binding)
                .descriptor_count(1)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .offset(index * size_of::<vk::DescriptorBufferInfo>())
                .stride(size_of::<vk::DescriptorBufferInfo>())
        })
        .collect();
    // SAFETY: Every masked binding is a declared uniform buffer of the push
    // set layout, which the entry owns together with the pipeline layout and
    // destroys after the templates retired to it.
    let template = unsafe {
        layout.device.create_descriptor_update_template(
            &vk::DescriptorUpdateTemplateCreateInfo::default()
                .descriptor_update_entries(&entries)
                .template_type(vk::DescriptorUpdateTemplateType::PUSH_DESCRIPTORS_KHR)
                .descriptor_set_layout(layout.set_layout(UNIFORM_SET))
                .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
                .pipeline_layout(layout.push_layout)
                .set(UNIFORM_SET),
            None,
        )?
    };
    Ok(template)
}
/// The buffer initialization segments of `set`:
/// a segment ends at a gap, a change of type or stages, or an array binding.
fn clear_segments(key: &DescriptorLayoutKey, set: u32) -> Vec<ClearSegment> {
    let mut segments: Vec<ClearSegment> = Vec::new();
    let mut previous: Option<&LayoutBinding> = None;
    for binding in key.set_bindings(set).filter(|binding| {
        binding.count != 0
            && matches!(
                binding.kind,
                vk::DescriptorType::UNIFORM_BUFFER | vk::DescriptorType::STORAGE_BUFFER
            )
    }) {
        let extends = previous.is_some_and(|previous| {
            previous.binding + 1 == binding.binding
                && previous.kind == binding.kind
                && previous.stages == binding.stages
                && previous.count == 1
                && binding.count == 1
        });
        match segments.last_mut() {
            Some(segment) if extends => segment.count += 1,
            _ => segments.push(ClearSegment {
                binding: binding.binding,
                count: binding.count,
                kind: binding.kind,
                array: binding.count > 1,
            }),
        }
        previous = Some(binding);
    }
    segments
}
impl Drop for DescriptorSet {
    fn drop(&mut self) {
        let mut leases = self.owner.leases.lock().unwrap();
        leases[self.set].free.push(self.handle);
    }
}
impl Retired {
    /// Destroys the pools and templates.
    ///
    /// # Safety
    /// They belong to `device`, and no unfinished command buffer uses them.
    unsafe fn destroy(&mut self, device: &ash::Device) {
        // SAFETY: Forwarded from this function's contract.
        unsafe {
            for pool in self.pools.drain(..) {
                device.destroy_descriptor_pool(pool, None);
            }
            for template in self.templates.drain(..) {
                device.destroy_descriptor_update_template(template, None);
            }
        }
    }
}
impl Drop for DescriptorAllocator {
    fn drop(&mut self) {
        let retired = self.retired.get_mut().unwrap();
        let leases = self.leases.get_mut().unwrap();
        // SAFETY: The device cache drops an entry once no lease or set cache
        // retains it and the command buffers using their sets completed:
        // before the native device, after every queue, or in
        // `DescriptorLayoutCache::release_unused`, whose caller ensures it.
        unsafe {
            retired.destroy(&self.device);
            for pool in leases.iter().flat_map(|leased| &leased.pools.pools) {
                self.device.destroy_descriptor_pool(*pool, None);
            }
            if self.push_layout != vk::PipelineLayout::null() {
                self.device.destroy_pipeline_layout(self.push_layout, None);
            }
            for set in &self.sets {
                self.device.destroy_descriptor_set_layout(set.layout, None);
            }
        }
    }
}

type SetCompatKey = (u32, u32, Vec<(u32, i32, u32, u32)>);

/// The ids of a device's distinct set layout definitions: two set layouts with one id are
/// identical, so pipeline layouts that share them are compatible at those sets.
#[derive(Default)]
struct SetLayoutIds {
    ids: HashMap<SetCompatKey, u32>,
    /// The last id given. No id is given twice: a recording can compare one with that of a
    /// layout whose definition is gone.
    last: u32,
}
impl SetLayoutIds {
    /// The id of the set layout of `flags`, `bindings` and the binding flags of its one binding.
    fn id(
        &mut self,
        flags: u32,
        binding_flags: u32,
        bindings: impl Iterator<Item = (u32, i32, u32, u32)>,
    ) -> u32 {
        *self
            .ids
            .entry((flags, binding_flags, bindings.collect()))
            .or_insert_with(|| {
                self.last += 1;
                self.last
            })
    }
}

/// A device's layout cache: an entry per layout key, created with its native layouts on first
/// use. Entries stay until `release_unused` finds them without another owner.
#[derive(Default)]
pub(crate) struct DescriptorLayoutCache {
    allocators: HashMap<DescriptorLayoutKey, Arc<DescriptorAllocator>>,
    /// The ids of released entries. With those of `allocators` they are the numbers below the
    /// count of both.
    free_ids: Vec<usize>,
    set_layouts: SetLayoutIds,
}
impl DescriptorLayoutCache {
    /// The entry of `key`.
    pub(crate) fn allocator(
        &mut self,
        device: &Device,
        key: DescriptorLayoutKey,
    ) -> Result<Arc<DescriptorAllocator>> {
        if let Some(allocator) = self.allocators.get(&key) {
            return Ok(allocator.clone());
        }
        let id = self
            .free_ids
            .last()
            .copied()
            .unwrap_or(self.allocators.len());
        let allocator = Arc::new(DescriptorAllocator::new(
            device,
            key.clone(),
            id,
            &mut self.set_layouts,
        )?);
        self.free_ids.pop();
        self.allocators.insert(key, allocator.clone());
        Ok(allocator)
    }
    /// Destroys the entries that nothing else owns, and the pools and templates that dropped set
    /// caches left with the others.
    ///
    /// # Safety
    /// No unfinished command buffer uses a set or template of a dropped set cache.
    pub(crate) unsafe fn release_unused(&mut self) {
        let free_ids = &mut self.free_ids;
        self.allocators.retain(|_, allocator| {
            // The cache's lock is held, so an entry without another owner cannot gain one.
            if Arc::strong_count(allocator) == 1 {
                free_ids.push(allocator.id);
                return false;
            }
            // SAFETY: Forwarded from this function's contract; the entry created them on its
            // device.
            unsafe {
                allocator.retired.lock().unwrap().destroy(&allocator.device);
            }
            true
        });
        let used: HashSet<u32> = self
            .allocators
            .values()
            .flat_map(|allocator| allocator.set_compat_ids.iter().copied())
            .collect();
        self.set_layouts.ids.retain(|_, id| used.contains(id));
    }
    /// Drops every entry, before the device.
    pub(crate) fn clear(&mut self) {
        self.allocators.clear();
    }
}

/// Whether `set` holds one sampled image, storage image, texel buffer or sampler array that a
/// persistent resource array's own set fills: its layout is the same in every program, visible to
/// every stage, and its elements are written in place while bound. A layout of `pool_heaps`
/// also has such sets below the texture set.
pub(crate) fn persistent_array_set<'a>(
    device: &Device,
    (set, pool_heaps): (u32, bool),
    mut bindings: impl Iterator<Item = &'a LayoutBinding>,
) -> bool {
    let (Some(binding), None) = (bindings.next(), bindings.next()) else {
        return false;
    };
    let array_set = if pool_heaps {
        !(TEXTURE_SET..=IMAGE_SET).contains(&set)
    } else {
        set >= EXTRA_SET_BASE
    };
    array_set
        && binding.binding == 0
        && binding.count > 1
        && device.supports_persistent_array(binding.kind)
}

/// A persistent resource array's own set, from a pool of its own. Each command buffer that binds
/// the set retains it; the last owner destroys the pool.
pub(crate) struct PersistentSet {
    device: Arc<Device>,
    pool: vk::DescriptorPool,
    pub(crate) handle: vk::DescriptorSet,
}
impl PersistentSet {
    /// A set of `layout`, a persistent array set of `count` descriptors of `kind`, which is the
    /// set's variable count where the layout's binding has one (`variable`).
    pub(crate) fn new(
        device: &Arc<Device>,
        (layout, variable): (vk::DescriptorSetLayout, bool),
        kind: vk::DescriptorType,
        count: u32,
    ) -> Result<Self> {
        // SAFETY: The pool takes one set of the layout's single binding; the set owns it.
        let pool = unsafe {
            device.raw.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND)
                    .pool_sizes(&[vk::DescriptorPoolSize {
                        ty: kind,
                        descriptor_count: count,
                    }])
                    .max_sets(1),
                None,
            )?
        };
        let counts = [count];
        let mut variable_count = vk::DescriptorSetVariableDescriptorCountAllocateInfo::default()
            .descriptor_counts(&counts);
        let mut allocate = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(pool)
            .set_layouts(std::slice::from_ref(&layout));
        if variable {
            allocate = allocate.push_next(&mut variable_count);
        }
        // SAFETY: `layout` is a live update-after-bind layout of one `kind` binding of `count`
        // descriptors, or of at least `count` where its count is variable, which the new pool
        // fits.
        let allocated = unsafe { device.raw.allocate_descriptor_sets(&allocate) };
        match allocated {
            Ok(sets) => Ok(Self {
                device: device.clone(),
                pool,
                handle: sets[0],
            }),
            Err(error) => {
                // SAFETY: No set of the pool was allocated.
                unsafe { device.raw.destroy_descriptor_pool(pool, None) };
                Err(error.into())
            }
        }
    }
}
impl Drop for PersistentSet {
    fn drop(&mut self) {
        // SAFETY: Every command buffer that bound the set retained it; the last owner runs
        // after they complete.
        unsafe { self.device.raw.destroy_descriptor_pool(self.pool, None) };
    }
}
