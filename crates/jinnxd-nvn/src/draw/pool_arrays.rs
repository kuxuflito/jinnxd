//! The pool heaps that programs index by texture handle: for each texture pool and shader
//! dimensions, a heap whose element at a texture's pool index is its view, and for each sampler
//! pool and comparison mode, a heap of its samplers. A draw binds the heaps and resolves no
//! texture. An element is written again when its slot is registered or released and when the
//! surface it shows changes its host image.
//!
//! An element the host cannot show reads as missing and keeps the reason. Where a stage's bound
//! texture handles, the bound texture pool or a refusal change, each stage counts its bound
//! handles that name a refused slot of the bound texture pool. A draw checks only a stage with
//! such a handle: once its arrays are current, against the texture arrays it binds, when the
//! handles, the arrays bound or any refusal changed since its last check, and stops at an
//! element a handle names that reads as missing for a reason. Handles a shader reads from
//! guest memory are not checked. A handle change tests one bit of `ColdSlots`; a handle naming a
//! slot whose surface is dormant wakes it.
use super::{
    DrawState,
    cold_slots::ColdSlots,
    programs,
    resources::{
        BIND_IMAGE, BIND_TEXTURE, ImageWrites, StorageWriteTargets, StoreReach, texel_binding_kind,
    },
};
use crate::release::family::STAGES;
use crate::{
    descriptor_tables::{DescriptorPool, SamplerVariant, TexelViewKey},
    images::{Access, AccessImageId, Reach, StorageView, other_access_size},
    pools::PoolSpan,
    texture,
    unsupported::unsupported,
};
use ash::vk;
use jinnxd_common::host_time::HostInstant;
use jinnxd_gpu::{
    HostDriverContext, HostDriverError, HostDriverUnsupported, TextureCacheError, ThreedError,
};
use jinnxd_shader::{PoolTextureHandle, TextureDescriptor, TextureShape, spirv::ShaderMetadata};
use jinnxd_vulkan::{
    compute::LinkedProgram,
    driver::{DriverBinding, HeapIndex},
};
use rustc_hash::{FxHashMap, FxHashSet};
use std::sync::Arc;
use std::time::Duration;

/// The pool slots the bound handles of a draw name for one array.
type NamedSlots = smallvec::SmallVec<[u32; 8]>;

/// The pool arrays.
#[derive(Default)]
pub(super) struct PoolArrays {
    arrays: Vec<PoolArray>,
    /// The elements of arrays a pool change removed, for the recorder to retire.
    pub(super) removed: Vec<DriverBinding>,
    /// The heaps of the removed arrays, for the recorder to release.
    pub(super) removed_heaps: Vec<HeapIndex>,
    /// The run of changed elements a refresh writes at once.
    run: Vec<DriverBinding>,
    /// The texel buffer slots a draw places, reused.
    placed_texels: Vec<u32>,
    /// The slots a bound handle takes the cold path for: refused or naming a dormant surface.
    pub(super) cold: ColdSlots,
    /// Whether a refusal or the bound texture pool changed since the stages' counts.
    recount: bool,
    /// The bound handles of each stage that name a refused slot of the bound texture pool.
    pub(super) named_refusals: [u32; STAGES],
    /// The stages whose bound handles are checked at their next draw, by `NVNshaderStage`.
    pub(super) unchecked_handles: [bool; STAGES],
    /// The texture heaps a stage binds at the draw being checked, and those its handles were
    /// last checked against.
    bound_heaps: Vec<HeapIndex>,
    checked_heaps: [Vec<HeapIndex>; STAGES],
    /// Whether stores that an access image's copy can undo were logged (`log_undone_stores`).
    undone_stores_logged: bool,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Source {
    Textures {
        pool: u32,
        shape: TextureShape,
    },
    StorageImages {
        pool: u32,
        shape: TextureShape,
        format: rspirv::spirv::ImageFormat,
    },
    UniformTexelBuffers {
        pool: u32,
    },
    StorageTexelBuffers {
        pool: u32,
        format: rspirv::spirv::ImageFormat,
    },
    /// A sampler pool's samplers in the comparison mode the binding takes, if it sets one.
    Samplers {
        pool: u32,
        comparison: Option<bool>,
    },
}
impl Source {
    fn pool(self) -> DescriptorPool {
        match self {
            Self::Textures { pool, .. }
            | Self::StorageImages { pool, .. }
            | Self::UniformTexelBuffers { pool }
            | Self::StorageTexelBuffers { pool, .. } => DescriptorPool::Textures(pool),
            Self::Samplers { pool, .. } => DescriptorPool::Samplers(pool),
        }
    }
}
/// The stage, program and binding an array was materialized for, and the count of the stage's
/// texture input changes then.
#[derive(Clone, Copy, PartialEq, Eq)]
struct MaterializedStamp {
    stage: usize,
    program_address: usize,
    binding: u32,
    texture_changes: u64,
}
/// The stamps whose draws an array's elements are kept current for.
const KEPT_STAMPS: usize = 16;
/// The time without a dynamic-handle draw after which an eager image array returns to lazy
/// materialization so idle surfaces can be evicted. An eager array pins the surfaces of its
/// registered textures while the game draws with it, on every device, so this time does not
/// raise the largest pinned set: it only carries the pin across a gap in such draws. It outlasts
/// a loading screen, whose presents draw with no such array for seconds and at any rate; the
/// first frame after it reads the whole array again, and surfaces evicted in between would all
/// be created in that frame.
const EAGER_IDLE: Duration = Duration::from_secs(60);
/// What an array did for the draws of one stamp.
struct KeptStamp {
    stamp: MaterializedStamp,
    /// The program the stamp names by address, kept so that no other program takes the address
    /// while the entry lives.
    program: Arc<LinkedProgram>,
    /// The frame in which the elements the stamp's handles name were materialized and their
    /// surfaces touched.
    materialized: Option<u64>,
    /// The alias refresh at which the surfaces the stamp's handles name were sampled.
    sampled: Option<u64>,
}
/// The stamps draws alternate between. Element changes forget them all; the stamp itself
/// changes with the stage's texture handles.
#[derive(Default)]
struct KeptStamps {
    entries: [Option<KeptStamp>; KEPT_STAMPS],
    /// The entry materialized last, skipped when choosing an eviction slot in the ring.
    latest: Option<usize>,
    /// The entry a new stamp takes.
    next: usize,
}
impl KeptStamps {
    fn find(&self, stamp: MaterializedStamp) -> Option<usize> {
        if let Some(latest) = self.latest
            && self.entries[latest]
                .as_ref()
                .is_some_and(|entry| entry.stamp == stamp)
        {
            return Some(latest);
        }
        self.entries
            .iter()
            .position(|entry| entry.as_ref().is_some_and(|entry| entry.stamp == stamp))
    }
    /// Whether entry `index` was materialized and its surfaces touched in `frame`.
    fn is_materialized(&self, index: Option<usize>, frame: u64) -> bool {
        index.is_some_and(|index| {
            self.entries[index]
                .as_ref()
                .is_some_and(|entry| entry.materialized == Some(frame))
        })
    }
    /// Whether entry `index` had its surfaces sampled at alias refresh `refresh`.
    fn is_sampled(&self, index: Option<usize>, refresh: u64) -> bool {
        index.is_some_and(|index| {
            self.entries[index]
                .as_ref()
                .is_some_and(|entry| entry.sampled == Some(refresh))
        })
    }
    /// The entry of `stamp` of `program`: reuses the unique slot for
    /// `(stage, program_address, binding)` when `texture_changes` advanced so older stamps do not
    /// evict other programs or clone the program `Arc`.
    fn entry(&mut self, stamp: MaterializedStamp, program: &Arc<LinkedProgram>) -> usize {
        let same_key = |entry: &KeptStamp| {
            entry.stamp.stage == stamp.stage
                && entry.stamp.program_address == stamp.program_address
                && entry.stamp.binding == stamp.binding
        };
        let found = self
            .latest
            .filter(|&latest| self.entries[latest].as_ref().is_some_and(same_key))
            .or_else(|| {
                self.entries
                    .iter()
                    .position(|entry| entry.as_ref().is_some_and(same_key))
            });
        if let Some(index) = found {
            let entry = self.entries[index].as_mut().expect("matched entry");
            if entry.stamp.texture_changes != stamp.texture_changes {
                entry.stamp = stamp;
                entry.materialized = None;
                entry.sampled = None;
            }
            return index;
        }
        if self.latest == Some(self.next) {
            self.next = (self.next + 1) % KEPT_STAMPS;
        }
        let index = self.next;
        self.next = (self.next + 1) % KEPT_STAMPS;
        let program = match self.entries[index].take() {
            Some(entry) if Arc::ptr_eq(&entry.program, program) => entry.program,
            _ => Arc::clone(program),
        };
        self.entries[index] = Some(KeptStamp {
            stamp,
            program,
            materialized: None,
            sampled: None,
        });
        index
    }
    fn mark_materialized(
        &mut self,
        hit: Option<usize>,
        stamp: MaterializedStamp,
        program: &Arc<LinkedProgram>,
        frame: u64,
    ) -> usize {
        let index = hit.unwrap_or_else(|| self.entry(stamp, program));
        if let Some(entry) = &mut self.entries[index] {
            entry.materialized = Some(frame);
        }
        self.latest = Some(index);
        index
    }
    fn mark_sampled(
        &mut self,
        hit: Option<usize>,
        stamp: MaterializedStamp,
        program: &Arc<LinkedProgram>,
        refresh: u64,
    ) {
        let index = hit.unwrap_or_else(|| self.entry(stamp, program));
        if let Some(entry) = &mut self.entries[index] {
            entry.sampled = Some(refresh);
        }
    }
    /// The elements or the surfaces they show changed: no stamp stands. The entries keep their
    /// programs until new stamps take them.
    fn forget(&mut self) {
        for entry in self.entries.iter_mut().flatten() {
            entry.materialized = None;
            entry.sampled = None;
        }
        self.latest = None;
    }
}
/// Why an element is written: a handle of the draw names it, or it is one of the elements an
/// array keeps current.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ElementUse {
    Named,
    Listed,
}
struct PoolArray {
    source: Source,
    /// The elements the array's set declares in every layout that binds it; a program whose
    /// layout declares another count takes an array of its own. Where the device's limits size
    /// a program's heaps by how many it declares, each distinct count among the programs that
    /// read one pool keeps its own copy of the pool's elements: its own heap, written,
    /// materialized and versioned apart. Where the limits allow every heap a handle's full
    /// index range, every program declares the same count and a pool has one array of a kind.
    declared: u32,
    /// Whether the heap's layout uses `VK_EXT_descriptor_buffer` rather than descriptor sets.
    descriptor_buffer: bool,
    /// Whether the array holds two elements per pool slot, the slot's own sampler and then its
    /// forced variant (`jinnxd_shader::blocks::PoolHeaps::forced_anisotropy`): a sampler array
    /// while a Texture filtering level is forced.
    paired: bool,
    heap: HeapIndex,
    /// Whether every registered slot in this pool stays materialized: a sampler array, or an
    /// array that a shader indexes by handles the CPU cannot resolve ahead of the draw.
    eager: bool,
    /// Whether a draw required dynamic-handle materialization since the last present.
    eager_draw: bool,
    /// The most recent present that followed such a draw.
    last_eager_present: Option<HostInstant>,
    /// What each element shows, by pool index.
    elements: Box<[Element]>,
    /// The pool indices whose elements are written at the array's next use.
    changed: Vec<u32>,
    // Number of readable elements for each surface. Several slots may hold the same view.
    surfaces: FxHashMap<u32, usize>,
    /// Number of storage-image slots referencing each `(surface, [mip_base, mip_count, layer_base, layer_count])`.
    storage_regions: FxHashMap<(u32, [u32; 4]), usize>,
    /// The slots whose element shows a buffer texture (`texture::TARGET_BUFFER`) or reads as
    /// missing for a reason, which a change of the pool address map resolves again.
    texel_slots: FxHashSet<u32>,
    /// The slots whose element shows an access image.
    access_slots: FxHashSet<u32>,
    /// Whether registered images of another texel size than the accesses were logged.
    unnamed_logged: bool,
    /// The pool generation the texel slots' spans were resolved under.
    pools_generation: u64,
    sampled_refresh: Option<u64>,
    /// The draw stamps for which the referenced slots were materialized and touched, and their
    /// surfaces' pending alias copies and deferred virtual loads flushed.
    stamps: KeptStamps,
}
impl PoolArray {
    /// The elements each pool slot takes.
    fn elements_per_slot(&self) -> u32 {
        if self.paired { 2 } else { 1 }
    }
    /// The pool slot whose sampler element `index` shows, and the variant it shows.
    fn sampler_slot(&self, index: u32) -> (u32, SamplerVariant) {
        if self.paired && index % 2 == 1 {
            (index / 2, SamplerVariant::Forced)
        } else {
            (index / self.elements_per_slot(), SamplerVariant::Own)
        }
    }
    /// Logs, once, that a slot of `changed` holds an image of another texel size than the accesses
    /// of the shaders that compute their handles into the array.
    fn log_unnamed(&mut self, changed: &[u32]) {
        if !self.eager || self.unnamed_logged {
            return;
        }
        let unnamed = |&&slot: &&u32| {
            let element = &self.elements[slot as usize];
            !element.materialized && element.refused.is_some()
        };
        if let Some(slot) = changed.iter().find(unnamed) {
            log::warn!(
                target: "Nvn",
                "a shader computes its handles into {:?}: an image of another texel size than its \
                 accesses, such as the one at index {slot}, reads as missing if the shader accesses it",
                self.source
            );
            self.unnamed_logged = true;
        }
    }
    /// Whether the array serves a binding of `source` whose set declares `declared` elements
    /// with the same descriptor-buffer mode.
    fn serves(&self, source: Source, declared: u32, descriptor_buffer: bool) -> bool {
        self.source == source
            && self.declared == declared
            && self.descriptor_buffer == descriptor_buffer
    }
}
/// A texel buffer element: its pool span and host format, and the view the heap shows.
#[derive(Clone, Copy)]
struct TexelBufferSlot {
    span: PoolSpan,
    format: vk::Format,
    view: Option<TexelViewKey>,
}
/// What an element shows, whether a texture is registered at its index, and why a registered
/// one reads as missing.
struct Element {
    materialized: bool,
    surface: Option<u32>,
    subresources: Option<vk::ImageSubresourceRange>,
    /// The access image a storage image element shows in place of the surface.
    access: Option<AccessImageId>,
    texel: Option<TexelBufferSlot>,
    binding: DriverBinding,
    refused: Option<HostDriverError>,
}
impl Element {
    fn readable_surface(&self) -> Option<u32> {
        if matches!(self.binding, DriverBinding::Image { .. }) {
            self.surface
        } else {
            None
        }
    }
    /// The key of the region a store to the element writes, for `PoolArray::storage_regions`:
    /// none for an access image, which is copied into its surface.
    fn stored_region(&self) -> Option<(u32, [u32; 4])> {
        if self.access.is_some() {
            return None;
        }
        Some(region_key(self.readable_surface()?, self.subresources?))
    }
}
impl Default for Element {
    fn default() -> Self {
        Self {
            materialized: false,
            surface: None,
            subresources: None,
            access: None,
            texel: None,
            binding: DriverBinding::Missing,
            refused: None,
        }
    }
}
fn region_key(surface: u32, range: vk::ImageSubresourceRange) -> (u32, [u32; 4]) {
    (
        surface,
        [
            range.base_mip_level,
            range.level_count,
            range.base_array_layer,
            range.layer_count,
        ],
    )
}

impl PoolArray {
    /// Shows `element` at pool index `index`, keeping the counts of the surfaces, storage regions
    /// and texel slots the elements show, and returns the element shown before.
    fn show(&mut self, index: u32, element: Element) -> Element {
        let current = element.readable_surface();
        let current_region = element.stored_region();
        let texel_source = matches!(
            self.source,
            Source::UniformTexelBuffers { .. } | Source::StorageTexelBuffers { .. }
        );
        let texel = element.texel.is_some() || (texel_source && element.refused.is_some());
        let previous = std::mem::replace(&mut self.elements[index as usize], element);
        let previous_surface = previous.readable_surface();
        let previous_region = previous.stored_region();
        if current != previous_surface {
            if let Some(surface) = previous_surface {
                release_count(&mut self.surfaces, surface);
            }
            if let Some(surface) = current {
                *self.surfaces.entry(surface).or_default() += 1;
            }
            self.sampled_refresh = None;
        }
        if current_region != previous_region {
            if let Some(key) = previous_region {
                release_count(&mut self.storage_regions, key);
            }
            if let Some(key) = current_region {
                *self.storage_regions.entry(key).or_default() += 1;
            }
        }
        if texel {
            self.texel_slots.insert(index);
        } else {
            self.texel_slots.remove(&index);
        }
        if self.elements[index as usize].access.is_some() {
            self.access_slots.insert(index);
        } else {
            self.access_slots.remove(&index);
        }
        previous
    }
}

/// Counts one fewer element showing `key`, dropping it at none.
fn release_count<K: std::hash::Hash + Eq>(counts: &mut FxHashMap<K, usize>, key: K) {
    let count = counts.get_mut(&key).expect("a shown element is counted");
    *count -= 1;
    if *count == 0 {
        counts.remove(&key);
    }
}

impl PoolArrays {
    /// Whether an array lists `subresources` of `surface` for stores and a shader, perhaps of
    /// another command, computed its handles into the array since the last present. The store
    /// asked about may still be one a handle names, so a certain conflict can end as a warning.
    pub(super) fn lists_store(
        &self,
        surface: u32,
        subresources: vk::ImageSubresourceRange,
    ) -> bool {
        let region = region_key(surface, subresources);
        self.arrays
            .iter()
            .any(|array| array.eager_draw && array.storage_regions.contains_key(&region))
    }
    /// Logs, once, that a command whose shader computes its handles can store to one image in
    /// the two ways `conflict` names, where the copy of an access image can undo the other stores.
    pub(super) fn log_undone_stores(&mut self, conflict: impl FnOnce() -> String) {
        if !std::mem::replace(&mut self.undone_stores_logged, true) {
            log::warn!(
                target: "Nvn",
                "a shader that computes its handles can lose {}",
                conflict()
            );
        }
    }
    /// Records a registration or a pool's release, before the tables apply it.
    pub(super) fn changed(&mut self, (pool, slot): (DescriptorPool, Option<u32>)) {
        match slot {
            Some(slot) => self.slot_changed(pool, slot),
            None => self.remove(pool),
        }
    }
    /// Refreshes the heap elements for a changed texture slot.
    pub(super) fn texture_changed(&mut self, pool: u32, slot: u32) {
        self.slot_changed(DescriptorPool::Textures(pool), slot);
    }
    /// Demotes non-sampler arrays that have not served a dynamic-handle draw for [`EAGER_IDLE`]
    /// before the present at `now` back to lazy materialization so idle surfaces can be evicted.
    /// Returns `true` when any array left eager mode.
    pub(super) fn demote_idle_eager(&mut self, now: HostInstant) -> bool {
        let mut demoted = false;
        for array in &mut self.arrays {
            if matches!(array.source, Source::Samplers { .. }) || !array.eager {
                continue;
            }
            if std::mem::take(&mut array.eager_draw) {
                array.last_eager_present = Some(now);
            } else if array
                .last_eager_present
                .is_none_or(|last| now.duration_since(last) >= EAGER_IDLE)
            {
                array.eager = false;
                demoted = true;
            }
        }
        demoted
    }
    /// Whether any active eager bindless descriptor array currently pins a view of `surface`.
    pub(super) fn holds_surface(&self, surface: u32) -> bool {
        self.arrays
            .iter()
            .any(|array| array.eager && array.surfaces.contains_key(&surface))
    }
    /// Drops materialized descriptor heap entries for evicted `(pool, slot)` pairs so their views
    /// and underlying host images can be freed.
    pub(super) fn dematerialize_slots(
        &mut self,
        slots: &[(u32, u32)],
        recorder: &mut jinnxd_vulkan::driver::DriverRecorder,
    ) {
        for array in &mut self.arrays {
            let (Source::Textures { pool, .. } | Source::StorageImages { pool, .. }) = array.source
            else {
                continue;
            };
            for &(slot_pool, slot) in slots {
                if slot_pool != pool || (slot as usize) >= array.elements.len() {
                    continue;
                }
                if !array.elements[slot as usize].materialized {
                    continue;
                }
                let previous = array.show(slot, Element::default());
                if previous.refused.is_some() && matches!(array.source, Source::Textures { .. }) {
                    self.cold.remove_refusal(pool, slot);
                    self.recount = true;
                }
                recorder.retire([previous.binding]);
                recorder.write_heap(array.heap, slot, &[DriverBinding::Missing]);
                array.stamps.forget();
            }
        }
    }
    pub(super) fn invalidate_materialized(&mut self) {
        for array in &mut self.arrays {
            array.stamps.forget();
        }
    }
    fn slot_changed(&mut self, pool: DescriptorPool, slot: u32) {
        for array in &mut self.arrays {
            if array.source.pool() != pool {
                continue;
            }
            let per_slot = array.elements_per_slot();
            let first = slot * per_slot;
            if (first as usize) < array.elements.len() {
                array.stamps.forget();
                for index in first..first + per_slot {
                    if array.eager || array.elements[index as usize].materialized {
                        array.changed.push(index);
                    }
                }
            }
        }
    }

    /// Removes the arrays of `pool`, keeping their elements for the recorder to retire.
    fn remove(&mut self, pool: DescriptorPool) {
        let removed = &mut self.removed;
        let removed_heaps = &mut self.removed_heaps;
        self.arrays.retain_mut(|array| {
            let keep = array.source.pool() != pool;
            if !keep {
                removed.extend(array.elements.iter().map(|element| element.binding));
                removed_heaps.push(array.heap);
            }
            keep
        });
        if let DescriptorPool::Textures(id) = pool {
            self.recount |= self.cold.remove_pool(id);
        }
    }
    /// Whether `handle`, bound with texture pool `pool`, names a refused slot.
    fn names_refusal(&self, pool: Option<u32>, handle: u32, mask: u32) -> bool {
        handle != 0 && pool.is_some_and(|pool| self.cold.is_refused(pool, handle & mask))
    }
    /// A bound handle of NVN stage `stage` changed from `previous` to `handle`, with texture pool
    /// `pool` bound: the stage's count and its next check follow, unless a pending recount
    /// replaces the counts. Returns the slot `handle` names when it is cold but not refused,
    /// for the caller to wake its surface.
    pub(super) fn handle_changed(
        &mut self,
        stage: usize,
        pool: Option<u32>,
        [previous, handle]: [u32; 2],
        mask: u32,
    ) -> Option<(u32, u32)> {
        self.unchecked_handles[stage] = true;
        let pool = pool?;
        let cold = |handle: u32| handle != 0 && self.cold.is_cold(pool, handle & mask);
        let refused = |handle: u32| cold(handle) && self.cold.is_refused(pool, handle & mask);
        let (removed, added) = (refused(previous), refused(handle));
        if !self.recount {
            self.named_refusals[stage] =
                self.named_refusals[stage] + u32::from(added) - u32::from(removed);
        }
        (cold(handle) && !added).then_some((pool, handle & mask))
    }
    /// Marks the stages' counts for a recount, after the bound texture pool changed.
    pub(super) fn texture_pool_changed(&mut self) {
        self.recount |= self.cold.any_refused();
    }
}

impl DrawState {
    /// The heap that pool-indexed `descriptor` of `program` binds, with its elements current.
    /// An unbound pool has no heap.
    pub(super) fn pool_heap(
        &mut self,
        stage_slots: &mut super::resources::StageSlots<'_>,
        descriptor: &TextureDescriptor,
        comparison: Option<bool>,
        program: &Arc<LinkedProgram>,
        metadata: &ShaderMetadata,
        context: &mut HostDriverContext<'_>,
    ) -> Result<Option<HeapIndex>, HostDriverError> {
        let source = match descriptor.shape {
            Some(shape) => match self.queue.texture_pool {
                Some(pool) => Source::Textures { pool, shape },
                None => return Ok(None),
            },
            None => match self.queue.sampler_pool {
                Some(pool) => Source::Samplers { pool, comparison },
                None => return Ok(None),
            },
        };
        self.apply_restored_slots();
        let refresh = match source {
            Source::Textures { .. } => self.images.sampled_alias_refresh(),
            _ => None,
        };
        let stage = stage_slots.stage;
        let stamp = MaterializedStamp {
            stage,
            program_address: Arc::as_ptr(program) as usize,
            binding: descriptor.binding.binding,
            texture_changes: self.blocks.stages[stage].texture_changes,
        };
        let frame = self.images.current_frame();
        let descriptor_buffer = program.uses_descriptor_buffer();
        let found = self
            .pool_arrays
            .arrays
            .iter()
            .position(|array| array.serves(source, descriptor.array_length, descriptor_buffer));
        let mut stamp_hit = None;
        if let Some(index) = found {
            let array = &self.pool_arrays.arrays[index];
            let materialized = if matches!(source, Source::Samplers { .. }) {
                true
            } else {
                stamp_hit = array.stamps.find(stamp);
                array.stamps.is_materialized(stamp_hit, frame)
            };
            if array.changed.is_empty()
                && materialized
                && (refresh.is_none()
                    || array.sampled_refresh == refresh
                    || refresh.is_some_and(|r| array.stamps.is_sampled(stamp_hit, r)))
            {
                return Ok(Some(array.heap));
            }
        }
        let mut arrays = std::mem::take(&mut self.pool_arrays.arrays);
        let result = (|| {
            let index = match found {
                Some(index) => {
                    self.refresh(&mut arrays[index], context)?;
                    index
                }
                None => {
                    arrays.push(self.create(
                        source,
                        (descriptor.binding.set, descriptor.array_length),
                        program,
                        context,
                    )?);
                    arrays.len() - 1
                }
            };
            let array = &mut arrays[index];
            if let Source::Textures { pool, .. } = array.source {
                let sources = pool_reads(metadata, descriptor);
                let mut hit = stamp_hit;
                let mut materialized_named = None;
                if !array.stamps.is_materialized(hit, frame) {
                    materialized_named = Some(self.materialize_for_draw(
                        array,
                        pool,
                        stage_slots,
                        sources,
                        context,
                    )?);
                    hit = Some(array.stamps.mark_materialized(hit, stamp, program, frame));
                }
                if let Some(refresh) = self.images.sampled_alias_refresh()
                    && array.sampled_refresh != Some(refresh)
                    && !array.stamps.is_sampled(hit, refresh)
                {
                    if let Some(named) = materialized_named {
                        self.sample_named_pool_textures(
                            array,
                            named.as_deref(),
                            (hit, stamp, program),
                            refresh,
                        )?;
                    } else {
                        self.sample_pool_textures(
                            array,
                            stage_slots,
                            sources,
                            (hit, stamp, program),
                            refresh,
                        )?;
                    }
                }
            }
            Ok(Some(array.heap))
        })();
        self.pool_arrays.arrays = arrays;
        result
    }

    /// The heap that pool-indexed storage image `descriptor` of `program` binds, with its
    /// elements current, alias reads synced, and writes prepared for the elements the stage's
    /// bound handles name, or for every element where the shader computes its handles. An
    /// unbound pool has no heap.
    pub(super) fn pool_image_heap(
        &mut self,
        stage_slots: &mut super::resources::StageSlots<'_>,
        descriptor: &TextureDescriptor,
        program: &LinkedProgram,
        metadata: &ShaderMetadata,
        image_writes: &mut ImageWrites,
        context: &mut HostDriverContext<'_>,
    ) -> Result<Option<HeapIndex>, HostDriverError> {
        let (Some(pool), Some(shape)) = (self.queue.texture_pool, descriptor.shape) else {
            return Ok(None);
        };
        let source = Source::StorageImages {
            pool,
            shape,
            format: descriptor.format,
        };
        let mut arrays = std::mem::take(&mut self.pool_arrays.arrays);
        let result = (|| {
            let index = self.heap_array_index(
                &mut arrays,
                source,
                (descriptor.binding.set, descriptor.array_length),
                program,
                context,
            )?;
            let array = &mut arrays[index];
            let named = self.named_elements(
                array,
                (pool, stage_slots),
                pool_reads(metadata, descriptor),
                BIND_IMAGE,
                context,
            )?;
            self.prepare_pool_images(array, named.as_deref(), descriptor, image_writes)?;
            Ok(Some(array.heap))
        })();
        self.pool_arrays.arrays = arrays;
        result
    }

    /// Wakes the surfaces of the storage image elements `named` of `array`, or of every element,
    /// syncs their aliases for a shader that loads them, and prepares their writes for one that
    /// stores to them.
    fn prepare_pool_images(
        &mut self,
        array: &mut PoolArray,
        named: Option<&[u32]>,
        descriptor: &TextureDescriptor,
        image_writes: &mut ImageWrites,
    ) -> Result<(), HostDriverError> {
        let usage = descriptor.usage;
        let loaded = usage.image_load || usage.image_atomic;
        let stored = usage.image_store || usage.image_atomic;
        let refresh = self.images.sampled_alias_refresh();
        let Some(named) = named else {
            let recorder = self.recorder.as_mut().expect("an active executor");
            for &surface in array.surfaces.keys() {
                self.images.wake_named(surface, &mut self.pools, recorder)?;
            }
            if loaded
                && let Some(refresh) = refresh
                && array.sampled_refresh != Some(refresh)
            {
                self.sample_dynamic_heap(array, BIND_IMAGE, refresh)?;
            }
            if !loaded && refresh.is_some() {
                self.read_access_aliases(array)?;
            }
            if stored {
                for &(surface, region) in array.storage_regions.keys() {
                    self.prepare_storage_image_write(
                        surface,
                        color_subresources(region),
                        image_writes,
                    )?;
                }
            }
            for &slot in &array.access_slots {
                let element = &array.elements[slot as usize];
                if let (Some(access), Some(surface), Some(subresources)) =
                    (element.access, element.surface, element.subresources)
                {
                    let store = stored.then_some(StoreReach::Listed);
                    self.use_access_image(access, (surface, subresources), store, image_writes)?;
                }
            }
            return Ok(());
        };
        for &slot in named {
            let element = &array.elements[slot as usize];
            let Some(surface) = element.readable_surface() else {
                continue;
            };
            let recorder = self.recorder.as_mut().expect("an active executor");
            self.images.wake_named(surface, &mut self.pools, recorder)?;
            self.images.touch(surface);
            // An access image takes the surface's latest texels, and its stores bring them back.
            if (loaded || element.access.is_some()) && refresh.is_some() {
                self.images
                    .read_image_alias(surface, BIND_IMAGE, &mut self.pools, recorder)?;
            }
            if let (Some(access), Some(subresources)) = (element.access, element.subresources) {
                let store = stored.then_some(StoreReach::Named);
                self.use_access_image(access, (surface, subresources), store, image_writes)?;
            } else if stored && let Some(subresources) = element.subresources {
                self.prepare_storage_image_write(surface, subresources, image_writes)?;
            }
        }
        Ok(())
    }
    /// Copies other images' pending writes into the surfaces whose access images `array` shows.
    fn read_access_aliases(&mut self, array: &PoolArray) -> Result<(), HostDriverError> {
        let recorder = self.recorder.as_mut().expect("an active executor");
        for &slot in &array.access_slots {
            if let Some(surface) = array.elements[slot as usize].surface {
                self.images
                    .read_image_alias(surface, BIND_IMAGE, &mut self.pools, recorder)?;
            }
        }
        Ok(())
    }

    /// The heap that pool-indexed uniform or storage texel-buffer `descriptor` of `program` binds,
    /// with its elements current and the pool storage of the elements the stage's bound handles
    /// name placed, or of every element where the shader computes its handles. An unbound pool
    /// has no heap.
    #[expect(
        clippy::too_many_arguments,
        reason = "a texel heap places its elements with the stage's handles and write targets"
    )]
    pub(super) fn pool_texel_buffer_heap(
        &mut self,
        stage_slots: &mut super::resources::StageSlots<'_>,
        descriptor: &TextureDescriptor,
        storage: bool,
        program: &LinkedProgram,
        metadata: &ShaderMetadata,
        writes: Option<&mut StorageWriteTargets<'_>>,
        context: &mut HostDriverContext<'_>,
    ) -> Result<Option<HeapIndex>, HostDriverError> {
        let Some(pool) = self.queue.texture_pool else {
            return Ok(None);
        };
        let storage_format = storage.then_some(descriptor.format);
        let source = match storage_format {
            Some(format) => Source::StorageTexelBuffers { pool, format },
            None => Source::UniformTexelBuffers { pool },
        };
        let (entry, usage) = texel_binding_kind(storage_format);
        let access = if writes.is_some() {
            Access::Written
        } else {
            Access::Read
        };
        let mut arrays = std::mem::take(&mut self.pool_arrays.arrays);
        let result = (|| {
            let index = self.heap_array_index(
                &mut arrays,
                source,
                (descriptor.binding.set, descriptor.array_length),
                program,
                context,
            )?;
            let array = &mut arrays[index];
            let generation = self.pools.generation();
            if generation != array.pools_generation {
                self.resolve_texel_spans(array, pool, storage_format, context)?;
                array.pools_generation = generation;
            }
            let named = self.named_elements(
                array,
                (pool, stage_slots),
                pool_reads(metadata, descriptor),
                entry,
                context,
            )?;
            let mut placed = std::mem::take(&mut self.pool_arrays.placed_texels);
            placed.clear();
            match &named {
                Some(named) => placed.extend(
                    named
                        .iter()
                        .copied()
                        .filter(|&slot| array.elements[slot as usize].texel.is_some()),
                ),
                None => placed.extend(array.texel_slots.iter().copied()),
            }
            let mut writes = writes;
            let result = placed.iter().try_for_each(|&slot| {
                match self.place_pool_texel(
                    array,
                    slot,
                    (access, entry, usage),
                    writes.as_deref_mut(),
                    context,
                ) {
                    // An element no bound handle names reads as missing, keeping the reason.
                    Err(error) if named.is_none() && unrepresentable(&error) => {
                        self.refuse_texel(array, slot, error);
                        Ok(())
                    }
                    placed => placed,
                }
            });
            self.pool_arrays.placed_texels = placed;
            result.map(|()| Some(array.heap))
        })();
        self.pool_arrays.arrays = arrays;
        result
    }

    /// Writes again the texel buffer elements of `array` whose span or format the pool address
    /// map resolves differently than the element shows, or that read as missing for a reason.
    fn resolve_texel_spans(
        &mut self,
        array: &mut PoolArray,
        pool: u32,
        storage_format: Option<rspirv::spirv::ImageFormat>,
        context: &mut HostDriverContext<'_>,
    ) -> Result<(), HostDriverError> {
        let (entry, _) = texel_binding_kind(storage_format);
        for &slot in &array.texel_slots {
            let shown = array.elements[slot as usize]
                .texel
                .map(|texel| (texel.span, texel.format));
            let resolved = match self.descriptors.texture(pool, slot) {
                Some(registration) => {
                    match self.resolve_texel_buffer_span(&registration, storage_format, entry) {
                        Ok(resolved) => resolved,
                        // The element, made again, keeps the reason.
                        Err(error) if unrepresentable(&error) => None,
                        Err(error) => return Err(error),
                    }
                }
                None => None,
            };
            if resolved != shown {
                array.changed.push(slot);
            }
        }
        self.refresh(array, context)
    }

    /// Places texel buffer element `slot` of `array` with `access`, and writes its view into the
    /// heap where the view it shows does not match the placed range.
    fn place_pool_texel(
        &mut self,
        array: &mut PoolArray,
        slot: u32,
        (access, entry, usage): (Access, &'static str, vk::BufferUsageFlags),
        writes: Option<&mut StorageWriteTargets<'_>>,
        context: &mut HostDriverContext<'_>,
    ) -> Result<(), HostDriverError> {
        let Some(texel) = array.elements[slot as usize].texel else {
            return Ok(());
        };
        let range = self.access_texel_buffer(texel.span, access, entry, writes, context)?;
        let key = TexelViewKey {
            buffer_releases: self.recorder().buffer_releases(range.buffer),
            format: texel.format,
            range,
        };
        if texel.view == Some(key) {
            return Ok(());
        }
        let view = self
            .recorder()
            .create_buffer_view(range, texel.format, usage)?;
        let binding = DriverBinding::TexelBuffer(view);
        let recorder = self.recorder();
        recorder.write_heap(array.heap, slot, &[binding]);
        let element = &mut array.elements[slot as usize];
        let previous = std::mem::replace(&mut element.binding, binding);
        if let Some(texel) = &mut element.texel {
            texel.view = Some(key);
        }
        if !matches!(previous, DriverBinding::Missing) {
            recorder.retire([previous]);
        }
        Ok(())
    }

    /// The array of `source` for set `set` of `program`, which declares `declared` elements,
    /// created for that set when there is none; a pool's length is fixed, so one array serves
    /// every program that reads the pool and declares that length.
    fn heap_array_index(
        &mut self,
        arrays: &mut Vec<PoolArray>,
        source: Source,
        (set, declared): (u32, u32),
        program: &LinkedProgram,
        context: &mut HostDriverContext<'_>,
    ) -> Result<usize, HostDriverError> {
        let descriptor_buffer = program.uses_descriptor_buffer();
        match arrays
            .iter()
            .position(|array| array.serves(source, declared, descriptor_buffer))
        {
            Some(index) => {
                self.refresh(&mut arrays[index], context)?;
                Ok(index)
            }
            None => {
                arrays.push(self.create(source, (set, declared), program, context)?);
                Ok(arrays.len() - 1)
            }
        }
    }

    /// Writes the elements selected by the draw's texture handles that are readable at record
    /// time. A handle the GPU writes later in the epoch selects an element this may not have
    /// written: the missing descriptor in a descriptor-buffer heap; in a descriptor-set heap,
    /// an unwritten descriptor, both above the highest written element and in the gaps below
    /// it, since a set version receives only the runs written into it.
    fn materialize_for_draw(
        &mut self,
        array: &mut PoolArray,
        pool: u32,
        stage_slots: &mut super::resources::StageSlots<'_>,
        sources: Option<&[PoolTextureHandle]>,
        context: &mut HostDriverContext<'_>,
    ) -> Result<Option<NamedSlots>, HostDriverError> {
        let named = self.materialize_named(array, (pool, stage_slots), sources, context)?;
        for &slot in named.iter().flatten() {
            if let Some(surface) = array.elements[slot as usize].readable_surface() {
                self.images.touch(surface);
            }
        }
        Ok(named)
    }

    /// The slots that the stage's handles `sources` name in `array`, with their elements
    /// written. None, marking the array eager for the current frame and materializing every
    /// registered element if lazy, where the shader computes a handle or one cannot be read at
    /// record time.
    fn materialize_named(
        &mut self,
        array: &mut PoolArray,
        (pool, stage_slots): (u32, &mut super::resources::StageSlots<'_>),
        sources: Option<&[PoolTextureHandle]>,
        context: &mut HostDriverContext<'_>,
    ) -> Result<Option<NamedSlots>, HostDriverError> {
        let Some(sources) = sources else {
            self.mark_eager_used(array, pool, context)?;
            return Ok(None);
        };
        let mut named = NamedSlots::new();
        for &source in sources {
            let Some(handle) = self.pool_handle(stage_slots, source)? else {
                self.mark_eager_used(array, pool, context)?;
                return Ok(None);
            };
            named.push(self.texture_slot(array, handle) as u32);
        }
        for &slot in &named {
            if !array.elements[slot as usize].materialized {
                let binding = self.element(array, slot, ElementUse::Named, context)?;
                self.recorder().write_heap(array.heap, slot, &[binding]);
            }
        }
        Ok(Some(named))
    }

    fn mark_eager_used(
        &mut self,
        array: &mut PoolArray,
        pool: u32,
        context: &mut HostDriverContext<'_>,
    ) -> Result<(), HostDriverError> {
        array.eager_draw = true;
        if !array.eager {
            self.materialize_all(array, pool, context)?;
        }
        Ok(())
    }

    /// The slots of a storage image or texel buffer `array` that the stage's handles `sources`
    /// name, as `materialize_named` gives them; none where the shader computes its handles. Fails,
    /// naming the reason, at a named element that reads as missing for one.
    fn named_elements(
        &mut self,
        array: &mut PoolArray,
        (pool, stage_slots): (u32, &mut super::resources::StageSlots<'_>),
        sources: Option<&[PoolTextureHandle]>,
        entry: &'static str,
        context: &mut HostDriverContext<'_>,
    ) -> Result<Option<NamedSlots>, HostDriverError> {
        let named = self.materialize_named(array, (pool, stage_slots), sources, context)?;
        for &slot in named.iter().flatten() {
            if let Some(error) = &array.elements[slot as usize].refused {
                return Err(unsupported(
                    entry,
                    format!("texture pool index {slot}: {error}"),
                ));
            }
        }
        Ok(named)
    }

    /// Writes the changed elements of the eager image arrays, at a present. A game registers an
    /// area's textures through the seconds of a loading screen, whose frames draw with no such
    /// array: written at the array's next use, they would all be created and loaded in the first
    /// frame of the new area.
    pub(crate) fn refresh_eager_image_arrays(
        &mut self,
        context: &mut HostDriverContext<'_>,
    ) -> Result<(), HostDriverError> {
        self.apply_restored_slots();
        let waits = |array: &PoolArray| {
            array.eager
                && !array.changed.is_empty()
                && !matches!(array.source, Source::Samplers { .. })
        };
        if !self.pool_arrays.arrays.iter().any(waits) {
            return Ok(());
        }
        let mut arrays = std::mem::take(&mut self.pool_arrays.arrays);
        let result = arrays
            .iter_mut()
            .filter(|array| waits(array))
            .try_for_each(|array| self.refresh(array, context));
        self.pool_arrays.arrays = arrays;
        result
    }

    /// Writes again, at their next use, the elements of the texture pool slots whose evicted
    /// surface was re-created.
    pub(super) fn apply_restored_slots(&mut self) {
        if self.images.restored_slots.is_empty() {
            return;
        }
        for (pool, slot) in self.images.restored_slots.drain(..) {
            self.pool_arrays.texture_changed(pool, slot);
            self.descriptors.drop_resolution(pool, slot);
        }
        self.textures_changed();
    }

    /// The element a texture handle selects. A handle past the pool, which only a game that
    /// breaks the contract passes, selects the last element here and past the heap in a shader.
    fn texture_slot(&self, array: &PoolArray, handle: u32) -> usize {
        let last = array.elements.len().saturating_sub(1);
        ((handle & self.family.encoding.texture_id_mask) as usize).min(last)
    }

    /// Makes `array` eager: writes the element of every registered slot, since a draw may read
    /// any of them. The slots of superseded images stay missing until a draw names them, as they
    /// do when the image is evicted while the array is eager: a game holds hundreds of render
    /// targets registered over memory that its later targets took, and giving each an image
    /// again takes gigabytes.
    #[cold]
    fn materialize_all(
        &mut self,
        array: &mut PoolArray,
        pool: u32,
        context: &mut HostDriverContext<'_>,
    ) -> Result<(), HostDriverError> {
        array.eager = true;
        for index in 0..array.elements.len() {
            if !array.elements[index].materialized
                && self
                    .descriptors
                    .texture(pool, index as u32)
                    .is_some_and(|registration| !self.images.superseded(registration.texture.image))
            {
                array.changed.push(index as u32);
            }
        }
        self.refresh(array, context)
    }

    fn sample_named_pool_textures(
        &mut self,
        array: &mut PoolArray,
        named: Option<&[u32]>,
        (hit, stamp, program): (Option<usize>, MaterializedStamp, &Arc<LinkedProgram>),
        refresh: u64,
    ) -> Result<(), HostDriverError> {
        if let Some(named) = named {
            for &slot in named {
                let element = &array.elements[slot as usize];
                if let Some(surface) = element.readable_surface() {
                    self.images.read_image_alias(
                        surface,
                        BIND_TEXTURE,
                        &mut self.pools,
                        self.recorder.as_mut().unwrap(),
                    )?;
                }
            }
            array.stamps.mark_sampled(hit, stamp, program, refresh);
            return Ok(());
        }
        self.sample_dynamic_heap(array, BIND_TEXTURE, refresh)
    }

    fn sample_pool_textures(
        &mut self,
        array: &mut PoolArray,
        stage_slots: &mut super::resources::StageSlots<'_>,
        sources: Option<&[jinnxd_shader::PoolTextureHandle]>,
        (hit, stamp, program): (Option<usize>, MaterializedStamp, &Arc<LinkedProgram>),
        refresh: u64,
    ) -> Result<(), HostDriverError> {
        if let Some(sources) = sources {
            for &source in sources {
                let Some(handle) = self.pool_handle(stage_slots, source)? else {
                    return self.sample_dynamic_heap(array, BIND_TEXTURE, refresh);
                };
                let element = &array.elements[self.texture_slot(array, handle)];
                if let Some(surface) = element.readable_surface() {
                    self.images.read_image_alias(
                        surface,
                        BIND_TEXTURE,
                        &mut self.pools,
                        self.recorder.as_mut().unwrap(),
                    )?;
                }
            }
            array.stamps.mark_sampled(hit, stamp, program, refresh);
            return Ok(());
        }
        self.sample_dynamic_heap(array, BIND_TEXTURE, refresh)
    }

    fn sample_dynamic_heap(
        &mut self,
        array: &mut PoolArray,
        entry: &'static str,
        refresh: u64,
    ) -> Result<(), HostDriverError> {
        self.images.sample_heap_aliases(
            &array.surfaces,
            entry,
            &mut self.pools,
            self.recorder.as_mut().unwrap(),
        )?;
        array.sampled_refresh = Some(refresh);
        Ok(())
    }

    /// A heap of `source`'s pool's length, twice it for a sampler heap that holds each sampler
    /// twice, for set `set` of `program`, which declares `declared` elements.
    #[cold]
    fn create(
        &mut self,
        source: Source,
        (set, declared): (u32, u32),
        program: &LinkedProgram,
        context: &mut HostDriverContext<'_>,
    ) -> Result<PoolArray, HostDriverError> {
        let paired = matches!(source, Source::Samplers { .. }) && self.forced_anisotropy.is_some();
        let length = match source.pool() {
            DescriptorPool::Textures(pool) => self.descriptors.lengths(Some(pool), None).0,
            DescriptorPool::Samplers(pool) => {
                let slots = self.descriptors.lengths(None, Some(pool)).1;
                if paired { slots * 2 } else { slots }
            }
        };
        let comparison = match source {
            Source::Samplers { comparison, .. } => comparison,
            Source::Textures { .. }
            | Source::StorageImages { .. }
            | Source::UniformTexelBuffers { .. }
            | Source::StorageTexelBuffers { .. } => None,
        };
        let heap = self
            .recorder()
            .create_heap(program.program(), (set, length), comparison)?;
        let eager = matches!(source, Source::Samplers { .. });
        let mut array = PoolArray {
            source,
            declared,
            descriptor_buffer: program.uses_descriptor_buffer(),
            paired,
            heap,
            eager,
            eager_draw: false,
            last_eager_present: None,
            elements: (0..length).map(|_| Element::default()).collect(),
            changed: Vec::new(),
            surfaces: FxHashMap::default(),
            storage_regions: FxHashMap::default(),
            texel_slots: FxHashSet::default(),
            access_slots: FxHashSet::default(),
            unnamed_logged: false,
            pools_generation: self.pools.generation(),
            sampled_refresh: None,
            stamps: KeptStamps::default(),
        };
        if eager {
            let mut bindings = Vec::with_capacity(length as usize);
            for index in 0..length {
                bindings.push(self.element(&mut array, index, ElementUse::Listed, context)?);
            }
            self.recorder().write_heap(array.heap, 0, &bindings);
        }
        Ok(array)
    }

    /// Writes the changed elements.
    fn refresh(
        &mut self,
        array: &mut PoolArray,
        context: &mut HostDriverContext<'_>,
    ) -> Result<(), HostDriverError> {
        if array.changed.is_empty() {
            return Ok(());
        }
        let mut changed = std::mem::take(&mut array.changed);
        changed.sort_unstable();
        changed.dedup();
        let mut run = std::mem::take(&mut self.pool_arrays.run);
        run.clear();
        let result = self.write_runs(array, &changed, &mut run, context);
        array.log_unnamed(&changed);
        self.pool_arrays.run = run;
        changed.clear();
        array.changed = changed;
        result
    }
    /// Writes the elements at the sorted pool indices `changed` of `array`, a run of adjacent
    /// indices at a time, through `run`.
    fn write_runs(
        &mut self,
        array: &mut PoolArray,
        changed: &[u32],
        run: &mut Vec<DriverBinding>,
        context: &mut HostDriverContext<'_>,
    ) -> Result<(), HostDriverError> {
        let mut first = changed[0];
        for &index in changed {
            if index != first + run.len() as u32 {
                self.recorder().write_heap(array.heap, first, run);
                run.clear();
                first = index;
            }
            run.push(self.element(array, index, ElementUse::Listed, context)?);
        }
        self.recorder().write_heap(array.heap, first, run);
        Ok(())
    }

    /// The element at pool index `index` of `array`, recorded as what the element shows. What it
    /// showed before is kept until the parts that may read it complete.
    fn element(
        &mut self,
        array: &mut PoolArray,
        index: u32,
        element_use: ElementUse,
        context: &mut HostDriverContext<'_>,
    ) -> Result<DriverBinding, HostDriverError> {
        let element = match array.source {
            Source::Samplers { pool, .. } => {
                let (slot, variant) = array.sampler_slot(index);
                Element {
                    materialized: true,
                    surface: None,
                    subresources: None,
                    access: None,
                    texel: None,
                    // A pool holds samplers no draw uses; one the host cannot make reads as missing,
                    // as an unregistered index does.
                    binding: match self.registered_sampler(pool, slot, variant, context) {
                        Ok(Some(sampler)) => DriverBinding::Sampler(sampler),
                        Ok(None) => DriverBinding::Missing,
                        Err(error) if unrepresentable(&error) => {
                            log::debug!(target: "Nvn", "sampler pool index {slot} reads as missing: {error}");
                            DriverBinding::Missing
                        }
                        Err(error) => return Err(error),
                    },
                    refused: None,
                }
            }
            Source::Textures { pool, shape } => match self.descriptors.texture(pool, index) {
                // A buffer texture is read through texel views, never from a sampled heap.
                Some(registration)
                    if registration.view.target_of(&registration.texture)
                        == texture::TARGET_BUFFER =>
                {
                    missing_element()
                }
                Some(registration) => {
                    // A pool holds textures no draw samples; one the host cannot show reads as
                    // missing, as an unregistered index does.
                    let recorder = self
                        .recorder
                        .as_mut()
                        .expect("the executor starts before drawing");
                    let (view, refused) = match self.images.sampled_view(
                        (&registration.texture, &registration.view),
                        Some(shape),
                        Reach::Listed,
                        &mut self.pools,
                        recorder,
                    ) {
                        Ok(view) => (view, None),
                        Err(error) if unrepresentable(&error) => {
                            log::debug!(target: "Nvn", "texture pool index {index} reads as missing: {error}");
                            (None, Some(error))
                        }
                        Err(error) => return Err(error),
                    };
                    let view = view.map(|view| recorder.add_view(&view));
                    if refused.is_some() {
                        self.pool_arrays.cold.add_refusal(pool, index);
                        self.pool_arrays.recount = true;
                        self.pool_arrays.unchecked_handles = [true; STAGES];
                    }
                    Element {
                        materialized: true,
                        surface: Some(
                            self.images
                                .listed_surface(registration.texture.image)
                                .unwrap_or(registration.texture.image),
                        ),
                        subresources: None,
                        access: None,
                        texel: None,
                        binding: view.map_or(DriverBinding::Missing, |view| DriverBinding::Image {
                            view,
                            sampler: None,
                        }),
                        refused,
                    }
                }
                None => missing_element(),
            },
            Source::StorageImages {
                pool,
                shape,
                format,
            } => self.pool_storage_image_element((pool, index), (shape, format), element_use)?,
            Source::UniformTexelBuffers { pool } => self.texel_buffer_element(pool, index, None)?,
            Source::StorageTexelBuffers { pool, format } => {
                self.texel_buffer_element(pool, index, Some(format))?
            }
        };
        let binding = element.binding;
        let previous = array.show(index, element);
        if previous.refused.is_some()
            && let Source::Textures { pool, .. } = array.source
        {
            self.pool_arrays.cold.remove_refusal(pool, index);
            self.pool_arrays.recount = true;
        }
        self.recorder().retire([previous.binding]);
        Ok(binding)
    }

    /// The element of a storage image array of `shape` and shader format `format` at pool index
    /// `index`: a storage view of the registered texture, missing for an unregistered index or a
    /// buffer texture, and missing for a reason for a texture the host cannot show so. A listed
    /// texture whose texels have another size than the accesses is missing until a handle names
    /// it.
    fn pool_storage_image_element(
        &mut self,
        (pool, index): (u32, u32),
        (shape, format): (TextureShape, rspirv::spirv::ImageFormat),
        element_use: ElementUse,
    ) -> Result<Element, HostDriverError> {
        let Some(registration) = self.descriptors.texture(pool, index) else {
            return Ok(missing_element());
        };
        if registration.view.target_of(&registration.texture) == texture::TARGET_BUFFER {
            return Ok(missing_element());
        }
        let recorder = self
            .recorder
            .as_mut()
            .expect("the executor starts before drawing");
        let view = match self
            .images
            .admit_storage(registration.texture.image, recorder)
            .and_then(|_| {
                self.images.sampled_view(
                    (&registration.texture, &registration.view),
                    Some(shape),
                    Reach::Listed,
                    &mut self.pools,
                    recorder,
                )
            }) {
            Ok(Some(base)) => {
                let shown = (&registration.texture, &registration.view);
                match other_access_size(&base, shown, format) {
                    Ok(Some(size)) if element_use == ElementUse::Listed => {
                        log::debug!(
                            target: "Nvn",
                            "storage image pool index {index} reads as missing until named: {size}"
                        );
                        return Ok(unnamed_element(unsupported(BIND_IMAGE, size.to_string())));
                    }
                    Ok(_) => self
                        .images
                        .storage_view(&base, shown, format, recorder)
                        .map(|view| view.map(|view| (view, base.subresources()))),
                    Err(error) => Err(error),
                }
            }
            Ok(None) => Ok(None),
            Err(error) => Err(error),
        };
        match view {
            Ok(Some((StorageView { view, access }, subresources))) => Ok(Element {
                materialized: true,
                surface: Some(
                    self.images
                        .listed_surface(registration.texture.image)
                        .unwrap_or(registration.texture.image),
                ),
                subresources: Some(subresources),
                access,
                texel: None,
                binding: DriverBinding::Image {
                    view: recorder.add_view(&view),
                    sampler: None,
                },
                refused: None,
            }),
            Ok(None) => Ok(missing_element()),
            Err(error) if unrepresentable(&error) => {
                log::debug!(
                    target: "Nvn",
                    "storage image pool index {index} reads as missing: {error}"
                );
                Ok(refused_element(error))
            }
            Err(error) => Err(error),
        }
    }

    /// The element of a texel buffer array read with shader format `storage_format` at pool
    /// index `index`: the registered buffer texture's span, which the draw places, missing for
    /// an unregistered index or a texture that is not a buffer, and missing for a reason for a
    /// buffer the host cannot show.
    fn texel_buffer_element(
        &mut self,
        pool: u32,
        index: u32,
        storage_format: Option<rspirv::spirv::ImageFormat>,
    ) -> Result<Element, HostDriverError> {
        let (entry, _) = texel_binding_kind(storage_format);
        let Some(registration) = self.descriptors.texture(pool, index) else {
            return Ok(missing_element());
        };
        let (span, format) =
            match self.resolve_texel_buffer_span(&registration, storage_format, entry) {
                Ok(Some(resolved)) => resolved,
                Ok(None) => return Ok(missing_element()),
                Err(error) if unrepresentable(&error) => {
                    log::debug!(
                        target: "Nvn",
                        "texel buffer pool index {index} reads as missing: {error}"
                    );
                    return Ok(refused_element(error));
                }
                Err(error) => return Err(error),
            };
        Ok(Element {
            materialized: true,
            surface: None,
            subresources: None,
            access: None,
            texel: Some(TexelBufferSlot {
                span,
                format,
                view: None,
            }),
            binding: DriverBinding::Missing,
            refused: None,
        })
    }

    /// Makes texel buffer element `slot` of `array`, whose pool storage the host cannot place or
    /// view, read as missing for the reason `error`.
    fn refuse_texel(&mut self, array: &mut PoolArray, slot: u32, error: HostDriverError) {
        log::debug!(
            target: "Nvn",
            "texel buffer pool index {slot} reads as missing: {error}"
        );
        let previous = array.show(slot, refused_element(error));
        if !matches!(previous.binding, DriverBinding::Missing) {
            let recorder = self.recorder();
            recorder.write_heap(array.heap, slot, &[DriverBinding::Missing]);
            recorder.retire([previous.binding]);
        }
    }
    /// Counts again, where a refusal or the bound texture pool changed, each stage's bound handles
    /// that name a refused slot of the bound texture pool.
    pub(super) fn recount_named_refusals(&mut self) {
        if !std::mem::take(&mut self.pool_arrays.recount) {
            return;
        }
        let mask = self.family.encoding.texture_id_mask;
        let pool = self.queue.texture_pool;
        for stage in 0..STAGES {
            let named = self.queue.handles[stage]
                .texture_words(self.family.handles)
                .filter(|&(_, handle)| self.pool_arrays.names_refusal(pool, handle, mask))
                .count();
            self.pool_arrays.named_refusals[stage] = named as u32;
        }
    }
    /// Fails, naming the reason, at a texture element of the heaps NVN stage `stage` binds with
    /// `metadata`, its arrays current, that a bound handle of the stage names and that reads as
    /// missing for a reason; nothing is read when neither the handles, the heaps bound nor any
    /// refusal changed since the stage's last check. A handle of zero is taken as unbound.
    pub(super) fn check_bound_handles(
        &mut self,
        stage: usize,
        metadata: Option<&ShaderMetadata>,
    ) -> Result<(), HostDriverError> {
        let pool = self.queue.texture_pool;
        let arrays = &mut self.pool_arrays;
        arrays.bound_heaps.clear();
        let descriptors = metadata.map_or(&[][..], |metadata| &metadata.textures);
        for descriptor in descriptors {
            let (Some(pool), Some(shape)) = (pool, descriptor.shape) else {
                continue;
            };
            if !programs::pool_indexed(descriptor.key) {
                continue;
            }
            let source = Source::Textures { pool, shape };
            for array in arrays
                .arrays
                .iter()
                .filter(|array| array.source == source && array.declared == descriptor.array_length)
            {
                arrays.bound_heaps.push(array.heap);
            }
        }
        if !arrays.unchecked_handles[stage] && arrays.bound_heaps == arrays.checked_heaps[stage] {
            return Ok(());
        }
        let mask = self.family.encoding.texture_id_mask;
        let handles = self.queue.handles[stage]
            .texture_words(self.family.handles)
            .map(|(_, handle)| handle)
            .filter(|&handle| handle != 0);
        for &heap in &arrays.bound_heaps {
            let Some(array) = arrays.arrays.iter().find(|array| array.heap == heap) else {
                continue;
            };
            for handle in handles.clone() {
                let index = handle & mask;
                let refused = array
                    .elements
                    .get(index as usize)
                    .and_then(|element| element.refused.as_ref());
                if let Some(error) = refused {
                    return Err(unsupported(
                        BIND_TEXTURE,
                        format!("texture pool index {index}: {error}"),
                    ));
                }
            }
        }
        std::mem::swap(&mut arrays.bound_heaps, &mut arrays.checked_heaps[stage]);
        arrays.unchecked_handles[stage] = false;
        Ok(())
    }
}

/// A written element that shows nothing.
fn missing_element() -> Element {
    Element {
        materialized: true,
        ..Element::default()
    }
}

/// A written element that reads as missing for the reason `error`.
fn refused_element(error: HostDriverError) -> Element {
    Element {
        refused: Some(error),
        ..missing_element()
    }
}

/// An element that reads as missing for the reason `error` until a handle names it.
fn unnamed_element(error: HostDriverError) -> Element {
    Element {
        refused: Some(error),
        ..Element::default()
    }
}

/// The colour subresources `[base mip level, level count, base layer, layer count]`.
fn color_subresources(
    [base_mip_level, level_count, base_array_layer, layer_count]: [u32; 4],
) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level,
        level_count,
        base_array_layer,
        layer_count,
    }
}

/// The handles a stage reads for pool-indexed `descriptor` of `metadata`; none where it
/// computes one.
pub(super) fn pool_reads<'a>(
    metadata: &'a ShaderMetadata,
    descriptor: &TextureDescriptor,
) -> Option<&'a [PoolTextureHandle]> {
    metadata
        .pool_texture_reads
        .iter()
        .find(|reads| reads.binding == descriptor.binding)
        .and_then(|reads| reads.handles.as_deref())
}

/// Whether `error` names state the host cannot show, which a pool element reads as missing, as
/// opposed to a failure of the device or of guest memory: a texture or view the host does not
/// support, a texture descriptor or layout it cannot make, or a shader texture target it has
/// no view for.
pub(super) fn unrepresentable(error: &HostDriverError) -> bool {
    let unsupported =
        |error: &jinnxd_vulkan::Error| matches!(error, jinnxd_vulkan::Error::Unsupported(_));
    if let Some(error) = error.downcast_ref::<jinnxd_vulkan::Error>() {
        return unsupported(error);
    }
    if let Some(error) = error.downcast_ref::<TextureCacheError>() {
        return match error {
            TextureCacheError::Unsupported(_)
            | TextureCacheError::HostLimit
            | TextureCacheError::Descriptor(_)
            | TextureCacheError::Layout(_) => true,
            TextureCacheError::Native(error) => unsupported(error),
            TextureCacheError::SharedNative(error) => unsupported(error),
            _ => false,
        };
    }
    error.is::<HostDriverUnsupported>()
        || matches!(
            error.downcast_ref::<ThreedError>(),
            Some(ThreedError::Invalid(_))
        )
}
