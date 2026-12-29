//! Tiles of sparse-resident images: which are bound, binding and unbinding
//! them, and the mip tail bound at creation.
use crate::{Device, Error, Queue, Result, device_memory::MemoryBlock, mapped_memory::Growth};
use ash::vk;
use rectangles::{Cover, Rectangle, TilePosition};
use smallvec::SmallVec;
use std::{
    ops::{ControlFlow, Range},
    sync::{Arc, Mutex},
};

mod rectangles;
mod tile_pool;
pub(crate) use tile_pool::TilePool;

/// A box of texels of one level in consecutive layers of an image, by X, Y
/// and Z. A 2D image's box has depth 1, a 3D image's one layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageRegion {
    pub level: u32,
    pub first_layer: u32,
    pub layer_count: u32,
    pub offset: [u32; 3],
    pub extent: [u32; 3],
}

/// Whether released tiles need clearing before another image can acquire them.
pub(crate) enum ReleasedContents {
    Zero,
    Written,
}

const UNBOUND: u32 = u32::MAX;
/// Maximum tiles bound in one pool run (2 MiB at 64 KiB tiles), bounding the
/// memory a single surviving tile can hold against partial unbinding.
const MAX_RUN_TILES: u32 = 32;

/// One tile of one level and layer.
#[derive(Clone, Copy)]
struct Slot {
    /// The binding whose memory is bound there, or [`UNBOUND`].
    binding: u32,
    /// Resident regions over the slot not released yet.
    users: u32,
    /// Changes with each release and each new user, so that a queued unbind
    /// applies only while no user came back since its release.
    release: u32,
}
impl Slot {
    const EMPTY: Self = Self {
        binding: UNBOUND,
        users: 0,
        release: 0,
    };
}
/// The tiles of a level before the mip tail, in rows of `columns`.
struct Level {
    first: u32,
    columns: u32,
    extent: [u32; 2],
}
/// A run of pool tiles that one bind gave a rectangle of slots. Vulkan does
/// not say which tile of the run holds which slot, so the run returns to the
/// pool only once none of its slots is bound. Memory so held has no bound:
/// a released slot that becomes resident again takes new memory while the
/// rest of its old run stays allocated.
struct Binding {
    tiles: Range<u32>,
    /// The slots of the rectangle still bound to the run.
    bound: u32,
}
struct Slots {
    slots: Vec<Slot>,
    /// The bindings slots name, by index; a binding with no bound slot is
    /// unused and listed in `unused`.
    bindings: Vec<Binding>,
    unused: Vec<u32>,
    /// The slots one residency change binds or unbinds, then the
    /// rectangles that cover them.
    changing: Vec<u32>,
    cover: Cover,
    /// Whether the pool failed to give a tile, which is logged once.
    exhausted: bool,
}

/// A slot whose users all released, with the release it was left at.
#[derive(Clone, Copy)]
pub(crate) struct ReleasedSlot {
    slot: u32,
    release: u32,
}

/// The memory of a sparse-resident image: tiles from a pool, bound while a
/// resident region covers them, and the mip tail bound whole.
pub(crate) struct SparseImage {
    pool: Arc<TilePool>,
    heap: usize,
    /// The memory types the image's tiles may take.
    memory_types: u32,
    aliased: bool,
    /// Shared allocations stay alive until their replacement bind completes.
    pub(crate) shared: Mutex<std::collections::HashMap<u32, Arc<crate::driver::SharedTile>>>,
    tile_bytes: u64,
    aspect: vk::ImageAspectFlags,
    /// The texels of one tile.
    granularity: [u32; 2],
    levels: SmallVec<[Level; 16]>,
    layer_slots: u32,
    layers: u32,
    /// The render queue and the host driver can change residency. Drawing does not
    /// access the tile table.
    slots: Mutex<Slots>,
    tail: Option<MipTail>,
}
/// The memory of a mip tail.
#[expect(
    dead_code,
    reason = "the slice or block is never read; it is held for its Drop, which returns the memory"
)]
enum MipTailMemory {
    Pooled(crate::memory_pool::MemorySlice),
    Dedicated(MemoryBlock),
}
struct MipTail {
    /// The memory `binds` name.
    _memory: MipTailMemory,
    binds: Vec<vk::SparseMemoryBind>,
}

impl SparseImage {
    /// The tile layout of the created `image`, with mip tail memory.
    pub(super) fn new(
        pool: Arc<TilePool>,
        mip_pool: Option<Arc<super::NativeMemoryPool>>,
        image: vk::Image,
        info: super::ImageInfo,
        flags: vk::ImageCreateFlags,
    ) -> Result<Self> {
        let device = pool.device().clone();
        // SAFETY: `image` is a live sparse-resident image of this device.
        let (requirements, sparse) = unsafe {
            let requirements = device.raw.get_image_memory_requirements(image);
            let sparse = device.raw.get_image_sparse_memory_requirements(image);
            (requirements, sparse)
        };
        let [plane] = sparse.as_slice() else {
            return Err(Error::Unsupported(
                "sparse image with separate metadata or aspect memory requirements",
            ));
        };
        let properties = plane.format_properties;
        if properties.aspect_mask != info.aspect()
            || properties.aspect_mask.as_raw().count_ones() != 1
            || properties
                .flags
                .contains(vk::SparseImageFormatFlags::NONSTANDARD_BLOCK_SIZE)
            || properties.image_granularity.width == 0
            || properties.image_granularity.height == 0
        {
            return Err(Error::Unsupported("sparse image block shape"));
        }
        // Each chunk of tiles takes a memory type when the pool adds it; an
        // image whose tiles no device-local type can hold fails here rather
        // than at its first bind.
        device.memory_type(
            requirements.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        let granularity = [
            properties.image_granularity.width,
            properties.image_granularity.height,
        ];
        let mut levels = SmallVec::new();
        let mut layer_slots = 0u32;
        for level in 0..plane.image_mip_tail_first_lod.min(info.mip_levels) {
            let extent = [
                (info.extent[0] >> level).max(1),
                (info.extent[1] >> level).max(1),
            ];
            let columns = extent[0].div_ceil(granularity[0]);
            let rows = extent[1].div_ceil(granularity[1]);
            levels.push(Level {
                first: layer_slots,
                columns,
                extent,
            });
            layer_slots = columns
                .checked_mul(rows)
                .and_then(|tiles| layer_slots.checked_add(tiles))
                .ok_or(Error::Unsupported("sparse image tile count"))?;
        }
        let count = usize::try_from(u64::from(layer_slots) * u64::from(info.layers))
            .ok()
            .filter(|&count| count < UNBOUND as usize)
            .ok_or(Error::Unsupported("sparse image tile count"))?;
        let mut slots = Vec::new();
        slots
            .try_reserve_exact(count)
            .map_err(|_| Error::Unsupported("sparse image tile table"))?;
        slots.resize(count, Slot::EMPTY);
        let tail = MipTail::new(&device, mip_pool, pool.policy(), requirements, plane, info)?;
        Ok(Self {
            heap: pool.heap(requirements.memory_type_bits, requirements.alignment),
            pool,
            memory_types: requirements.memory_type_bits,
            aliased: flags.contains(vk::ImageCreateFlags::SPARSE_ALIASED),
            shared: Mutex::default(),
            tile_bytes: requirements.alignment,
            aspect: properties.aspect_mask,
            granularity,
            levels,
            layer_slots,
            layers: info.layers,
            slots: Mutex::new(Slots {
                slots,
                bindings: Vec::new(),
                unused: Vec::new(),
                changing: Vec::new(),
                cover: Cover::default(),
                exhausted: false,
            }),
            tail,
        })
    }
    pub(crate) fn pool(&self) -> &Arc<TilePool> {
        &self.pool
    }
    pub(crate) fn whole_tile(&self, region: ImageRegion) -> Option<u32> {
        let level = self.levels.get(region.level as usize)?;
        if !self.aliased
            || region.first_layer >= self.layers
            || region.layer_count != 1
            || region.extent != [self.granularity[0], self.granularity[1], 1]
            || region.offset[2] != 0
        {
            return None;
        }
        for (axis, &end) in level.extent.iter().enumerate() {
            if !region.offset[axis].is_multiple_of(self.granularity[axis])
                || region.offset[axis].checked_add(region.extent[axis])? > end
            {
                return None;
            }
        }
        Some(
            region.first_layer * self.layer_slots
                + level.first
                + region.offset[1] / self.granularity[1] * level.columns
                + region.offset[0] / self.granularity[0],
        )
    }
    pub(crate) fn tile_requirements(&self) -> vk::MemoryRequirements {
        vk::MemoryRequirements {
            size: self.tile_bytes,
            alignment: self.tile_bytes,
            memory_type_bits: self.memory_types,
        }
    }
    /// The bytes of one tile, which a zero fill copies at most.
    pub(crate) fn tile_bytes(&self) -> u64 {
        self.tile_bytes
    }
    pub(crate) fn tiled_levels(&self) -> u32 {
        self.levels.len() as u32
    }
    pub(super) fn has_mip_tail(&self) -> bool {
        self.tail.is_some()
    }
    /// Opaque memory bindings for the tail, retained with the image until its bind completes.
    pub(super) fn mip_tail_binds(&self) -> &[vk::SparseMemoryBind] {
        &self.tail.as_ref().expect("an allocated mip tail").binds
    }
    /// Adds a user to every tile that `regions` cover. A tile that had no
    /// user binds pool memory, which reads zero, or keeps the memory a queued
    /// release has not unbound yet, which its release zeroed; `binds` takes
    /// the binds, and `queue`, the render queue, any zero fill of new pool
    /// tiles, before them. The tiles that bind form rectangles of a layer and
    /// level, and each rectangle binds in as few binds as the pool's runs of
    /// consecutive tiles allow. When the device or host has no memory left,
    /// the tiles still to bind stay unbound, which also reads zero. On any
    /// other failure the tile table and `binds` are as before the call.
    pub(crate) fn make_resident(
        &self,
        regions: &[ImageRegion],
        queue: &Queue,
        binds: &mut Vec<vk::SparseImageMemoryBind>,
    ) -> Result<()> {
        let slots = &mut *self.slots.lock().unwrap();
        let first_bind = binds.len();
        let mut changed = SmallVec::<[(u32, Slot); 64]>::new();
        let mut created = SmallVec::<[u32; 16]>::new();
        let result = self
            .add_users(slots, regions, &mut changed)
            .and_then(|()| self.bind_new_users(slots, queue, binds, &mut created));
        if result.is_err() {
            for (index, slot) in changed.into_iter().rev() {
                slots.slots[index as usize] = slot;
            }
            binds.truncate(first_bind);
            // Never bound, so they still read zero.
            self.pool.free(
                self.heap,
                created
                    .iter()
                    .map(|&binding| slots.bindings[binding as usize].tiles.clone()),
            );
            for &binding in &created {
                slots.bindings[binding as usize].bound = 0;
            }
            slots.unused.extend(created);
        }
        result
    }
    /// Adds a user to every slot `regions` cover, recording each slot's
    /// state before in `changed`, and lists the unbound slots that gained
    /// their first user in `slots.changing`.
    fn add_users(
        &self,
        slots: &mut Slots,
        regions: &[ImageRegion],
        changed: &mut SmallVec<[(u32, Slot); 64]>,
    ) -> Result<()> {
        slots.changing.clear();
        for &region in regions {
            for index in self.tiles(region)? {
                let slot = &mut slots.slots[index as usize];
                changed.push((index, *slot));
                slot.users += 1;
                if slot.users != 1 {
                    continue;
                }
                slot.release = slot.release.wrapping_add(1);
                if slot.binding == UNBOUND {
                    slots.changing.push(index);
                }
            }
        }
        Ok(())
    }
    /// Binds pool memory to the slots of `slots.changing`, by rectangles;
    /// `created` takes the bindings it creates.
    fn bind_new_users(
        &self,
        slots: &mut Slots,
        queue: &Queue,
        binds: &mut Vec<vk::SparseImageMemoryBind>,
        created: &mut SmallVec<[u32; 16]>,
    ) -> Result<()> {
        self.cover_changing(slots);
        for index in 0..slots.cover.rectangles.len() {
            let rectangle = slots.cover.rectangles[index].clone();
            if self
                .bind_rectangle(slots, rectangle, queue, binds, created)?
                .is_break()
            {
                break;
            }
        }
        Ok(())
    }
    /// Binds `rectangle` to runs of at most [`MAX_RUN_TILES`] pool tiles: whole
    /// rows of it per run while a row fits within the cap, otherwise capped
    /// row segments. Breaks when the device or host has no memory left and no
    /// tile is free.
    fn bind_rectangle(
        &self,
        slots: &mut Slots,
        rectangle: Rectangle,
        queue: &Queue,
        binds: &mut Vec<vk::SparseImageMemoryBind>,
        created: &mut SmallVec<[u32; 16]>,
    ) -> Result<ControlFlow<()>> {
        let width = rectangle.columns.len() as u32;
        let mut rows = rectangle.rows.clone();
        // The columns of the first row of `rows` left to bind.
        let mut columns = rectangle.columns.clone();
        while !rows.is_empty() {
            let whole_rows = columns == rectangle.columns && width <= MAX_RUN_TILES;
            let (wanted, row) = if whole_rows {
                let max_rows = (MAX_RUN_TILES / width).min(rows.len() as u32);
                (width * max_rows, width)
            } else {
                let count = (columns.len() as u32).min(MAX_RUN_TILES);
                (count, count)
            };
            let run = match self.pool.allocate(self.heap, queue, wanted, row) {
                Ok(run) => run,
                Err(error) if out_of_memory(&error) => {
                    if !slots.exhausted {
                        slots.exhausted = true;
                        log::warn!(target: "Gpu", "Sparse-resident image tiles stay unbound and read zero: {error}");
                    }
                    return Ok(ControlFlow::Break(()));
                }
                Err(error) => return Err(error),
            };
            // Whole rows, or part of a row: of a row longer than a chunk, or
            // over free runs shorter than a row when the device has no
            // memory to add a chunk. A run that holds a row is whole rows.
            let length = run.tiles.len() as u32;
            let part = if whole_rows && length >= width {
                let count = length / width;
                rows.start += count;
                Rectangle {
                    rows: rows.start - count..rows.start,
                    ..rectangle.clone()
                }
            } else {
                let end = columns.start + length;
                let part = Rectangle {
                    rows: rows.start..rows.start + 1,
                    columns: columns.start..end,
                    ..rectangle.clone()
                };
                columns.start = end;
                if columns.is_empty() {
                    rows.start += 1;
                    columns = rectangle.columns.clone();
                }
                part
            };
            let binding = slots.add_binding(Binding {
                bound: part.tile_count(),
                tiles: run.tiles,
            });
            created.push(binding);
            for index in self.slot_indices(part.clone()) {
                slots.slots[index as usize].binding = binding;
            }
            // The bind takes the run's tiles and no more: the free tiles
            // after the run may bind elsewhere in the same batch. Vulkan
            // does not say so; this was checked on RADV and on ANV over the
            // xe kernel driver.
            binds.push(
                self.rectangle_bind(&part)
                    .memory(run.memory)
                    .memory_offset(run.offset),
            );
        }
        Ok(ControlFlow::Continue(()))
    }
    /// Removes a user from every tile that `regions` cover. Of the bound
    /// tiles left without users, `released` takes the slots, for
    /// [`unbind`](Self::unbind) once the work that may use them completes,
    /// and `clears` the copies of zeros, from offset zero of a tile-sized
    /// buffer, that the caller records before any later use of the image,
    /// so that they read zero from the release on and return to the pool
    /// zeroed. On failure the tile table, `released` and `clears` are as
    /// before the call.
    pub(crate) fn release(
        &self,
        regions: &[ImageRegion],
        (released, clears): (&mut Vec<ReleasedSlot>, &mut Vec<vk::BufferImageCopy>),
    ) -> Result<()> {
        let slots = &mut *self.slots.lock().unwrap();
        let (first_release, first_clear) = (released.len(), clears.len());
        let mut changed = SmallVec::<[(u32, Slot); 64]>::new();
        let mut remove_users = || -> Result<()> {
            for &region in regions {
                for index in self.tiles(region)? {
                    let slot = &mut slots.slots[index as usize];
                    if slot.users == 0 {
                        return Err(Error::Unsupported(
                            "sparse region released more often than made resident",
                        ));
                    }
                    changed.push((index, *slot));
                    slot.users -= 1;
                    if slot.users != 0 || slot.binding == UNBOUND {
                        continue;
                    }
                    released.push(ReleasedSlot {
                        slot: index,
                        release: slot.release,
                    });
                    let bind = self.slot_bind(index);
                    clears.push(
                        vk::BufferImageCopy::default()
                            .image_subresource(vk::ImageSubresourceLayers {
                                aspect_mask: bind.subresource.aspect_mask,
                                mip_level: bind.subresource.mip_level,
                                base_array_layer: bind.subresource.array_layer,
                                layer_count: 1,
                            })
                            .image_offset(bind.offset)
                            .image_extent(bind.extent),
                    );
                }
            }
            Ok(())
        };
        let result = remove_users();
        if result.is_err() {
            for (index, slot) in changed.into_iter().rev() {
                slots.slots[index as usize] = slot;
            }
            released.truncate(first_release);
            clears.truncate(first_clear);
        }
        result
    }
    /// Unbinds the `released` tiles that gained no user since their release:
    /// `binds` takes their unbinds, by rectangles, and the runs of pool
    /// tiles left with no bound slot, zeroed by the releases, return to the
    /// pool. The caller queues the unbinds before any later bind, once the
    /// zero fills of the releases completed, and calls
    /// [`trim_pool`](Self::trim_pool) only once they complete.
    pub(crate) fn unbind(
        &self,
        released: &[ReleasedSlot],
        binds: &mut Vec<vk::SparseImageMemoryBind>,
        contents: ReleasedContents,
    ) {
        let slots = &mut *self.slots.lock().unwrap();
        slots.changing.clear();
        let mut freed = SmallVec::<[Range<u32>; 16]>::new();
        for released in released {
            let slot = &mut slots.slots[released.slot as usize];
            if slot.users != 0 || slot.release != released.release || slot.binding == UNBOUND {
                continue;
            }
            // The run stays allocated while another of its slots is bound,
            // however long.
            let binding = &mut slots.bindings[slot.binding as usize];
            binding.bound -= 1;
            if binding.bound == 0 {
                freed.push(binding.tiles.clone());
                slots.unused.push(slot.binding);
            }
            slot.binding = UNBOUND;
            slots.changing.push(released.slot);
        }
        match contents {
            ReleasedContents::Zero => self.pool.free(self.heap, freed),
            ReleasedContents::Written => self.pool.free_written(self.heap, freed),
        }
        self.cover_changing(slots);
        binds.extend(
            slots
                .cover
                .rectangles
                .iter()
                .map(|rectangle| self.rectangle_bind(rectangle)),
        );
    }
    /// Frees the chunks of this image's pool heap that no tile uses; no
    /// unbind of the render queue may be in flight.
    pub(crate) fn trim_pool(&self) -> Result<()> {
        self.pool.trim(self.heap)
    }
    /// The slots `region` covers.
    fn tiles(&self, region: ImageRegion) -> Result<impl Iterator<Item = u32> + '_> {
        let layers = region.first_layer..region.first_layer + region.layer_count;
        let level = self.levels.get(region.level as usize);
        // Sparse-resident images are 2D.
        if region.layer_count == 0
            || region.extent.contains(&0)
            || region.offset[2] != 0
            || region.extent[2] != 1
            || layers.end > self.layers
            || level.is_some_and(|level| {
                region.offset[0] + region.extent[0] > level.extent[0]
                    || region.offset[1] + region.extent[1] > level.extent[1]
            })
        {
            return Err(Error::Unsupported("sparse region outside its image"));
        }
        // The mip tail is bound whole.
        let (columns, rows) = match level {
            Some(_) => (
                region.offset[0] / self.granularity[0]
                    ..(region.offset[0] + region.extent[0]).div_ceil(self.granularity[0]),
                region.offset[1] / self.granularity[1]
                    ..(region.offset[1] + region.extent[1]).div_ceil(self.granularity[1]),
            ),
            None => (0..0, 0..0),
        };
        Ok(layers.flat_map(move |layer| {
            self.slot_indices(Rectangle {
                layer,
                level: region.level,
                rows: rows.clone(),
                columns: columns.clone(),
            })
        }))
    }
    /// The slots of `rectangle`, in row order.
    fn slot_indices(&self, rectangle: Rectangle) -> impl Iterator<Item = u32> + '_ {
        // The mip tail has no slots.
        let (first, columns_per_row) = self
            .levels
            .get(rectangle.level as usize)
            .map_or((0, 0), |level| (level.first, level.columns));
        let first = rectangle.layer * self.layer_slots + first;
        let columns = rectangle.columns;
        rectangle.rows.flat_map(move |row| {
            columns
                .clone()
                .map(move |column| first + row * columns_per_row + column)
        })
    }
    /// The layer, level, row and column of slot `index`.
    fn position(&self, index: u32) -> TilePosition {
        let within = index % self.layer_slots;
        let (level, tiles) = self
            .levels
            .iter()
            .enumerate()
            .rfind(|(_, level)| level.first <= within)
            .unwrap();
        let tile = within - tiles.first;
        TilePosition {
            layer: index / self.layer_slots,
            level: level as u32,
            row: tile / tiles.columns,
            column: tile % tiles.columns,
        }
    }
    /// Covers the slots of `slots.changing` with `slots.cover`.
    fn cover_changing(&self, slots: &mut Slots) {
        slots.changing.sort_unstable();
        slots
            .cover
            .cover(slots.changing.iter().map(|&index| self.position(index)));
    }
    /// The unbound bind of slot `index`, clipped to its level.
    pub(crate) fn slot_bind(&self, index: u32) -> vk::SparseImageMemoryBind {
        self.rectangle_bind(&Rectangle::tile(self.position(index)))
    }
    /// The unbound bind of `rectangle`, clipped to its level.
    fn rectangle_bind(&self, rectangle: &Rectangle) -> vk::SparseImageMemoryBind {
        let level = &self.levels[rectangle.level as usize];
        let x = rectangle.columns.start * self.granularity[0];
        let y = rectangle.rows.start * self.granularity[1];
        vk::SparseImageMemoryBind::default()
            .subresource(vk::ImageSubresource {
                aspect_mask: self.aspect,
                mip_level: rectangle.level,
                array_layer: rectangle.layer,
            })
            .offset(vk::Offset3D {
                x: x as i32,
                y: y as i32,
                z: 0,
            })
            .extent(vk::Extent3D {
                width: (rectangle.columns.end * self.granularity[0]).min(level.extent[0]) - x,
                height: (rectangle.rows.end * self.granularity[1]).min(level.extent[1]) - y,
                depth: 1,
            })
    }
}
impl Slots {
    /// Stores `binding` in an unused place, or a new one, and returns its
    /// index.
    fn add_binding(&mut self, binding: Binding) -> u32 {
        if let Some(index) = self.unused.pop() {
            self.bindings[index as usize] = binding;
            return index;
        }
        self.bindings.push(binding);
        // At most one binding per slot, and slots count below `UNBOUND`.
        (self.bindings.len() - 1) as u32
    }
}
impl Drop for SparseImage {
    fn drop(&mut self) {
        // The image is destroyed before its memory, so no bind names these;
        // they may hold its data.
        let slots = self.slots.get_mut().unwrap();
        self.pool.free_written(
            self.heap,
            slots
                .bindings
                .iter()
                .filter(|binding| binding.bound != 0)
                .map(|binding| binding.tiles.clone()),
        );
    }
}

/// Whether `error` is the device or host running out of memory, which
/// leaves a tile unbound instead of failing the residency change.
pub(crate) fn out_of_memory(error: &Error) -> bool {
    matches!(
        error,
        Error::Vulkan(
            vk::Result::ERROR_OUT_OF_DEVICE_MEMORY | vk::Result::ERROR_OUT_OF_HOST_MEMORY
        )
    )
}

impl MipTail {
    /// Memory for the mip tail of each layer, or of the whole image when the
    /// layers share one, and its binds; none when every level is tiled. Sub-allocated from
    /// `mip_pool` when available so sparse mip tails share pooled `VkDeviceMemory` blocks instead
    /// of adding one `VkDeviceMemory` allocation per sparse image.
    fn new(
        device: &Arc<Device>,
        mip_pool: Option<Arc<super::NativeMemoryPool>>,
        policy: crate::allocation_policy::MemoryPolicy,
        requirements: vk::MemoryRequirements,
        sparse: &vk::SparseImageMemoryRequirements,
        info: super::ImageInfo,
    ) -> Result<Option<Self>> {
        if sparse.image_mip_tail_first_lod >= info.mip_levels || sparse.image_mip_tail_size == 0 {
            return Ok(None);
        }
        let single = sparse
            .format_properties
            .flags
            .contains(vk::SparseImageFormatFlags::SINGLE_MIPTAIL);
        let count = if single { 1 } else { info.layers };
        let size = sparse.image_mip_tail_size;
        let total = size
            .checked_mul(u64::from(count))
            .ok_or(Error::Unsupported("sparse mip tail extent"))?;
        let tail_reqs = vk::MemoryRequirements {
            size: total,
            alignment: requirements.alignment,
            memory_type_bits: requirements.memory_type_bits,
        };
        let (memory_handle, base_offset, owner) = if let Some(pool) = mip_pool {
            let (memory, _, slice) = pool.allocate_image_in_bucket(
                tail_reqs,
                crate::memory_pool::BlockBucket::SparseMetadata,
            )?;
            slice.commit_binding();
            let offset = slice.offset();
            (memory, offset, MipTailMemory::Pooled(slice))
        } else {
            let info = vk::MemoryAllocateInfo::default()
                .allocation_size(total)
                .memory_type_index(policy.select(
                    device,
                    tail_reqs,
                    vk::MemoryPropertyFlags::DEVICE_LOCAL,
                )?);
            let memory = MemoryBlock::new(device.clone(), &info, false, Growth::Required)?;
            let handle = memory.memory;
            (handle, 0, MipTailMemory::Dedicated(memory))
        };
        let binds = (0..u64::from(count))
            .map(|layer| {
                vk::SparseMemoryBind::default()
                    .resource_offset(
                        sparse.image_mip_tail_offset + layer * sparse.image_mip_tail_stride,
                    )
                    .size(size)
                    .memory(memory_handle)
                    .memory_offset(base_offset + layer * size)
            })
            .collect();
        Ok(Some(Self {
            _memory: owner,
            binds,
        }))
    }
}
