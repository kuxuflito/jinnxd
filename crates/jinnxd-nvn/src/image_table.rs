//! Where each texture's host image lies, on the game's threads. A texture gets its image when the
//! game initializes it: the image of an earlier texture at the same GPU address of the same pool
//! with the same guest layout, or a new one. An image keeps its id for its life; its storage, the
//! process memory its bytes live in, is the pool's own for an ordinary or physical pool and is
//! resolved through the mappings for a virtual pool, again whenever a mapping change covers it
//! (`remap`).
//!
//! An image whose bytes are a level and layer range of another image of the pool, with the same
//! block arrangement, is a subresource of that image's surface rather than an image of its own:
//! it shares the surface's host image through views (`Subresource`). A new image that holds an
//! earlier surface's bytes the same way becomes the surface of the earlier one and of its
//! subresources.
use super::{
    formats, guest,
    texture::{self, Description, Texture},
};
use jinnxd_cpu::guest::HostCallFailed;
use jinnxd_gpu::ImagePageMapping;
use std::collections::{BTreeMap, HashMap};

/// Where an image's bytes are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Backing {
    Storage(Storage),
    /// A reserved virtual texture whose mapped pieces reach the image separately.
    Paged,
    /// Before the reservation's first explicit map, GPU writes supply its backing.
    BeforeTiles,
    /// Some byte of the image's virtual range is mapped to no physical pool.
    Unmapped,
    /// The image's virtual range maps to pieces of physical storage that do not continue one
    /// another.
    Discontiguous,
}
impl Backing {
    /// Whether mapped pieces, or GPU writes before the first map, back the image rather than
    /// one storage range.
    pub(crate) const fn is_paged(&self) -> bool {
        matches!(self, Self::Paged | Self::BeforeTiles)
    }
}
/// Process memory holding an image's bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Storage {
    /// The pool whose storage holds the bytes: the image's own pool, or the physical pool its
    /// virtual range maps to.
    pub(crate) pool: u32,
    /// The number of that pool's registration.
    pub(crate) registration: std::num::NonZeroU64,
    pub(crate) address: u64,
    /// Whether NVN gives the game a CPU mapping of the backing pool.
    pub(crate) cpu_mappable: bool,
}
impl Storage {
    /// The storage's address with the pool registration that holds it.
    pub(crate) fn pool_address(self) -> jinnxd_gpu::PoolAddress {
        jinnxd_gpu::PoolAddress {
            pool: jinnxd_gpu::PoolRegistration {
                id: self.pool,
                number: self.registration,
            },
            address: self.address,
        }
    }
}
/// A new image the executor learns of before any work that uses it.
pub(crate) struct NewImage {
    pub(crate) id: u32,
    pub(crate) pool: u32,
    /// The GPU address of the image's first byte, its size and the description of the texture
    /// the image was made for.
    pub(crate) address: u64,
    pub(crate) size: u64,
    pub(crate) description: Description,
    pub(crate) backing: Backing,
    pub(crate) pages: Vec<ImagePageMapping>,
    /// The surface this image is a subresource of; none for a surface of its own.
    pub(crate) surface: Option<Subresource>,
    /// The earlier images that become subresources of this one.
    pub(crate) absorbed: Vec<(u32, Subresource)>,
}
/// Where an image's bytes lie in a surface: the surface's image id and the first level and
/// layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Subresource {
    pub(crate) surface: u32,
    pub(crate) level: u32,
    pub(crate) layer: u32,
}

/// An image's storage after a mapping change, applied before submissions made after the call.
/// Work submitted before the call may use either mapping, as the API permits.
pub(crate) struct Rebacking {
    pub(crate) id: u32,
    pub(crate) backing: Backing,
    pub(crate) pages: Vec<ImagePageMapping>,
}

/// Every image's identity by pool and GPU address, and its storage.
#[derive(Default)]
pub(crate) struct ImageTable {
    pools: HashMap<u32, PoolImages>,
    /// Each image's record, by id; id 0 is no image.
    records: Vec<Option<Record>>,
    free: Vec<u32>,
}
#[derive(Default)]
struct PoolImages {
    /// Images by the GPU address they start at.
    placed: BTreeMap<u64, Vec<Placed>>,
    /// The largest image's bytes, which bounds the search for images that start before an
    /// address and reach past it.
    largest: u64,
}
struct Placed {
    layout: LayoutKey,
    end: u64,
    id: u32,
}
struct Record {
    address: u64,
    size: u64,
    backing: Backing,
    description: Description,
    surface: Option<Subresource>,
}

/// What decides whether two textures over the same storage read it the same way: the
/// description with the format reduced to its storage class and without the swizzle and the
/// depth-stencil mode, which views change.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct LayoutKey(Description);
impl LayoutKey {
    pub(crate) fn of(description: &Description) -> Self {
        let mut key = *description;
        key.format = storage_class(description.format);
        key.swizzle = [0; 4];
        key.depth_stencil_mode = 0;
        Self(key)
    }
}
/// Uncompressed color formats of one texel size share a class; a depth or stencil format and a
/// compressed format each are a class of their own.
fn storage_class(format: u32) -> u32 {
    const TEXEL_CLASS: u32 = 0x1000;
    match formats::block(format) {
        Some(block)
            if !formats::DEPTH_STENCIL.contains(&format)
                && block.width == 1
                && block.height == 1 =>
        {
            TEXEL_CLASS | block.bytes
        }
        _ => format,
    }
}

impl ImageTable {
    /// The image of a texture of `description` and `size` bytes at GPU address `address` in
    /// memory pool `pool`, whose bytes are at `backing`, and the new image when it has none yet.
    pub(crate) fn place(
        &mut self,
        pool: u32,
        address: u64,
        size: u64,
        description: &Description,
        (backing, pages): (Backing, Vec<ImagePageMapping>),
    ) -> (u32, Option<NewImage>) {
        let layout = LayoutKey::of(description);
        let images = self.pools.entry(pool).or_default();
        if let Some(placed) = images
            .placed
            .get(&address)
            .and_then(|placed| placed.iter().find(|placed| placed.layout == layout))
        {
            return (placed.id, None);
        }
        let surface = self.containing_surface(pool, address, size, description);
        let id = self.free.pop().unwrap_or_else(|| {
            if self.records.is_empty() {
                self.records.push(None);
            }
            self.records.push(None);
            (self.records.len() - 1) as u32
        });
        let absorbed = match surface {
            Some(_) => Vec::new(),
            None => self.absorb(pool, id, address, size, description),
        };
        let images = self.pools.get_mut(&pool).expect("entered above");
        images.largest = images.largest.max(size);
        images.placed.entry(address).or_default().push(Placed {
            layout,
            end: address + size,
            id,
        });
        self.records[id as usize] = Some(Record {
            address,
            size,
            backing,
            description: *description,
            surface,
        });
        let image = NewImage {
            id,
            pool,
            address,
            size,
            description: *description,
            backing,
            surface,
            absorbed,
            pages,
        };
        (id, Some(image))
    }
    /// The surface of pool `pool` whose bytes hold those of an image of `description` and
    /// `size` bytes at `address` as a level and layer range.
    fn containing_surface(
        &self,
        pool: u32,
        address: u64,
        size: u64,
        description: &Description,
    ) -> Option<Subresource> {
        let images = self.pools.get(&pool)?;
        images
            .placed
            .range(address.saturating_sub(images.largest)..=address)
            .flat_map(|(_, placed)| placed)
            .filter(|placed| placed.end >= address + size)
            .find_map(|placed| {
                let record = self.records[placed.id as usize].as_ref()?;
                if record.surface.is_some() {
                    return None;
                }
                let (level, layer) =
                    subresource(&record.description, record.address, description, address)?;
                Some(Subresource {
                    surface: placed.id,
                    level,
                    layer,
                })
            })
    }
    /// Makes the surfaces of pool `pool` whose bytes the new image `id` holds as a level and
    /// layer range its subresources, with their own subresources, and returns them.
    fn absorb(
        &mut self,
        pool: u32,
        id: u32,
        address: u64,
        size: u64,
        description: &Description,
    ) -> Vec<(u32, Subresource)> {
        let Some(images) = self.pools.get(&pool) else {
            return Vec::new();
        };
        let mut absorbed = Vec::new();
        for placed in images
            .placed
            .range(address..address + size)
            .flat_map(|(_, placed)| placed)
            .filter(|placed| placed.end <= address + size)
        {
            let Some(record) = self.records[placed.id as usize].as_ref() else {
                continue;
            };
            if record.surface.is_some() {
                continue;
            }
            if let Some((level, layer)) =
                subresource(description, address, &record.description, record.address)
            {
                absorbed.push((
                    placed.id,
                    Subresource {
                        surface: id,
                        level,
                        layer,
                    },
                ));
            }
        }
        if absorbed.is_empty() {
            return absorbed;
        }
        // The absorbed surfaces' own subresources move to the new surface too.
        for (index, record) in self.records.iter().enumerate() {
            let Some(Subresource {
                surface,
                level,
                layer,
            }) = record.as_ref().and_then(|record| record.surface)
            else {
                continue;
            };
            if let Some(&(_, at)) = absorbed.iter().find(|(absorbed, _)| *absorbed == surface) {
                let moved = Subresource {
                    surface: id,
                    level: at.level + level,
                    layer: at.layer + layer,
                };
                absorbed.push((index as u32, moved));
            }
        }
        for &(absorbed, subresource) in &absorbed {
            let record = self.records[absorbed as usize]
                .as_mut()
                .expect("an absorbed image");
            record.surface = Some(subresource);
        }
        absorbed
    }
    /// The process memory holding `texture`'s direct backing.
    pub(crate) fn storage(&self, texture: &Texture) -> guest::Result<Storage> {
        self.storage_with_pages(texture, |_| Ok(Backing::Paged))
    }
    /// Resolves paged backing when a texel call needs contiguous process storage.
    pub(crate) fn storage_with_pages(
        &self,
        texture: &Texture,
        resolve: impl FnOnce(u64) -> guest::Result<Backing>,
    ) -> guest::Result<Storage> {
        let backing = self
            .records
            .get(texture.image as usize)
            .and_then(Option::as_ref)
            .map(|record| match record.backing {
                Backing::Paged => resolve(record.size),
                backing => Ok(backing),
            })
            .transpose()?;
        match backing {
            Some(Backing::Storage(storage)) => Ok(storage),
            backing => {
                log::error!(
                    target: "Nvn",
                    "a texture at {:#x} without process storage ({backing:?})",
                    texture.address
                );
                Err(HostCallFailed)
            }
        }
    }
    /// The image id of the surface that holds `texture`'s bytes, its own for a surface.
    pub(crate) fn surface(&self, texture: &Texture) -> u32 {
        self.records
            .get(texture.image as usize)
            .and_then(Option::as_ref)
            .and_then(|record| record.surface)
            .map_or(texture.image, |subresource| subresource.surface)
    }
    /// Resolves the storage of pool `pool`'s images that overlap the GPU address `ranges` again
    /// through `resolve` (GPU address and size to backing), and returns the images whose storage
    /// changed.
    pub(crate) fn remap(
        &mut self,
        pool: u32,
        ranges: &[(u64, u64)],
        resolve: impl Fn(u64, u64) -> Backing,
        page_mappings: impl Fn(u64, std::ops::Range<u64>, &mut Vec<ImagePageMapping>),
    ) -> Vec<Rebacking> {
        let Some(images) = self.pools.get(&pool) else {
            return Vec::new();
        };
        let mut covered = Vec::new();
        for &(start, end) in ranges {
            let overlapping = images
                .placed
                .range(start.saturating_sub(images.largest)..end)
                .flat_map(|(_, placed)| placed)
                .filter(|placed| placed.end > start);
            for placed in overlapping {
                if !covered.contains(&placed.id) {
                    covered.push(placed.id);
                }
            }
        }
        let mut rebackings = Vec::new();
        for id in covered {
            let record = self.records[id as usize].as_mut().expect("a placed image");
            if matches!(record.backing, Backing::Paged | Backing::BeforeTiles) {
                record.backing = Backing::Paged;
                if record.surface.is_none() {
                    let mut pages = Vec::new();
                    for &(start, end) in ranges {
                        let start = start.max(record.address);
                        let end = end.min(record.address + record.size);
                        if start < end {
                            page_mappings(record.address, start..end, &mut pages);
                        }
                    }
                    rebackings.push(Rebacking {
                        id,
                        backing: Backing::Paged,
                        pages,
                    });
                }
                continue;
            }
            let backing = resolve(record.address, record.size);
            if backing == record.backing {
                continue;
            }
            record.backing = backing;
            if record.surface.is_some() {
                continue;
            }
            rebackings.push(Rebacking {
                id,
                backing,
                pages: Vec::new(),
            });
        }
        rebackings
    }
    /// The images of memory pool `pool`, which end with it.
    pub(crate) fn release_pool(&mut self, pool: u32) -> Vec<u32> {
        let Some(images) = self.pools.remove(&pool) else {
            return Vec::new();
        };
        let ids: Vec<u32> = images
            .placed
            .into_values()
            .flatten()
            .map(|placed| placed.id)
            .collect();
        for &id in &ids {
            self.records[id as usize] = None;
        }
        ids
    }
    /// Returns ids only after the executor has retired every use of their images.
    pub(crate) fn recycle(&mut self, ids: &[u32]) {
        self.free.extend_from_slice(ids);
    }
}

/// The first level and layer at which the bytes of an image of `inner` at GPU address
/// `inner_address` lie in an image of `outer` at `outer_address`, with the same block
/// arrangement, format class, samples and flags; none when they do not.
fn subresource(
    outer: &Description,
    outer_address: u64,
    inner: &Description,
    inner_address: u64,
) -> Option<(u32, u32)> {
    let comparable = storage_class(outer.format) == storage_class(inner.format)
        && outer.samples == inner.samples
        && outer.flags == inner.flags
        && !texture::is_pitch(outer)
        && dimensions_fit(outer.target, inner.target);
    if !comparable || inner_address < outer_address {
        return None;
    }
    let (outer_layout, inner_layout) = (texture::layout(outer)?, texture::layout(inner)?);
    let offset = usize::try_from(inner_address - outer_address).ok()?;
    let layer_stride = outer_layout.layer_stride().max(1);
    let (layer, offset) = (offset / layer_stride, offset % layer_stride);
    let inner_layers = texture::layers(inner);
    let layers_fit = if inner_layers == 1 {
        layer < texture::layers(outer) as usize
    } else {
        layer == 0 && inner.levels == outer.levels && inner_layers <= texture::layers(outer)
    };
    let outer_mips = outer_layout.mips();
    let level = outer_mips
        .iter()
        .position(|mip| mip.guest_offset == offset)?;
    let inner_mips = inner_layout.mips();
    let first = &outer_mips[level];
    let texels_fit =
        |index: usize| level_extent(inner, index) == level_extent(outer, level + index);
    let levels_fit = level + inner_mips.len() <= outer_mips.len()
        && (0..inner_mips.len()).all(texels_fit)
        && inner_mips
            .iter()
            .zip(&outer_mips[level..])
            .all(|(inner, outer)| {
                inner.guest_offset + first.guest_offset == outer.guest_offset
                    && inner.width_blocks == outer.width_blocks
                    && inner.height_blocks == outer.height_blocks
                    && inner.depth == outer.depth
                    && inner.gob_blocks_y == outer.gob_blocks_y
                    && inner.gob_blocks_z == outer.gob_blocks_z
                    && inner.row_of_gobs == outer.row_of_gobs
                    && inner.slice_of_gobs == outer.slice_of_gobs
            });
    (layers_fit && levels_fit).then_some((level as u32, layer as u32))
}

/// Whether a texture of target `inner` can view a surface of target `outer`. The host image of
/// a cube surface is cube-compatible, so a cube texture needs one; 2D textures view cube faces.
/// One-dimensional and 3D textures view surfaces of their own dimensionality only.
fn dimensions_fit(outer: u32, inner: u32) -> bool {
    use texture::{TARGET_1D, TARGET_1D_ARRAY, TARGET_3D, TARGET_CUBEMAP, TARGET_CUBEMAP_ARRAY};
    let one_dimensional = |target| matches!(target, TARGET_1D | TARGET_1D_ARRAY);
    let cube = |target| matches!(target, TARGET_CUBEMAP | TARGET_CUBEMAP_ARRAY);
    one_dimensional(outer) == one_dimensional(inner)
        && (outer == TARGET_3D) == (inner == TARGET_3D)
        && (!cube(inner) || cube(outer))
}
/// The texel extent of level `level` of a texture of `description`; the height of a 1D array
/// counts its layers.
fn level_extent(description: &Description, level: usize) -> [u32; 3] {
    let shrink = |extent: u32| (extent >> level).max(1);
    let height = match description.target {
        texture::TARGET_1D_ARRAY => 1,
        _ => shrink(description.height),
    };
    let depth = match description.target {
        texture::TARGET_3D => shrink(description.depth),
        _ => 1,
    };
    [shrink(description.width), height, depth]
}
