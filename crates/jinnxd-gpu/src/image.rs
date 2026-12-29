//! Guest textures, their groups and tracking handles, and texture caches.
mod auto_delete_cache;
mod guest_image;
mod host;
mod host_copy;
mod released_textures;
mod sparse_blocks;
mod texture;
mod texture_arena;
pub(crate) mod texture_cache;
pub(crate) mod texture_compatibility;
mod texture_group;
#[expect(
    unsafe_code,
    reason = "sync handlers guarantee thread-independent destruction"
)]
mod texture_group_handle;
mod texture_shared;
mod texture_tiles;

pub use guest_image::{
    DeclaredViews, FinalizedPools, GpuLoad, GuestImage, GuestImages, ImagePageMapping,
    ImageTracking, LargeLevelConversion, LargeLevels, LoadedBytes, OpenSaves, PageMark, PageMarks,
    PendingEvictionSave, PendingLoad, PitchCopy, PoolAddress, PoolRegistration, RawBlockCopy,
    ReplacedTexels, StagedRead, StagedWriteBack, SurfaceSave, UnsentWrites, ViewUse,
    VirtualInitialLoad, WriteBatch, WrittenLoads, for_each_difference,
    sampled_view as guest_sampled_view,
};
pub(crate) use host::{HostTexture, converted_native_info};
pub(crate) use texture::{Texture, sampled_view_info};
pub(crate) use texture_arena::TextureId;
pub use texture_cache::TextureCacheError;
pub(crate) use texture_cache::{TextureCache, TextureCacheShared};
pub(crate) use texture_compatibility::TextureSearchFlags;
pub(crate) use texture_group::TextureGroup;
pub(crate) use texture_shared::{TexturePoolOwner, TextureShared};
pub(crate) use texture_tiles::WrittenTexels;

use crate::host_sync::SyncState;
use jinnxd_kernel::{DeviceMemoryView, RetainedProcessMemory};
use jinnxd_memory::{GuestMemoryError, MultiRange, WrittenRuns};
use jinnxd_texture::{DIVIDE_BYTES, PIECE_BYTES};
use jinnxd_vulkan::{
    gal::{ImageHelper, ThreadedRenderer},
    graphics::ImageHelperKind,
};
use std::{ops::Range, sync::Arc};

use crate::tracking_ids::{HOST_DRIVER_BUFFER_RESOURCE, TEXTURE_RESOURCE, WATCH_RESOURCE};

/// Renderer, memory and synchronization shared by one process's textures.
#[derive(Clone)]
pub(crate) struct TextureContext {
    pub(crate) renderer: ThreadedRenderer,
    pub(crate) memory: RetainedProcessMemory,
    pub(crate) sync: Arc<SyncState>,
    /// The process's stores through device addresses not applied yet.
    pub(crate) address_stores: Arc<crate::buffers::AddressStores>,
    helpers: Vec<ImageHelper>,
    res_scale: crate::render_scale::RenderScale,
    conversion: crate::TextureConversion,
    /// Where the textures' ASTC converts to BC7.
    astc_recompression: crate::texture_upload::AstcRecompression,
}

impl TextureContext {
    pub(crate) fn helper(&self, kind: ImageHelperKind) -> Option<ImageHelper> {
        self.helpers
            .iter()
            .find(|helper| helper.kind() == kind)
            .cloned()
    }

    pub(crate) fn res_scale(&self) -> f32 {
        self.res_scale.get()
    }

    /// The context of the emulated renderer's textures, whose ASTC converts as the user's
    /// recompression setting in `conversion` asks.
    pub(crate) fn new(
        renderer: ThreadedRenderer,
        memory: RetainedProcessMemory,
        sync: Arc<SyncState>,
        address_stores: Arc<crate::buffers::AddressStores>,
        helpers: Vec<ImageHelper>,
        res_scale: crate::render_scale::RenderScale,
        conversion: crate::TextureConversion,
    ) -> Self {
        Self {
            renderer,
            memory,
            sync,
            address_stores,
            helpers,
            res_scale,
            conversion,
            astc_recompression: crate::texture_upload::AstcRecompression::from_setting(
                conversion.recompression,
            ),
        }
    }

    /// This context for the host driver's images, whose ASTC converts to BC7 wherever the
    /// device samples it.
    pub(crate) fn for_host_driver(&self) -> Self {
        Self {
            astc_recompression: crate::texture_upload::AstcRecompression::WhereSupported,
            ..self.clone()
        }
    }

    pub(crate) fn astc_recompression(&self) -> crate::texture_upload::AstcRecompression {
        self.astc_recompression
    }

    /// Where ASTC textures convert: on the GPU when the policy asks for it
    /// and the renderer's conversion programs are ready.
    pub(crate) fn astc_converter(&self) -> crate::texture_upload::AstcConverter {
        if self.conversion.gpu_astc_conversion && self.renderer.astc_conversion_ready() {
            crate::texture_upload::AstcConverter::Gpu
        } else {
            crate::texture_upload::AstcConverter::Cpu
        }
    }
}

/// The pieces of the mapped guest bytes at CPU address `cpu` that `bytes`
/// takes, each with its address.
fn pieces(cpu: u64, bytes: &mut [u8]) -> impl Iterator<Item = (u64, &mut [u8])> + Send {
    (cpu..)
        .step_by(PIECE_BYTES)
        .zip(bytes.chunks_mut(PIECE_BYTES))
}

/// Which threads read guest bytes.
#[derive(Clone, Copy)]
enum ReadOn {
    /// The calling thread alone.
    Caller,
    /// The calling thread and the helpers of [`jinnxd_texture::divide`].
    Threads,
}

impl ReadOn {
    /// The threads of a load's read of `mapped` bytes: a read of
    /// [`DIVIDE_BYTES`] or more divides, as the transfer that follows it
    /// does, since its copy is new memory.
    fn for_load(mapped: usize) -> Self {
        if mapped < DIVIDE_BYTES {
            Self::Caller
        } else {
            Self::Threads
        }
    }
}

/// Waits for the process's pending stores through device addresses, which a read of guest
/// memory must see.
pub(crate) fn wait_for_stores(context: &TextureContext) -> Result<(), TextureCacheError> {
    Ok(context
        .address_stores
        .wait(&context.renderer, &context.memory)?)
}

/// Reads each of `pieces` of mapped guest memory without triggering
/// tracking actions.
fn read_pieces<'a>(
    context: &TextureContext,
    pieces: impl Iterator<Item = (u64, &'a mut [u8])> + Send,
    on: ReadOn,
) -> Result<(), TextureCacheError> {
    wait_for_stores(context)?;
    read_pieces_waited(context, pieces, on)
}

/// `read_pieces` once the caller waited for the pending stores (`wait_for_stores`).
fn read_pieces_waited<'a>(
    context: &TextureContext,
    mut pieces: impl Iterator<Item = (u64, &'a mut [u8])> + Send,
    on: ReadOn,
) -> Result<(), TextureCacheError> {
    let read = |(address, piece): (u64, &mut [u8])| {
        context.memory.device_view().read_untracked(address, piece)
    };
    match on {
        ReadOn::Caller => pieces.try_for_each(read)?,
        ReadOn::Threads => jinnxd_texture::divide(pieces, read)?,
    }
    Ok(())
}

/// Reads the mapped guest bytes at CPU address `cpu` into `output` for a
/// load, without triggering tracking actions.
fn read_mapped(
    context: &TextureContext,
    cpu: u64,
    output: &mut [u8],
) -> Result<(), TextureCacheError> {
    let on = ReadOn::for_load(output.len());
    read_pieces(context, pieces(cpu, output), on)
}

/// The bytes a guest hash reads at a time, through a buffer on the stack.
const HASH_CHUNK_BYTES: usize = 16 * 1024;

/// The xxh3-128 hash of the bytes of `range`, read in place without
/// triggering tracking actions; none when `range` is not one mapped run, which
/// a caller reads with [`read_range_waited`] instead. Equals `xxh3_128` of the
/// bytes [`read_range_waited`] returns. The caller waits for the pending stores
/// first (`wait_for_stores`).
pub(crate) fn hash_range_waited(
    context: &TextureContext,
    range: &MultiRange,
) -> Result<Option<u128>, TextureCacheError> {
    let mut runs = range.sub_ranges();
    let (Some(run), None) = (runs.next(), runs.next()) else {
        return Ok(None);
    };
    if run.is_unmapped() {
        return Ok(None);
    }
    let view = context.memory.device_view();
    let bytes = view.untracked_bytes(run.address, run.size as usize)?;
    let mut hasher = xxhash_rust::xxh3::Xxh3Default::new();
    let mut chunk = [0u8; HASH_CHUNK_BYTES];
    let mut at = 0;
    while at < bytes.len() {
        let end = (at + HASH_CHUNK_BYTES).min(bytes.len());
        let chunk = &mut chunk[..end - at];
        bytes.slice(at..end).read_into(chunk);
        hasher.update(chunk);
        at = end;
    }
    Ok(Some(hasher.digest128()))
}

/// Reads the bytes of `range` for a load, with zeros for its unmapped parts,
/// which the read never writes. Its mapped bytes decide whether it divides.
pub(crate) fn read_range(
    context: &TextureContext,
    range: &MultiRange,
) -> Result<Vec<u8>, TextureCacheError> {
    wait_for_stores(context)?;
    read_range_waited(context, range)
}

/// `read_range` once the caller waited for the pending stores (`wait_for_stores`).
pub(crate) fn read_range_waited(
    context: &TextureContext,
    range: &MultiRange,
) -> Result<Vec<u8>, TextureCacheError> {
    let mapped = range
        .sub_ranges()
        .filter(|sub_range| !sub_range.is_unmapped())
        .map(|sub_range| sub_range.size as usize)
        .sum();
    read_range_on(context, range, ReadOn::for_load(mapped))
}

/// Reads the bytes of `range` directly into caller-provided `output` (zeros for unmapped parts),
/// avoiding an intermediate heap allocation, once the caller waited for pending stores.
pub(crate) fn read_into_waited(
    context: &TextureContext,
    range: &MultiRange,
    output: &mut [u8],
) -> Result<(), TextureCacheError> {
    debug_assert_eq!(output.len() as u64, range.size());
    let mut mapped_bytes = 0usize;
    let mut rest = output;
    let mut mapped_runs = smallvec::SmallVec::<[(u64, &mut [u8]); 4]>::new();
    for sub_range in range.sub_ranges() {
        let (bytes, after) = std::mem::take(&mut rest).split_at_mut(sub_range.size as usize);
        rest = after;
        if sub_range.is_unmapped() {
            bytes.fill(0);
        } else {
            mapped_bytes += bytes.len();
            mapped_runs.push((sub_range.address, bytes));
        }
    }
    read_pieces_waited(
        context,
        mapped_runs
            .into_iter()
            .flat_map(|(address, bytes)| pieces(address, bytes)),
        ReadOn::for_load(mapped_bytes),
    )
}

/// Reads the bytes of `range`, with zeros for its unmapped parts, on the
/// threads `on` names, once the caller waited for the pending stores.
fn read_range_on(
    context: &TextureContext,
    range: &MultiRange,
    on: ReadOn,
) -> Result<Vec<u8>, TextureCacheError> {
    let mut data = crate::texture_upload::zeroed_bytes(range.size() as usize)?.into_vec();
    let mut rest = data.as_mut_slice();
    let mapped = range.sub_ranges().filter_map(|sub_range| {
        let (bytes, after) = std::mem::take(&mut rest).split_at_mut(sub_range.size as usize);
        rest = after;
        (!sub_range.is_unmapped()).then_some((sub_range.address, bytes))
    });
    read_pieces_waited(
        context,
        mapped.flat_map(|(address, bytes)| pieces(address, bytes)),
        on,
    )?;
    Ok(data)
}

/// Where a texture's write-back sends the unmapped parts of its range: the
/// address space whose sparse pages they are and the GPU address of the
/// range's start.
pub(crate) struct SparseWriteback {
    pub(crate) space: crate::GpuAddressSpace,
    pub(crate) address: u64,
}

/// Writes `data` to the mapped parts of `range` without triggering tracking
/// actions, marking the write watches and host driver pool chunks over them,
/// and its unmapped parts through their GPU address in `sparse`, which backs
/// their blocks in a region that backs blocks on write.
pub(crate) fn write_range(
    context: &TextureContext,
    range: &MultiRange,
    data: &[u8],
    sparse: Option<&SparseWriteback>,
) -> Result<(), TextureCacheError> {
    let memory = context.memory.device_view();
    let mut offset = 0;
    for sub_range in range.sub_ranges() {
        let size = sub_range.size as usize;
        let bytes = &data[offset..offset + size];
        if !sub_range.is_unmapped() {
            let (address, size) = (sub_range.address, sub_range.size);
            let below = memory.unsaved_writes_below(address, size, HOST_DRIVER_BUFFER_RESOURCE);
            below.write_over(address..address + size, &mut |part| {
                let bytes = &bytes[offsets(&part, address)];
                crate::code_watch::write_flush(&memory, part.start, bytes)
            })?;
            let written = &(address..address + size);
            signal_over_chunks(&memory, written, &mut |page, each| each(page))?;
        } else if let Some(sparse) = sparse {
            let address = sparse.address + offset as u64;
            sparse.space.write_untracked(&memory, address, bytes)?;
        }
        offset += size;
    }
    Ok(())
}

/// Writes parts of `data` to the mapped parts of `range` without triggering tracking actions, and
/// marks the write watches and host driver pool chunks once over the parts of each mapped range.
/// `parts` gets the bytes of `data` that such a range takes, and calls its second argument with
/// each part to write, from the start of those bytes and in ascending order. It gives the same
/// parts when asked again for some of the bytes. `wrote` gets each part of `data` written, once.
pub(crate) fn write_parts(
    context: &TextureContext,
    range: &MultiRange,
    data: &[u8],
    parts: impl Fn(Range<usize>, &mut dyn FnMut(Range<usize>)),
    mut wrote: impl FnMut(Range<usize>),
) -> Result<(), TextureCacheError> {
    let memory = context.memory.device_view();
    let mut offset = 0;
    for sub_range in range.sub_ranges() {
        let bytes = offset..offset + sub_range.size as usize;
        offset = bytes.end;
        if sub_range.is_unmapped() {
            continue;
        }
        let address = sub_range.address;
        let below =
            memory.unsaved_writes_below(address, sub_range.size, HOST_DRIVER_BUFFER_RESOURCE);
        let mut written: Option<Range<u64>> = None;
        let mut result = Ok(());
        parts(bytes.clone(), &mut |part| {
            let texels = address + part.start as u64..address + part.end as u64;
            let start = written
                .as_ref()
                .map_or(texels.start, |written| written.start);
            written = Some(start..texels.end);
            wrote(bytes.start + part.start..bytes.start + part.end);
            if result.is_ok() {
                result = below.write_over(texels, &mut |texels| {
                    let data = &data[bytes.clone()][offsets(&texels, address)];
                    memory.write_untracked(texels.start, data)
                });
            }
        });
        result?;
        if let Some(written) = written {
            signal_over_chunks(&memory, &written, &mut |page, each| {
                let start = page.start;
                let page = offsets(&page, address);
                let page = bytes.start + page.start..bytes.start + page.end;
                parts(page, &mut |part| {
                    each(start + part.start as u64..start + part.end as u64);
                });
            })?;
            let size = written.end - written.start;
            memory.signal_untracked_write(written.start, size, WATCH_RESOURCE)?;
        }
    }
    Ok(())
}

/// Marks the host driver pool chunks over `range`, in which the caller wrote the bytes that
/// `written` tells, and keeps the bytes from the saves of GPU writes published while it wrote. The
/// chunks are marked before they are checked for such writes, so a write published after the check
/// follows a sync that has the bytes unless that sync came before the mark. The bytes kept are
/// marked again: a sync in between took the mark without them.
fn signal_over_chunks(
    memory: &DeviceMemoryView<'_>,
    range: &Range<u64>,
    written: &mut WrittenRuns<'_>,
) -> Result<(), GuestMemoryError> {
    let (start, size) = (range.start, range.end - range.start);
    memory.signal_untracked_write(start, size, HOST_DRIVER_BUFFER_RESOURCE)?;
    let kept = memory
        .unsaved_writes_below(start, size, HOST_DRIVER_BUFFER_RESOURCE)
        .keep_written(range, written);
    if kept {
        memory.signal_untracked_write(start, size, HOST_DRIVER_BUFFER_RESOURCE)?;
    }
    Ok(())
}

/// The offsets of the addresses `part` from `start`.
fn offsets(part: &Range<u64>, start: u64) -> Range<usize> {
    (part.start - start) as usize..(part.end - start) as usize
}

/// Whether a page of `range` had a GPU write in a host driver pool chunk, saved or not. A
/// write-back that preserves bytes it read there must then leave them out, as the GPU may write
/// them until the write-back ends.
pub(crate) fn chunk_writes_reach(context: &TextureContext, range: &Range<u64>) -> bool {
    let size = range.end - range.start;
    let memory = context.memory.device_view();
    !memory
        .unsaved_writes_below(range.start, size, HOST_DRIVER_BUFFER_RESOURCE)
        .is_empty()
}

/// Runs write tracking actions on `range`, including texture flushes and dirty
/// marks, before a tracked writeback reads and rewrites the region.
pub(crate) fn notify_range(
    context: &TextureContext,
    range: &MultiRange,
) -> Result<(), TextureCacheError> {
    let memory = context.memory.device_view();
    for sub_range in range.sub_ranges().filter(|range| !range.is_unmapped()) {
        memory.notify_write(sub_range.address, sub_range.size)?;
    }
    Ok(())
}

/// The bytes of `range` for a write-back, read on the calling thread, with zeros for its
/// unmapped parts, once the caller waited for the pending stores (`wait_for_stores`).
pub(crate) fn read_guest_waited(
    context: &TextureContext,
    range: &MultiRange,
) -> Result<Vec<u8>, TextureCacheError> {
    read_range_on(context, range, ReadOn::Caller)
}

/// The tracked writable-region transaction shared by whole and slice flushes.
fn writeback_range(
    context: &TextureContext,
    (range, sparse): (&MultiRange, Option<SparseWriteback>),
    tracked: bool,
    convert: impl FnOnce(&mut [u8]) -> Result<(), TextureCacheError>,
) -> Result<(), TextureCacheError> {
    if tracked {
        notify_range(context, range)?;
    }
    // A write-back can run inside a guest thread's fault handler, where no
    // thread is started: its read stays on the calling thread.
    wait_for_stores(context)?;
    let mut region = read_guest_waited(context, range)?;
    convert(&mut region)?;
    write_range(context, range, &region, sparse.as_ref())
}
