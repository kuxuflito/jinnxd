//! CPU access to a texture's texels: `nvnTextureWriteTexels` stores linear texel rows in the
//! texture's storage in its layout, and `nvnTextureReadTexels` loads them from it, as the
//! console's driver does for textures in CPU-mappable pools. The stores and the CPU's own writes,
//! which `nvnTextureFlushTexels` follows, reach the texture's host image when it loads from the
//! storage (`images`). A load reads the storage as the CPU's own loads do, through its tracking,
//! and sees the GPU work the game waited for where the host copies it back to the storage. A load
//! of block-linear storage with GPU writes saves the surface into its storage first, and fails
//! for a surface that has no save rather than return the texels from before the writes.
use super::{
    entries::{Driver, Entry},
    formats,
    guest::{self, Result},
    image_table::Backing,
    objects, texture,
    unsupported::unsupported,
    virtual_pools,
};
use jinnxd_cpu::guest::{HostCall, HostCallFailed};
use std::ops::Range;

pub(crate) const ENTRIES: &[(&str, Entry)] = &[
    (
        "nvnTextureWriteTexels",
        Entry::Call(|call| texels(call, Direction::Write, None)),
    ),
    (
        "nvnTextureWriteTexelsStrided",
        Entry::Call(|call| texels_strided(call, Direction::Write)),
    ),
    (
        "nvnTextureReadTexels",
        Entry::Call(|call| texels(call, Direction::Read, None)),
    ),
    (
        "nvnTextureReadTexelsStrided",
        Entry::Call(|call| texels_strided(call, Direction::Read)),
    ),
    ("nvnTextureFlushTexels", Entry::Call(flush_texels)),
];

/// Whether an access stores the caller's texels in the storage or loads them from it.
#[derive(Clone, Copy, Debug)]
enum Direction {
    Write,
    Read,
}

/// `NVNcopyRegion`: x, y and z offsets, then width, height and depth.
#[derive(Debug)]
struct Region {
    offset: [u32; 3],
    extent: [u32; 3],
}
fn read_region(call: &HostCall<'_>, address: u64) -> Result<Region> {
    let bytes = guest::read_array::<0x18>(call, address)?;
    let value = |index: usize| {
        let value = i32::from_le_bytes(bytes[index * 4..index * 4 + 4].try_into().unwrap());
        u32::try_from(value).map_err(|_| {
            log::error!(target: "Nvn", "a texel region with a negative value");
            HostCallFailed
        })
    };
    Ok(Region {
        offset: [value(0)?, value(1)?, value(2)?],
        extent: [value(3)?, value(4)?, value(5)?.max(1)],
    })
}

/// `nvnTextureFlushTexels(texture, view, region)`: the CPU wrote the texture's storage, which
/// the storage's write tracking has seen.
fn flush_texels(call: &mut HostCall<'_>) -> Result {
    Driver::enter(call);
    Ok(())
}

/// `nvnTexture{Write,Read}TexelsStrided(texture, view, region, data, rowStride, imageStride)`.
fn texels_strided(call: &mut HostCall<'_>, direction: Direction) -> Result {
    let [.., row_stride, image_stride] = guest::arguments::<6>(call);
    texels(call, direction, Some((row_stride, image_stride)))
}

/// `nvnTexture{Write,Read}Texels(texture, view, region, data)`: `strides` are the caller's row
/// and image strides, tightly packed rows of blocks without them.
fn texels(call: &mut HostCall<'_>, direction: Direction, strides: Option<(u64, u64)>) -> Result {
    let driver = Driver::enter(call);
    let [texture, view, region, data] = guest::arguments(call);
    let name = texture::current_name(call, driver, texture)?;
    let (texture, storage, surface) = {
        let objects = driver.objects();
        let texture = objects::found(driver.recording_objects.texture(name), "texture")?;
        let storage = objects.images.storage_with_pages(&texture, |size| {
            let key = objects::found(objects.textures.key(name.id), "texture")?;
            let (backing, _) =
                virtual_pools::backing(&objects.pools, key.pool, key.offset, size, false)?;
            Ok(match backing {
                Backing::Storage(storage) if !storage.cpu_mappable => Backing::Paged,
                backing => backing,
            })
        })?;
        (texture, storage.address, objects.images.surface(&texture))
    };
    let entry = match (direction, strides) {
        (Direction::Write, None) => "nvnTextureWriteTexels",
        (Direction::Write, Some(_)) => "nvnTextureWriteTexelsStrided",
        (Direction::Read, None) => "nvnTextureReadTexels",
        (Direction::Read, Some(_)) => "nvnTextureReadTexelsStrided",
    };
    if let Direction::Read = direction
        && !driver
            .unsaved_surfaces()
            .save([texture.image, surface])
            .map_err(|error| call.fail(error))?
    {
        return Err(call.fail(unsupported(
            entry,
            format!(
                "reading texels the GPU wrote to block-linear storage ({:?})",
                texture.description
            ),
        )));
    }
    let view = match view {
        0 => texture::View::default(),
        view => texture::read_view(call, view)?,
    };
    let region = read_region(call, region)?;
    let Some(Plan {
        mut texels,
        runs,
        caller_rows,
    }) = Plan::of((&texture, storage), &view, &region, (data, strides))
    else {
        return Err(call.fail(unsupported(
            entry,
            format!("{region:?} of {view:?} of {:?}", texture.description),
        )));
    };
    let memory = driver.memory();
    match direction {
        Direction::Write => {
            for (caller, range) in caller_rows {
                guest::read(call, caller, &mut texels[range])?;
            }
            store(call, memory, &runs, &texels)
        }
        Direction::Read => {
            load(call, memory, &runs, &mut texels)?;
            for (caller, range) in caller_rows {
                guest::write(call, caller, &texels[range])?;
            }
            Ok(())
        }
    }
}

/// The texels of a region of a texture, packed image after image, with the storage runs and the
/// caller's rows that hold each packed range.
struct Plan {
    texels: Vec<u8>,
    /// Storage address and packed range of each run of consecutive storage bytes.
    runs: Vec<(u64, Range<usize>)>,
    /// Caller address and packed range of each row of blocks.
    caller_rows: Vec<(u64, Range<usize>)>,
}
impl Plan {
    /// The plan for `region` of `view` of `texture` over its storage at `storage`, with the
    /// caller's texels at `data` and its row and image strides; none for a region the texture
    /// does not hold whole blocks of.
    fn of(
        (texture, storage): (&texture::Texture, u64),
        view: &texture::View,
        region: &Region,
        (data, strides): (u64, Option<(u64, u64)>),
    ) -> Option<Self> {
        let layout = texture::layout(&texture.description)?;
        let block = formats::block(texture.description.format)?;
        let level = u32::from(view.base_level) * u32::from(view.set & texture::VIEW_LEVELS != 0);
        let mip = layout.mips().get(level as usize)?;
        // The z offset is the first slice of a 3D texture and the first layer of the others.
        let three_dimensional = texture.description.target == texture::TARGET_3D;
        let view_layer =
            u32::from(view.first_layer) * u32::from(view.set & texture::VIEW_LAYERS != 0);
        let [x, y] = [
            region.offset[0] / block.width,
            region.offset[1] / block.height,
        ];
        let [columns, rows] = [
            region.extent[0].div_ceil(block.width),
            region.extent[1].div_ceil(block.height),
        ];
        let fits = |start: u32, count: u32, limit: u32| {
            start.checked_add(count).is_some_and(|end| end <= limit)
        };
        // The region starts at a block; storage holds whole blocks, so a region that ends inside
        // one covers it.
        if !fits(x, columns, mip.width_blocks)
            || !fits(y, rows, mip.height_blocks)
            || !region.offset[0].is_multiple_of(block.width)
            || !region.offset[1].is_multiple_of(block.height)
            || region.extent[..2].contains(&0)
        {
            return None;
        }
        // The images written must lie inside the slices of a 3D level or the texture's layers.
        let images = match three_dimensional {
            true => fits(region.offset[2], region.extent[2], mip.depth),
            false => view_layer
                .checked_add(region.offset[2])
                .is_some_and(|first| {
                    fits(
                        first,
                        region.extent[2],
                        texture::layers(&texture.description),
                    )
                }),
        };
        if !images {
            return None;
        }
        let row_bytes = u64::from(columns) * u64::from(block.bytes);
        let (row_stride, image_stride) =
            strides.unwrap_or((row_bytes, row_bytes * u64::from(rows)));
        // The packed texels, image after image; the storage runs and the caller's rows they hold.
        let image_bytes = row_bytes * u64::from(rows);
        let texels = vec![0u8; image_bytes as usize * region.extent[2] as usize];
        let mut runs = Vec::new();
        let mut caller_rows = Vec::new();
        for image in 0..region.extent[2] {
            let (layer, slice) = match three_dimensional {
                true => (view_layer, region.offset[2] + image),
                false => (view_layer + region.offset[2] + image, 0),
            };
            for row_index in 0..rows {
                let caller =
                    data + u64::from(image) * image_stride + u64::from(row_index) * row_stride;
                let packed = (image * rows + row_index) as usize * row_bytes as usize;
                caller_rows.push((caller, packed..packed + row_bytes as usize));
                let start = x as usize * block.bytes as usize;
                layout
                    .row_spans(
                        level,
                        (layer, y + row_index, slice),
                        start..start + row_bytes as usize,
                        |offset, column, run| {
                            let start = packed + column;
                            runs.push((storage + offset as u64, start..start + run));
                        },
                    )
                    .ok()?;
            }
        }
        Some(Self {
            texels,
            runs,
            caller_rows,
        })
    }
}

/// Writes the packed `texels` to their storage `runs`, signalling the write to the tracking over
/// the span the runs cover.
fn store(
    call: &mut HostCall<'_>,
    memory: &jinnxd_kernel::RetainedProcessMemory,
    runs: &[(u64, Range<usize>)],
    texels: &[u8],
) -> Result {
    let (start, end) = span(runs);
    if start >= end {
        return Ok(());
    }
    let view = memory.device_view();
    let stored = view
        .notify_write(start, end - start)
        .and_then(|()| {
            runs.iter().try_for_each(|(address, range)| {
                view.write_untracked(*address, &texels[range.clone()])
            })
        })
        .and_then(|()| view.landed(start, end - start));
    stored.map_err(|error| call.fail(Box::new(error)))
}

/// Reads the packed `texels` from their storage `runs` with one read over the span the runs
/// cover, which signals the span's tracking as the CPU's own loads do.
fn load(
    call: &mut HostCall<'_>,
    memory: &jinnxd_kernel::RetainedProcessMemory,
    runs: &[(u64, Range<usize>)],
    texels: &mut [u8],
) -> Result {
    let (start, end) = span(runs);
    if start >= end {
        return Ok(());
    }
    let mut storage = vec![0u8; (end - start) as usize];
    memory
        .device_view()
        .read_tracked(start, &mut storage)
        .map_err(|error| call.fail(Box::new(error)))?;
    for (address, range) in runs {
        let at = (address - start) as usize;
        texels[range.clone()].copy_from_slice(&storage[at..at + range.len()]);
    }
    Ok(())
}

/// The storage span `runs` cover; empty for no runs.
fn span(runs: &[(u64, Range<usize>)]) -> (u64, u64) {
    runs.iter()
        .fold((u64::MAX, 0), |(start, end), (address, range)| {
            (start.min(*address), end.max(address + range.len() as u64))
        })
}
