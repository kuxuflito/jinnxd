use super::*;
use crate::{
    DepthStencilMode, MappingKind, SwizzleComponent, TextureInfo, TextureTarget,
    image::TextureSearchFlags, lookup_texture_format,
};
use jinnxd_memory::GuestMemory;
use jinnxd_vulkan::{Device, Instance};
use std::sync::Arc;

#[path = "../../tests/common/mod.rs"]
mod common;
#[path = "../../tests/common/gal.rs"]
mod gal;

/// A sparse reservation larger than every test texture.
const SPARSE: u64 = 0x40_0000_0000;
const RESERVED: u64 = 1 << 30;
const PAGES: u64 = 8;

struct Fixture {
    resources: crate::test_support::Resources,
    cpu: u64,
    native: gal::Native,
    _memory: common::ProcessMemory,
    _instance: Arc<Instance>,
}
impl Fixture {
    /// A process of `PAGES` CPU pages and a sparse GPU reservation, or None
    /// on a device without sparse-resident images.
    fn new() -> Option<Self> {
        Self::with_pages(PAGES)
    }

    /// As [`Self::new`], with `pages` CPU pages.
    fn with_pages(pages: u64) -> Option<Self> {
        let instance = Instance::new(&[], true).unwrap();
        let (device, queue) = Device::headless(&instance).unwrap();
        if !device.capabilities().sparse_resident_images {
            return None;
        }
        let mut native = gal::Native::new(device, queue);
        let (memory, cpu) = common::process(pages);
        let resources =
            crate::test_support::Resources::new(native.take_producer(), memory.retained_owner())
                .unwrap();
        resources
            .address_space()
            .lock()
            .unwrap()
            .reserve_sparse(SPARSE, RESERVED)
            .unwrap();
        Some(Self {
            resources,
            cpu,
            native,
            _memory: memory,
            _instance: instance,
        })
    }

    /// Maps the GPU page at `gpu` to CPU page `page`, filled with `fill`.
    fn map(&self, gpu: u64, page: u64, fill: &[u8]) {
        let cpu = self.cpu + page * PAGE_SIZE;
        let bytes = fill.repeat(PAGE_SIZE as usize / fill.len());
        self.resources.memory.cpu_view().write(cpu, &bytes).unwrap();
        self.resources
            .address_space()
            .lock()
            .unwrap()
            .map(gpu, cpu, PAGE_SIZE, MappingKind::PITCH)
            .unwrap();
    }

    fn unmap(&self, gpu: u64) {
        self.resources
            .address_space()
            .lock()
            .unwrap()
            .unmap(gpu, PAGE_SIZE)
            .unwrap();
    }

    fn texture(&mut self, info: TextureInfo) -> TextureId {
        let maps = self.resources.read_view();
        let texture = self
            .resources
            .textures
            .find_or_create_texture(
                Some(&maps),
                TextureSearchFlags::NONE,
                info,
                None,
                None,
                &self.resources.channel.sync,
            )
            .unwrap()
            .unwrap();
        self.synchronize(texture);
        texture
    }

    fn synchronize(&mut self, texture: TextureId) {
        self.resources
            .textures
            .synchronize_memory(texture, &self.resources.channel.sync)
            .unwrap();
    }

    /// Translates the texture's range again, as a remap reaching its pool
    /// entry does, and synchronizes it.
    fn remap(&mut self, texture: TextureId) {
        let maps = self.resources.read_view();
        let entry = self.resources.textures.texture(texture).unwrap();
        let range = maps
            .physical_regions(entry.info().gpu_address, entry.size())
            .unwrap();
        assert!(
            self.resources
                .textures
                .update_mapping(texture, range)
                .unwrap()
        );
        self.synchronize(texture);
    }

    /// The host data of `[layer, level]` of the texture.
    fn slice(&self, texture: TextureId, layer: u32, level: u32) -> Vec<u8> {
        let entry = self.resources.textures.texture(texture).unwrap();
        assert!(entry.is_sparse_resident());
        self.native
            .renderer
            .with_texture_data(
                entry.host_texture().unwrap(),
                Some([layer, level]),
                <[u8]>::to_vec,
            )
            .unwrap()
    }
}

/// A block-linear 2D texture at the reservation's start, with GOB blocks of 16.
fn info(format: crate::TextureFormatInfo, size: i32, layers: i32, levels: i32) -> TextureInfo {
    TextureInfo {
        gpu_address: SPARSE,
        width: size,
        height: size,
        depth_or_layers: layers,
        levels,
        samples_in_x: 1,
        samples_in_y: 1,
        stride: 0,
        is_linear: false,
        gob_blocks_y: 16,
        gob_blocks_z: 1,
        gob_blocks_tile_x: 1,
        gob: jinnxd_texture::GobArrangement::Tegra,
        target: if layers > 1 {
            TextureTarget::Texture2DArray
        } else {
            TextureTarget::Texture2D
        },
        format,
        depth_stencil_mode: DepthStencilMode::Depth,
        swizzle: [
            SwizzleComponent::Red,
            SwizzleComponent::Green,
            SwizzleComponent::Blue,
            SwizzleComponent::Alpha,
        ],
        layer_stride: 0,
        invalid_format: None,
    }
}

/// A 16384x16384 R8 texture of 7 levels: 341 MiB of host image.
fn r8() -> (TextureInfo, TextureLayout) {
    let info = info(lookup_texture_format(0x2491d, false).unwrap(), 16384, 1, 7);
    let layout = TextureLayout::new(info.layout_descriptor().unwrap()).unwrap();
    (info, layout)
}

/// The GPU address of page `page` of level 5 of the R8 texture, a 512x512
/// level whose columns of GOB blocks are 64 texels wide and two pages long.
fn level_5_page(layout: &TextureLayout, page: u64) -> u64 {
    SPARSE + layout.mips()[5].guest_offset as u64 + page * PAGE_SIZE
}

/// Whether each texel of the 512-texel-wide R8 `slice` reads the value of
/// the area of `areas` that holds it, and zero outside every area.
fn holds(slice: &[u8], areas: &[(Range<usize>, Range<usize>, u8)]) -> bool {
    slice.chunks_exact(512).enumerate().all(|(y, row)| {
        row.iter().enumerate().all(|(x, &texel)| {
            let expected = areas
                .iter()
                .find(|(xs, ys, _)| xs.contains(&x) && ys.contains(&y))
                .map_or(0, |area| area.2);
            texel == expected
        })
    })
}

/// A load binds the tiles of the mapped pages and keeps their data, and a
/// page a remap maps later loads alone: the page loaded before is not read
/// again although its guest bytes changed without a tracked write.
#[test]
#[ignore = "requires headless Vulkan with sparse residency"]
fn sparse_texture_loads_its_mapped_pages_alone() {
    let Some(mut f) = Fixture::new() else {
        return;
    };
    let (info, layout) = r8();
    // The upper half of GOB column 0 of level 5.
    f.map(level_5_page(&layout, 0), 0, &[0x5a]);
    let texture = f.texture(info);
    assert!(holds(&f.slice(texture, 0, 5), &[(0..64, 0..64, 0x5a)]));
    f.resources
        .memory
        .device_view()
        .write_untracked(f.cpu, &[0x11; PAGE_SIZE as usize])
        .unwrap();
    // The upper half of GOB column 1.
    f.map(level_5_page(&layout, 2), 1, &[0xa5]);
    f.remap(texture);
    assert!(holds(
        &f.slice(texture, 0, 5),
        &[(0..64, 0..64, 0x5a), (64..128, 0..64, 0xa5)]
    ));
}

/// A huge Switch 1 texture whose every page maps binds all its memory, as
/// any other texture does.
#[test]
#[ignore = "requires headless Vulkan with sparse residency"]
fn fully_mapped_huge_texture_is_not_sparse_resident() {
    let Some(mut f) = Fixture::new() else {
        return;
    };
    let (info, layout) = r8();
    let span = PAGES * PAGE_SIZE;
    for offset in (0..layout.guest_size() as u64).step_by(span as usize) {
        f.resources
            .address_space()
            .lock()
            .unwrap()
            .map(SPARSE + offset, f.cpu, span, MappingKind::PITCH)
            .unwrap();
    }
    let texture = f.texture(info);
    let entry = f.resources.textures.texture(texture).unwrap();
    assert!(!entry.is_sparse_resident());
}

/// A huge Switch 2 texture whose every page maps loads page by page: when
/// the guest maps other memory at one of its pages, that page loads alone.
/// The other pages are not read again, although their guest bytes changed
/// without a tracked write.
#[test]
#[ignore = "requires headless Vulkan with sparse residency"]
fn remapped_page_of_a_fully_mapped_texture_loads_alone() {
    /// CPU pages mapped again and again along the texture; one more page
    /// follows them.
    const BACKING: u64 = 2048;
    let Some(mut f) = Fixture::with_pages(BACKING + 1) else {
        return;
    };
    let (mut info, layout) = r8();
    info.gob = jinnxd_texture::GobArrangement::Turing;
    // Past the sparse reservation.
    info.gpu_address = SPARSE + RESERVED;
    let fill = |page: u64| (page % 251) as u8 + 1;
    for page in 0..=BACKING {
        let bytes = [fill(page); PAGE_SIZE as usize];
        let cpu = f.cpu + page * PAGE_SIZE;
        f.resources.memory.cpu_view().write(cpu, &bytes).unwrap();
    }
    let map = |f: &Fixture, offset: u64, page: u64, size: u64| {
        let cpu = f.cpu + page * PAGE_SIZE;
        f.resources
            .address_space()
            .lock()
            .unwrap()
            .map(info.gpu_address + offset, cpu, size, MappingKind::PITCH)
            .unwrap();
    };
    let (size, span) = (layout.guest_size() as u64, BACKING * PAGE_SIZE);
    for offset in (0..size).step_by(span as usize) {
        map(&f, offset, 0, span.min(size - offset));
    }
    let texture = f.texture(info.clone());
    // Each page of the 512x512 level 5 holds half a column of GOB blocks.
    let level = layout.mips()[5].guest_offset as u64;
    let mut areas: Vec<_> = (0..64)
        .map(|page| {
            let (x, y) = ((page % 16) / 2 * 64, page / 16 * 128 + page % 2 * 64);
            let backing = (level / PAGE_SIZE + page as u64) % BACKING;
            (x..x + 64, y..y + 64, fill(backing))
        })
        .collect();
    assert!(holds(&f.slice(texture, 0, 5), &areas));
    f.resources
        .memory
        .device_view()
        .write_untracked(f.cpu, &vec![0xff; span as usize])
        .unwrap();
    map(&f, level + 3 * PAGE_SIZE, BACKING, PAGE_SIZE);
    f.remap(texture);
    areas[3].2 = fill(BACKING);
    assert!(holds(&f.slice(texture, 0, 5), &areas));
}

/// A Switch 2 texture in a sparse reservation loads by page from 128 MiB of
/// host image: an 8192x8192 R16 texture of 5 levels, 170 MiB, binds and
/// loads its one mapped page.
#[test]
#[ignore = "requires headless Vulkan with sparse residency"]
fn reserved_texture_of_170_mib_loads_its_mapped_page_alone() {
    let Some(mut f) = Fixture::new() else {
        return;
    };
    let mut info = info(lookup_texture_format(0x2491b, false).unwrap(), 8192, 1, 5);
    info.gob = jinnxd_texture::GobArrangement::Turing;
    let layout = TextureLayout::new(info.layout_descriptor().unwrap()).unwrap();
    f.map(SPARSE + layout.mips()[4].guest_offset as u64, 0, &[0x5a]);
    let texture = f.texture(info);
    let slice = f.slice(texture, 0, 4);
    let loaded = slice.iter().filter(|&&byte| byte == 0x5a).count();
    assert_eq!(loaded, PAGE_SIZE as usize);
    assert_eq!(
        slice.iter().filter(|&&byte| byte == 0).count(),
        slice.len() - loaded
    );
}

/// A page that unmaps releases its tiles, which read zero from then on, and
/// mapping it again makes it resident and loads it again.
#[test]
#[ignore = "requires headless Vulkan with sparse residency"]
fn unmapped_page_of_a_sparse_texture_reads_zero() {
    let Some(mut f) = Fixture::new() else {
        return;
    };
    let (info, layout) = r8();
    let (first, second) = (level_5_page(&layout, 0), level_5_page(&layout, 1));
    f.map(first, 0, &[0x5a]);
    f.map(second, 1, &[0x3c]);
    let texture = f.texture(info);
    assert!(holds(
        &f.slice(texture, 0, 5),
        &[(0..64, 0..64, 0x5a), (0..64, 64..128, 0x3c)]
    ));
    f.unmap(first);
    f.remap(texture);
    assert!(holds(&f.slice(texture, 0, 5), &[(0..64, 64..128, 0x3c)]));
    f.map(first, 2, &[0x77]);
    f.remap(texture);
    assert!(holds(
        &f.slice(texture, 0, 5),
        &[(0..64, 0..64, 0x77), (0..64, 64..128, 0x3c)]
    ));
}

/// An ASTC array too large for RGBA8 converts to BC7 and is sparse-resident;
/// a load converts the rectangles of its mapped page alone, to the bytes the
/// CPU decoder and BC7 encoder give.
#[test]
#[ignore = "requires headless Vulkan with sparse residency"]
fn huge_astc_array_samples_its_bc7_rectangles() {
    let Some(mut f) = Fixture::new() else {
        return;
    };
    // 8192x8192 ASTC 8x8 in 4 layers: 1.4 GiB as RGBA8, 357 MiB as BC7.
    let info = info(lookup_texture_format(0x24944, true).unwrap(), 8192, 4, 6);
    let layout = TextureLayout::new(info.layout_descriptor().unwrap()).unwrap();
    // A void-extent block of one color.
    let block = [
        0xfc, 0xfd, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00, 0x40, 0x00, 0x80, 0x00, 0xc0, 0xff,
        0xff,
    ];
    let start = layout.layer_stride() + layout.mips()[5].guest_offset;
    f.map(SPARSE + start as u64, 0, &block);
    let texture = f.texture(info);
    // Level 5 is 256x256 texels with GOB blocks of 4: the page holds two
    // GOB columns, 64 by 256 texels.
    let regions: Vec<_> = layout
        .texel_regions(start..start + PAGE_SIZE as usize)
        .unwrap()
        .collect();
    assert_eq!(regions.len(), 1);
    assert_eq!(
        (regions[0].offset, regions[0].extent),
        ([0, 0, 0], [64, 256, 1])
    );
    let extent = jinnxd_texture::TextureExtent {
        width: 64,
        height: 256,
        depth: 1,
        levels: 1,
        layers: 1,
    };
    let blocks = block.repeat(8 * 32);
    let astc = jinnxd_texture::AstcFormat::new(8, 8).unwrap();
    let expected =
        jinnxd_texture::encode_bc7(extent, &astc.decode(extent, &blocks).unwrap().0).unwrap();
    let slice = f.slice(texture, 1, 5);
    // BC7 rows of 64 blocks; the rectangle is 16 blocks wide.
    for (row, bytes) in slice.chunks_exact(64 * 16).enumerate() {
        let (inside, outside) = bytes.split_at(16 * 16);
        assert_eq!(inside, &expected[row * 256..row * 256 + 256], "row {row}");
        assert!(outside.iter().all(|&byte| byte == 0), "row {row}");
    }
    assert!(f.slice(texture, 0, 5).iter().all(|&byte| byte == 0));
}

/// Entry words of a linear RGBA8 2D texture of `width` by 2 texels at
/// `address`.
fn linear_descriptor(address: u64, width: u32) -> Vec<u8> {
    let swizzle = (2 << 19) | (3 << 22) | (4 << 25) | (5 << 28);
    [
        0x24908 | swizzle,
        address as u32,
        (address >> 32) as u32 | (2 << 21),
        (width * 4) >> 5,
        (width - 1) | (1 << 23),
        1 | (1 << 31),
        0,
        0,
    ]
    .into_iter()
    .flat_map(u32::to_le_bytes)
    .collect()
}

/// A pool entry whose first page is sparse has no texture while nothing of
/// it maps, and gets one at its next lookup once a map changes that.
#[test]
#[ignore = "requires headless Vulkan with sparse residency"]
fn pool_entry_over_a_sparse_first_page_waits_for_a_map() {
    const POOL_PAGE: u64 = 7;
    let Some(mut f) = Fixture::new() else {
        return;
    };
    let pool = f.cpu + POOL_PAGE * PAGE_SIZE;
    f.resources
        .memory
        .cpu_view()
        .write(pool, &linear_descriptor(SPARSE, 8))
        .unwrap();
    f.resources.advance_sequence();
    let lookup = |f: &mut Fixture| {
        let maps = f.resources.read_view();
        f.resources
            .channel
            .pools
            .find_or_create(&mut f.resources.textures, pool, 0)
            .unwrap()
            .get(&mut f.resources.textures, &maps, 0, true)
            .unwrap()
    };
    assert_eq!(lookup(&mut f), None);
    assert_eq!(lookup(&mut f), None);
    f.map(SPARSE, 0, &[9]);
    let texture = lookup(&mut f).unwrap();
    let host = f
        .resources
        .textures
        .texture(texture)
        .unwrap()
        .host_texture()
        .unwrap();
    let data = f
        .native
        .renderer
        .with_texture_data(host, None, <[u8]>::to_vec)
        .unwrap();
    assert_eq!(data, [9; 64]);
}

/// A texture its pool entry released keeps no pool entry. A map into its
/// unmapped part ends its release, so the entry's next lookup translates
/// the range again and loads the mapped page.
#[test]
#[ignore = "requires headless Vulkan with sparse residency"]
fn released_texture_is_not_reused_after_a_map_into_its_hole() {
    const POOL_PAGE: u64 = 7;
    /// Texels in a row of one page.
    const WIDTH: u32 = PAGE_SIZE as u32 / 4;
    let Some(mut f) = Fixture::new() else {
        return;
    };
    let pool = f.cpu + POOL_PAGE * PAGE_SIZE;
    let write_entry = |f: &mut Fixture, entry: &[u8]| {
        f.resources.memory.cpu_view().write(pool, entry).unwrap();
        f.resources.advance_sequence();
    };
    let lookup = |f: &mut Fixture| {
        let maps = f.resources.read_view();
        f.resources
            .channel
            .pools
            .find_or_create(&mut f.resources.textures, pool, 0)
            .unwrap()
            .get(&mut f.resources.textures, &maps, 0, true)
            .unwrap()
    };
    f.map(SPARSE, 0, &[1]);
    let descriptor = linear_descriptor(SPARSE, WIDTH);
    write_entry(&mut f, &descriptor);
    assert!(lookup(&mut f).is_some());
    write_entry(&mut f, &[0; 32]);
    assert_eq!(lookup(&mut f), None);

    f.map(SPARSE + PAGE_SIZE, 1, &[2]);
    write_entry(&mut f, &descriptor);
    let texture = lookup(&mut f).unwrap();
    let host = f
        .resources
        .textures
        .texture(texture)
        .unwrap()
        .host_texture()
        .unwrap();
    let data = f
        .native
        .renderer
        .with_texture_data(host, None, <[u8]>::to_vec)
        .unwrap();
    let (first, second) = data.split_at(PAGE_SIZE as usize);
    assert!(first.iter().all(|&byte| byte == 1));
    assert!(second.iter().all(|&byte| byte == 2));
}

#[derive(Default)]
struct Ordering;
impl crate::TransferOrdering for Ordering {
    fn prepare_dma(&mut self) -> Result<(), crate::TransferError> {
        Ok(())
    }
    fn advance_sequence(&mut self) {}
    fn release_semaphore(&mut self, _: crate::TransferRelease) -> Result<(), crate::TransferError> {
        Ok(())
    }
}

/// The GPU address of the blit source, outside the sparse reservation.
const SOURCE: u64 = 0x10_0000_0000;
/// The blocks the blits write, from the first to past the last: columns 8
/// to 24 and rows 4 to 12.
const WRITTEN: [i32; 4] = [8, 4, 24, 12];

/// A GPU address outside the reservation that maps the memory of the
/// blitted level again.
const ALIAS: u64 = 0x20_0000_0000;

/// Where a blit addresses the level it writes.
#[derive(Clone, Copy, Debug)]
enum Destination {
    /// At the texture's own GPU addresses.
    Texture,
    /// At `ALIAS`, which maps the same memory.
    Alias,
}

/// When the sparse-resident texture of a blit is created.
#[derive(Clone, Copy, Debug)]
enum Order {
    /// Before the guest maps the pages the blit writes; the remap the
    /// mapping queued reaches the texture after the blit.
    TextureFirst,
    /// At a lookup after the blit, which found no texture to write.
    BlitFirst,
}

/// Whether ASTC conversions run on the device at a blit.
#[derive(Clone, Copy, Debug)]
enum Conversions {
    Running,
    /// The scratch cannot grow, so conversions stop and run on the CPU.
    Stopped,
}

/// The host data of `level` of `layer` of the texture `info` describes, a
/// level of 32 by 32 blocks of 16 bytes in four pages, after the guest maps
/// those pages filled with `old` and at once blits RGBA32F texels holding
/// `new` blocks into the `WRITTEN` blocks of it through the 2D engine's
/// sink, with the texture created in `order`, at the texture's addresses or
/// at another mapping of its memory, with ASTC `conversions`.
fn blit_blocks(
    info: TextureInfo,
    (layer, level): (u32, u32),
    (old, new): (&[u8], &[u8]),
    (order, destination, conversions): (Order, Destination, Conversions),
) -> Option<Vec<u8>> {
    let mut f = Fixture::new()?;
    // ASTC blocks a GPU command wrote convert on the device once the
    // programs compiled.
    let ready = std::time::Instant::now();
    while info.format.format == jinnxd_vulkan::Format::Astc8x8Srgb
        && !f.native.renderer.astc_conversion_ready()
    {
        assert!(ready.elapsed().as_secs() < 120, "conversion programs");
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    if let Conversions::Stopped = conversions {
        jinnxd_vulkan::fault::fail_once(jinnxd_vulkan::fault::FaultPoint::AstcScratch);
    }
    let layout = TextureLayout::new(info.layout_descriptor().unwrap()).unwrap();
    let start = SPARSE
        + (layer as usize * layout.layer_stride() + layout.mips()[level as usize].guest_offset)
            as u64;
    let texture = match order {
        // The texture exists before the level maps, over a page of layer 0.
        Order::TextureFirst => {
            f.map(SPARSE, 5, &[0]);
            Some(f.texture(info.clone()))
        }
        Order::BlitFirst => None,
    };
    for page in 0..4 {
        f.map(start + page * PAGE_SIZE, page, old);
        f.map(ALIAS + page * PAGE_SIZE, page, old);
    }
    let target = match destination {
        Destination::Texture => start,
        Destination::Alias => ALIAS,
    };
    f.map(SOURCE, 4, new);
    let surface = |address, width, linear| crate::TwodSurface {
        surface: crate::CopySurface {
            address,
            width,
            height: if linear { 8 } else { 32 },
            depth: 1,
            pitch: if linear { 16 * 16 } else { 0 },
            linear,
            gob_y: if linear { 1 } else { 16 },
            gob_z: 1,
            gob: jinnxd_texture::GobArrangement::Tegra,
            x: 0,
            y: 0,
            bytes_per_pixel: 16,
        },
        format: 0xc0,
        memory_layout: 0,
    };
    let maps = f.resources.read_view();
    let mut ordering = Ordering;
    let resources = &mut f.resources;
    let mut sink = crate::NativeTransferSink {
        memory: &resources.channel.memory,
        maps: &maps,
        buffers: &mut resources.buffers,
        gal: &mut resources.renderer_resources.gal,
        textures: &mut resources.textures,
        sync: &resources.channel.sync,
        ordering: &mut ordering,
        fast_2d_copy: false,
    };
    crate::TransferSink::blit(
        &mut sink,
        &crate::TwodBlit {
            source: surface(SOURCE, 16, true),
            destination: surface(target, 32, false),
            source_region: [0, 0, 16, 8],
            destination_region: WRITTEN,
            linear_filter: false,
        },
    )
    .unwrap();
    let Some(texture) = texture else {
        let texture = f.texture(info);
        return Some(f.slice(texture, layer, level));
    };
    // The pool's remap the mapping queued comes after the blit.
    let entry = f.resources.textures.texture(texture).unwrap();
    let range = maps
        .physical_regions(entry.info().gpu_address, entry.size())
        .unwrap();
    if range != *entry.range() {
        assert!(f.resources.textures.update_mapping(texture, range).unwrap());
    }
    f.synchronize(texture);
    Some(f.slice(texture, layer, level))
}

/// Every order of creation and blit, at each address of the level, with
/// conversions running.
fn cases() -> impl Iterator<Item = (Order, Destination, Conversions)> {
    [Order::TextureFirst, Order::BlitFirst]
        .into_iter()
        .flat_map(|order| {
            [Destination::Texture, Destination::Alias].map(|at| (order, at, Conversions::Running))
        })
}

/// Whether block `(x, y)` of a level of 32 by 32 blocks is one the blits
/// write.
fn written(x: usize, y: usize) -> bool {
    let [left, top, right, bottom] = WRITTEN.map(|n| n as usize);
    (left..right).contains(&x) && (top..bottom).contains(&y)
}

/// A void-extent ASTC block of one colour.
fn void_extent(colour: [u8; 8]) -> Vec<u8> {
    [[0xfc, 0xfd, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff], colour].concat()
}

/// A blit whose RGBA32F texels hold ASTC blocks, into a region of a huge
/// ASTC array, writes that region as BC7 on the device, whether the array
/// exists at the blit or is created later, at the array's addresses or at
/// another mapping of its memory: the level reads as the CPU
/// decoder and BC7 encoder give for the guest blocks with the written ones
/// in place.
#[test]
#[ignore = "requires headless Vulkan with sparse residency"]
fn blit_of_astc_blocks_lands_as_bc7_in_a_sparse_array() {
    let old = void_extent([0, 0, 0, 0, 0, 0, 0, 0xff]);
    let new = void_extent([0, 0x40, 0, 0x80, 0, 0xc0, 0xff, 0xff]);
    // Level 5 of 8192x8192 ASTC 8x8 is 256x256 texels, 32 by 32 blocks.
    let info = info(lookup_texture_format(0x24944, true).unwrap(), 8192, 4, 6);
    let blocks: Vec<u8> = (0..32 * 32)
        .flat_map(|n| {
            if written(n % 32, n / 32) {
                new.clone()
            } else {
                old.clone()
            }
        })
        .collect();
    let extent = jinnxd_texture::TextureExtent {
        width: 256,
        height: 256,
        depth: 1,
        levels: 1,
        layers: 1,
    };
    let astc = jinnxd_texture::AstcFormat::new(8, 8).unwrap();
    let expected =
        jinnxd_texture::encode_bc7(extent, &astc.decode(extent, &blocks).unwrap().0).unwrap();
    // Conversions that stop read the written blocks back and convert them on
    // the CPU.
    let stopped = (Order::BlitFirst, Destination::Texture, Conversions::Stopped);
    for case in cases().chain([stopped]) {
        let Some(slice) = blit_blocks(info.clone(), (1, 5), (&old, &new), case) else {
            return;
        };
        assert!(slice == expected, "{case:?}");
    }
}

/// A blit of BC6H blocks into a region of a sparse-resident BC6H array
/// copies them into that region as they are, whether the array exists at
/// the blit or is created later, and whether the blit addresses the array
/// or another mapping of its memory.
#[test]
#[ignore = "requires headless Vulkan with sparse residency"]
fn blit_of_bc6h_blocks_lands_in_a_sparse_array() {
    let (old, new) = ([0x11; 16], [0xa7; 16]);
    // Level 6 of 8192x8192 BC6H is 128x128 texels, 32 by 32 blocks.
    let info = info(lookup_texture_format(0x7ff91, false).unwrap(), 8192, 4, 7);
    for case in cases() {
        let Some(slice) = blit_blocks(info.clone(), (2, 6), (&old, &new), case) else {
            return;
        };
        for (n, block) in slice.chunks_exact(16).enumerate() {
            let expected = if written(n % 32, n / 32) { new } else { old };
            assert_eq!(block, expected, "{case:?} block {n}");
        }
    }
}
