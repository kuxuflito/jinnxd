use super::*;
use crate::{
    DepthStencilMode, HostSyncFlags, InlineEngine, MappingKind, NativeTransferSink,
    SwizzleComponent, TextureDescriptor, TransferError, TransferOrdering, TwodEngine, color_format,
    image::{HostTexture, Texture, TextureSearchFlags},
};
use jinnxd_memory::{GuestMemory, PAGE_SIZE};
use jinnxd_vulkan::{Device, Instance};

#[path = "../../tests/common/mod.rs"]
mod common;
#[path = "../../tests/common/gal.rs"]
mod gal;

const GPU: u64 = 0x10_0000;
const PAGES: u64 = 4;

struct Fixture {
    resources: crate::test_support::Resources,
    cpu: u64,
    native: gal::Native,
    _memory: common::ProcessMemory,
    _instance: Arc<Instance>,
}
impl Fixture {
    fn new() -> Self {
        Self::with_pages(PAGES)
    }

    fn with_pages(pages: u64) -> Self {
        let instance = Instance::new(&[], true).unwrap();
        let (device, queue) = Device::headless(&instance).unwrap();
        let mut native = gal::Native::new(device, queue);
        let (memory, cpu) = common::process(pages);
        let resources =
            crate::test_support::Resources::new(native.take_producer(), memory.retained_owner())
                .unwrap();
        resources
            .address_space()
            .lock()
            .unwrap()
            .map(GPU, cpu, pages * PAGE_SIZE, MappingKind::PITCH)
            .unwrap();
        Self {
            resources,
            cpu,
            native,
            _memory: memory,
            _instance: instance,
        }
    }

    /// A linear RGBA8 texture of 8 by 2 texels in page `page`.
    fn info(page: u64) -> TextureInfo {
        TextureInfo {
            gpu_address: GPU + page * PAGE_SIZE,
            width: 8,
            height: 2,
            depth_or_layers: 1,
            levels: 1,
            samples_in_x: 1,
            samples_in_y: 1,
            stride: 32,
            is_linear: true,
            gob_blocks_y: 1,
            gob_blocks_z: 1,
            gob_blocks_tile_x: 1,
            gob: jinnxd_texture::GobArrangement::Tegra,
            target: TextureTarget::Texture2D,
            format: color_format(0xd5),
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

    fn texture(&mut self, info: TextureInfo) -> TextureId {
        self.texture_with(info, TextureSearchFlags::NONE)
    }

    fn texture_with(&mut self, info: TextureInfo, flags: TextureSearchFlags) -> TextureId {
        let maps = self.resources.read_view();
        let texture = self
            .resources
            .textures
            .find_or_create_texture(
                Some(&maps),
                flags,
                info,
                None,
                None,
                &self.resources.channel.sync,
            )
            .unwrap()
            .unwrap();
        self.resources
            .textures
            .synchronize_memory(texture, &self.resources.channel.sync)
            .unwrap();
        texture
    }

    fn entry(&self, texture: TextureId) -> &Texture {
        self.resources.textures.texture(texture).unwrap()
    }

    fn entry_mut(&mut self, texture: TextureId) -> &mut Texture {
        self.resources.textures.texture_mut(texture).unwrap()
    }

    fn signal_modified(&mut self, texture: TextureId) {
        self.resources
            .textures
            .signal_modified(texture, &self.resources.channel.sync)
            .unwrap();
    }

    fn set_scale(&mut self, texture: TextureId, scale: f32) {
        self.resources.textures.set_scale(texture, scale).unwrap();
    }

    fn synchronize(&mut self, texture: TextureId) {
        self.resources
            .textures
            .synchronize_memory(texture, &self.resources.channel.sync)
            .unwrap();
    }

    /// The shared part of the texture, to see when it is released.
    fn shared(&self, texture: TextureId) -> std::sync::Weak<TextureShared> {
        Arc::downgrade(&self.entry(texture).shared)
    }

    /// The tracking handles of the texture's group.
    fn handles(&self, texture: TextureId) -> Vec<Arc<TextureGroupHandle>> {
        self.entry(texture)
            .group()
            .unwrap()
            .layout
            .read()
            .unwrap()
            .handles
            .clone()
    }

    /// Fills the RGBA8 texture with `color` on the GPU, as a draw to it
    /// would, and signals it.
    fn clear(&mut self, texture: TextureId, color: [f32; 4]) {
        let texel = color.map(|value| (value * 255.0).round() as u8);
        self.fill(texture, texel);
        self.signal_modified(texture);
    }

    /// Writes `texel` to every texel of the first level of the RGBA8 texture
    /// on the GPU, without signalling it.
    fn fill(&self, texture: TextureId, texel: [u8; 4]) {
        let renderer = &self.native.renderer;
        let mut view = self.entry(texture).host_texture().unwrap().clone();
        let range = view.subresources();
        if range.level_count > 1 {
            view = renderer
                .create_texture_view(
                    view.texture().clone(),
                    jinnxd_vulkan::graphics::ViewInfo {
                        kind: ash::vk::ImageViewType::TYPE_2D,
                        aspect: range.aspect_mask,
                        mips: range.base_mip_level..range.base_mip_level + 1,
                        layers: range.base_array_layer..range.base_array_layer + 1,
                        components: Default::default(),
                    },
                )
                .unwrap();
        }
        let [width, height, depth] = view.extent();
        let texels = width * height * depth * view.subresources().layer_count;
        renderer
            .set_texture_data(view.id(), texel.repeat(texels as usize).into())
            .unwrap();
    }

    fn publish(&mut self, flags: HostSyncFlags) {
        let sync = self.resources.publish_host_sync(flags).unwrap().unwrap();
        self.native.renderer.wait_sync(sync).unwrap();
    }

    /// A guest CPU read of `size` bytes at `page`, on a thread of its own as
    /// guest threads are.
    fn read(&self, page: u64, size: usize) -> Vec<u8> {
        let memory = self.resources.memory.clone();
        let address = self.cpu + page * PAGE_SIZE;
        std::thread::spawn(move || {
            let mut bytes = vec![0; size];
            memory.cpu_view().read(address, &mut bytes).unwrap();
            bytes
        })
        .join()
        .unwrap()
    }

    fn host_data(&self, texture: TextureId) -> Vec<u8> {
        self.host_slice(texture, None)
    }

    /// The host data of the texture, or of its `[layer, level]` slice.
    fn host_slice(&self, texture: TextureId, selection: Option<[u32; 2]>) -> Vec<u8> {
        let host = self.entry(texture).host_texture().unwrap();
        self.native
            .renderer
            .with_texture_data(host, selection, <[u8]>::to_vec)
            .unwrap()
    }

    fn write(&self, page: u64, bytes: &[u8]) {
        self.resources
            .memory
            .cpu_view()
            .write(self.cpu + page * PAGE_SIZE, bytes)
            .unwrap();
    }
}

/// Texture pool entry words of a linear RGBA8 2D texture at `address`.
fn linear_descriptor(address: u64, width: u32, height: u32, stride: u32) -> [u32; 8] {
    let swizzle = (2 << 19) | (3 << 22) | (4 << 25) | (5 << 28);
    [
        0x24908 | swizzle,
        address as u32,
        (address >> 32) as u32 | (2 << 21),
        stride >> 5,
        (width - 1) | (1 << 23),
        (height - 1) | (1 << 31),
        0,
        0,
    ]
}

fn descriptor_bytes(words: [u32; 8]) -> Vec<u8> {
    words.into_iter().flat_map(u32::to_le_bytes).collect()
}

fn pixels(bytes: &[u8]) -> Vec<[u8; 4]> {
    bytes
        .chunks_exact(4)
        .map(|pixel| pixel.try_into().unwrap())
        .collect()
}

#[derive(Default)]
struct Ordering {
    sequence: u32,
}
impl TransferOrdering for Ordering {
    fn prepare_dma(&mut self) -> Result<(), TransferError> {
        Ok(())
    }
    fn advance_sequence(&mut self) {
        self.sequence += 1;
    }
    fn release_semaphore(&mut self, _: crate::TransferRelease) -> Result<(), TransferError> {
        Ok(())
    }
}

#[test]
#[ignore = "requires headless Vulkan"]
fn lookups_reuse_the_texture_and_its_tracking_handles() {
    let mut f = Fixture::new();
    f.resources
        .memory
        .cpu_view()
        .write(f.cpu, &[7; 64])
        .unwrap();
    let texture = f.texture(Fixture::info(0));
    let tracking = f.handles(texture);
    assert_eq!(f.host_data(texture), [7; 64]);
    f.resources
        .memory
        .cpu_view()
        .write(f.cpu, &[9; 64])
        .unwrap();
    let again = f.texture(Fixture::info(0));
    assert_eq!(texture, again);
    assert_eq!(f.host_data(texture), [9; 64]);
    let current = f.handles(again);
    assert_eq!(tracking.len(), current.len());
    assert!(
        tracking
            .iter()
            .zip(&current)
            .all(|(old, new)| Arc::ptr_eq(old, new))
    );
}

#[test]
#[ignore = "requires headless Vulkan"]
fn gpu_modification_reaches_a_cpu_read() {
    let mut f = Fixture::new();
    let texture = f.texture(Fixture::info(0));
    f.clear(texture, [0.0, 1.0, 0.0, 1.0]);
    f.publish(HostSyncFlags::FORCE);
    let bytes = f.read(0, 64);
    assert!(
        pixels(&bytes)
            .iter()
            .all(|pixel| *pixel == [0, 255, 0, 255])
    );
}

#[test]
#[ignore = "requires headless Vulkan"]
fn gpu_tracking_creates_scaled_flush_storage_on_consumer() {
    let mut f = Fixture::new();
    let mut info = Fixture::info(0);
    info.width = 32;
    info.height = 18;
    info.stride = 128;
    let size = info.stride as usize * info.height as usize;
    f.write(0, &vec![0; size]);
    let texture = f.texture_with(info, TextureSearchFlags::WITH_UPSCALE);
    f.set_scale(texture, 2.0);
    // The fixture bound this thread as the actual GPU producer. There is no
    // sync publication before the tracking read: its complete action must
    // create/copy/read cold storage directly on the render consumer, then
    // reuse that storage for the second access without self-queuing a view.
    for (color, expected) in [
        ([1., 0., 0., 1.], [255, 0, 0, 255]),
        ([0., 1., 0., 1.], [0, 255, 0, 255]),
    ] {
        f.clear(texture, color);
        let mut bytes = vec![0; size];
        f.resources
            .memory
            .cpu_view()
            .read(f.cpu, &mut bytes)
            .unwrap();
        assert!(pixels(&bytes).iter().all(|pixel| *pixel == expected));
        assert!(f.handles(texture).iter().all(|handle| !handle.modified()));
        assert_eq!(f.entry(texture).scale_factor(), 2.0);
    }
}

#[test]
#[ignore = "requires headless Vulkan"]
fn background_scaled_depth_flush_preserves_storage() {
    let mut f = Fixture::new();
    let mut info = Fixture::info(0);
    info.width = 32;
    info.height = 18;
    info.stride = 0;
    info.is_linear = false;
    info.format = crate::threed_formats::depth_format(0xa);
    let layout = jinnxd_texture::TextureLayout::new(info.layout_descriptor().unwrap()).unwrap();
    f.write(0, &vec![0; layout.guest_size()]);
    let texture = f.texture_with(info, TextureSearchFlags::WITH_UPSCALE);
    f.set_scale(texture, 2.0);
    let value = 0.625f32.to_le_bytes();
    f.fill(texture, value);
    f.signal_modified(texture);
    // Block-linear storage starts without the linear readback preference, so
    // this sync does not pre-copy to a flush buffer and blacklist its scale.
    f.publish(HostSyncFlags::FORCE);
    assert_eq!(f.entry(texture).scale_factor(), 2.0);
    // A real off-GPU memory access reaches the existing flushability gate and
    // its checked single-sample adapter. D32 uses native nearest blitting.
    let bytes = f.read(0, layout.guest_size());
    let mut host = vec![0; layout.host_size()];
    layout.linearize(&bytes, &mut host).unwrap();
    assert!(host.chunks_exact(4).all(|texel| texel == value));
    assert_eq!(f.entry(texture).scale_factor(), 2.0);
    assert!(f.handles(texture).iter().all(|handle| !handle.modified()));
}

#[test]
#[ignore = "requires headless Vulkan"]
fn buffered_syncpoint_data_keeps_newer_writes_pending() {
    let mut f = Fixture::new();
    let texture = f.texture(Fixture::info(0));
    // Flushes on guest threads raise the balance that makes syncpoints copy
    // the texture into its flush buffer.
    for _ in 0..2 {
        f.clear(texture, [0.0, 0.0, 1.0, 1.0]);
        f.publish(HostSyncFlags::FORCE);
        f.read(0, 64);
    }
    f.clear(texture, [1.0, 0.0, 0.0, 1.0]);
    f.publish(HostSyncFlags::SYNCPOINT);
    f.clear(texture, [0.0, 1.0, 0.0, 1.0]);
    // The guest sees the state of its syncpoint; the newer write stays
    // modified instead of being cleared by the older data.
    assert!(
        pixels(&f.read(0, 64))
            .iter()
            .all(|pixel| *pixel == [255, 0, 0, 255])
    );
    assert!(f.handles(texture).iter().all(|handle| handle.modified()));
    f.publish(HostSyncFlags::SYNCPOINT);
    assert!(
        pixels(&f.read(0, 64))
            .iter()
            .all(|pixel| *pixel == [0, 255, 0, 255])
    );
    assert!(f.handles(texture).iter().all(|handle| !handle.modified()));
}

#[test]
#[ignore = "requires headless Vulkan"]
fn unmapped_texture_no_longer_writes_back() {
    let mut f = Fixture::new();
    f.resources
        .memory
        .cpu_view()
        .write(f.cpu, &[5; 64])
        .unwrap();
    let texture = f.texture(Fixture::info(0));
    f.clear(texture, [1.0, 1.0, 1.0, 1.0]);
    f.resources
        .address_space()
        .lock()
        .unwrap()
        .unmap(GPU, PAGE_SIZE)
        .unwrap();
    assert_eq!(f.read(0, 64), [5; 64]);
}

#[test]
#[ignore = "requires headless Vulkan"]
fn twod_copy_writes_the_destination_and_keeps_untouched_texels() {
    let mut f = Fixture::new();
    let view = f.resources.memory.cpu_view();
    view.write(f.cpu, &[71; 64]).unwrap();
    view.write(f.cpu + PAGE_SIZE, &[3; 64]).unwrap();
    let maps = f.resources.read_view();
    let mut ordering = Ordering::default();
    let mut engine = TwodEngine::new(crate::GpuArchitecture::Maxwell);
    {
        let resources = &mut f.resources;
        let mut sink = NativeTransferSink {
            memory: &resources.channel.memory,
            maps: &maps,
            buffers: &mut resources.buffers,
            gal: &mut resources.renderer_resources.gal,
            textures: &mut resources.textures,
            sync: &resources.channel.sync,
            ordering: &mut ordering,
            fast_2d_copy: false,
        };
        for (base, address) in [(0x200, GPU + PAGE_SIZE), (0x230, GPU)] {
            for (offset, value) in [
                (0, 0xd5),
                (4, 1),
                (12, 1),
                (20, 32),
                (24, 8),
                (28, 2),
                (32, (address >> 32) as u32),
                (36, address as u32),
            ] {
                engine.write(base + offset, value, &mut sink).unwrap();
            }
        }
        for (offset, value) in [(0x8b8, 4), (0x8bc, 2), (0x8c4, 1), (0x8cc, 1), (0x8dc, 0)] {
            engine.write(offset, value, &mut sink).unwrap();
        }
    }
    f.publish(HostSyncFlags::FORCE);
    for row in f.read(1, 64).chunks_exact(32) {
        assert_eq!(&row[..16], &[71; 16]);
        assert_eq!(&row[16..], &[3; 16]);
    }
}

#[test]
#[ignore = "requires headless Vulkan"]
fn dma_cached_rgba_copy_preserves_texel_width() {
    let mut f = Fixture::new();
    let mut source_info = Fixture::info(0);
    source_info.width = 64;
    source_info.height = 8;
    source_info.stride = 0;
    source_info.is_linear = false;
    let source = f.texture(source_info.clone());
    f.clear(source, [1.0, 0.0, 0.0, 1.0]);
    let maps = f.resources.read_view();
    let mut ordering = Ordering::default();
    let mut engine = crate::DmaEngine::new(crate::GpuArchitecture::Maxwell);
    {
        let resources = &mut f.resources;
        let mut sink = NativeTransferSink {
            memory: &resources.channel.memory,
            maps: &maps,
            buffers: &mut resources.buffers,
            gal: &mut resources.renderer_resources.gal,
            textures: &mut resources.textures,
            sync: &resources.channel.sync,
            ordering: &mut ordering,
            fast_2d_copy: true,
        };
        for (offset, value) in [
            (0x400, 0),
            (0x404, GPU as u32),
            (0x408, 0),
            (0x40c, (GPU + PAGE_SIZE) as u32),
            (0x414, 256),
            (0x418, 256),
            (0x41c, 8),
            (0x728, 0),
            (0x72c, 256),
            (0x730, 8),
            (0x734, 1),
            (0x300, 0x300),
        ] {
            engine.write(offset, value, &mut sink).unwrap();
        }
    }
    let mut destination_info = source_info;
    destination_info.gpu_address += PAGE_SIZE;
    destination_info.is_linear = true;
    destination_info.stride = 256;
    let destination = f
        .resources
        .textures
        .find_or_create_texture(
            Some(&maps),
            TextureSearchFlags::NO_CREATE,
            destination_info,
            None,
            None,
            &f.resources.channel.sync,
        )
        .unwrap()
        .expect("DMA destination uses the cached source texel width");
    let data = f.host_data(destination);
    assert_eq!(data.len(), 64 * 8 * 4);
    assert!(data.chunks_exact(4).all(|pixel| pixel == [255, 0, 0, 255]));
}

#[test]
#[ignore = "requires headless Vulkan"]
fn inline_upload_writes_an_existing_texture() {
    let mut f = Fixture::new();
    let mut info = Fixture::info(0);
    info.width = 4;
    info.stride = 0;
    info.is_linear = false;
    info.format = color_format(0xf3);
    let texture = f.texture(info);
    let maps = f.resources.read_view();
    let mut ordering = Ordering::default();
    let mut inline = InlineEngine::new(crate::GpuArchitecture::Maxwell);
    {
        let resources = &mut f.resources;
        let mut sink = NativeTransferSink {
            memory: &resources.channel.memory,
            maps: &maps,
            buffers: &mut resources.buffers,
            gal: &mut resources.renderer_resources.gal,
            textures: &mut resources.textures,
            sync: &resources.channel.sync,
            ordering: &mut ordering,
            fast_2d_copy: true,
        };
        for (offset, value) in [
            (0x180, 4),
            (0x184, 2),
            (0x188, (GPU >> 32) as u32),
            (0x18c, GPU as u32),
            (0x198, 4),
            (0x19c, 2),
            (0x1b0, 0),
        ] {
            inline.write(offset, value, &mut sink).unwrap();
        }
        inline
            .load([0x04030201, 0x08070605][..].into(), &mut sink)
            .unwrap();
        inline.load([0xffffffff][..].into(), &mut sink).unwrap();
    }
    assert_eq!(f.host_data(texture), [1, 2, 3, 4, 5, 6, 7, 8]);
    assert_eq!(ordering.sequence, 0);
}

#[test]
#[ignore = "requires headless Vulkan"]
fn views_evicted_and_pool_released_textures_are_freed() {
    const POOL_PAGE: u64 = 19;
    const SAMPLED_PAGE: u64 = 18;
    let mut f = Fixture::with_pages(20);
    // The least recently used texture leaves the auto-delete cache once it
    // holds more than its capacity of textures.
    let mut small = Fixture::info(1);
    small.height = 1;
    let evicted = f.texture(small.clone());
    let evicted_shared = f.shared(evicted);
    let fillers: Vec<_> = (1..=2048u64)
        .map(|index| {
            let mut info = small.clone();
            info.gpu_address += index * 32;
            let texture = f.texture(info);
            f.shared(texture)
        })
        .collect();
    assert!(evicted_shared.upgrade().is_none());
    // A view of a storage texture.
    let mut storage_info = Fixture::info(0);
    storage_info.width = 16;
    storage_info.height = 16;
    storage_info.levels = 2;
    storage_info.stride = 0;
    storage_info.is_linear = false;
    storage_info.gob_blocks_y = 2;
    let storage = f.texture(storage_info.clone());
    let mut view_info = storage_info;
    view_info.levels = 1;
    let view = f.texture_with(view_info, TextureSearchFlags::FOR_SAMPLER);
    assert!(f.entry(view).is_view());
    // The new textures reuse the evicted texture's slot; its id names none
    // of them.
    assert!(f.resources.textures.get(evicted).is_none());
    // A pool texture whose entry changes is kept as released.
    let sampled_address = GPU + SAMPLED_PAGE * PAGE_SIZE;
    f.write(
        POOL_PAGE,
        &descriptor_bytes(linear_descriptor(sampled_address, 8, 2, 32)),
    );
    let maps = f.resources.read_view();
    let pool_cpu = f.cpu + POOL_PAGE * PAGE_SIZE;
    let sampled = f
        .resources
        .channel
        .pools
        .find_or_create(&mut f.resources.textures, pool_cpu, 0)
        .unwrap()
        .get(&mut f.resources.textures, &maps, 0, true)
        .unwrap()
        .unwrap();
    f.write(
        POOL_PAGE,
        &descriptor_bytes(linear_descriptor(sampled_address, 4, 2, 32)),
    );
    f.resources.advance_sequence();
    let replacement = f
        .resources
        .channel
        .pools
        .find_or_create(&mut f.resources.textures, pool_cpu, 0)
        .unwrap()
        .get(&mut f.resources.textures, &maps, 0, true)
        .unwrap()
        .unwrap();
    assert_ne!(sampled, replacement);
    assert!(f.entry(sampled).released_entry.is_some());
    let weak = [storage, view, sampled, replacement].map(|texture| f.shared(texture));
    let groups = [storage, sampled, replacement]
        .map(|texture| Arc::downgrade(f.entry(texture).group().unwrap()));
    drop(maps);
    let Fixture {
        resources, native, ..
    } = f;
    // The fixture unregisters the process while the caches are retained.
    drop(resources);
    assert!(weak.iter().all(|texture| texture.upgrade().is_none()));
    assert!(groups.iter().all(|group| group.upgrade().is_none()));
    assert!(fillers.iter().all(|texture| texture.upgrade().is_none()));
    drop(native);
}

#[test]
#[ignore = "requires headless Vulkan"]
fn pending_sync_tracks_writes_after_texture_becomes_view() {
    let mut f = Fixture::new();
    let mut info = Fixture::info(0);
    info.width = 16;
    info.height = 16;
    info.stride = 0;
    info.is_linear = false;
    info.gob_blocks_y = 2;
    let texture = f.texture(info.clone());
    f.clear(texture, [1.0, 0.0, 0.0, 1.0]);
    // A storage with a second level takes the texture as its view, disposing
    // its group before the write's sync.
    let mut storage_info = info;
    storage_info.levels = 2;
    f.texture(storage_info);
    assert!(f.entry(texture).is_view());
    f.publish(HostSyncFlags::FORCE);
    // The sync signalled the texture modified-dirty, so its next write
    // registers with the storage's group and waits for a syncpoint.
    f.clear(texture, [0.0, 1.0, 0.0, 1.0]);
    let sync = f.resources.textures.context().sync.sync_number();
    f.publish(HostSyncFlags::SYNCPOINT);
    assert!(f.resources.textures.context().sync.sync_number() > sync);
}

#[test]
#[ignore = "requires headless Vulkan"]
fn textures_disposed_with_a_sync_pending_are_released() {
    let mut f = Fixture::new();
    let mut info = Fixture::info(0);
    info.width = 16;
    info.height = 16;
    info.levels = 2;
    info.stride = 0;
    info.is_linear = false;
    info.gob_blocks_y = 2;
    let texture = f.texture(info.clone());
    let mut view_info = info;
    view_info.levels = 1;
    let view = f.texture_with(view_info, TextureSearchFlags::FOR_SAMPLER);
    assert!(f.entry(view).is_view());
    f.clear(texture, [1.0, 0.0, 0.0, 1.0]);
    let weak_view = f.shared(view);
    let weak = f.shared(texture);
    let group = Arc::downgrade(f.entry(texture).group().unwrap());
    let registry = Arc::downgrade(&f.resources.textures.context().sync);
    let Fixture {
        mut resources,
        native,
        ..
    } = f;
    // The process exits before the write's sync.
    resources.unregister();
    let (resources, context) = resources.into_parts();
    drop(resources);
    assert!(weak.upgrade().is_none());
    assert!(weak_view.upgrade().is_none());
    assert!(group.upgrade().is_none());
    assert!(registry.upgrade().is_some());
    drop(context);
    assert!(registry.upgrade().is_none());
    drop(native);
}

#[test]
#[ignore = "requires headless Vulkan"]
fn cpu_reads_racing_gpu_modifications_see_whole_gpu_writes() {
    let mut f = Fixture::new();
    f.write(0, &[0; 64]);
    let texture = f.texture(Fixture::info(0));
    let colors: Vec<[u8; 4]> = (1..=24u8)
        .map(|value| [value, 255 - value, value, 255])
        .collect();
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let reader = {
        let memory = f.resources.memory.clone();
        let address = f.cpu;
        let stop = stop.clone();
        let colors = colors.clone();
        std::thread::spawn(move || {
            let mut reads = 0;
            while !stop.load(std::sync::atomic::Ordering::Acquire) {
                let mut bytes = [0; 64];
                memory.cpu_view().read(address, &mut bytes).unwrap();
                let pixels = pixels(&bytes);
                // Each flush writes one whole GPU state.
                assert!(pixels.iter().all(|pixel| *pixel == pixels[0]));
                assert!(pixels[0] == [0; 4] || colors.contains(&pixels[0]));
                reads += 1;
            }
            reads
        })
    };
    for (index, color) in colors.iter().enumerate() {
        f.clear(texture, color.map(|value| f32::from(value) / 255.0));
        f.publish(if index % 2 == 0 {
            HostSyncFlags::FORCE
        } else {
            HostSyncFlags::SYNCPOINT
        });
    }
    stop.store(true, std::sync::atomic::Ordering::Release);
    assert!(reader.join().unwrap() > 0);
    f.publish(HostSyncFlags::FORCE);
    assert!(
        pixels(&f.read(0, 64))
            .iter()
            .all(|pixel| pixel == colors.last().unwrap())
    );
}

fn depth_stencil_fixture() -> (Fixture, TextureInfo, [u8; 64]) {
    let f = Fixture::new();
    let mut guest = [0x5a; 64];
    for row in [0, 32] {
        guest[row..row + 12].copy_from_slice(&[0x91, 0x00, 0x00, 0x40].repeat(3));
    }
    f.write(0, &guest);
    let mut info = TextureDescriptor::from_words(linear_descriptor(GPU, 3, 2, 32))
        .info(crate::GpuArchitecture::Maxwell)
        .unwrap();
    info.format = crate::lookup_texture_format(0x24a29, false).unwrap();
    (f, info, guest)
}

#[test]
#[ignore = "requires headless Vulkan"]
fn depth_stencil_data_survives_upload_and_flush() {
    let (mut f, info, guest) = depth_stencil_fixture();
    assert!(info.format.format.is_depth_or_stencil());
    let texture = f.texture(info);
    f.signal_modified(texture);
    f.publish(HostSyncFlags::FORCE);
    assert_eq!(f.read(0, 64), guest);
}

/// Depth and stencil survive a copy into a multisample texture and back,
/// each copy drawing both planes in one pass per layer.
#[test]
#[ignore = "requires headless Vulkan"]
fn depth_stencil_round_trips_through_a_multisample_copy() {
    let mut f = Fixture::new();
    let log = f._instance.validation_log();
    let mut guest = [0; 64];
    for row in [0, 32] {
        guest[row..row + 16].copy_from_slice(&[0x91, 0, 0, 0x40, 0x22, 0x11, 0, 0x7f].repeat(2));
    }
    f.write(0, &guest);
    let info = |page, target| {
        let mut info =
            TextureDescriptor::from_words(linear_descriptor(GPU + page * PAGE_SIZE, 4, 2, 32))
                .info(crate::GpuArchitecture::Maxwell)
                .unwrap();
        info.format = crate::lookup_texture_format(0x24a29, false).unwrap();
        if target == TextureTarget::Texture2DMultisample {
            info.target = target;
            info.samples_in_x = 2;
            info.is_linear = false;
        }
        info
    };
    let infos = [
        info(0, TextureTarget::Texture2D),
        info(1, TextureTarget::Texture2DMultisample),
        info(2, TextureTarget::Texture2D),
    ];
    let textures = infos.clone().map(|info| f.texture(info));
    let hosts = textures.map(|texture| f.entry(texture).host_texture().unwrap().clone());
    let context = f.resources.textures.context();
    for step in 0..2 {
        crate::image::host_copy::copy_to(
            context,
            (&hosts[step], &infos[step]),
            (&hosts[step + 1], &infos[step + 1]),
            0,
            0,
        )
        .unwrap();
    }
    f.signal_modified(textures[2]);
    f.publish(HostSyncFlags::FORCE);
    // A host without the sample count stores the first sample of each pixel.
    if hosts[1].texture_info().image.samples == ash::vk::SampleCountFlags::TYPE_1 {
        for row in [0, 32] {
            for pixel in (row..row + 16).step_by(8) {
                guest.copy_within(pixel..pixel + 4, pixel + 4);
            }
        }
    }
    assert_eq!(f.read(2, 64), guest);
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires headless Vulkan"]
fn flush_heavy_depth_stencil_reads_come_from_the_flush_buffer() {
    let (mut f, info, guest) = depth_stencil_fixture();
    // A linear texture starts flush-heavy: a syncpoint copies it into its
    // flush buffer.
    let texture = f.texture(info);
    f.signal_modified(texture);
    f.publish(HostSyncFlags::SYNCPOINT | HostSyncFlags::FORCE);
    // A later GPU write that is not signalled reaches only the texture.
    let view = f.entry_mut(texture).draw_texture().unwrap();
    let [width, height, _] = view.extent();
    let pipeline = f.resources.renderer_resources.gal.pipeline();
    pipeline
        .set_render_targets(&[], Some(view.id()), [width, height], 1)
        .unwrap();
    pipeline
        .clear_render_target_depth_stencil(jinnxd_vulkan::gal::DepthStencilClear {
            layer: 0,
            layer_count: 1,
            values: jinnxd_vulkan::gal::DepthStencilValues {
                depth: 0.0,
                depth_mask: true,
                stencil: 0,
                stencil_mask: 0xff,
            },
        })
        .unwrap();
    f.publish(HostSyncFlags::FORCE);
    assert_eq!(f.read(0, 64), guest);
}

/// The GPU thread looks textures up while another thread unmaps and maps
/// their memory again; every lookup finishes, and the texture found after the
/// last remap holds the guest data.
#[test]
#[ignore = "requires headless Vulkan"]
fn texture_lookups_racing_unmaps_finish() {
    const LOOKUPS: u32 = 256;
    let mut f = Fixture::new();
    f.write(0, &[9; 64]);
    let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let remapper = {
        let space = f.resources.address_space();
        let done = done.clone();
        let cpu = f.cpu;
        std::thread::spawn(move || {
            while !done.load(std::sync::atomic::Ordering::Acquire) {
                let mut space = space.lock().unwrap();
                space.unmap(GPU, PAGE_SIZE).unwrap();
                space.map(GPU, cpu, PAGE_SIZE, MappingKind::PITCH).unwrap();
            }
        })
    };
    for _ in 0..LOOKUPS {
        let maps = f.resources.read_view();
        if let Some(texture) = f
            .resources
            .textures
            .find_or_create_texture(
                Some(&maps),
                TextureSearchFlags::NONE,
                Fixture::info(0),
                None,
                None,
                &f.resources.channel.sync,
            )
            .unwrap()
        {
            f.synchronize(texture);
        }
    }
    done.store(true, std::sync::atomic::Ordering::Release);
    remapper.join().unwrap();
    let texture = f.texture(Fixture::info(0));
    assert_eq!(f.host_data(texture), [9; 64]);
}

#[test]
#[ignore = "requires headless Vulkan"]
fn dirty_layer_reloads_alone() {
    let mut f = Fixture::new();
    let mut info = Fixture::info(0);
    // Tracking is page granular: each layer fills a page.
    info.width = 32;
    info.height = 32;
    info.depth_or_layers = 2;
    info.target = TextureTarget::Texture2DArray;
    info.stride = 0;
    info.is_linear = false;
    info.gob_blocks_y = 4;
    let array = f.texture(info.clone());
    let layer_size = f.entry(array).layer_size();
    assert_eq!(layer_size, PAGE_SIZE);
    let memory = f.resources.memory.clone();
    let device = memory.device_view();
    // A view of layer 1 gives each layer its own tracking handle.
    let mut layer = info;
    layer.gpu_address += layer_size;
    layer.depth_or_layers = 1;
    layer.target = TextureTarget::Texture2D;
    let view = f.texture_with(layer, TextureSearchFlags::FOR_SAMPLER);
    assert!(f.entry(view).is_view());
    assert!(f.handles(array).len() > 1);
    // Untracked data in layer 0, a tracked write in layer 1.
    device
        .write_untracked(f.cpu, &vec![3; layer_size as usize])
        .unwrap();
    let address = f.cpu + layer_size;
    let memory = f.resources.memory.clone();
    let size = layer_size as usize;
    std::thread::spawn(move || memory.cpu_view().write(address, &vec![4; size]).unwrap())
        .join()
        .unwrap();
    f.synchronize(array);
    assert!(
        f.host_slice(array, Some([0, 0]))
            .iter()
            .all(|byte| *byte == 0)
    );
    assert!(
        f.host_slice(array, Some([1, 0]))
            .iter()
            .all(|byte| *byte == 4)
    );
}

/// Fills layer 1 of `array` with copies of `bytes`, written from a guest
/// thread as a game writes.
fn write_layer_1(f: &Fixture, array: TextureId, bytes: &[u8]) {
    let layer_size = f.entry(array).layer_size();
    let memory = f.resources.memory.clone();
    let address = f.cpu + layer_size;
    let bytes = bytes.repeat(layer_size as usize / bytes.len());
    std::thread::spawn(move || memory.cpu_view().write(address, &bytes).unwrap())
        .join()
        .unwrap();
}

/// Writes `bytes` to every byte of layer 1 of `array` from a guest thread,
/// synchronizes `view` and returns the texels of the array's layer 1.
fn write_layer_through_view(
    f: &mut Fixture,
    (array, view): (TextureId, TextureId),
    bytes: &[u8],
) -> Vec<[u8; 4]> {
    write_layer_1(f, array, bytes);
    f.synchronize(view);
    pixels(&f.host_slice(array, Some([1, 0])))
}

/// A two-layer array of `width` texels whose layers each fill a page, and a
/// texture of `view_width` texels at its layer 1 found with `flags`.
fn layer_texture(
    f: &mut Fixture,
    mut info: TextureInfo,
    view_width: i32,
    flags: TextureSearchFlags,
) -> (TextureId, TextureId) {
    info.depth_or_layers = 2;
    info.target = TextureTarget::Texture2DArray;
    info.stride = 0;
    info.is_linear = false;
    let array = f.texture(info.clone());
    let layer_size = f.entry(array).layer_size();
    assert_eq!(layer_size, PAGE_SIZE);
    let texture = f.texture_with(
        TextureInfo {
            gpu_address: info.gpu_address + layer_size,
            width: view_width,
            depth_or_layers: 1,
            target: TextureTarget::Texture2D,
            ..info
        },
        flags,
    );
    (array, texture)
}

/// As `layer_texture`, for a texture that becomes a view of the layer.
fn layer_view(
    f: &mut Fixture,
    info: TextureInfo,
    view_width: i32,
    flags: TextureSearchFlags,
) -> (TextureId, TextureId) {
    let textures = layer_texture(f, info, view_width, flags);
    assert!(f.entry(textures.1).is_view());
    textures
}

/// A sampler texture two ASTC 4x4 texels narrower than a layer of an array,
/// in as many blocks. A view of the layer would have the layer's width, so
/// normalised coordinates and size queries would see 64 texels; the texture
/// has a host image of its own 62 texels instead, and a CPU write to its
/// memory loads it.
#[test]
#[ignore = "requires headless Vulkan"]
fn narrower_astc_sampler_texture_keeps_its_texel_size() {
    let mut f = Fixture::new();
    let info = astc_4x4(64, 64, 1);
    // Each layer of 16 by 16 blocks fills a page.
    let (array, texture) = layer_texture(&mut f, info, 62, TextureSearchFlags::FOR_SAMPLER);
    assert!(!f.entry(texture).is_view());
    let host = f.entry(texture).host_texture().unwrap();
    assert_eq!(host.extent(), [62, 64, 1]);
    write_layer_1(&f, array, &ASTC_YELLOW);
    f.synchronize(texture);
    let texels = pixels(&f.host_slice(texture, None));
    assert_eq!(texels.len(), 62 * 64);
    assert!(texels.iter().all(|texel| *texel == YELLOW));
}

/// An ASTC 4x4 void-extent block of opaque yellow, and the texel it decodes
/// to.
const ASTC_YELLOW: [u8; 16] = [
    0xfc, 0xfd, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0, 0, 0xff, 0xff,
];
const YELLOW: [u8; 4] = [0xff, 0xff, 0, 0xff];

/// A block-linear ASTC 4x4 texture at page 0, in blocks two GOBs high.
fn astc_4x4(width: i32, height: i32, levels: i32) -> TextureInfo {
    let mut info = Fixture::info(0);
    info.width = width;
    info.height = height;
    info.levels = levels;
    info.stride = 0;
    info.is_linear = false;
    info.gob_blocks_y = 2;
    info.format = crate::lookup_texture_format(0x24940, false).unwrap();
    info
}

/// A sampler texture one texel wider than the second mip of a texture where
/// that mip lies, in as many blocks: 31 and 30 ASTC 4x4 texels are both 8
/// blocks. The copy from the mip has 30 texels per row, so the texture loads
/// its texels from memory first: it is wider than the mip, though narrower
/// than the overlap's 60-texel first mip.
#[test]
#[ignore = "requires headless Vulkan"]
fn a_sampler_texture_wider_than_a_mip_loads_its_last_column() {
    let mut f = Fixture::new();
    let info = astc_4x4(60, 64, 2);
    let layout = jinnxd_texture::TextureLayout::new(info.layout_descriptor().unwrap()).unwrap();
    f.write(
        0,
        &ASTC_YELLOW.repeat(layout.guest_size() / ASTC_YELLOW.len()),
    );
    let overlap = f.texture(info.clone());
    let mip = &layout.mips()[1];
    let mut request = astc_4x4(31, 32, 1);
    request.gpu_address += mip.guest_offset as u64;
    request.gob_blocks_y = mip.gob_blocks_y;
    let texture = f.texture_with(request, TextureSearchFlags::FOR_SAMPLER);
    assert_ne!(texture, overlap);
    assert!(!f.entry(texture).is_view());
    let texels = pixels(&f.host_slice(texture, None));
    assert_eq!(texels.len(), 31 * 32);
    assert!(texels.iter().all(|texel| *texel == YELLOW));
}

/// A lookup for another use than sampling, such as a copy, accepts a texture
/// with the request's blocks only if it has the request's texels: an ASTC
/// 4x4 texture two texels narrower is copied into a texture of the request's
/// width instead of serving the request with a host image too narrow for it.
#[test]
#[ignore = "requires headless Vulkan"]
fn a_lookup_skips_a_texture_narrower_inside_its_last_block() {
    let mut f = Fixture::new();
    let narrow = f.texture(astc_4x4(62, 64, 1));
    let texture = f.texture(astc_4x4(64, 64, 1));
    assert_ne!(texture, narrow);
    let host = f.entry(texture).host_texture().unwrap();
    assert_eq!(host.extent(), [64, 64, 1]);
}

/// A texture two RGBA8 texels narrower than a layer, found for another use
/// than sampling: it views the whole layer, and a CPU write to it loads every
/// texel of the layer.
#[test]
#[ignore = "requires headless Vulkan"]
fn cpu_write_to_a_narrower_rgba8_view_loads_the_layer() {
    let mut f = Fixture::new();
    let mut info = Fixture::info(0);
    // Each layer of 32 by 32 texels fills a page; 30 and 32 texels both take
    // two 64-byte GOBs per row.
    info.width = 32;
    info.height = 32;
    info.gob_blocks_y = 4;
    let textures = layer_view(&mut f, info, 30, TextureSearchFlags::NONE);
    let texels = write_layer_through_view(&mut f, textures, &[7]);
    assert!(texels.iter().all(|texel| *texel == [7; 4]));
}

/// A render target two RGBA8 texels narrower than a layer views the whole
/// layer. Flushing it, as its eviction from the cache does, writes every
/// texel of the layer to guest memory at the layer's row pitch. The memory is
/// read as texture loads read it, without the tracked flush of a CPU read,
/// which would write the layer again through the array.
#[test]
#[ignore = "requires headless Vulkan"]
fn narrower_render_target_view_flushes_its_layer() {
    let mut f = Fixture::new();
    let mut info = Fixture::info(0);
    info.width = 32;
    info.height = 32;
    info.gob_blocks_y = 4;
    info.is_linear = false;
    let (_, view) = layer_view(&mut f, info.clone(), 30, TextureSearchFlags::NONE);
    // Each texel holds its own coordinates, so a wrong row pitch shows.
    let texels: Vec<u8> = (0..32u8)
        .flat_map(|y| (0..32u8).flat_map(move |x| [x, y, 1, 255]))
        .collect();
    let host = f.entry(view).host_texture().unwrap().id();
    f.native
        .renderer
        .set_texture_data(host, texels.clone().into())
        .unwrap();
    f.signal_modified(view);
    f.resources.textures.flush_modified(view, false).unwrap();
    let layer = jinnxd_texture::TextureLayout::new(info.layout_descriptor().unwrap()).unwrap();
    let range = jinnxd_memory::MultiRange::new(f.cpu + PAGE_SIZE, layer.guest_size() as u64);
    let guest = crate::image::read_range(f.resources.textures.context(), &range).unwrap();
    let mut flushed = vec![0; layer.host_size()];
    layer.linearize(&guest, &mut flushed).unwrap();
    assert_eq!(flushed, texels);
}

#[test]
#[ignore = "requires headless Vulkan"]
fn scaled_uploads_load_at_1x_until_the_texture_is_blacklisted() {
    let mut f = Fixture::new();
    let mut info = Fixture::info(0);
    info.width = 32;
    info.height = 18;
    info.stride = 128;
    let size = 128 * 18;
    f.write(0, &vec![10; size]);
    let texture = f.texture_with(info, TextureSearchFlags::WITH_UPSCALE);
    f.set_scale(texture, 2.0);
    assert_eq!(f.entry(texture).scale_factor(), 2.0);
    for (value, scale) in [(20, 2.0), (30, 2.0), (40, 1.0)] {
        f.write(0, &vec![value; size]);
        f.synchronize(texture);
        assert_eq!(f.entry(texture).scale_factor(), scale);
        let data = f.host_data(texture);
        assert_eq!(data.len(), size * (scale * scale) as usize);
        assert!(data.iter().all(|byte| *byte == value));
    }
}

/// A 3D texture of two levels, BC1 when `compressed`, else its
/// block-sized RG32 alias, whose texel is one BC1 block.
fn volume(width: i32, height: i32, compressed: bool) -> TextureInfo {
    let mut info = Fixture::info(0);
    info.width = width;
    info.height = height;
    info.levels = 2;
    info.target = TextureTarget::Texture3D;
    info.stride = 0;
    info.is_linear = false;
    let format = if compressed { 0x24924 } else { 0x49204 };
    info.format = crate::lookup_texture_format(format, false).unwrap();
    info
}

/// Creates `first` over guest data, then its alias `second` over newer guest
/// data, and checks that the alias holds the data of `first` at each level,
/// which only its copy from `first` puts there.
fn assert_alias_copies(first: TextureInfo, second: TextureInfo) {
    let mut f = Fixture::new();
    let log = f._instance.validation_log();
    let memory = f.resources.memory.clone();
    let device = memory.device_view();
    let page = (0..PAGE_SIZE).map(|i| i as u8).collect::<Vec<_>>();
    device.write_untracked(f.cpu, &page).unwrap();
    let source = f.texture(first);
    device
        .write_untracked(f.cpu, &vec![0xee; PAGE_SIZE as usize])
        .unwrap();
    let alias = f.texture(second);
    assert_ne!(source, alias);
    for level in 0..2 {
        let expected = f.host_slice(source, Some([0, level]));
        assert!(expected.iter().any(|byte| *byte != 0xee));
        assert_eq!(f.host_slice(alias, Some([0, level])), expected);
    }
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires headless Vulkan"]
fn compressed_volume_copies_into_its_block_sized_alias() {
    // Level 1 of the alias is one texel against a 4 by 4 texel mip.
    assert_alias_copies(volume(8, 8, true), volume(2, 2, false));
}

#[test]
#[ignore = "requires headless Vulkan"]
fn volume_copy_handles_partial_compressed_alias_blocks() {
    // The compressed mips of 6 and 3 texels end inside their last block.
    assert_alias_copies(volume(2, 2, false), volume(6, 6, true));
}

#[test]
#[ignore = "requires headless Vulkan"]
fn volume_storage_binding_preserves_guest_texels() {
    use ash::vk;
    use jinnxd_vulkan::Format;

    let mut f = Fixture::new();
    let log = f._instance.validation_log();
    let mut info = Fixture::info(0);
    info.target = TextureTarget::Texture3D;
    info.depth_or_layers = 2;
    info.is_linear = false;
    info.stride = 0;
    let texture = f.texture(info);
    let base = f.entry(texture).host_texture().unwrap().clone();
    assert!(
        base.texture_info()
            .image
            .usage
            .contains(vk::ImageUsageFlags::STORAGE)
    );
    for format in [Format::R8G8B8A8Unorm, Format::R32Uint] {
        let mut selected = None;
        assert!(
            f.entry_mut(texture)
                .select_storage_texture(TextureTarget::Texture3D, Some(format), &mut selected)
                .unwrap()
        );
        let view = selected.unwrap();
        assert_eq!(view.info().kind, vk::ImageViewType::TYPE_3D);
        assert_eq!(view.extent(), [8, 2, 2]);
        assert!(view.texture() == base.texture());
        assert_eq!(view.format(), format);
        let texel = [0x11, 0x42, 0x85, 0xc8];
        f.native
            .renderer
            .set_texture_data(view.id(), texel.repeat(32).into())
            .unwrap();
        assert_eq!(f.host_data(texture), texel.repeat(32));
    }
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires headless Vulkan"]
fn binding_views_reuse_formats_until_storage_changes() {
    use jinnxd_vulkan::Format;

    let mut f = Fixture::new();
    let mut info = Fixture::info(0);
    info.width = 32;
    info.height = 18;
    info.stride = 128;
    info.swizzle.swap(0, 2);
    let texture = f.texture_with(info, TextureSearchFlags::WITH_UPSCALE);
    let base = f.entry(texture).host_texture().unwrap().clone();
    let array_target = TextureTarget::Texture2DArray;
    let select_storage = |f: &mut Fixture, format, view: &mut Option<HostTexture>| {
        f.entry_mut(texture)
            .select_storage_texture(TextureTarget::Texture2D, Some(format), view)
            .unwrap()
    };
    let select_array = |f: &mut Fixture, view: &mut Option<HostTexture>| {
        f.entry_mut(texture)
            .select_target_texture(array_target, view)
            .unwrap()
    };
    let mut array = None;
    assert!(select_array(&mut f, &mut array));
    let array = array.unwrap();
    // A slot holding the selected view is left unchanged.
    let mut bound = Some(array.clone());
    assert!(!select_array(&mut f, &mut bound));
    let draw = f.entry_mut(texture).draw_texture().unwrap();
    assert!(draw != base);
    let formats = [Format::R8G8B8A8Unorm, Format::R32Uint];
    let views = formats.map(|format| {
        let mut view = None;
        assert!(select_storage(&mut f, format, &mut view));
        view.unwrap()
    });
    for (format, view) in formats.into_iter().zip(&views) {
        let mut bound = Some(view.clone());
        assert!(!select_storage(&mut f, format, &mut bound));
    }
    f.set_scale(texture, 2.0);
    let scaled = f.entry(texture).host_texture().unwrap().clone();
    assert!(scaled.texture() != base.texture());
    assert!(select_array(&mut f, &mut bound));
    let scaled_array = bound.unwrap();
    let scaled_draw = f.entry_mut(texture).draw_texture().unwrap();
    assert!(scaled_array != array && scaled_array.texture() == scaled.texture());
    assert!(scaled_draw != draw && scaled_draw.texture() == scaled.texture());
    for (format, view) in formats.into_iter().zip(views) {
        let mut bound = Some(view.clone());
        assert!(select_storage(&mut f, format, &mut bound));
        let scaled_view = bound.unwrap();
        assert!(scaled_view != view && scaled_view.texture() == scaled.texture());
    }
    f.publish(HostSyncFlags::FORCE);
}

#[test]
#[ignore = "requires headless Vulkan"]
fn a_volume_dependency_copies_only_its_selected_slice() {
    let mut f = Fixture::new();
    let mut info = Fixture::info(0);
    info.width = 8;
    info.height = 8;
    info.depth_or_layers = 3;
    info.target = TextureTarget::Texture3D;
    info.stride = 0;
    info.is_linear = false;
    let layout = jinnxd_texture::TextureLayout::new(info.layout_descriptor().unwrap()).unwrap();
    f.write(0, &vec![0x11; layout.guest_size()]);
    f.write(2, &vec![0x22; layout.guest_size()]);
    let source = f.texture(info.clone());
    info.gpu_address += 2 * PAGE_SIZE;
    let destination = f.texture(info);
    f.resources
        .textures
        .create_copy_dependency(source, destination, (0, 0), true, &f.resources.channel.sync)
        .unwrap();
    f.fill(destination, [0; 4]);
    let (to, from) = (f.handles(destination), f.handles(source));
    assert!(
        f.resources
            .textures
            .copy_handle(&to[0], Some(&from[0]), &f.resources.channel.sync)
            .unwrap()
    );
    let bytes = f.host_data(destination);
    let slice_size = 8 * 8 * 4;
    assert_eq!(&bytes[..slice_size], &[0x11; 8 * 8 * 4]);
    assert!(bytes[slice_size..].iter().all(|byte| *byte == 0));
}

/// A block-linear BC1 texture of `width` by `height` texels with `levels`
/// mips at page 0.
fn bc1(width: i32, height: i32, levels: i32) -> TextureInfo {
    let mut info = Fixture::info(0);
    info.width = width;
    info.height = height;
    info.levels = levels;
    info.stride = 0;
    info.is_linear = false;
    info.format = crate::lookup_texture_format(0x24924, false).unwrap();
    info
}

/// Creates `existing` and writes a pattern to its mip `levels[0]` on the
/// GPU, as a draw would. Then creates `requested` over the same memory and
/// returns the pattern and the host data of its mip `levels[1]`. The render
/// loop finishes without validation messages.
fn bc1_copy(existing: TextureInfo, requested: TextureInfo, levels: [u32; 2]) -> [Vec<u8>; 2] {
    let mut f = Fixture::new();
    let log = f._instance.validation_log();
    let kind = if existing.target == TextureTarget::Texture3D {
        ash::vk::ImageViewType::TYPE_3D
    } else {
        ash::vk::ImageViewType::TYPE_2D
    };
    let source = f.texture(existing);
    let renderer = &f.native.renderer;
    let mip = renderer
        .create_texture_view(
            f.entry(source).host_texture().unwrap().texture().clone(),
            jinnxd_vulkan::graphics::ViewInfo {
                kind,
                aspect: ash::vk::ImageAspectFlags::COLOR,
                mips: levels[0]..levels[0] + 1,
                layers: 0..1,
                components: Default::default(),
            },
        )
        .unwrap();
    let [width, height, depth] = mip.extent();
    let blocks = width.div_ceil(4) * height.div_ceil(4) * depth;
    let pattern: Vec<u8> = (0..blocks * 8).map(|i| (i * 13 + 5) as u8).collect();
    renderer
        .set_texture_data(mip.id(), pattern.clone().into())
        .unwrap();
    f.signal_modified(source);
    let destination = f.texture(requested);
    assert_ne!(source, destination);
    let copied = f.host_slice(destination, Some([0, levels[1]]));
    drop(mip);
    let Fixture { native, .. } = f;
    native.finish().unwrap();
    assert!(log.messages().is_empty(), "{:?}", log.messages());
    [pattern, copied]
}

#[test]
#[ignore = "requires headless Vulkan"]
fn a_copy_dependency_copies_bc1_mips_differing_inside_a_block() {
    // The third mips are 14 and 16 texels wide, both 4 by 4 blocks.
    let [written, copied] = bc1_copy(bc1(56, 64, 3), bc1(64, 64, 3), [2, 2]);
    assert_eq!(copied, written);
}

#[test]
#[ignore = "requires headless Vulkan"]
fn a_narrower_bc1_overlap_copies_its_partial_last_block() {
    // An existing 31 by 32 texture where the 32 by 32 second mip of a new 64
    // by 64 texture lies, both 8 by 8 blocks: the new texture copies the
    // existing one's data, its partial last block included.
    let mut narrow = bc1(31, 32, 1);
    narrow.gpu_address += 2048;
    let [written, copied] = bc1_copy(narrow, bc1(64, 64, 2), [0, 1]);
    assert_eq!(copied, written);
}

#[test]
#[ignore = "requires headless Vulkan"]
fn volume_dependencies_copy_bc1_mips_within_blocks() {
    // The third mips of these volumes are 14 and 16 texels wide, both 4 by 4
    // blocks.
    let volume = |width| TextureInfo {
        target: TextureTarget::Texture3D,
        ..bc1(width, 64, 3)
    };
    let [written, copied] = bc1_copy(volume(56), volume(64), [2, 2]);
    assert_eq!(copied, written);
}

#[test]
#[ignore = "requires headless Vulkan"]
fn renderer_failure_keeps_cpu_readback_protected() {
    use std::sync::mpsc;
    use std::time::Duration;
    let mut f = Fixture::new();
    let texture = f.texture(Fixture::info(0));
    f.clear(texture, [0., 1., 0., 1.]);
    f.native.renderer.flush().unwrap();
    let (entered, entry) = mpsc::sync_channel(1);
    let (release, released) = mpsc::sync_channel(1);
    let renderer = f.native.renderer.clone();
    let gate = std::thread::spawn(move || {
        renderer.texture_io_action(move |_| {
            entered.send(()).unwrap();
            released.recv_timeout(Duration::from_secs(5)).unwrap();
        })
    });
    entry.recv_timeout(Duration::from_secs(5)).unwrap();
    f.resources
        .publish_host_sync(HostSyncFlags::FORCE)
        .unwrap()
        .unwrap();
    let (started, start) = mpsc::sync_channel(1);
    let (finished, finish) = mpsc::sync_channel(1);
    let memory = f.resources.memory.clone();
    let address = f.cpu;
    let reader = std::thread::spawn(move || {
        started.send(()).unwrap();
        let mut bytes = [0x5a; 64];
        let result = memory.cpu_view().read(address, &mut bytes);
        finished.send((result, bytes)).unwrap();
    });
    start.recv_timeout(Duration::from_secs(5)).unwrap();
    assert!(matches!(
        finish.recv_timeout(Duration::from_millis(100)),
        Err(mpsc::RecvTimeoutError::Timeout)
    ));
    // The queued sync submission fails in the real renderer, which closes
    // GAL and releases the tracked CPU reader before any bytes are copied.
    jinnxd_vulkan::fault::fail_once(jinnxd_vulkan::fault::FaultPoint::Submit);
    release.send(()).unwrap();
    gate.join().unwrap().unwrap();
    let (result, bytes) = finish.recv_timeout(Duration::from_secs(5)).unwrap();
    reader.join().unwrap();
    assert!(matches!(
        result,
        Err(jinnxd_memory::GuestMemoryError::Tracking(_))
    ));
    assert_eq!(bytes, [0x5a; 64]);
    assert!(f.handles(texture).iter().all(|handle| handle.modified()));
    let mut again = [0xa5; 64];
    assert!(matches!(
        f.resources.memory.cpu_view().read(f.cpu, &mut again),
        Err(jinnxd_memory::GuestMemoryError::Tracking(_))
    ));
    assert_eq!(again, [0xa5; 64]);
    let Fixture {
        resources, native, ..
    } = f;
    drop(resources);
    let error = native.finish().unwrap_err();
    assert!(
        matches!(
            error,
            jinnxd_vulkan::Error::Vulkan(ash::vk::Result::ERROR_OUT_OF_HOST_MEMORY)
        ),
        "{error:?}"
    );
}

/// Points entry 0 of the pool at `pool_page` to the 8 by 2 texture in
/// `page` and returns the texture the pool gives for it.
fn pool_texture(f: &mut Fixture, pool_page: u64, page: u64) -> TextureId {
    f.write(
        pool_page,
        &descriptor_bytes(linear_descriptor(GPU + page * PAGE_SIZE, 8, 2, 32)),
    );
    f.resources.advance_sequence();
    let maps = f.resources.read_view();
    f.resources
        .channel
        .pools
        .find_or_create(&mut f.resources.textures, f.cpu + pool_page * PAGE_SIZE, 0)
        .unwrap()
        .get(&mut f.resources.textures, &maps, 0, true)
        .unwrap()
        .unwrap()
}

#[test]
#[ignore = "requires headless Vulkan"]
fn rotating_pool_entry_keeps_textures_until_they_age_out() {
    const POOL_PAGE: u64 = 9;
    const PAGES: [u64; 4] = [1, 2, 3, 4];
    // Each texture returns after 24 frames, well past the two ticks every
    // released texture is kept.
    const FRAMES_PER_STEP: u64 = 6;
    let mut f = Fixture::with_pages(10);
    for page in PAGES {
        f.write(page, &[page as u8; 64]);
    }
    let tick = |f: &mut Fixture, frames: u64| {
        for _ in 0..frames {
            f.resources.textures.tick().unwrap();
        }
    };
    let first = PAGES.map(|page| {
        let texture = pool_texture(&mut f, POOL_PAGE, page);
        tick(&mut f, FRAMES_PER_STEP);
        texture
    });
    let shared = first.map(|texture| f.shared(texture));
    for round in 0..3 {
        // A guest write to a released texture is loaded at its next use.
        f.write(2, &[round + 10; 64]);
        for (index, page) in PAGES.into_iter().enumerate() {
            let texture = pool_texture(&mut f, POOL_PAGE, page);
            assert_eq!(texture, first[index]);
            let expected = if page == 2 { round + 10 } else { page as u8 };
            assert_eq!(f.host_data(texture), [expected; 64]);
            tick(&mut f, FRAMES_PER_STEP);
        }
    }
    // Textures the pool no longer uses end after their time.
    pool_texture(&mut f, POOL_PAGE, 1);
    tick(&mut f, crate::image::released_textures::RELEASED_TICKS);
    assert!(shared[0].upgrade().is_some());
    assert!(
        shared[1..]
            .iter()
            .all(|texture| texture.upgrade().is_none())
    );
}
