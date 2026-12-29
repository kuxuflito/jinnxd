#[path = "../common/mod.rs"]
mod common;
#[path = "../common/counter.rs"]
mod counter;
use crate::failure_log;
use crate::test_support;
#[path = "../common/gal.rs"]
mod gal;
use crate::*;
use jinnxd_memory::{GuestMemory, PAGE_SIZE};
use jinnxd_vulkan::{Instance, graphics::*};
#[derive(Default)]
struct Effects {
    reports: Vec<(CounterKind, u64)>,
}
impl ThreedEffects for Effects {
    type CounterView = counter::View;
    fn method(
        &mut self,
        _offset: u32,
        _value: u32,
        _state: &RegisterState,
        _resources: &mut GuestResources,
    ) -> Result<(), ThreedError> {
        Ok(())
    }
    fn conditional(
        &mut self,
        address: u64,
        condition: u32,
        resources: &mut GuestResources,
    ) -> Result<bool, ThreedError> {
        if condition == 1 {
            return Ok(true);
        }
        if condition == 0 {
            return Ok(false);
        }
        let cpu = resources
            .maps
            .translate(address)
            .map_err(ThreedError::backend)?;
        let view = resources.channel.memory.device_view();
        let mut bytes = [0; 24];
        view.read_tracked(cpu, &mut bytes)
            .map_err(ThreedError::backend)?;
        Ok(match condition {
            2 => u32::from_le_bytes(bytes[4..8].try_into().unwrap()) != 0,
            3 => bytes[..8] == bytes[16..24],
            4 => bytes[..8] != bytes[16..24],
            _ => true,
        })
    }
    fn counter_report(
        &mut self,
        kind: CounterKind,
        _address: u64,
        _: crate::report_semaphore::Structure,
        _timestamp: u64,
        _divisor: f32,
    ) -> Result<jinnxd_vulkan::gal::CounterEvent<counter::View>, ThreedError> {
        self.reports.push((kind, 0));
        Ok(jinnxd_vulkan::gal::CounterEvent::new(counter::View::default()).0)
    }
    fn timestamp(&self) -> u64 {
        0
    }
    fn architecture(&self) -> crate::GpuArchitecture {
        crate::GpuArchitecture::Maxwell
    }
}
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn guest_vtg_draws_execute_vertex_and_geometry_children() {
    run(DrawFixture::Vertex);
    run(DrawFixture::Geometry);
}
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn vtg_draw_keeps_sampled_texture_when_its_pool_is_unmapped() {
    run(DrawFixture::UnmappedPool);
}
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn skipped_buffer_bounds_keep_the_previous_renderer_assignments() {
    run(DrawFixture::SkippedBuffers);
}
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn zero_count_vtg_commits_child_image_and_the_next_draw() {
    run(DrawFixture::ChildImage);
}
enum DrawFixture {
    Vertex,
    Geometry,
    UnmappedPool,
    SkippedBuffers,
    ChildImage,
}

fn run(fixture: DrawFixture) {
    let failures = failure_log::events();
    let geometry = matches!(fixture, DrawFixture::Geometry);
    let retain_texture = matches!(fixture, DrawFixture::UnmappedPool);
    let skip_buffers = matches!(fixture, DrawFixture::SkippedBuffers);
    let child_image = matches!(fixture, DrawFixture::ChildImage);
    const ALIGN: u64 = 65536;
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) =
        jinnxd_vulkan::fault::device_for_graphics_transforms(&instance, false, false, true)
            .unwrap();
    let mut native = gal::Native::new(device.clone(), queue);
    let (memory, cpu) = common::process(7 * ALIGN / PAGE_SIZE);
    let owner = memory.retained_owner();
    let mut resources =
        test_support::Resources::new(native.take_producer(), owner.clone()).unwrap();
    resources
        .address_space()
        .lock()
        .unwrap()
        .map(ALIGN, cpu, ALIGN, MappingKind::PITCH)
        .unwrap();
    resources
        .address_space()
        .lock()
        .unwrap()
        .map(2 * ALIGN, cpu + ALIGN, ALIGN, MappingKind::PITCH)
        .unwrap();
    resources
        .address_space()
        .lock()
        .unwrap()
        .map(3 * ALIGN, cpu + 2 * ALIGN, ALIGN, MappingKind::PITCH)
        .unwrap();
    for index in 4..=7 {
        resources
            .address_space()
            .lock()
            .unwrap()
            .map(
                index * ALIGN,
                cpu + (index - 1) * ALIGN,
                ALIGN,
                MappingKind::PITCH,
            )
            .unwrap();
    }
    let fixture: serde_json::Value = serde_json::from_str(
        include_str!("../../../../tests/fixtures/shader-graphics-transforms-spirv.jsonl")
            .lines()
            .nth(usize::from(geometry))
            .unwrap(),
    )
    .unwrap();
    for (key, offset) in [
        ("vertex_words", 0),
        ("fragment_words", 4096),
        ("geometry_words", 8192),
    ] {
        if !fixture["input"][key].is_array() {
            continue;
        }
        let mut words: Vec<_> = fixture["input"][key]
            .as_array()
            .unwrap()
            .iter()
            .map(|word| u64::from_str_radix(word.as_str().unwrap(), 16).unwrap())
            .collect();
        if retain_texture && key == "fragment_words" {
            let sampled: serde_json::Value = serde_json::from_str(
                include_str!("../../../../tests/fixtures/shader-graphics-sampled-spirv.jsonl")
                    .lines()
                    .find(|line| line.contains("\"sampled-fragment-implicit\""))
                    .unwrap(),
            )
            .unwrap();
            words = sampled["input"]["fragment_words"]
                .as_array()
                .unwrap()
                .iter()
                .map(|word| u64::from_str_radix(word.as_str().unwrap(), 16).unwrap())
                .collect();
        }
        if !geometry && key == "vertex_words" {
            // Store the same value through a second descriptor in CB0.
            words[24] = 0x4c98_0000_0007_0008 | (4 << 20);
            words.extend([0xeedc_0000_0007_0809, 0, 0xe300_0000_0007_000f]);
        }
        if skip_buffers && key == "fragment_words" {
            words[11] = 0x4c98_0000_0007_0000;
        }
        if child_image && key == "vertex_words" {
            *words.last_mut().unwrap() = 0x0100_0000_0007_f001;
            words.extend([
                0x0100_0000_0007_f002,
                0x0100_0000_0257_f004,
                0,
                0xeb28_0006_0017_0104,
                0xe300_0000_0007_000f,
            ]);
        }
        let bytes: Vec<_> = words.into_iter().flat_map(u64::to_le_bytes).collect();
        owner.cpu_view().write(cpu + offset, &bytes).unwrap();
    }
    // This fixture's primitive-indexed ALD preserves raw words. The signed
    // native texel view must retain the original float-position bit patterns.
    let vertices: Vec<_> = [-1f32, -1., 0., 1., 3., -1., 0., 1., -1., 3., 0., 1.]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    owner.cpu_view().write(cpu + ALIGN, &vertices).unwrap();
    let descriptor: Vec<_> = [4 * ALIGN as u32, 0, 16, 0, 6 * ALIGN as u32, 0, 16, 0]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    owner
        .cpu_view()
        .write(cpu + 4 * ALIGN, &descriptor)
        .unwrap();
    let compiler = native.compiler.clone();
    let mut engine = ThreedEngine::new_initialized(crate::GpuArchitecture::Maxwell);
    let mut executor = ThreedExecutor::default();
    let mut effects = Effects::default();
    if retain_texture || child_image {
        let pool = 7 * ALIGN;
        let tic = [
            (if child_image { 0x7ff8fu32 } else { 0x24908u32 })
                | (2 << 19)
                | (3 << 22)
                | (4 << 25)
                | (5 << 28),
            (pool + 4096) as u32,
            2 << 21,
            1,
            1 << 23,
            1 << 31,
            0,
            0,
        ];
        let bytes: Vec<_> = tic.into_iter().flat_map(u32::to_le_bytes).collect();
        owner.cpu_view().write(cpu + 6 * ALIGN, &bytes).unwrap();
        owner
            .cpu_view()
            .write(cpu + 6 * ALIGN + 4096, &[255, 0, 0, 255])
            .unwrap();
        for (offset, value) in [
            (0x1578, pool as u32),
            (0x157c, 0),
            (0x1560, (pool + 2048) as u32),
            (0x1564, 0),
            (0x2608, 5),
        ] {
            engine
                .write(
                    offset,
                    value,
                    &mut executor.backend(resources.view(), &compiler, &mut effects),
                )
                .unwrap();
        }
    }
    if skip_buffers {
        owner
            .cpu_view()
            .write(cpu + 4 * ALIGN + 256, &0.25f32.to_le_bytes())
            .unwrap();
        for (offset, value) in [
            (0x2380, 16),
            (0x2384, 0),
            (0x2388, (5 * ALIGN + 256) as u32),
            (0x2490, 1),
        ] {
            engine
                .write(
                    offset,
                    value,
                    &mut executor.backend(resources.view(), &compiler, &mut effects),
                )
                .unwrap();
        }
    }
    let methods = [
        (0x124, 2),
        (0x800, 0),
        (0x804, (3 * ALIGN) as u32),
        (0x808, 16),
        (0x80c, 2),
        (0x810, 0xd5),
        (0x814, 0x1000),
        (0x818, 1),
        (0x121c, 1),
        (0x1538, 0),
        (0x12cc, 2),
        (0x12e8, 2),
        (0x12e4, 2),
        (0x135c, 2),
        (0x1360, 3),
        // Blend factors one and zero overwrite with the source color.
        (0x1344, 0x4001),
        (0x1348, 0x4000),
        (0x37c, 1),
        (0x1918, 0),
        (0x192c, 1),
        (0xa00, 2f32.to_bits()),
        (0xa04, 1f32.to_bits()),
        (0xa08, 1f32.to_bits()),
        (0xa0c, 2f32.to_bits()),
        (0xa10, 1f32.to_bits()),
        (0xa14, 0),
        (0xc08, 0),
        (0xc0c, 1f32.to_bits()),
        (0xd7c, 1),
        (0x193c, 1),
        (0xe00, 0),
        (0x13ac, 0),
        (0x1608, 0),
        (0x160c, ALIGN as u32),
        (0x2040, 1),
        (0x2044, 0),
        (0x2140, 1),
        (0x2144, 4096),
        (0x2100, u32::from(geometry)),
        (0x2104, 8192),
        (0x2380, 32),
        (0x2384, 0),
        (0x2388, (5 * ALIGN) as u32),
        (0x2410, 1),
        // The enable uses bit 0: value 2 keeps per-vertex fetches.
        (0x1884, 2),
        (0x1c0c, 1),
        (0x1c00, 16 | 1 << 12),
        (0x1c04, 0),
        (0x1c08, (2 * ALIGN) as u32),
        (0x1f00, 0),
        (0x1f04, (2 * ALIGN + 47) as u32),
        (0x1160, if geometry { 0x3820_0000 } else { 0x3020_0000 }),
        (0xd74, 0),
        (0xd78, 0),
        (0x1618, 4),
        (0x1614, 0),
    ];
    for (offset, value) in crate::test_support::target_clips(4, 2)
        .into_iter()
        .chain(methods)
    {
        let mut backend = executor.backend(resources.view(), &compiler, &mut effects);
        engine.write(offset, value, &mut backend).unwrap();
    }
    if child_image {
        for (offset, value) in [(0x1618, 4), (0x1614, 0)] {
            engine
                .write(
                    offset,
                    value,
                    &mut executor.backend(resources.view(), &compiler, &mut effects),
                )
                .unwrap();
        }
        let maps = resources.read_view();
        let texture = resources
            .channel
            .pools
            .find_or_create(&mut resources.textures, cpu + 6 * ALIGN, 0)
            .unwrap()
            .get(&mut resources.textures, &maps, 0, false)
            .unwrap()
            .unwrap();
        assert!(
            resources
                .textures
                .texture(texture)
                .unwrap()
                .group()
                .unwrap()
                .modified_sequence()
                > 0,
            "{:?}",
            failure_log::since(&failures)
        );
    }
    // A zero-count draw commits vertex helper data without shader invocations;
    // the following real draw binds that existing buffer.
    let sync = test_support::publish(&mut resources.view(), HostSyncFlags::FORCE)
        .unwrap()
        .unwrap();
    native.renderer.wait_sync(sync).unwrap();
    let mut untouched = [1; 32];
    owner
        .cpu_view()
        .read(cpu + 2 * ALIGN, &mut untouched)
        .unwrap();
    assert_eq!(untouched, [0; 32]);
    for (offset, value) in [(0xd78, 3), (0x1618, 4), (0x1614, 0)] {
        engine
            .write(
                offset,
                value,
                &mut executor.backend(resources.view(), &compiler, &mut effects),
            )
            .unwrap();
    }
    // A guest read flushes the bound target. Its unbind then asks for a host
    // sync at once, as linear targets start above the flush-pressure
    // threshold; repeated refresh creates no fence.
    let mut flushed = [0; 32];
    owner
        .cpu_view()
        .read(cpu + 2 * ALIGN, &mut flushed)
        .unwrap();
    let sync = resources.textures.context().sync.sync_number();
    executor
        .refresh_modified_textures(&mut resources.view())
        .unwrap();
    assert_eq!(resources.textures.context().sync.sync_number(), sync + 1);
    native.renderer.wait_sync(sync).unwrap();
    executor
        .refresh_modified_textures(&mut resources.view())
        .unwrap();
    assert_eq!(resources.textures.context().sync.sync_number(), sync + 1);
    if let Some(sync) = test_support::publish(&mut resources.view(), HostSyncFlags::FORCE).unwrap()
    {
        native.renderer.wait_sync(sync).unwrap();
    }
    let mut pixels = vec![0; 32];
    owner.cpu_view().read(cpu + 2 * ALIGN, &mut pixels).unwrap();
    let color = pixels.as_slice();
    let expected = if retain_texture {
        [8, 0, 0, 255]
    } else {
        [64, 0, 0, 255]
    };
    assert!(
        color.chunks_exact(4).all(|pixel| pixel == expected),
        "{pixels:?}"
    );
    if retain_texture {
        resources
            .address_space()
            .lock()
            .unwrap()
            .unmap(7 * ALIGN, ALIGN)
            .unwrap();
        owner.cpu_view().write(cpu + 2 * ALIGN, &[0; 32]).unwrap();
        resources.advance_sequence();
        for (offset, value) in [(0x1618, 4), (0x1614, 0)] {
            engine
                .write(
                    offset,
                    value,
                    &mut executor.backend(resources.view(), &compiler, &mut effects),
                )
                .unwrap();
        }
        let sync = test_support::publish(&mut resources.view(), HostSyncFlags::FORCE)
            .unwrap()
            .unwrap();
        native.renderer.wait_sync(sync).unwrap();
        owner.cpu_view().read(cpu + 2 * ALIGN, &mut pixels).unwrap();
        assert!(
            pixels.chunks_exact(4).all(|pixel| pixel == expected),
            "{pixels:?}"
        );
    }
    if skip_buffers {
        let maps = resources.read_view();
        let selected = BufferCache::translate_multi_buffers(&maps, 4 * ALIGN, 16).unwrap();
        let range = resources
            .buffers
            .get_buffer_range(
                &mut resources.renderer_resources.gal,
                &selected,
                crate::buffers::BufferStage::default(),
                false,
            )
            .unwrap();
        resources
            .renderer_resources
            .gal
            .set_buffer_data(range.buffer, range.offset as u64, &222u32.to_le_bytes())
            .unwrap();
        owner
            .cpu_view()
            .write(cpu + 4 * ALIGN, &0u64.to_le_bytes())
            .unwrap();
        resources.advance_sequence();
        for (offset, value) in [(0x2490, 0), (0x1618, 4), (0x1614, 0)] {
            engine
                .write(
                    offset,
                    value,
                    &mut executor.backend(resources.view(), &compiler, &mut effects),
                )
                .unwrap();
        }
        let sync = test_support::publish(&mut resources.view(), HostSyncFlags::FORCE)
            .unwrap()
            .unwrap();
        native.renderer.wait_sync(sync).unwrap();
        let mut stored = [0; 4];
        native
            .renderer
            .get_buffer_data(&range.buffer, range.offset as u64, &mut stored)
            .unwrap();
        assert_eq!(stored, 111u32.to_le_bytes());
        owner.cpu_view().read(cpu + 2 * ALIGN, &mut pixels).unwrap();
        assert!(
            pixels.chunks_exact(4).all(|pixel| pixel == expected),
            "{pixels:?}"
        );
        engine
            .write(
                0x2410,
                0,
                &mut executor.backend(resources.view(), &compiler, &mut effects),
            )
            .unwrap();
        engine
            .write(
                0x1618,
                4,
                &mut executor.backend(resources.view(), &compiler, &mut effects),
            )
            .unwrap();
        let error = engine
            .write(
                0x1614,
                0,
                &mut executor.backend(resources.view(), &compiler, &mut effects),
            )
            .unwrap_err();
        assert!(
            matches!(error, ThreedError::Backend(error) if error.downcast_ref::<BufferCacheError>().and_then(std::error::Error::source).is_some_and(|source| source.is::<jinnxd_memory::GuestMemoryError>()))
        );
    }
    if !geometry && !retain_texture && !skip_buffers && !child_image {
        let mut stored = [0; 4];
        owner.cpu_view().read(cpu + 3 * ALIGN, &mut stored).unwrap();
        assert_eq!(u32::from_le_bytes(stored), 111);
        owner.cpu_view().read(cpu + 5 * ALIGN, &mut stored).unwrap();
        assert_eq!(u32::from_le_bytes(stored), 111);
        for changed in [false, true] {
            if changed {
                owner
                    .cpu_view()
                    .write(cpu + 4 * ALIGN, &(7 * ALIGN as u32).to_le_bytes())
                    .unwrap();
            }
            resources.advance_sequence();
            for (offset, value) in [(0x1618, 4), (0x1614, 0)] {
                let mut backend = executor.backend(resources.view(), &compiler, &mut effects);
                engine.write(offset, value, &mut backend).unwrap();
            }
            // Each draw records the writes of every storage slot it writes.
            let maps = resources.read_view();
            let peer = resources.buffers.check_modified(
                &mut resources.renderer_resources.gal,
                &maps,
                6 * ALIGN,
                16,
            );
            assert!(peer.unwrap().0);
            let first = if changed { 7 } else { 4 } * ALIGN;
            let first = resources.buffers.check_modified(
                &mut resources.renderer_resources.gal,
                &maps,
                first,
                16,
            );
            assert!(first.unwrap().0);
        }
        let sync = test_support::publish(&mut resources.view(), HostSyncFlags::FORCE)
            .unwrap()
            .unwrap();
        native.renderer.wait_sync(sync).unwrap();
        // The changed descriptor rebinds the slot: the shader's value reaches
        // GPU 7 * ALIGN, not only the write record.
        owner.cpu_view().read(cpu + 6 * ALIGN, &mut stored).unwrap();
        assert_eq!(u32::from_le_bytes(stored), 111);
        owner.cpu_view().read(cpu + 5 * ALIGN, &mut stored).unwrap();
        assert_eq!(u32::from_le_bytes(stored), 111);
    }
    drop((
        executor, engine, compiler, resources, native, device, instance,
    ));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}
