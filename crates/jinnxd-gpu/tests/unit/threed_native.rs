#[path = "../common/mod.rs"]
mod common;
use crate::router;
#[path = "../common/counter.rs"]
mod counter;
use crate::test_support;
#[path = "../common/gal.rs"]
mod gal;
use crate::*;
use jinnxd_memory::{GuestMemory, PAGE_SIZE};
use jinnxd_vulkan::{Device, Instance, graphics::*};
use std::{
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};
#[derive(Default)]
struct Effects {
    reports: Vec<(
        CounterKind,
        jinnxd_vulkan::gal::CounterConsumer<counter::View>,
    )>,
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
        let (event, consumer) = jinnxd_vulkan::gal::CounterEvent::new(counter::View::default());
        self.reports.push((kind, consumer));
        Ok(event)
    }
    fn timestamp(&self) -> u64 {
        0
    }
    fn architecture(&self) -> crate::GpuArchitecture {
        crate::GpuArchitecture::Maxwell
    }
}
fn publish_and_wait(resources: &mut GuestResources) {
    let sync = test_support::publish(resources, HostSyncFlags::FORCE)
        .unwrap()
        .unwrap();
    resources.renderer_resources.gal.wait_sync(sync).unwrap();
}
fn complete_report(
    resources: &test_support::Resources,
    event: &mut jinnxd_vulkan::gal::CounterConsumer<counter::View>,
) -> CounterResult {
    resources
        .renderer_resources
        .gal
        .flush_pending_query()
        .unwrap();
    let counters = resources.renderer_resources.gal.counter_context();
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        if let Some(result) = event
            .with_reader(&counters, |mut reader| {
                loop {
                    if let jinnxd_vulkan::graphics::CounterStatus::Ready(result) =
                        reader.poll().unwrap()
                    {
                        break result;
                    }
                    assert!(Instant::now() < deadline);
                    std::thread::yield_now();
                }
            })
            .unwrap()
        {
            return result;
        }
        assert!(Instant::now() < deadline);
        std::thread::yield_now();
    }
}

/// The guest bytes the draws wrote through transform feedback, read as the
/// CPU reads them after a host sync: the tracked read flushes them.
fn read_feedback(resources: &mut GuestResources, address: u64, size: u64) -> Vec<u8> {
    publish_and_wait(resources);
    let cpu = resources.maps.translate(address).unwrap();
    let mut bytes = vec![0; size as usize];
    resources
        .channel
        .memory
        .cpu_view()
        .read(cpu, &mut bytes)
        .unwrap();
    bytes
}
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn guest_draws_render_maxwell_fixture_to_guest_targets() {
    const ALIGN: u64 = 65536;
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let mut native = gal::Native::new(device.clone(), queue);
    let compiler = native.compiler.clone();
    let (memory, cpu) = common::process(6 * ALIGN / PAGE_SIZE);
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
    let fixture: serde_json::Value = serde_json::from_str(
        include_str!("../../../../tests/fixtures/shader-graphics-spirv.jsonl")
            .lines()
            .next()
            .unwrap(),
    )
    .unwrap();
    for (key, offset) in [("vertex_words", 0u64), ("fragment_words", 4096)] {
        let bytes: Vec<_> = fixture["input"][key]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|word| {
                u64::from_str_radix(word.as_str().unwrap(), 16)
                    .unwrap()
                    .to_le_bytes()
            })
            .collect();
        owner.cpu_view().write(cpu + offset, &bytes).unwrap();
    }
    let vertices: Vec<_> = [-1f32, -1., 0., 1., 3., -1., 0., 1., -1., 3., 0., 1.]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    owner.cpu_view().write(cpu + ALIGN, &vertices).unwrap();
    let mut engine = ThreedEngine::new_initialized(crate::GpuArchitecture::Maxwell);
    let mut executor = ThreedExecutor::default();
    let mut effects = Effects::default();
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
        (0x135c, 3),
        (0x1360, 2),
        (0x1344, 0x4000),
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
        (0x1c00, 16 | 1 << 12),
        (0x1c04, 0),
        (0x1c08, (2 * ALIGN) as u32),
        // Ordinary arrays use their actual count, even when the
        // end register names the end of the GPU address space.
        (0x1f00, 0xff),
        (0x1f04, u32::MAX),
        (0x1160, 1 << 21 | 7 << 27),
        (0xd74, 0),
        (0xd78, 3),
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
    // Several production draws share one logical query reported by the guest.
    for _ in 0..2 {
        for (offset, value) in [(0x1618, 4), (0x1614, 0)] {
            let mut backend = executor.backend(resources.view(), &compiler, &mut effects);
            engine.write(offset, value, &mut backend).unwrap();
        }
    }
    let mut backend = executor.backend(resources.view(), &compiler, &mut effects);
    engine
        .write(0x1b0c, 2 | (0x15 << 23), &mut backend)
        .unwrap();
    let report = &mut effects.reports[0].1;
    assert_eq!(complete_report(&resources, report).value, 24);
    // Start another interval, then force a native submission before reporting.
    for (offset, value) in [(0x1618, 4), (0x1614, 0)] {
        let mut backend = executor.backend(resources.view(), &compiler, &mut effects);
        engine.write(offset, value, &mut backend).unwrap();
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
    resources.renderer_resources.gal.wait_sync(sync).unwrap();
    executor
        .refresh_modified_textures(&mut resources.view())
        .unwrap();
    assert_eq!(resources.textures.context().sync.sync_number(), sync + 1);
    let info = TextureInfo {
        gpu_address: 3 * ALIGN,
        width: 4,
        height: 2,
        depth_or_layers: 1,
        levels: 1,
        samples_in_x: 1,
        samples_in_y: 1,
        stride: 16,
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
    };
    assert!(
        test_support::read_target(&resources, &info)
            .chunks_exact(4)
            .all(|pixel| pixel == [255, 0, 0, 255])
    );
    publish_and_wait(&mut resources.view());
    let mut pixels = [0; 32];
    owner.cpu_view().read(cpu + 2 * ALIGN, &mut pixels).unwrap();
    assert!(
        pixels
            .chunks_exact(4)
            .all(|pixel| pixel == [255, 0, 0, 255])
    );
    // Publishing the host sync preserves the outstanding partial interval across
    // native submissions. Another channel executor shares that interval and
    // reports the eight drawn samples.
    let mut other_executor = ThreedExecutor::default();
    let mut other_engine = ThreedEngine::new_initialized(crate::GpuArchitecture::Maxwell);
    {
        let mut backend = other_executor.backend(resources.view(), &compiler, &mut effects);
        other_engine
            .write(0x1b0c, 2 | (0x15 << 23), &mut backend)
            .unwrap();
    }
    assert_eq!(effects.reports.len(), 2);
    assert_eq!(effects.reports[1].0, CounterKind::SamplesPassed);
    let report = &mut effects.reports[1].1;
    assert_eq!(complete_report(&resources, report).value, 8);

    // Clear the target's guest memory, then remap its GPU address. Group 27
    // remains clean, so the unchanged draw must write the original texture.
    owner.cpu_view().write(cpu + 2 * ALIGN, &[0; 32]).unwrap();
    resources
        .address_space()
        .lock()
        .unwrap()
        .map(3 * ALIGN, cpu + 4 * ALIGN, ALIGN, MappingKind::PITCH)
        .unwrap();
    // An unchanged target binding retains its CPU range after completion.
    // Marking all channel state dirty refreshes address translations separately.
    for (offset, value) in [(0x1618, 4), (0x1614, 0)] {
        let mut backend = executor.backend(resources.view(), &compiler, &mut effects);
        engine.write(offset, value, &mut backend).unwrap();
    }
    let mut original = [0; 32];
    owner
        .cpu_view()
        .read(cpu + 2 * ALIGN, &mut original)
        .unwrap();
    assert!(
        original
            .chunks_exact(4)
            .all(|pixel| pixel == [255, 0, 0, 255])
    );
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
    // The indirect draw reads its arguments through this mapping.
    resources
        .address_space()
        .lock()
        .unwrap()
        .map(4 * ALIGN, cpu + 3 * ALIGN, ALIGN, MappingKind::PITCH)
        .unwrap();
    let arguments: Vec<_> = [3u32, 1, 0, 0]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    owner.cpu_view().write(cpu + 3 * ALIGN, &arguments).unwrap();
    // A tracked CPU write waits for the target writeback before overwriting it.
    owner.cpu_view().write(cpu + 2 * ALIGN, &[0; 32]).unwrap();
    let draw = GuestDraw::Indirect {
        address: 4 * ALIGN,
        size: 16,
        count_address: None,
        max_count: 1,
        stride: 16,
        indexed: false,
        index_count: 0,
    };
    let mut backend = executor.backend(resources.view(), &compiler, &mut effects);
    engine.draw(draw.clone(), 4, &mut backend).unwrap();
    // Refreshing textures at the end of the command buffer unbinds the target.
    executor
        .refresh_modified_textures(&mut resources.view())
        .unwrap();
    assert!(
        test_support::read_target(&resources, &info)
            .chunks_exact(4)
            .all(|pixel| pixel == [255, 0, 0, 255]),
        "indirect draw renders its guest arguments"
    );
    // The capture starts at the loaded write pointer, here the buffer start.
    resources
        .address_space()
        .lock()
        .unwrap()
        .map(6 * ALIGN, cpu + 5 * ALIGN, ALIGN, MappingKind::PITCH)
        .unwrap();
    for (offset, value) in [
        (0x744, 1),
        (0x380, 1),
        (0x384, 0),
        (0x388, (6 * ALIGN) as u32),
        (0x38c, 48),
        (0x390, 0),
        (0x700, 0),
        (0x704, 4),
        (0x708, 16),
        (0x2800, u32::from_le_bytes([28, 29, 30, 31])),
        (0x1618, 4),
        (0x1614, 0),
    ] {
        let mut backend = executor.backend(resources.view(), &compiler, &mut effects);
        engine.write(offset, value, &mut backend).unwrap();
    }
    let feedback = read_feedback(&mut resources.view(), 6 * ALIGN, 48);
    // Force state refresh after the CPU readback before resuming draws.
    executor.force_state_update();
    assert_eq!(feedback, vertices);
    // Scaled 32-bit fetch uses integer vertex storage and shader conversion.
    // Constant attributes use the renderer's stride-zero all-zero buffer.
    let integer_vertices: Vec<_> = [-1i32, -1, 0, 1, 3, -1, 0, 1, -1, 3, 0, 1]
        .into_iter()
        .flat_map(i32::to_le_bytes)
        .collect();
    owner
        .cpu_view()
        .write(cpu + ALIGN, &integer_vertices)
        .unwrap();
    for (attribute, expected) in [
        (1 << 21 | 6 << 27, vertices.clone()),
        (1 << 21 | 7 << 27 | 64, vec![0; 48]),
    ] {
        let direct = GuestDraw::Direct {
            count: 3,
            instances: 1,
            first: 0,
            vertex_offset: 0,
            first_instance: 0,
            first_instance_id: 0,
            indexed: false,
            inline_index_count: Default::default(),
        };
        // Each case captures from the buffer start.
        for (offset, value) in [(0x1160, attribute), (0x390, 0)] {
            let mut backend = executor.backend(resources.view(), &compiler, &mut effects);
            engine.write(offset, value, &mut backend).unwrap();
        }
        let mut backend = executor.backend(resources.view(), &compiler, &mut effects);
        engine.draw(direct.clone(), 4, &mut backend).unwrap();
        let feedback = read_feedback(&mut resources.view(), 6 * ALIGN, 48);
        // Force state refresh after the CPU readback before resuming draws.
        executor.force_state_update();
        assert_eq!(feedback, expected);
    }
    // Consecutive draws append within the active feedback span. No readback,
    // upload, rebind, or shader change occurs between these draws.
    owner.cpu_view().write(cpu + ALIGN, &vertices).unwrap();
    owner.cpu_view().write(cpu + 5 * ALIGN, &[0; 144]).unwrap();
    for (offset, value) in [(0x1160, 1 << 21 | 7 << 27), (0x38c, 144), (0x390, 0)] {
        let mut backend = executor.backend(resources.view(), &compiler, &mut effects);
        engine.write(offset, value, &mut backend).unwrap();
    }
    for _ in 0..2 {
        for (offset, value) in [(0x1618, 4), (0x1614, 0)] {
            let mut backend = executor.backend(resources.view(), &compiler, &mut effects);
            engine.write(offset, value, &mut backend).unwrap();
        }
    }
    let feedback = read_feedback(&mut resources.view(), 6 * ALIGN, 96);
    // Force state refresh after the CPU readback before resuming draws.
    executor.force_state_update();
    assert_eq!(feedback, [vertices.clone(), vertices.clone()].concat());
    // A submission ends the rendering; the next capture still appends.
    publish_and_wait(&mut resources.view());
    resources.advance_sequence();
    owner.cpu_view().write(cpu + 5 * ALIGN, &[0; 144]).unwrap();
    for (offset, value) in [(0x1618, 4), (0x1614, 0)] {
        let mut backend = executor.backend(resources.view(), &compiler, &mut effects);
        engine.write(offset, value, &mut backend).unwrap();
    }
    let feedback = read_feedback(&mut resources.view(), 6 * ALIGN, 144);
    // Force state refresh after the CPU readback before resuming draws.
    executor.force_state_update();
    assert_eq!(feedback, [vec![0; 96], vertices.clone()].concat());
    // The ordinary register path uses the existing conversion helpers rather
    // than VTG. Packed 16-bit writes preserve the guest 8-bit index state and inline words.
    let four_vertices = [vertices.clone(), vertices[..16].to_vec()].concat();
    owner.cpu_view().write(cpu + ALIGN, &four_vertices).unwrap();
    // These CPU writes start a new synchronization sequence.
    resources.advance_sequence();
    for (primitive, indexed, expected_slots) in [
        (7, false, vec![0usize, 1, 2, 0, 2, 3]),
        (7, true, vec![0, 1, 2, 0, 2, 0]),
        (2, false, vec![0, 1, 1, 2, 2, 0]),
        // The explicit closing pass appends the closing line.
        (2, true, vec![0, 1, 1, 2, 2, 0]),
    ] {
        publish_and_wait(&mut resources.view());
        owner.cpu_view().write(cpu + 5 * ALIGN, &[0; 96]).unwrap();
        resources.advance_sequence();
        let count = if primitive == 2 { 3 } else { 4 };
        let mut methods = vec![
            (0x1f04, (2 * ALIGN + 63) as u32),
            (0x38c, 96),
            (0x390, 0),
            (0xd78, count),
        ];
        if indexed {
            methods.push((0x17d8, 0));
            methods.push((0x15f0, 1 << 16));
            if primitive == 2 {
                methods.push((0x15e8, 2));
            } else {
                methods.push((0x15f0, 2));
            }
        }
        if primitive == 7 && indexed {
            methods.push((0x17e8, (primitive << 28) | (count << 16)));
        } else {
            methods.extend([(0x1618, primitive), (0x1614, 0)]);
        }
        for (offset, value) in methods {
            let mut backend = executor.backend(resources.view(), &compiler, &mut effects);
            engine.write(offset, value, &mut backend).unwrap();
        }
        if indexed {
            assert_eq!(engine.read(0x17d8).unwrap(), 0);
        }
        if primitive == 7 && indexed {
            // A null index buffer keeps the renderer's inline 32-bit binding. A
            // zero draw publishes TF binding metadata without outputs.
            let zero = GuestDraw::Direct {
                count: 0,
                instances: 1,
                first: 0,
                vertex_offset: 0,
                first_instance: 0,
                first_instance_id: 0,
                indexed: true,
                inline_index_count: Default::default(),
            };
            let mut backend = executor.backend(resources.view(), &compiler, &mut effects);
            engine.draw(zero.clone(), 4, &mut backend).unwrap();
            assert_eq!(engine.read(0x17d8).unwrap(), 0);
        }
        let feedback = read_feedback(&mut resources.view(), 6 * ALIGN, 96);
        // Force state refresh after the CPU readback before resuming draws.
        executor.force_state_update();
        let expected: Vec<_> = expected_slots
            .into_iter()
            .flat_map(|slot| four_vertices[slot * 16..slot * 16 + 16].iter().copied())
            .collect();
        let bytes = &feedback;
        assert_eq!(
            &bytes[..expected.len()],
            &expected,
            "primitive {primitive}, indexed {indexed}"
        );
        if primitive == 7 && indexed {
            let mut next_executor = ThreedExecutor::default();
            let marker = test_support::publish(&mut resources.view(), HostSyncFlags::FORCE)
                .unwrap()
                .unwrap();
            resources.renderer_resources.gal.wait_sync(marker).unwrap();
            owner.cpu_view().write(cpu + 5 * ALIGN, &[0; 96]).unwrap();
            resources.advance_sequence();
            let next = GuestDraw::Direct {
                count: 3,
                instances: 1,
                first: 0,
                vertex_offset: 0,
                first_instance: 0,
                first_instance_id: 0,
                indexed: true,
                inline_index_count: Default::default(),
            };
            let mut backend = next_executor.backend(resources.view(), &compiler, &mut effects);
            engine.write(0x390, 0, &mut backend).unwrap();
            engine.draw(next.clone(), 4, &mut backend).unwrap();
            let feedback = read_feedback(&mut resources.view(), 6 * ALIGN, 96);
            // Force state refresh after the CPU readback before resuming draws.
            executor.force_state_update();
            assert_eq!(&feedback[..48], &four_vertices[..48]);
        }
    }
    owner.cpu_view().write(cpu + ALIGN, &vertices).unwrap();
    // A draw after a clear of another target binds its own target again.
    let drawn = TextureInfo {
        gpu_address: 3 * ALIGN + 8192,
        ..info.clone()
    };
    let cleared = TextureInfo {
        gpu_address: 3 * ALIGN + 12288,
        ..info.clone()
    };
    for (offset, value) in [
        (0x744, 0),
        (0x804, cleared.gpu_address as u32),
        (0x840, 0),
        (0x844, drawn.gpu_address as u32),
        (0x848, 16),
        (0x84c, 2),
        (0x850, 0xd5),
        (0x854, 0x1000),
        (0x858, 1),
        (0x85c, 0),
        (0x121c, 1 | 1 << 4),
        (0x1618, 4),
        (0x1614, 0),
        (0x1618, 4),
        (0x1614, 0),
        (0xd80, 0),
        (0xd84, 0),
        (0xd88, 0),
        (0xd8c, 0),
        (0x19d0, 15 << 2),
        (0x1618, 4),
        (0x1614, 0),
        (0x121c, 1),
    ] {
        let mut backend = executor.backend(resources.view(), &compiler, &mut effects);
        engine.write(offset, value, &mut backend).unwrap();
    }
    assert!(
        test_support::read_target(&resources, &drawn)
            .chunks_exact(4)
            .all(|pixel| pixel == [255, 0, 0, 255])
    );
    assert!(
        test_support::read_target(&resources, &cleared)
            .iter()
            .all(|byte| *byte == 0)
    );
    // The process preference reaches the actual framebuffer selection and
    // asynchronous helper path. This 32x8 target is eligible for scaling.
    resources.render_scale.set(2.0).unwrap();
    for (offset, value) in crate::test_support::target_clips(32, 8).into_iter().chain([
        (0x744, 0),
        (0x804, (3 * ALIGN + 4096) as u32),
        (0x808, 128),
        (0x80c, 8),
        (0xa00, 16f32.to_bits()),
        (0xa04, 4f32.to_bits()),
        (0xa0c, 16f32.to_bits()),
        (0xa10, 4f32.to_bits()),
        (0xd74, 0),
        (0xd78, 3),
        (0x1618, 4),
        (0x1614, 0),
    ]) {
        let mut backend = executor.backend(resources.view(), &compiler, &mut effects);
        engine.write(offset, value, &mut backend).unwrap();
    }
    let info = TextureInfo {
        gpu_address: 3 * ALIGN + 4096,
        width: 32,
        height: 8,
        depth_or_layers: 1,
        levels: 1,
        samples_in_x: 1,
        samples_in_y: 1,
        stride: 128,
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
    };
    assert!(
        test_support::read_target(&resources, &info)
            .chunks_exact(4)
            .all(|pixel| pixel == [255, 0, 0, 255])
    );
    // Inline UBO writes capture CPU coordinates once, use read tracking for
    // redundancy checks, and invalidate native buffers only for changed bytes.
    owner
        .cpu_view()
        .write(cpu + 4 * ALIGN, &22u32.to_le_bytes())
        .unwrap();
    resources
        .address_space()
        .lock()
        .unwrap()
        .map(7 * ALIGN, cpu + 4 * ALIGN, ALIGN, MappingKind::PITCH)
        .unwrap();
    let tracking = owner
        .device_view()
        .begin_granular_tracking(
            cpu + 4 * ALIGN,
            PAGE_SIZE,
            Vec::new(),
            PAGE_SIZE,
            0,
            jinnxd_memory::RegionFlags::NONE,
        )
        .unwrap();
    let tracked = &tracking.handles()[0];
    tracked.reprotect(false).unwrap();
    let precise_writes = Arc::new(Mutex::new(Vec::new()));
    let observed = precise_writes.clone();
    tracking
        .register_precise_action(
            cpu + 4 * ALIGN,
            PAGE_SIZE,
            Some(Arc::new(move |_, _, write| {
                observed.lock().unwrap().push(write);
                false
            })),
        )
        .unwrap();
    let pre_actions = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let arm_read = || {
        let observed = pre_actions.clone();
        tracked
            .register_action(Some(Arc::new(move |_, _| {
                observed.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            })))
            .unwrap();
    };
    arm_read();
    engine.set_uniform_buffer(4096, 7 * ALIGN, Some(0)).unwrap();
    {
        let mut backend = executor.backend(resources.view(), &compiler, &mut effects);
        engine.write(0x2390, 12, &mut backend).unwrap();
        engine.flush_uniform_updates(&mut backend).unwrap();
    }
    arm_read();
    engine.set_uniform_buffer(4096, 7 * ALIGN, Some(0)).unwrap();
    {
        let mut backend = executor.backend(resources.view(), &compiler, &mut effects);
        engine.write(0x2390, 12, &mut backend).unwrap();
        engine.flush_uniform_updates(&mut backend).unwrap();
    }
    engine.set_uniform_buffer(4096, 7 * ALIGN, Some(0)).unwrap();
    {
        let mut backend = executor.backend(resources.view(), &compiler, &mut effects);
        engine.write(0x2390, 13, &mut backend).unwrap();
    }
    resources
        .address_space()
        .lock()
        .unwrap()
        .map(7 * ALIGN, cpu + 3 * ALIGN, ALIGN, MappingKind::PITCH)
        .unwrap();
    let mut untouched = [0; 4];
    owner
        .device_view()
        .read_untracked(cpu + 3 * ALIGN, &mut untouched)
        .unwrap();
    arm_read();
    {
        let mut backend = executor.backend(resources.view(), &compiler, &mut effects);
        engine.flush_uniform_updates(&mut backend).unwrap();
    }
    let mut original = [0; 4];
    owner
        .device_view()
        .read_untracked(cpu + 4 * ALIGN, &mut original)
        .unwrap();
    assert_eq!(original, 13u32.to_le_bytes());
    let mut current = [0; 4];
    owner
        .device_view()
        .read_untracked(cpu + 3 * ALIGN, &mut current)
        .unwrap();
    assert_eq!(current, untouched);
    assert!(pre_actions.load(std::sync::atomic::Ordering::Relaxed) >= 3);
    assert!(!precise_writes.lock().unwrap().contains(&true));
    assert!(!tracked.dirty());
    // An enabled HLE zero draw commits state and bindings.
    let zero = GuestDraw::Direct {
        count: 0,
        instances: 1,
        first: 0,
        vertex_offset: 0,
        first_instance: 0,
        first_instance_id: 0,
        indexed: false,
        inline_index_count: Default::default(),
    };
    let mut backend = executor.backend(resources.view(), &compiler, &mut effects);
    engine.draw(zero.clone(), 4, &mut backend).unwrap();
    drop(tracking);
    drop(effects);
    drop(other_executor);
    drop((
        executor, engine, compiler, resources, native, device, instance,
    ));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

/// The fixture's vertex shader passes attribute 0 through as the position,
/// which transform feedback records. Each of three point instances reads its
/// position from one element of an instance-rate binding with an 18-byte
/// stride; the R32G32B32A32 position needs four-byte alignment. Attribute 1,
/// a byte format on the same binding, does not lower that alignment. The
/// binding ends 16 bytes into its third element, after that position.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn odd_vertex_strides_preserve_final_partial_vertex() {
    use jinnxd_vulkan::Vendor;
    const ALIGN: u64 = 65536;
    const STRIDE: usize = 18;
    fn elements(positions: &[[f32; 4]]) -> Vec<u8> {
        let mut bytes = vec![];
        for position in positions {
            let start = bytes.len();
            bytes.extend(position.iter().flat_map(|value| value.to_le_bytes()));
            bytes.resize(start + STRIDE, 0);
        }
        bytes
    }
    let bytes = |positions: &[[f32; 4]]| -> Vec<u8> {
        positions
            .iter()
            .flatten()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    };
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let vendor = device.capabilities().vendor;
    // Robust buffer access is enabled on NVIDIA only.
    let robust = vendor == Vendor::Nvidia;
    assert_eq!(
        device.enabled_features().robust_buffer_access,
        robust,
        "{vendor:?}"
    );
    assert_eq!(
        device.features().robust_buffer_access != 0,
        robust,
        "{vendor:?}"
    );
    let mut native = gal::Native::new(device.clone(), queue);
    let compiler = native.compiler.clone();
    let (memory, cpu) = common::process(4 * ALIGN / PAGE_SIZE);
    let owner = memory.retained_owner();
    let mut resources =
        test_support::Resources::new(native.take_producer(), owner.clone()).unwrap();
    for page in 1..5 {
        resources
            .address_space()
            .lock()
            .unwrap()
            .map(
                page * ALIGN,
                cpu + (page - 1) * ALIGN,
                ALIGN,
                MappingKind::PITCH,
            )
            .unwrap();
    }
    let fixture: serde_json::Value = serde_json::from_str(
        include_str!("../../../../tests/fixtures/shader-graphics-spirv.jsonl")
            .lines()
            .next()
            .unwrap(),
    )
    .unwrap();
    for (key, offset) in [("vertex_words", 0u64), ("fragment_words", 4096)] {
        let bytes: Vec<_> = fixture["input"][key]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|word| {
                u64::from_str_radix(word.as_str().unwrap(), 16)
                    .unwrap()
                    .to_le_bytes()
            })
            .collect();
        owner.cpu_view().write(cpu + offset, &bytes).unwrap();
    }
    let positions = [
        [-1.0, -1.0, 0.0, 1.0],
        [0.5, -0.5, 0.25, 1.0],
        [-0.5, 0.5, 0.75, 1.0],
    ];
    let mut engine = ThreedEngine::new_initialized(crate::GpuArchitecture::Maxwell);
    let mut executor = ThreedExecutor::default();
    let mut effects = Effects::default();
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
        (0x135c, 3),
        (0x1360, 2),
        (0x1344, 0x4000),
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
        (0x1c00, STRIDE as u32 | 1 << 12),
        (0x1c04, 0),
        (0x1c08, (2 * ALIGN) as u32),
        (0x1c0c, 1),
        (0x1880, 1),
        (0x1f00, 0),
        (0x1f04, (2 * ALIGN) as u32 + 2 * STRIDE as u32 + 15),
        (0x1160, 1 << 21 | 7 << 27),
        (0x1164, 0x0a << 21 | 2 << 27 | 12 << 7),
        (0x744, 1),
        (0x380, 1),
        (0x384, 0),
        (0x388, (4 * ALIGN) as u32),
        (0x38c, 48),
        (0x700, 0),
        (0x704, 4),
        (0x708, 16),
        (0x2800, u32::from_le_bytes([28, 29, 30, 31])),
    ];
    for (offset, value) in crate::test_support::target_clips(4, 2)
        .into_iter()
        .chain(methods)
    {
        let mut backend = executor.backend(resources.view(), &compiler, &mut effects);
        engine.write(offset, value, &mut backend).unwrap();
    }
    let points = GuestDraw::Direct {
        count: 1,
        instances: 3,
        first: 0,
        vertex_offset: 0,
        first_instance: 0,
        first_instance_id: 0,
        indexed: false,
        inline_index_count: Default::default(),
    };
    // Writes the vertex data, draws and checks the recorded positions.
    let mut draw = |positions: &[[f32; 4]]| {
        owner
            .cpu_view()
            .write(cpu + ALIGN, &elements(positions))
            .unwrap();
        owner.cpu_view().write(cpu + 3 * ALIGN, &[0; 48]).unwrap();
        resources.advance_sequence();
        // Resuming the channel marks all state dirty.
        executor.force_state_update();
        let mut backend = executor.backend(resources.view(), &compiler, &mut effects);
        // A write pointer load starts each capture at the buffer's start.
        engine.write(0x390, 0, &mut backend).unwrap();
        engine.draw(points.clone(), 0, &mut backend).unwrap();
        let feedback = read_feedback(&mut resources.view(), 4 * ALIGN, 48);
        assert_eq!(feedback, bytes(positions), "{vendor:?}");
    };
    draw(&positions);
    // Rewrites of the vertex data reach the next draw's copy.
    draw(&[
        [0.5, 0.5, 0.5, 1.0],
        [-0.5, 0.25, 0.125, 1.0],
        [0.75, -0.75, 1.0, 1.0],
    ]);
    drop((executor, resources, compiler, native, device, memory));
    drop(instance);
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn macro_clear_reads_published_zero_before_conditional() {
    const ALIGN: u64 = 65536;
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let mut native = gal::Native::new(device, queue);
    let (memory, cpu) = common::process(4 * ALIGN / PAGE_SIZE);
    let owner = memory.retained_owner();
    let (runtime, queue) = GpuRuntime::new();
    let id = runtime
        .open_channel(owner.clone(), crate::EntryFetch::Submission)
        .unwrap();
    let context = runtime.channel_context(id).unwrap();
    runtime
        .map_address_space(
            &context.address_space,
            ALIGN,
            cpu,
            4 * ALIGN,
            MappingKind::PITCH,
        )
        .unwrap();
    memory.write(cpu + ALIGN, &[3; 64]).unwrap();
    let mut executor = router::Gpu::new(
        NativeEngineExecutor::new_with_settings(
            queue,
            native.take_producer(),
            native.compiler.clone(),
            Default::default(),
        )
        .unwrap(),
    );
    let method = |words: &mut Vec<u32>, offset: u32, value: u32| {
        words.extend([(1 << 29) | (1 << 16) | (offset / 4), value]);
    };
    let mut words = Vec::new();
    for (offset, value) in crate::test_support::target_clips(4, 2).into_iter().chain([
        (0x800, 0),
        (0x804, (2 * ALIGN) as u32),
        (0x808, 4),
        (0x80c, 2),
        (0x810, 0xd5),
        (0x814, 0),
        (0x818, 1),
        (0x121c, 1),
        (0x1538, 0),
        (0xd80, 0),
        (0xd84, 0),
        (0xd88, 0),
        (0xd8c, 0),
        (0x19d0, 15 << 2),
        (0x1550, 0),
        (0x1554, (2 * ALIGN) as u32),
        (0x1558, 2),
        (0x114, 0),
    ]) {
        method(&mut words, offset, value);
    }
    words.push((3 << 29) | (4 << 16) | (0x118 / 4));
    words.extend([0x019d0221, 0x000008c1, 0x00000011, 0]);
    method(&mut words, 0x11c, 30);
    method(&mut words, 0x120, 0);
    let point = runtime.channel_syncpoint(id).unwrap();
    method(&mut words, 0x74, (point << 8) | 1);
    runtime.enqueue_host_commands(id, &words).unwrap();
    let deadline = Instant::now() + Duration::from_secs(30);
    while runtime.syncpoints().value(point).unwrap() != 1 {
        executor.dispatch_calls().unwrap();
        assert!(Instant::now() < deadline);
        std::thread::yield_now();
    }
    let mut predicate = [0; 4];
    owner
        .device_view()
        .read_untracked(cpu + ALIGN + 4, &mut predicate)
        .unwrap();
    assert_eq!(predicate, [3; 4]);

    // The red clear makes a stale nonzero predicate visible.
    words.clear();
    method(&mut words, 0xd80, 1f32.to_bits());
    words.push((4 << 29) | (60 << 16) | 0xe3c);
    method(&mut words, 0x74, (point << 8) | 1);
    runtime.enqueue_host_commands(id, &words).unwrap();
    while runtime.syncpoints().value(point).unwrap() != 2 {
        executor.dispatch_calls().unwrap();
        assert!(Instant::now() < deadline);
        std::thread::yield_now();
    }
    owner
        .device_view()
        .read_untracked(cpu + ALIGN + 4, &mut predicate)
        .unwrap();
    assert_eq!(predicate, [0; 4]);
    let mut pixels = [0; 32];
    owner.cpu_view().read(cpu + ALIGN, &mut pixels).unwrap();
    assert_eq!(pixels, [0; 32]);
    runtime.close_channel(id).unwrap();
    executor.dispatch_calls().unwrap();
    executor.retire().unwrap();
    drop((context, runtime, native, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

/// A continuation splits only where a divisor stream would fetch another
/// element than the unsplit draw: before each multiple of a divisor its
/// start is not aligned to.
#[test]
fn instance_pieces_split_at_unaligned_divisor_multiples() {
    use crate::threed_native::instance_pieces;
    assert_eq!(instance_pieces(3, 5, &[]).as_slice(), [(3, 5)]);
    assert_eq!(instance_pieces(4, 5, &[1, 2, 4]).as_slice(), [(4, 5)]);
    assert_eq!(instance_pieces(1, 3, &[2]).as_slice(), [(1, 1), (2, 2)]);
    assert_eq!(
        instance_pieces(1, 6, &[2, 3]).as_slice(),
        [(1, 1), (2, 1), (3, 1), (4, 2), (6, 1)]
    );
    assert_eq!(instance_pieces(5, 2, &[4]).as_slice(), [(5, 2)]);
}
