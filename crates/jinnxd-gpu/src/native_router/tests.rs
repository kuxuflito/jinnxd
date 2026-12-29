use super::*;
use crate::buffers::BufferStage;
use jinnxd_memory::PAGE_SIZE;
use jinnxd_vulkan::{Device, Instance};
use std::time::{Duration, Instant};

#[path = "../../tests/common/mod.rs"]
mod common;
#[path = "../../tests/common/gal.rs"]
mod gal;

/// The back's channel `id`, current or not.
fn back_channel<'a>(
    current: &'a mut Option<(ChannelId, Box<NativeChannel>)>,
    channels: &'a mut BTreeMap<ChannelId, Box<NativeChannel>>,
    id: ChannelId,
) -> Option<&'a mut NativeChannel> {
    match current {
        Some((current, channel)) if *current == id => Some(channel),
        _ => channels.get_mut(&id).map(|channel| &mut **channel),
    }
}

/// Dispatches until a pass ends with the queue empty, then lets the back
/// apply every record on this thread, so that the tests can inspect the
/// back's caches. It suits only commands the front needs no drain for (no
/// syncpoint wait, macro read or full ring, and in debug builds no 3D
/// operation such as a draw or clear, before which the front checks its
/// mirror), which these tests send.
fn dispatch_then_apply(front: &mut GpuFront, back: &mut GpuBack) {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        front.dispatch_calls().unwrap();
        if !front.runtime().wait_for_commands(Duration::ZERO) {
            break;
        }
        assert!(Instant::now() < deadline);
    }
    front.stop();
    back.run(&Default::default()).unwrap();
}

/// Retires both halves on this thread.
fn retire(front: GpuFront, mut back: GpuBack) {
    front.retire();
    assert!(back.wait_for_retirement());
    back.retire().unwrap();
}

#[test]
#[ignore = "requires headless Vulkan"]
fn rejected_resource_owner_preserves_registered_physical_memory() {
    let instance = Instance::new(&[], true).unwrap();
    let (device, queue) = Device::headless(&instance).unwrap();
    let mut native = gal::Native::new(device, queue);
    let (memory, _) = common::process(1);
    let owner = memory.retained_owner();
    let (runtime, queue) = GpuRuntime::new();
    let physical = runtime.register_process(&owner);
    let writer = owner.claim_resource_writer().unwrap();
    let executor = NativeEngineExecutor::new_with_settings(
        queue,
        native.take_producer(),
        native.compiler.clone(),
        Default::default(),
    )
    .unwrap();
    let (front, mut back) = executor.split();
    let index = back.back.process_index(owner.clone()).unwrap();
    assert!(
        back.back
            .ensure_native_process(index, owner.clone(), runtime.sequence())
            .is_err()
    );
    assert!(Arc::ptr_eq(&physical, &runtime.register_process(&owner)));
    drop(writer);
    back.back
        .ensure_native_process(index, owner.clone(), runtime.sequence())
        .unwrap();
    assert!(Arc::ptr_eq(&physical, &runtime.register_process(&owner)));
    retire(front, back);
}

#[test]
#[ignore = "requires headless Vulkan"]
fn retirement_releases_unsynced_buffer_actions_and_migrations() {
    let instance = Instance::new(&[], true).unwrap();
    let (device, queue) = Device::headless(&instance).unwrap();
    let mut native = gal::Native::new(device, queue);
    let (memory, cpu) = common::process(2);
    let owner = memory.retained_owner();
    let (runtime, queue) = GpuRuntime::new();
    let maps = runtime.create_address_space(&owner, crate::GpuArchitecture::Maxwell);
    maps.lock()
        .unwrap()
        .map(PAGE_SIZE, cpu, 2 * PAGE_SIZE, MappingKind::PITCH)
        .unwrap();
    let executor = NativeEngineExecutor::new_with_settings(
        queue,
        native.take_producer(),
        native.compiler.clone(),
        Default::default(),
    )
    .unwrap();
    let mut executor = executor;
    executor.render_scale(owner.clone()).unwrap();
    let id = runtime
        .open_channel(owner.clone(), crate::EntryFetch::Submission)
        .unwrap();
    runtime.bind_address_space(id, maps.clone()).unwrap();
    runtime.enqueue_host_commands(id, &[0]).unwrap();
    let (mut front, mut back) = executor.split();
    dispatch_then_apply(&mut front, &mut back);

    let registry = std::rc::Rc::downgrade(&back.back.host_sync);
    let back_half = &mut back.back;
    let channel = back_channel(&mut back_half.current, &mut back_half.channels, id).unwrap();
    let view = channel.context.read_view();
    let gal = &mut back_half.renderer_resources.gal;
    let buffers = &mut back_half.processes[channel.process]
        .native
        .as_mut()
        .unwrap()
        .buffers;
    let small = buffers
        .translate_and_create_buffer(gal, &view, PAGE_SIZE, 64, BufferStage::default(), None)
        .unwrap();
    let prior_range = buffers
        .get_buffer_range(gal, &small, BufferStage::storage(false, true), true)
        .unwrap();
    native
        .renderer
        .pipeline()
        .clear_buffer(prior_range, 71)
        .unwrap();
    // Growing the written buffer retains its backing until the migration ends.
    buffers
        .translate_and_create_buffer(
            gal,
            &view,
            PAGE_SIZE,
            2 * PAGE_SIZE,
            BufferStage::default(),
            None,
        )
        .unwrap();
    native
        .renderer
        .get_buffer_data(&prior_range.buffer, prior_range.offset as u64, &mut [0; 64])
        .unwrap();
    back.back.retire_processes();
    assert!(
        native
            .renderer
            .get_buffer_data(&prior_range.buffer, prior_range.offset as u64, &mut [0; 64])
            .is_err()
    );
    retire(front, back);
    assert!(registry.upgrade().is_none());
    drop((maps, runtime, owner, memory, native));
}

#[test]
#[ignore = "requires headless Vulkan"]
fn channels_select_own_textures_from_shared_descriptors() {
    use jinnxd_memory::GuestMemory;
    let instance = Instance::new(&[], true).unwrap();
    let (device, queue) = Device::headless(&instance).unwrap();
    let mut native = gal::Native::new(device, queue);
    let (memory, cpu) = common::process(3);
    let owner = memory.retained_owner();
    let (runtime, queue) = GpuRuntime::new();
    let ids = [
        runtime
            .open_channel(owner.clone(), crate::EntryFetch::Submission)
            .unwrap(),
        runtime
            .open_channel(owner.clone(), crate::EntryFetch::Submission)
            .unwrap(),
    ];
    const TIC: u64 = 0x10000;
    const PAYLOAD: u64 = 0x20000;
    let swizzle = (2 << 19) | (3 << 22) | (4 << 25) | (5 << 28);
    let descriptor: [u32; 8] = [
        0x24908 | swizzle,
        PAYLOAD as u32,
        2 << 21,
        1,
        7 | (1 << 23),
        1 | (1 << 31),
        0,
        0,
    ];
    memory
        .write(
            cpu,
            &descriptor
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>(),
        )
        .unwrap();
    for (index, id) in ids.iter().enumerate() {
        let maps = runtime.create_address_space(&owner, crate::GpuArchitecture::Maxwell);
        runtime
            .map_address_space(&maps, TIC, cpu, PAGE_SIZE, MappingKind::PITCH)
            .unwrap();
        let payload = cpu + (index as u64 + 1) * PAGE_SIZE;
        runtime
            .map_address_space(&maps, PAYLOAD, payload, PAGE_SIZE, MappingKind::PITCH)
            .unwrap();
        memory.write(payload, &[17 + index as u8; 64]).unwrap();
        runtime.bind_address_space(*id, maps).unwrap();
        runtime.enqueue_host_commands(*id, &[0]).unwrap();
    }
    let executor = NativeEngineExecutor::new_with_settings(
        queue,
        native.take_producer(),
        native.compiler.clone(),
        Default::default(),
    )
    .unwrap();
    let (mut front, mut back) = executor.split();
    dispatch_then_apply(&mut front, &mut back);
    let back_half = &mut back.back;
    let first = back_channel(&mut back_half.current, &mut back_half.channels, ids[0])
        .unwrap()
        .process;
    let second = back_channel(&mut back_half.current, &mut back_half.channels, ids[1])
        .unwrap()
        .process;
    assert_eq!(first, second);
    for (id, expected) in [(ids[0], 17), (ids[1], 18), (ids[0], 17), (ids[1], 18)] {
        let channel = back_channel(&mut back_half.current, &mut back_half.channels, id).unwrap();
        let textures = &mut back_half.processes[channel.process]
            .native
            .as_mut()
            .unwrap()
            .textures;
        let maps = channel.context.read_view();
        let resources = &mut channel.resources;
        let texture = resources
            .pools
            .find_or_create(textures, cpu, 0)
            .unwrap()
            .get(textures, &maps, 0, true)
            .unwrap()
            .unwrap();
        textures
            .synchronize_memory(texture, &resources.sync)
            .unwrap();
        let host = textures.texture(texture).unwrap().host_texture().unwrap();
        let bytes = native
            .renderer
            .with_texture_data(host, None, <[u8]>::to_vec)
            .unwrap();
        assert_eq!(bytes, [expected; 64]);
    }
    retire(front, back);
    drop((runtime, owner, memory, native));
}

#[test]
#[ignore = "requires headless Vulkan"]
fn destroyed_channels_release_their_pool_textures() {
    use jinnxd_memory::GuestMemory;
    let instance = Instance::new(&[], true).unwrap();
    let (device, queue) = Device::headless(&instance).unwrap();
    let mut native = gal::Native::new(device, queue);
    let (memory, cpu) = common::process(4);
    let owner = memory.retained_owner();
    let (runtime, queue) = GpuRuntime::new();
    let id = runtime
        .open_channel(owner.clone(), crate::EntryFetch::Submission)
        .unwrap();
    const TIC: u64 = 0x10000;
    const PAYLOAD: u64 = 0x20000;
    let descriptor: [u32; 8] = [
        0x24908,
        PAYLOAD as u32,
        2 << 21,
        1,
        7 | (1 << 23),
        1 | (1 << 31),
        0,
        0,
    ];
    memory
        .write(
            cpu,
            &descriptor
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>(),
        )
        .unwrap();
    let maps = runtime.create_address_space(&owner, crate::GpuArchitecture::Maxwell);
    runtime
        .map_address_space(&maps, TIC, cpu, PAGE_SIZE, MappingKind::PITCH)
        .unwrap();
    runtime
        .map_address_space(
            &maps,
            PAYLOAD,
            cpu + PAGE_SIZE,
            PAGE_SIZE,
            MappingKind::PITCH,
        )
        .unwrap();
    runtime.bind_address_space(id, maps).unwrap();
    runtime.enqueue_host_commands(id, &[0]).unwrap();
    let executor = NativeEngineExecutor::new_with_settings(
        queue,
        native.take_producer(),
        native.compiler.clone(),
        Default::default(),
    )
    .unwrap();
    let (mut front, mut back) = executor.split();
    dispatch_then_apply(&mut front, &mut back);
    let back_half = &mut back.back;
    let channel = back_channel(&mut back_half.current, &mut back_half.channels, id).unwrap();
    let process = channel.process;
    let textures = &mut back_half.processes[process]
        .native
        .as_mut()
        .unwrap()
        .textures;
    let maps = channel.context.read_view();
    let texture = channel
        .resources
        .pools
        .find_or_create(textures, cpu, 0)
        .unwrap()
        .get(textures, &maps, 0, true)
        .unwrap()
        .unwrap();
    // The channel's pool holds the only reference.
    assert!(textures.texture(texture).unwrap().has_one_reference());

    runtime.close_channel(id).unwrap();
    runtime
        .enqueue_host_commands(
            runtime
                .open_channel(owner.clone(), crate::EntryFetch::Submission)
                .unwrap(),
            &[0],
        )
        .unwrap();
    dispatch_then_apply(&mut front, &mut back);
    let back_half = &mut back.back;
    assert!(back_channel(&mut back_half.current, &mut back_half.channels, id).is_none());
    let textures = &back_half.processes[process]
        .native
        .as_ref()
        .unwrap()
        .textures;
    assert!(textures.get(texture).is_none());
    retire(front, back);
    drop((runtime, owner, memory, native));
}
