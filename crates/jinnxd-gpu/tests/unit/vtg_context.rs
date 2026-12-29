use super::*;
use crate::{HostSyncFlags, test_support};
#[path = "../common/mod.rs"]
mod common;
#[path = "../common/gal.rs"]
mod gal;

#[test]
#[ignore = "requires native Vulkan generated index buffers"]
fn generated_indices_keep_capacity_and_cached_topology_prefixes() {
    let instance = jinnxd_vulkan::Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = jinnxd_vulkan::Device::headless(&instance).unwrap();
    let mut native = gal::Native::new(device, queue);
    let (memory, _) = common::process(1);
    let mut resources =
        test_support::Resources::new(native.take_producer(), memory.retained_owner()).unwrap();
    let mut helpers = VtgContext::default();
    let sequential = helpers
        .sequential_range(&resources.renderer_resources.gal, 6)
        .unwrap()
        .unwrap();
    let prefix = helpers
        .sequential_range(&resources.renderer_resources.gal, 3)
        .unwrap()
        .unwrap();
    assert!(sequential.buffer == prefix.buffer);
    assert_eq!(prefix.size, 12);
    let loop_full = helpers
        .topology_range(&resources.renderer_resources.gal, 2, 6)
        .unwrap();
    let loop_prefix = helpers
        .topology_range(&resources.renderer_resources.gal, 2, 3)
        .unwrap();
    assert!(loop_full.buffer == loop_prefix.buffer);
    let strip = helpers
        .topology_range(&resources.renderer_resources.gal, 3, 3)
        .unwrap();
    assert!(strip.buffer != loop_prefix.buffer);
    assert!(
        helpers
            .topology_range(&resources.renderer_resources.gal, 2, 3)
            .unwrap()
            .buffer
            == loop_prefix.buffer
    );
    let sync = test_support::publish(&mut resources.view(), HostSyncFlags::FORCE)
        .unwrap()
        .unwrap();
    native.renderer.wait_sync(sync).unwrap();

    assert_eq!(read_indices(&native.renderer, &prefix), [0, 1, 2]);
    // A shorter line loop reuses the buffer prefix without regenerating its closing pair.
    assert_eq!(
        read_indices(&native.renderer, &loop_prefix),
        [0, 1, 1, 2, 2, 3]
    );
    let grown = helpers
        .sequential_range(&resources.renderer_resources.gal, 8)
        .unwrap()
        .unwrap();
    assert!(grown.buffer != sequential.buffer);
    let loop_grown = helpers
        .topology_range(&resources.renderer_resources.gal, 2, 8)
        .unwrap();
    assert!(loop_grown.buffer != loop_full.buffer);
    let sync = test_support::publish(&mut resources.view(), HostSyncFlags::FORCE)
        .unwrap()
        .unwrap();
    native.renderer.wait_sync(sync).unwrap();
    assert_eq!(
        read_indices(&native.renderer, &grown),
        [0, 1, 2, 3, 4, 5, 6, 7]
    );
    assert_eq!(
        read_indices(&native.renderer, &loop_grown)[..6],
        [0, 1, 1, 2, 2, 3]
    );
    drop((
        sequential,
        prefix,
        loop_full,
        loop_prefix,
        strip,
        grown,
        loop_grown,
        helpers,
        resources,
        native,
        memory,
        instance,
    ));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires native Vulkan buffers"]
fn vtg_buffers_retain_owners_and_vertex_info_keeps_prior_words() {
    let instance = jinnxd_vulkan::Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = jinnxd_vulkan::Device::headless(&instance).unwrap();
    let alignment = device.capabilities().storage_buffer_offset_alignment.max(1);
    let mut native = gal::Native::new(device, queue);
    let (memory, _) = common::process(1);
    let mut resources =
        test_support::Resources::new(native.take_producer(), memory.retained_owner()).unwrap();
    let mut context = VtgContext::default();
    // Allocation advances past the previous range. Freeing ranges starts the
    // next draw at zero in the same buffer until it needs more capacity.
    let super::super::GeneratedBuffer::Range(first) = context
        .vertex_data
        .ensure(&resources.renderer_resources.gal, 64)
        .unwrap()
    else {
        panic!("expected nonempty output range")
    };
    let super::super::GeneratedBuffer::Range(second) = context
        .vertex_data
        .ensure(&resources.renderer_resources.gal, 16)
        .unwrap()
    else {
        panic!("expected nonempty output range")
    };
    assert_eq!(second.offset, 64u64.next_multiple_of(alignment) as i32);
    context.free_buffers();
    let super::super::GeneratedBuffer::Range(next_draw) = context
        .vertex_data
        .ensure(&resources.renderer_resources.gal, 16)
        .unwrap()
    else {
        panic!("expected nonempty output range")
    };
    assert!(next_draw.buffer == second.buffer);
    assert_eq!((next_draw.offset, next_draw.size), (0, 16));
    context.free_buffers();
    let super::super::GeneratedBuffer::Range(grown) = context
        .vertex_data
        .ensure(
            &resources.renderer_resources.gal,
            context.vertex_data.size.wrapping_add(1),
        )
        .unwrap()
    else {
        panic!("expected nonempty output range")
    };
    assert!(grown.buffer != second.buffer);
    assert_eq!(grown.offset, 0);

    // A later commit writes only its changed words.
    context.vertex_info.set_vertex_stride(3, 5, 2);
    context.vertex_info.set_vertex_counts(7, 1, 0, 0);
    context
        .vertex_info
        .commit(&resources.renderer_resources.gal)
        .unwrap();
    context.vertex_info.set_vertex_counts(9, 1, 0, 0);
    context
        .vertex_info
        .commit(&resources.renderer_resources.gal)
        .unwrap();
    let info = *context.vertex_info.range().unwrap();
    let sync = test_support::publish(&mut resources.view(), HostSyncFlags::FORCE)
        .unwrap()
        .unwrap();
    native.renderer.wait_sync(sync).unwrap();
    let words = read_indices(&native.renderer, &info);
    assert_eq!(words[..2], [9, 1]);
    assert_eq!(words[(32 + 3 * 16) / 4..][..4], [5, 1, 0, 0]);
    drop((
        first, second, next_draw, grown, info, context, resources, native, memory, instance,
    ));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

fn read_indices(renderer: &jinnxd_vulkan::gal::ThreadedRenderer, range: &BufferRange) -> Vec<u32> {
    let mut bytes = vec![0; range.size as usize];
    renderer
        .get_buffer_data(&range.buffer, range.offset as u64, &mut bytes)
        .unwrap();
    bytes
        .chunks_exact(4)
        .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
        .collect()
}
