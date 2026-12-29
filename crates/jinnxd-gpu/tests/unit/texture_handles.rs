use crate::{SamplerIndex, TextureHandle, TextureHandleIds};

#[test]
fn packed_slots_select_default_same_or_split_constant_buffers() {
    assert_eq!(
        TextureHandle {
            constant_buffer_slot: -1,
            handle: 0
        }
        .slots(7),
        (7, 7)
    );
    assert_eq!(
        TextureHandle {
            constant_buffer_slot: 3,
            handle: 0
        }
        .slots(7),
        (3, 3)
    );
    assert_eq!(
        TextureHandle {
            constant_buffer_slot: 0x0006_0003,
            handle: 0
        }
        .slots(7),
        (3, 5)
    );
    assert_eq!(
        TextureHandle {
            constant_buffer_slot: i32::MIN,
            handle: 0
        }
        .slots(7),
        (7, 7)
    );
}

#[test]
fn combined_handle_and_header_index_choose_literal_pool_ids() {
    let handle = TextureHandle {
        constant_buffer_slot: 0,
        handle: 2,
    };
    let words = [0x0090_0041, 0x00a0_0042, 0xabc1_2345];
    assert_eq!(
        handle
            .resolve_cached(&words, &[], SamplerIndex::Independent)
            .unwrap(),
        TextureHandleIds {
            texture: 0x12345,
            sampler: 0xabc
        }
    );
    assert_eq!(
        handle
            .resolve_cached(&words, &[], SamplerIndex::ViaHeaderIndex)
            .unwrap(),
        TextureHandleIds {
            texture: 0x12345,
            sampler: 0x12345
        }
    );
}

#[test]
fn split_handle_modes_combine_with_or_and_wrap_sampler_shift() {
    let texture = [0x0030_0041, 0x0050_0042];
    let samplers = [0, 0x0070_0000, 0x1234];
    let handle = |value| TextureHandle {
        constant_buffer_slot: 0x0004_0002,
        handle: value,
    };
    assert_eq!(
        handle(0x1000_4000)
            .resolve_cached(&texture, &samplers, SamplerIndex::Independent)
            .unwrap(),
        TextureHandleIds {
            texture: 0x41,
            sampler: 7
        }
    );
    assert_eq!(
        handle(0x2000_8001)
            .resolve_cached(&texture, &samplers, SamplerIndex::Independent)
            .unwrap(),
        TextureHandleIds {
            texture: 0x42,
            sampler: 0x235
        }
    );
    assert_eq!(
        handle(0x3049_0000)
            .resolve_cached(&texture, &[], SamplerIndex::Independent)
            .unwrap(),
        TextureHandleIds {
            texture: 0x41,
            sampler: 0x127
        }
    );
}

#[test]
fn cached_short_words_zero_and_array_stride_advances_two_words() {
    let handle = TextureHandle {
        constant_buffer_slot: 0,
        handle: 1,
    };
    let words = [0, 0x0020_0041, 0, 0x0060_0042];
    assert_eq!(
        handle
            .resolve_array_cached(&words, &[], 1, SamplerIndex::Independent)
            .unwrap(),
        TextureHandleIds {
            texture: 0x42,
            sampler: 6
        }
    );
    assert_eq!(
        handle
            .resolve_array_cached(&words, &[], 2, SamplerIndex::Independent)
            .unwrap(),
        TextureHandleIds {
            texture: 0,
            sampler: 0
        }
    );
    let separate = TextureHandle {
        constant_buffer_slot: 0,
        handle: 0x1000_8001,
    };
    assert_eq!(
        separate
            .resolve_cached(&words, &[0], SamplerIndex::Independent)
            .unwrap(),
        TextureHandleIds {
            texture: 0x41,
            sampler: 2
        }
    );
}

#[test]
fn cached_handles_reject_direct_arrays_and_unknown_modes() {
    let direct = TextureHandle {
        constant_buffer_slot: 0,
        handle: 0x4000_0000,
    };
    assert!(
        direct
            .resolve_cached(&[0x0010_0002], &[0x0030_0004], SamplerIndex::Independent)
            .is_err()
    );
    assert!(
        TextureHandle {
            constant_buffer_slot: 0,
            handle: 0xf000_0000
        }
        .resolve_cached(&[1], &[2], SamplerIndex::Independent)
        .is_err()
    );
}
#[test]
#[ignore = "requires native Vulkan texture pools"]
fn writes_beyond_descriptors_advance_modified_sequence() {
    use jinnxd_memory::GuestMemory;
    use std::sync::atomic::Ordering;
    let (memory, cpu) = common::process(2);
    let owner = memory.retained_owner();
    let (_native, context, mut pools, mut resources) = pool_cache(&owner);
    let textures = &mut resources.textures;
    // Four descriptors cover 128 bytes of the first tracked page.
    let pool = pools.find_or_create(textures, cpu, 3).unwrap();
    let previous = pool.check_modified(textures).unwrap();
    owner.cpu_view().write(cpu + 0x800, &[1]).unwrap();
    context.store(2, Ordering::Release);
    assert_ne!(pool.check_modified(textures).unwrap(), previous);
}

#[path = "../common/mod.rs"]
mod common;
use crate::test_support;
#[path = "../common/gal.rs"]
mod gal;

/// A texture pool cache over a headless device, with the shared context
/// sequence and the process resources whose texture cache it uses.
fn pool_cache(
    owner: &jinnxd_kernel::RetainedProcessMemory,
) -> (
    (gal::Native, std::sync::Arc<jinnxd_vulkan::Instance>),
    std::sync::Arc<std::sync::atomic::AtomicI32>,
    crate::TexturePoolCache,
    test_support::Resources,
) {
    let instance = jinnxd_vulkan::Instance::new(&[], true).unwrap();
    let (device, queue) = jinnxd_vulkan::Device::headless(&instance).unwrap();
    let mut native = gal::Native::new(device, queue);
    let resources = test_support::Resources::new(native.take_producer(), owner.clone()).unwrap();
    let context = std::sync::Arc::new(std::sync::atomic::AtomicI32::new(1));
    let pools = crate::TexturePoolCache::new(
        owner.clone(),
        resources.sync.clone(),
        context.clone(),
        crate::GpuArchitecture::Maxwell,
    );
    ((native, instance), context, pools, resources)
}

#[test]
#[ignore = "requires native Vulkan texture pools"]
fn pool_disposal_preserves_other_slots_and_releases_last_owner() {
    use crate::MappingKind;
    use jinnxd_memory::{GuestMemory, PAGE_SIZE};

    let (memory, cpu) = common::process(2);
    let owner = memory.retained_owner();
    let ((native, instance), context, mut first, mut resources) = pool_cache(&owner);
    let log = instance.validation_log();
    let mut second = crate::TexturePoolCache::new(
        owner.clone(),
        resources.sync.clone(),
        context,
        crate::GpuArchitecture::Maxwell,
    );
    resources
        .address_space()
        .lock()
        .unwrap()
        .map(PAGE_SIZE, cpu + PAGE_SIZE, PAGE_SIZE, MappingKind::PITCH)
        .unwrap();
    let descriptor: Vec<u8> = [
        0x24908u32,
        PAGE_SIZE as u32,
        0,
        0,
        (6 << 23) | 15,
        1 << 31,
        0,
        0,
    ]
    .into_iter()
    .flat_map(u32::to_le_bytes)
    .collect();
    for offset in [0, 32, 64] {
        owner.cpu_view().write(cpu + offset, &descriptor).unwrap();
    }
    let maps = resources.read_view();
    let textures = &mut resources.textures;
    let pool = first.find_or_create(textures, cpu, 1).unwrap();
    let texture = pool.get(textures, &maps, 0, true).unwrap().unwrap();
    assert_eq!(pool.get(textures, &maps, 1, true).unwrap(), Some(texture));
    let pool = second.find_or_create(textures, cpu + 64, 0).unwrap();
    assert_eq!(pool.get(textures, &maps, 0, true).unwrap(), Some(texture));

    first.dispose(textures);
    assert!(textures.get(texture).is_some());
    let pool = second.find_or_create(textures, cpu + 64, 0).unwrap();
    assert_eq!(pool.get(textures, &maps, 0, true).unwrap(), Some(texture));
    second.dispose(textures);
    assert!(textures.get(texture).is_none());
    drop((first, second, resources, native, memory, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires native Vulkan buffer views"]
fn separate_pool_views_reuse_until_buffer_backing_changes() {
    use crate::{MappingKind, TexturePoolCache, buffers::BufferStage};
    use jinnxd_memory::{GuestMemory, PAGE_SIZE};
    use jinnxd_vulkan::gal::ElementSlot;
    use std::sync::{Arc, atomic::AtomicI32};
    const ALIGN: u64 = 65536;
    let instance = jinnxd_vulkan::Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = jinnxd_vulkan::Device::headless(&instance).unwrap();
    let mut native = gal::Native::new(device, queue);
    let (memory, cpu) = common::process(2 * ALIGN / PAGE_SIZE);
    let owner = memory.retained_owner();
    let mut resources =
        test_support::Resources::new(native.take_producer(), owner.clone()).unwrap();
    let address_space = resources.address_space();
    address_space
        .lock()
        .unwrap()
        .map(ALIGN, cpu + ALIGN, ALIGN, MappingKind::PITCH)
        .unwrap();
    let words = [
        0x24908u32,
        ALIGN as u32,
        0,
        0,
        (6 << 23) | 15,
        1 << 31,
        0,
        0,
    ];
    owner
        .cpu_view()
        .write(
            cpu,
            &words
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>(),
        )
        .unwrap();
    let mut pools = TexturePoolCache::new(
        owner,
        resources.sync.clone(),
        Arc::new(AtomicI32::new(1)),
        crate::GpuArchitecture::Maxwell,
    );
    let pool = pools
        .find_or_create(&mut resources.textures, cpu, 0)
        .unwrap();
    let maps = resources.read_view();
    let bind = |pool: &mut crate::TexturePool,
                textures: &mut crate::TextureCache,
                buffers: &mut crate::BufferCache,
                gal: &mut jinnxd_vulkan::gal::GalProducer| {
        let selection = pool
            .select_texel_buffer(textures, &maps, 0, None)
            .unwrap()
            .unwrap();
        buffers
            .create_buffer_for_range(gal, &selection.bounds().range, BufferStage::default())
            .unwrap();
        let Some(ElementSlot::TexelBuffer(view)) = selection
            .bind(buffers, gal, BufferStage::default(), false)
            .unwrap()
        else {
            panic!("expected buffer texture view")
        };
        view
    };
    let first = bind(
        pool,
        &mut resources.textures,
        &mut resources.buffers,
        &mut resources.renderer_resources.gal,
    );
    assert!(
        first
            == bind(
                pool,
                &mut resources.textures,
                &mut resources.buffers,
                &mut resources.renderer_resources.gal
            )
    );
    // Enlarging the physical buffer replaces its native handle while the pool
    // texture and captured guest bounds stay the same.
    resources
        .buffers
        .create_buffer_for_range(
            &mut resources.renderer_resources.gal,
            &jinnxd_memory::MultiRange::new(cpu, 2 * ALIGN),
            BufferStage::default(),
        )
        .unwrap();
    let replaced = bind(
        pool,
        &mut resources.textures,
        &mut resources.buffers,
        &mut resources.renderer_resources.gal,
    );
    assert!(first != replaced);
    assert!(
        replaced
            == bind(
                pool,
                &mut resources.textures,
                &mut resources.buffers,
                &mut resources.renderer_resources.gal
            )
    );
    drop((first, replaced, pools, resources, native, memory, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}
