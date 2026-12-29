#[path = "../../jinnxd-memory/tests/support/region_queries.rs"]
mod region_queries;
use region_queries::RegionQueries;
mod common;
#[path = "common/gal.rs"]
mod gal;
use ash::vk;
use jinnxd_gpu::{GpuArchitecture, SamplerError, SamplerPoolCache};
use jinnxd_memory::GuestMemory;
use jinnxd_vulkan::{Device, Instance, gal as renderer, graphics::*};
use std::sync::{
    Arc,
    atomic::{AtomicI32, Ordering},
};

fn descriptor(color: [f32; 4]) -> [u8; 32] {
    let mut bytes = [0; 32];
    // Clamp to border in all axes, sRGB, nearest min/mag without mipmaps.
    bytes[..4].copy_from_slice(&0x20dbu32.to_le_bytes());
    bytes[4..8].copy_from_slice(&0x51u32.to_le_bytes());
    for (dest, value) in bytes[16..].chunks_exact_mut(4).zip(color) {
        dest.copy_from_slice(&value.to_le_bytes());
    }
    bytes
}

fn program(native: &gal::Native) -> renderer::Program {
    use jinnxd_vulkan::compute::{Priority, ProgramSource, ProgramStatus};
    let stage = |flag, bytes: &[u8]| {
        let words = bytes
            .chunks_exact(4)
            .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
            .collect();
        // SAFETY: These maintained stages use the declared sampler and 16-byte uniform ABI.
        unsafe { StageSource::new(flag, words) }.unwrap()
    };
    // SAFETY: The maintained image shader declares this sampler and fragment coordinate uniform.
    let source = unsafe {
        ProgramSource::new(
            vec![
                stage(
                    vk::ShaderStageFlags::VERTEX,
                    include_bytes!("../../jinnxd-vulkan/shaders/fullscreen.vert.spv"),
                ),
                stage(
                    vk::ShaderStageFlags::FRAGMENT,
                    include_bytes!("shaders/sampler-coordinate.frag.spv"),
                ),
            ],
            ShaderLayout {
                descriptors: vec![
                    DescriptorDeclaration {
                        set: 0,
                        binding: 0,
                        kind: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                        count: 1,
                        stages: vk::ShaderStageFlags::FRAGMENT,
                        min_size: 0,
                    },
                    DescriptorDeclaration {
                        set: 0,
                        binding: 1,
                        kind: vk::DescriptorType::UNIFORM_BUFFER,
                        count: 1,
                        stages: vk::ShaderStageFlags::FRAGMENT,
                        min_size: 16,
                    },
                ],
                push_constants: vec![],
            },
            None,
        )
    }
    .unwrap();
    let ticket = native
        .compiler
        .try_prepare_program(source, Priority::Demand)
        .unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
    loop {
        match ticket.poll() {
            ProgramStatus::Ready(_) => break,
            ProgramStatus::Pending => {}
            status => panic!("unexpected sampler program preparation: {status:?}"),
        }
        assert!(std::time::Instant::now() < deadline);
        std::thread::yield_now();
    }
    let jinnxd_vulkan::compute::ProgramSelection::Linked(linked) =
        native.renderer.select_program(&ticket).unwrap()
    else {
        panic!("sampler program was not linked")
    };
    linked.program().clone()
}

fn image(
    renderer: &renderer::GalProducer,
    extent: [u32; 2],
    bytes: &[u8],
) -> renderer::TextureView {
    let texture = renderer
        .create_texture_with_view_formats(
            renderer::TextureInfo {
                image: ImageInfo::color(extent),
                format: jinnxd_vulkan::Format::R8G8B8A8Unorm,
                samples: 1,
            },
            &[],
            false,
        )
        .unwrap();
    let view = renderer
        .create_texture_view(
            texture,
            ViewInfo {
                kind: vk::ImageViewType::TYPE_2D,
                mips: 0..1,
                layers: 0..1,
                aspect: vk::ImageAspectFlags::COLOR,
                components: vk::ComponentMapping::default(),
            },
        )
        .unwrap();
    renderer
        .set_texture_data(view.id(), bytes.to_vec().into())
        .unwrap();
    view
}

fn draw_sample(
    renderer: &renderer::GalProducer,
    program: renderer::Program,
    source: renderer::TextureView,
    sampler: renderer::Sampler,
    coord: [f32; 2],
) -> jinnxd_vulkan::Result<renderer::TextureView> {
    let texture = renderer.create_texture_with_view_formats(
        renderer::TextureInfo {
            image: ImageInfo::color([1, 1]),
            format: jinnxd_vulkan::Format::R8G8B8A8Unorm,
            samples: 1,
        },
        &[],
        false,
    )?;
    let output = renderer.create_texture_view(
        texture,
        ViewInfo {
            kind: vk::ImageViewType::TYPE_2D,
            mips: 0..1,
            layers: 0..1,
            aspect: vk::ImageAspectFlags::COLOR,
            components: vk::ComponentMapping::default(),
        },
    )?;
    let pipeline = renderer.pipeline();
    pipeline.set_program(&program)?;
    pipeline.set_render_targets(
        &[renderer::ColorTarget {
            slot: 0,
            view: output.id(),
        }],
        None,
        [1, 1],
        1,
    )?;
    pipeline.set_primitive_topology(vk::PrimitiveTopology::TRIANGLE_LIST)?;
    pipeline.set_viewports(&[vk::Viewport {
        x: 0.,
        y: 0.,
        width: 1.,
        height: 1.,
        min_depth: 0.,
        max_depth: 1.,
    }])?;
    pipeline.set_scissors(&[vk::Rect2D {
        offset: vk::Offset2D::default(),
        extent: vk::Extent2D {
            width: 1,
            height: 1,
        },
    }])?;
    pipeline.set_depth_test(false, false, vk::CompareOp::ALWAYS)?;
    pipeline.set_face_culling(vk::CullModeFlags::NONE)?;
    pipeline.set_blend_state(
        0,
        renderer::BlendDescriptor {
            enable: false,
            equation: vk::ColorBlendEquationEXT::default(),
        },
    )?;
    pipeline.update_bindings(&mut vec![renderer::DescriptorBinding {
        set: 0,
        binding: 0,
        elements: smallvec::smallvec![renderer::Binding::Image {
            view: source.id(),
            sampler: Some(sampler.id()),
        }],
    }])?;
    let bytes: Vec<_> = [coord[0], coord[1], 0., 0.]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let coordinates = renderer.create_owned_buffer(16, renderer::BufferAccess::HOST_MEMORY)?;
    renderer.set_buffer_data(*coordinates, 0, &bytes)?;
    pipeline.update_binding(renderer::DescriptorBinding {
        set: 0,
        binding: 1,
        elements: smallvec::smallvec![renderer::Binding::Buffer(renderer::BufferRange::new(
            *coordinates,
            0,
            16
        ))],
    })?;
    pipeline.draw(renderer::Draw::Direct {
        vertices: 3,
        instances: 1,
        first_vertex: 0,
        first_instance: 0,
    })?;
    Ok(output)
}

fn sample(
    renderer: &renderer::GalProducer,
    program: renderer::Program,
    image: renderer::TextureView,
    sampler: renderer::Sampler,
) -> [u8; 4] {
    let output = draw_sample(renderer, program, image, sampler, [-1., 0.5]).unwrap();
    renderer
        .with_texture_data(&output, None, |bytes| bytes.try_into().unwrap())
        .unwrap()
}

#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn cpu_descriptor_writes_update_border_on_sequence_change() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let native = gal::Native::new(device.clone(), queue);
    assert!(device.supports_custom_border_color());
    let (memory, address) = common::process(1);
    let owner = memory.retained_owner();
    owner
        .cpu_view()
        .write(address, &descriptor([0.25, 0.5, 0.75, 1.0]))
        .unwrap();
    let sequence = Arc::new(AtomicI32::new(1));
    let mut cache = SamplerPoolCache::new(
        native.renderer.clone(),
        owner.clone(),
        sequence.clone(),
        GpuArchitecture::Maxwell,
    );
    let first = cache
        .find_or_create(address, 0, -1.0)
        .unwrap()
        .get(0, -1.0)
        .unwrap()
        .unwrap();
    assert!(first.is_srgb());
    let first_handle = first.for_texture(false).unwrap();
    let program = program(&native);
    let image = image(native.producer(), [1, 1], &[255, 0, 0, 255]);
    assert_eq!(
        sample(
            native.producer(),
            program.clone(),
            image.clone(),
            first_handle.clone()
        ),
        [64, 128, 191, 255]
    );
    owner
        .cpu_view()
        .write(address, &descriptor([1.0; 4]))
        .unwrap();
    let same = cache
        .find_or_create(address, 0, -1.0)
        .unwrap()
        .get(0, -1.0)
        .unwrap()
        .unwrap()
        .for_texture(false)
        .unwrap();
    assert!(same == first_handle);
    sequence.fetch_add(1, Ordering::AcqRel);
    let changed = cache
        .find_or_create(address, 0, -1.0)
        .unwrap()
        .get(0, -1.0)
        .unwrap()
        .unwrap()
        .for_texture(false)
        .unwrap();
    assert!(changed != first_handle);
    assert!(first.is_disposed());
    assert!(first.for_texture(false).is_none());
    assert_eq!(
        sample(
            native.producer(),
            program.clone(),
            image.clone(),
            changed.clone()
        ),
        [255; 4]
    );
    drop((
        changed,
        same,
        first_handle,
        first,
        cache,
        program,
        image,
        native,
        device,
        instance,
    ));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn equal_sampler_bytes_reuse_identity_and_changes_replace_it() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let native = gal::Native::new(device.clone(), queue);
    let (memory, address) = common::process(2);
    let owner = memory.retained_owner();
    let original = descriptor([1.0; 4]);
    owner.cpu_view().write(address, &original).unwrap();
    owner.cpu_view().write(address + 4096, &original).unwrap();
    let sequence = Arc::new(AtomicI32::new(1));
    let mut cache = SamplerPoolCache::new(
        native.renderer.clone(),
        owner.clone(),
        sequence.clone(),
        GpuArchitecture::Maxwell,
    );
    let pool = cache.find_or_create(address, 128, -1.0).unwrap();
    let first = pool
        .get(0, -1.0)
        .unwrap()
        .unwrap()
        .for_texture(false)
        .unwrap();
    let second = pool
        .get(128, -1.0)
        .unwrap()
        .unwrap()
        .for_texture(false)
        .unwrap();
    let before = pool.check_modified(-1.0).unwrap();
    owner.cpu_view().write(address, &original).unwrap();
    let mut different = original;
    different[12] = 1; // Word 3 is unused by creation, but participates in raw equality.
    owner
        .device_view()
        .write_untracked(address + 4096, &different)
        .unwrap();
    sequence.fetch_add(1, Ordering::AcqRel);
    assert_ne!(pool.check_modified(-1.0).unwrap(), before);
    assert!(
        pool.get(0, -1.0)
            .unwrap()
            .unwrap()
            .for_texture(false)
            .unwrap()
            == first
    );
    assert!(
        pool.get(128, -1.0)
            .unwrap()
            .unwrap()
            .for_texture(false)
            .unwrap()
            == second
    );
    owner.cpu_view().write(address + 4096, &different).unwrap();
    sequence.fetch_add(1, Ordering::AcqRel);
    assert!(
        pool.get(128, -1.0)
            .unwrap()
            .unwrap()
            .for_texture(false)
            .unwrap()
            != second
    );
    drop((first, second, cache, native, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn precise_pool_writes_recheck_once_and_exempt_group_writes() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let native = gal::Native::new(device.clone(), queue);
    let (memory, address) = common::process(2);
    let owner = memory.retained_owner();
    owner
        .cpu_view()
        .write(address, &descriptor([1.0; 4]))
        .unwrap();
    let mut cache = SamplerPoolCache::new(
        native.renderer.clone(),
        owner.clone(),
        Arc::new(AtomicI32::new(7)),
        GpuArchitecture::Maxwell,
    );
    let pool = cache.find_or_create(address, 128, -1.0).unwrap();
    let first = pool
        .get(0, -1.0)
        .unwrap()
        .unwrap()
        .for_texture(false)
        .unwrap();
    let initial = pool.check_modified(-1.0).unwrap();
    owner
        .claim_resource_writer()
        .unwrap()
        .write_tracked_resource(address, &descriptor([0.0; 4]), Some(3))
        .unwrap();
    assert_eq!(pool.check_modified(-1.0).unwrap(), initial);
    assert!(
        pool.get(0, -1.0)
            .unwrap()
            .unwrap()
            .for_texture(false)
            .unwrap()
            == first
    );
    // One contiguous write notification spans both tracking granules. Its
    // precise actions must advance the modified offset only once.
    let mut input = vec![0; 4128];
    input[..32].copy_from_slice(&descriptor([0.0; 4]));
    owner
        .claim_resource_writer()
        .unwrap()
        .write_tracked_resource(address, &input, Some(1))
        .unwrap();
    assert_eq!(pool.check_modified(-1.0).unwrap(), initial.wrapping_add(1));
    let changed = pool
        .get(0, -1.0)
        .unwrap()
        .unwrap()
        .for_texture(false)
        .unwrap();
    assert!(changed != first);
    owner
        .claim_resource_writer()
        .unwrap()
        .write_tracked_resource(address, &descriptor([1.0; 4]), None)
        .unwrap();
    assert_eq!(pool.check_modified(-1.0).unwrap(), initial.wrapping_add(2));
    assert!(
        pool.get(0, -1.0)
            .unwrap()
            .unwrap()
            .for_texture(false)
            .unwrap()
            != changed
    );
    drop((first, changed, cache, native, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn forced_anisotropy_checks_filters_policy_and_ids() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let native = gal::Native::new(device.clone(), queue);
    let (memory, address) = common::process(1);
    let owner = memory.retained_owner();
    let mut mip = descriptor([1.0; 4]);
    mip[4..8].copy_from_slice(&0xa2u32.to_le_bytes()); // Linear min/mag, nearest mip.
    mip[8..12].copy_from_slice(&0xfff000u32.to_le_bytes());
    owner.cpu_view().write(address, &mip).unwrap();
    owner
        .cpu_view()
        .write(address + 32, &descriptor([1.0; 4]))
        .unwrap();
    let sequence = Arc::new(AtomicI32::new(1));
    let mut cache = SamplerPoolCache::new(
        native.renderer.clone(),
        owner,
        sequence.clone(),
        GpuArchitecture::Maxwell,
    );
    let pool = cache.find_or_create(address, 1, 1.0).unwrap();
    let first = pool.get(0, 1.0).unwrap().unwrap();
    assert!(first.for_texture(false).unwrap() != first.for_texture(true).unwrap());
    let nearest = pool.get(1, 1.0).unwrap().unwrap();
    assert!(nearest.for_texture(false).unwrap() == nearest.for_texture(true).unwrap());
    assert!(Arc::ptr_eq(&pool.get(0, 17.0).unwrap().unwrap(), &first));
    let before = pool.check_modified(1.0).unwrap();
    sequence.fetch_add(1, Ordering::AcqRel);
    assert!(pool.get(-1, 17.0).unwrap().is_none());
    assert!(pool.get(2, 17.0).unwrap().is_none());
    // Invalid IDs must not apply policy or assign the new sequence.
    let changed = pool.get(0, 17.0).unwrap().unwrap();
    assert_ne!(pool.check_modified(17.0).unwrap(), before.wrapping_add(1));
    assert!(!Arc::ptr_eq(&changed, &first));
    assert!(changed.for_texture(false).unwrap() == changed.for_texture(true).unwrap());
    sequence.fetch_add(1, Ordering::AcqRel);
    let before = pool.check_modified(1.0).unwrap();
    assert_eq!(before, 3); // Modification checking applies the sequence before policy invalidation.
    sequence.fetch_add(1, Ordering::AcqRel);
    let invalid = pool.get(0, 0.0).unwrap().unwrap();
    assert!(pool.get(1, 0.0).unwrap().is_some()); // Only forced mip samplers use below-one policy.
    let program = program(&native);
    let image = image(native.producer(), [1, 1], &[255, 0, 0, 255]);
    let attempted = draw_sample(
        native.producer(),
        program.clone(),
        image.clone(),
        invalid.for_texture(true).unwrap(),
        [-1., 0.5],
    );
    if let Ok(output) = attempted {
        assert!(
            native
                .renderer
                .with_texture_data(&output, None, |_| ())
                .is_err()
        );
    }
    drop((first, nearest, changed, invalid, cache, program, image));
    let error = native.finish().unwrap_err();
    let cause = match &error {
        jinnxd_vulkan::Error::Shared(cause) => &**cause,
        cause => cause,
    };
    assert!(
        matches!(cause, jinnxd_vulkan::Error::Message(_)),
        "{error:?}"
    );
    drop((device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn cpu_only_remap_retains_cached_sampler_until_legitimate_write() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let native = gal::Native::new(device.clone(), queue);
    let (memory, address) = common::process(1);
    let owner = memory.retained_owner();
    owner
        .cpu_view()
        .write(address, &descriptor([1.0; 4]))
        .unwrap();
    let sequence = Arc::new(AtomicI32::new(1));
    let mut cache = SamplerPoolCache::new(
        native.renderer.clone(),
        owner.clone(),
        sequence.clone(),
        GpuArchitecture::Maxwell,
    );
    let pool = cache.find_or_create(address, 0, -1.0).unwrap();
    let first = pool
        .get(0, -1.0)
        .unwrap()
        .unwrap()
        .for_texture(false)
        .unwrap();
    let program = program(&native);
    let image = image(native.producer(), [1, 1], &[255, 0, 0, 255]);
    memory.set_heap_size(0).unwrap();
    assert_eq!(memory.set_heap_size(4096).unwrap(), address);
    owner
        .device_view()
        .write_untracked(address, &descriptor([0.0; 4]))
        .unwrap();
    sequence.fetch_add(1, Ordering::AcqRel);
    let cached = pool
        .get(0, -1.0)
        .unwrap()
        .unwrap()
        .for_texture(false)
        .unwrap();
    assert!(cached == first);
    assert_eq!(
        sample(
            native.producer(),
            program.clone(),
            image.clone(),
            cached.clone()
        ),
        [255; 4]
    );
    owner
        .cpu_view()
        .write(address, &descriptor([0.0; 4]))
        .unwrap();
    sequence.fetch_add(1, Ordering::AcqRel);
    let changed = pool
        .get(0, -1.0)
        .unwrap()
        .unwrap()
        .for_texture(false)
        .unwrap();
    assert!(changed != first);
    assert_eq!(
        sample(
            native.producer(),
            program.clone(),
            image.clone(),
            changed.clone()
        ),
        [0; 4]
    );
    drop((
        first, cached, changed, cache, program, image, native, device, instance,
    ));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn aged_pools_retire_while_draws_retain_samplers() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let native = gal::Native::new(device.clone(), queue);
    let (memory, address) = common::process(1);
    let owner = memory.retained_owner();
    for index in 0..3 {
        owner
            .cpu_view()
            .write(address + index * 32, &descriptor([1.0; 4]))
            .unwrap();
    }
    let mut cache = SamplerPoolCache::new(
        native.renderer.clone(),
        owner,
        Arc::new(AtomicI32::new(1)),
        GpuArchitecture::Maxwell,
    );
    let a = cache
        .find_or_create(address, 0, -1.0)
        .unwrap()
        .get(0, -1.0)
        .unwrap()
        .unwrap()
        .for_texture(false)
        .unwrap();
    let guest_b = cache
        .find_or_create(address + 32, 0, -1.0)
        .unwrap()
        .get(0, -1.0)
        .unwrap()
        .unwrap();
    let b = guest_b.for_texture(false).unwrap();
    for _ in 0..20000 {
        cache.tick();
    }
    let pool = cache.find_or_create(address, 100, -1.0).unwrap();
    assert!(
        pool.get(0, -1.0)
            .unwrap()
            .unwrap()
            .for_texture(false)
            .unwrap()
            == a
    );
    assert!(pool.get(1, -1.0).unwrap().is_none()); // Address match retains original maximum ID.
    drop(a);
    cache
        .find_or_create(address + 64, 0, -1.0)
        .unwrap()
        .get(0, -1.0)
        .unwrap();
    let program = program(&native);
    let image = image(native.producer(), [1, 1], &[255, 0, 0, 255]);
    let previous = b.clone();
    let output = draw_sample(
        native.producer(),
        program.clone(),
        image.clone(),
        b,
        [-1., 0.5],
    )
    .unwrap();
    // Three pools are present; B is oldest and gets disposed before its own lookup.
    let replacement = cache
        .find_or_create(address + 32, 0, -1.0)
        .unwrap()
        .get(0, -1.0)
        .unwrap()
        .unwrap()
        .for_texture(false)
        .unwrap();
    assert!(guest_b.is_disposed());
    assert!(guest_b.for_texture(true).is_none());
    assert!(replacement != previous);
    drop(previous);
    drop(cache);
    let pixels = native
        .renderer
        .with_texture_data(&output, None, <[u8]>::to_vec)
        .unwrap();
    assert_eq!(pixels, [255; 4]);
    drop((
        guest_b,
        replacement,
        program,
        image,
        native,
        device,
        instance,
    ));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn invalid_maximum_ids_create_no_pool_and_minus_one_is_empty() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let native = gal::Native::new(device.clone(), queue);
    let (memory, address) = common::process(1);
    let owner = memory.retained_owner();
    owner
        .cpu_view()
        .write(address, &descriptor([1.0; 4]))
        .unwrap();
    let mut cache = SamplerPoolCache::new(
        native.renderer.clone(),
        owner.clone(),
        Arc::new(AtomicI32::new(1)),
        GpuArchitecture::Maxwell,
    );
    assert!(matches!(
        cache.find_or_create(address, -2, -1.0),
        Err(SamplerError::InvalidMaximumId)
    ));
    assert!(matches!(
        cache.find_or_create(address, i32::MAX, -1.0),
        Err(SamplerError::InvalidMaximumId)
    ));
    let pool = cache.find_or_create(address, 0, -1.0).unwrap();
    assert!(pool.get(0, -1.0).unwrap().is_some());
    assert!(pool.get(1, -1.0).unwrap().is_none());
    // Maximum ID -1 is an empty pool, which holds no descriptor.
    let mut empty = SamplerPoolCache::new(
        native.renderer.clone(),
        owner,
        Arc::new(AtomicI32::new(1)),
        GpuArchitecture::Maxwell,
    );
    let pool = empty.find_or_create(address, -1, -1.0).unwrap();
    assert!(pool.get(0, -1.0).unwrap().is_none());
    drop((empty, cache, native, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn descriptor_reads_bypass_permissions_and_other_tracking() {
    use jinnxd_kernel::Permission;
    use std::sync::atomic::AtomicUsize;
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let native = gal::Native::new(device.clone(), queue);
    let (memory, address) = common::process(1);
    let owner = memory.retained_owner();
    owner
        .cpu_view()
        .write(address, &descriptor([0.0; 4]))
        .unwrap();
    let storage = owner.device_view().resolve_physical(address, 32).unwrap();
    let other = owner
        .begin_tracking(address, 32, 1, jinnxd_memory::RegionFlags::NONE)
        .unwrap();
    other.modified_ranges().unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let called = calls.clone();
    other
        .register_action(Some(std::sync::Arc::new(move |_, _| {
            called.fetch_add(1, Ordering::AcqRel);
            storage[0]
                .backing()
                .write(storage[0].offset(), &descriptor([1.0; 4]))
                .unwrap();
        })))
        .unwrap();
    owner
        .set_memory_permission(address, 4096, Permission::None)
        .unwrap();
    let mut cache = SamplerPoolCache::new(
        native.renderer.clone(),
        owner.clone(),
        Arc::new(AtomicI32::new(1)),
        GpuArchitecture::Maxwell,
    );
    let first = cache
        .find_or_create(address, 0, -1.0)
        .unwrap()
        .get(0, -1.0)
        .unwrap()
        .unwrap()
        .for_texture(false)
        .unwrap();
    let program = program(&native);
    let image = image(native.producer(), [1, 1], &[255, 0, 0, 255]);
    assert_eq!(
        sample(
            native.producer(),
            program.clone(),
            image.clone(),
            first.clone()
        ),
        [0; 4]
    );
    assert_eq!(calls.load(Ordering::Acquire), 0);
    owner
        .set_memory_permission(address, 4096, Permission::ReadWrite)
        .unwrap();
    let mut bytes = [0; 32];
    owner.cpu_view().read(address, &mut bytes).unwrap();
    assert_eq!(bytes, descriptor([1.0; 4]));
    assert_eq!(calls.load(Ordering::Acquire), 1);
    drop((
        first, other, cache, program, image, native, device, instance,
    ));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn wrap_modes_and_filter_fallbacks_produce_expected_pixels() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let native = gal::Native::new(device.clone(), queue);
    let (memory, address) = common::process(1);
    let owner = memory.retained_owner();
    let program = program(&native);
    let image = image(native.producer(), [2, 1], &[255, 0, 0, 255, 0, 255, 0, 255]);
    let mut cache = SamplerPoolCache::new(
        native.renderer.clone(),
        owner.clone(),
        Arc::new(AtomicI32::new(1)),
        GpuArchitecture::Maxwell,
    );
    for (id, mode, want) in [
        (0, 0, [255, 0, 0, 255]),
        (1, 1, [0, 255, 0, 255]),
        (2, 2, [255, 0, 0, 255]),
        (3, 3, [255; 4]),
        (4, 4, [255, 0, 0, 255]),
        (5, 5, [0, 255, 0, 255]),
        (6, 6, [255; 4]),
        (7, 7, [255, 0, 0, 255]),
    ] {
        let mut bytes = descriptor([1.0; 4]);
        bytes[..4].copy_from_slice(&(mode | (2u32 << 3) | (2 << 6)).to_le_bytes());
        owner.cpu_view().write(address + id * 32, &bytes).unwrap();
        let sampler = cache
            .find_or_create(address, 9, -1.0)
            .unwrap()
            .get(id as i32, -1.0)
            .unwrap()
            .unwrap();
        assert!(!sampler.is_srgb());
        let output = draw_sample(
            native.producer(),
            program.clone(),
            image.clone(),
            sampler.for_texture(false).unwrap(),
            [-0.75, 0.5],
        )
        .unwrap();
        let result = native
            .renderer
            .with_texture_data(&output, None, <[u8]>::to_vec)
            .unwrap();
        assert_eq!(result, want, "wrap mode {mode}");
    }
    for (id, filter, want) in [
        (8, 0x00u32, [0, 255, 0, 255]),
        (9, 0x62u32, [128, 128, 0, 255]),
    ] {
        let mut bytes = descriptor([1.0; 4]);
        bytes[..4].copy_from_slice(&0x92u32.to_le_bytes()); // Clamp to edge, no sRGB.
        bytes[4..8].copy_from_slice(&filter.to_le_bytes());
        bytes[8..12].copy_from_slice(&0xfffu32.to_le_bytes()); // Reversed LOD bounds ignored by non-mip filters.
        owner.cpu_view().write(address + id * 32, &bytes).unwrap();
        let sampler = cache
            .find_or_create(address, 9, -1.0)
            .unwrap()
            .get(id as i32, -1.0)
            .unwrap()
            .unwrap();
        let output = draw_sample(
            native.producer(),
            program.clone(),
            image.clone(),
            sampler.for_texture(false).unwrap(),
            [0.5, 0.5],
        )
        .unwrap();
        let result = native
            .renderer
            .with_texture_data(&output, None, <[u8]>::to_vec)
            .unwrap();
        if filter == 0x62 {
            // Halfway UNORM interpolation can round 127.5 in either direction.
            for (actual, expected) in result[..2].iter().zip(&want[..2]) {
                assert!(actual.abs_diff(*expected) <= 1, "filter {filter}");
            }
            assert_eq!(&result[2..], &want[2..]);
        } else {
            assert_eq!(result, want, "filter {filter}");
        }
    }
    drop((cache, program, image, native, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn unsupported_custom_border_uses_opaque_black_fallback() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) =
        jinnxd_vulkan::fault::device_without_optional_sampler_features(&instance).unwrap();
    let native = gal::Native::new(device.clone(), queue);
    let (memory, address) = common::process(1);
    let owner = memory.retained_owner();
    owner
        .cpu_view()
        .write(address, &descriptor([0.25, 0.5, 0.75, 1.0]))
        .unwrap();
    let mut cache = SamplerPoolCache::new(
        native.renderer.clone(),
        owner,
        Arc::new(AtomicI32::new(1)),
        GpuArchitecture::Maxwell,
    );
    let sampler = cache
        .find_or_create(address, 0, -1.0)
        .unwrap()
        .get(0, -1.0)
        .unwrap()
        .unwrap()
        .for_texture(false)
        .unwrap();
    let program = program(&native);
    let image = image(native.producer(), [1, 1], &[255, 0, 0, 255]);
    assert_eq!(
        sample(
            native.producer(),
            program.clone(),
            image.clone(),
            sampler.clone()
        ),
        [0, 0, 0, 255]
    );
    drop((sampler, cache, program, image, native, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn unmapped_descriptors_fault_without_copying_whole_pool() {
    use jinnxd_memory::GuestMemoryError;
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let native = gal::Native::new(device.clone(), queue);
    let (memory, address) = common::process(2);
    let owner = memory.retained_owner();
    memory.set_heap_size(4096).unwrap();
    owner
        .cpu_view()
        .write(address, &descriptor([1.0; 4]))
        .unwrap();
    let mut cache = SamplerPoolCache::new(
        native.renderer.clone(),
        owner.clone(),
        Arc::new(AtomicI32::new(1)),
        GpuArchitecture::Maxwell,
    );
    let pool = cache.find_or_create(address, 128, -1.0).unwrap();
    let first = pool.get(0, -1.0).unwrap().unwrap();
    assert!(matches!(
        pool.get(128, -1.0),
        Err(SamplerError::Memory(GuestMemoryError::Unmapped { address: fault })) if fault == address + 4096
    ));
    assert!(Arc::ptr_eq(&pool.get(0, -1.0).unwrap().unwrap(), &first));
    memory.set_heap_size(8192).unwrap();
    owner
        .device_view()
        .write_untracked(address + 4096, &descriptor([0.0; 4]))
        .unwrap();
    let new = pool.get(128, -1.0).unwrap().unwrap();
    assert!(!Arc::ptr_eq(&first, &new));
    assert!(!first.is_disposed());
    assert!(new.for_texture(false).is_some());
    drop((first, new, cache, native, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}
