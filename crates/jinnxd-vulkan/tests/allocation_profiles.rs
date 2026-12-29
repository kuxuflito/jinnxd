#![cfg(feature = "fault-injection")]

use jinnxd_vulkan::{
    AllocationProfile, Device, Instance,
    fault::{FaultPoint, fail_once},
    graphics::{AllocationSettings, ImageInfo, MemoryAllocationDomain, MemoryPoolClass},
};

#[test]
#[ignore = "requires Vulkan and Khronos validation"]
fn startup_domains_keep_profile_blocks_and_clean_failed_uploads() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, mut queue) = Device::headless(&instance).unwrap();
    let directory =
        std::env::temp_dir().join(format!("jinnxd-startup-profile-{}", std::process::id()));
    std::fs::create_dir(&directory).unwrap();
    let settings = AllocationSettings {
        min_block_bytes: 1 << 20,
        keep_empty_blocks: 0,
        preallocation: Some(true),
        spare_blocks: 1,
        ..Default::default()
    };
    let profile = AllocationProfile::new(&device, &settings).unwrap();
    profile.use_title_profile(&directory).unwrap();
    let base = device.memory_stats();
    let images = MemoryAllocationDomain::new_profiled(
        device.clone(),
        MemoryPoolClass::OptimalImage,
        settings.clone(),
        profile.clone(),
    );
    let uploads = MemoryAllocationDomain::new_profiled(
        device.clone(),
        MemoryPoolClass::Buffer,
        settings,
        profile.clone(),
    );
    let pixels = [17, 23, 41, 255, 61, 71, 83, 255];
    // The startup consumer must keep its distinct Upload wait boundary and
    // release failed commands before a subsequent request reuses their slices.
    fail_once(FaultPoint::UploadWait);
    assert!(
        images
            .upload_rgba_for_startup(&uploads, &mut queue, [2, 1], &pixels)
            .is_err()
    );
    // Closing the profile stops its worker, which allocates spare blocks until then; the
    // profile still learns from the pools afterwards.
    profile.close().unwrap();
    let retained = device.memory_stats();
    assert!(retained.blocks > base.blocks);
    assert_eq!(
        retained.physical_bytes - base.physical_bytes,
        (retained.blocks - base.blocks) * (1 << 20)
    );
    let image = images
        .upload_rgba_for_startup(&uploads, &mut queue, [2, 1], &pixels)
        .unwrap();
    drop(image);
    assert!(
        device.memory_stats().blocks > base.blocks,
        "persistent startup blocks remain despite keep-empty zero"
    );
    // A GPU that shares the processor's memory reserves nothing and learns no profile.
    if device.is_integrated() {
        assert_eq!(profile.close().unwrap(), 0);
        drop((images, uploads, profile));
        assert_eq!(device.memory_stats(), base);
        std::fs::remove_dir_all(directory).unwrap();
        drop((queue, device, instance));
        assert!(log.messages().is_empty(), "{:?}", log.messages());
        return;
    }
    assert!(profile.close().unwrap() > 0);
    let saved = std::fs::read_to_string(profile.path().unwrap()).unwrap();
    let image_type = saved
        .lines()
        .find_map(|row| {
            let mut fields = row.split_whitespace();
            let memory_type = fields.next()?;
            (fields.next() == Some("0")).then_some(memory_type)
        })
        .expect("profile records the image memory type");
    let profile_path = profile.path().unwrap();
    drop((images, uploads, profile));
    assert_eq!(device.memory_stats(), base);

    // The next start of the title allocates the blocks it used before, its resources take
    // them, and its end returns them.
    let title = directory.join("title");
    std::fs::create_dir(&title).unwrap();
    let file = profile_path.file_name().unwrap();
    std::fs::write(title.join(file), format!("{image_type} 0 0 3\n")).unwrap();
    let settings = AllocationSettings {
        min_block_bytes: 1 << 20,
        keep_empty_blocks: 0,
        preallocation: Some(true),
        ..Default::default()
    };
    let profile = AllocationProfile::new(&device, &settings).unwrap();
    let images = MemoryAllocationDomain::new_profiled(
        device.clone(),
        MemoryPoolClass::OptimalImage,
        settings.clone(),
        profile.clone(),
    );
    let before_title = images
        .allocate_image(&queue, ImageInfo::color([2, 1]), &[])
        .unwrap();
    assert_eq!(device.memory_stats().blocks, base.blocks + 1);
    let held = images.begin_title(&title).unwrap().expect("a title's hold");
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while device.memory_stats().blocks < base.blocks + 3 {
        assert!(
            std::time::Instant::now() < deadline,
            "the title's blocks are reserved"
        );
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    let in_title: Vec<_> = (0..3)
        .map(|_| {
            images
                .allocate_image(&queue, ImageInfo::color([400, 400]), &[])
                .unwrap()
        })
        .collect();
    // The worker may have added spare blocks by now.
    assert!(device.memory_stats().blocks >= base.blocks + 3);
    drop((in_title, queue));
    assert!(device.memory_stats().blocks >= base.blocks + 3);
    // Closing the profile stops its worker, which keeps spare blocks until then.
    profile.close().unwrap();
    drop(held);
    assert_eq!(device.memory_stats().blocks, base.blocks + 1);
    drop((before_title, images, profile));
    assert_eq!(device.memory_stats(), base);
    std::fs::remove_dir_all(directory).unwrap();
    drop((device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}
