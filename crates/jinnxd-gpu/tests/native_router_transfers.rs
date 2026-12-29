mod common;
// Shared with the unit tests, which use all of it.
#[path = "common/failure_log.rs"]
mod failure_log;
#[path = "common/faults.rs"]
mod faults;
#[path = "common/gal.rs"]
mod gal;
#[expect(
    dead_code,
    reason = "the transfer tests use only part of the shared GPU helper"
)]
#[path = "common/router.rs"]
mod router;
use jinnxd_gpu::{
    ChannelError, ChannelId, DisplayFrame, GpuBack, GpuFront, GpuRuntime, MappingKind,
    NativeEngineExecutor, NativeEngineSettings,
};
use jinnxd_memory::{GuestMemory, PAGE_SIZE};
use jinnxd_vulkan::{Device, Format, Instance, fault::FaultPoint};
use std::time::{Duration, Instant};

fn write(words: &mut Vec<u32>, subchannel: u32, offset: u32, value: u32) {
    words.extend([
        (1 << 29) | (1 << 16) | (subchannel << 13) | (offset / 4),
        value,
    ]);
}
fn imm(assignment: u32, dst: u32, src: u32, value: i32) -> u32 {
    1 | assignment << 4 | dst << 8 | src << 11 | (value as u32) << 14
}
fn upload(words: &mut Vec<u32>, subchannel: u32, code: &[u32]) {
    write(words, subchannel, 0x114, 0);
    words.push((3 << 29) | ((code.len() as u32) << 16) | (subchannel << 13) | (0x118 / 4));
    words.extend(code);
    write(words, subchannel, 0x11c, 0);
    write(words, subchannel, 0x120, 0);
}
fn drain(executor: &mut router::Gpu, channel: ChannelId) {
    executor.settle(channel, Instant::now() + Duration::from_secs(30));
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn router_dma_inline_and_twod_macros_write_guest_bytes() {
    const THREED: u32 = 6;
    const COMPUTE: u32 = 7;
    const INLINE: u32 = 4;
    const TWOD: u32 = 5;
    const DMA: u32 = 2;
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let mut native = gal::Native::new(device, queue);
    let (memory, cpu) = common::process(9);
    let owner = memory.retained_owner();
    let (runtime, queue) = GpuRuntime::new();
    let id = runtime
        .open_channel(owner.clone(), jinnxd_gpu::EntryFetch::Submission)
        .unwrap();
    let context = runtime.channel_context(id).unwrap();
    context
        .address_space
        .lock()
        .unwrap()
        .map(PAGE_SIZE, cpu, 9 * PAGE_SIZE, MappingKind::PITCH)
        .unwrap();
    memory.write(cpu, &[71; 64]).unwrap();
    memory.write(cpu + 5 * PAGE_SIZE, &[3; 64]).unwrap();
    let mut executor = router::Gpu::new(
        NativeEngineExecutor::new_with_settings(
            queue,
            native.take_producer(),
            native.compiler.clone(),
            NativeEngineSettings {
                fast_2d_copy: false,
                ..Default::default()
            },
        )
        .unwrap(),
    );

    let mut words = Vec::new();
    for (subchannel, class) in [
        (THREED, 0xb197),
        (COMPUTE, 0xb1c0),
        (INLINE, 0xa140),
        (TWOD, 0x902d),
        (DMA, 0xb0b5),
    ] {
        write(&mut words, subchannel, 0, class);
    }
    for (offset, value) in [
        (0x400, 0),
        (0x404, PAGE_SIZE as u32),
        (0x408, 0),
        (0x40c, 2 * PAGE_SIZE as u32),
        (0x418, 8),
        (0x41c, 1),
        (0x300, 0),
    ] {
        write(&mut words, DMA, offset, value);
    }
    // The same decoded MME send used by component tests writes the actual 3D
    // inline bank. Compute then changes its own embedded bank for the shared
    // upload consumer; neither upload reads a separate inline register bank.
    upload(
        &mut words,
        THREED,
        &[
            imm(2, 2, 0, 0x60),
            imm(4, 0, 1, 0) | 0x80,
            imm(1, 0, 0, 0),
            0,
        ],
    );
    words.push((4 << 29) | (4 << 16) | (THREED << 13) | 0xe00);
    for (subchannel, destination, value) in [
        (THREED, 3 * PAGE_SIZE as u32, 0x10203040),
        (COMPUTE, 4 * PAGE_SIZE as u32, 0x50607080),
        (INLINE, 5 * PAGE_SIZE as u32, 0x90a0b0c0),
    ] {
        for (offset, field) in [
            (0x180, 4),
            (0x184, 1),
            (0x188, 0),
            (0x18c, destination),
            (0x1b0, 1),
        ] {
            if subchannel == THREED && offset == 0x180 {
                continue; // The actual 3D macro supplied this field above.
            }
            write(&mut words, subchannel, offset, field);
        }
        words.extend([
            (3 << 29) | (1 << 16) | (subchannel << 13) | (0x1b4 / 4),
            value,
        ]);
    }
    // Zero-length DMA still releases the semaphore, without copy preparation.
    for (offset, value) in [
        (0x418, 0),
        (0x240, 0),
        (0x244, 7 * PAGE_SIZE as u32),
        (0x248, 0x12345678),
        (0x300, 1 << 3),
    ] {
        write(&mut words, DMA, offset, value);
    }
    write(&mut words, THREED, 0x50, 0);
    runtime.enqueue_host_commands(id, &words).unwrap();
    drain(&mut executor, id);

    // Retain the same 8x2/cropped 4x2 texture fixture as native_transfers. A
    // 2D-target macro must read 2D's width4, while the 3D bank holds width1.
    let mut words = Vec::new();
    write(&mut words, THREED, 0x8b8, 1);
    write(&mut words, TWOD, 0x8b8, 4);
    for base in [0x200, 0x230] {
        let address = if base == 0x200 {
            6 * PAGE_SIZE
        } else {
            PAGE_SIZE
        };
        for (offset, value) in [
            (0, 0xd5),
            (4, 3),
            (12, 1),
            (20, 32),
            (24, 8),
            (28, 2),
            (32, 0),
            (36, address as u32),
        ] {
            write(&mut words, TWOD, base + offset, value);
        }
    }
    upload(
        &mut words,
        THREED,
        &[
            imm(2, 2, 0, 0x122e),
            5 | 1 << 4 | 3 << 8 | 0x22e << 14,
            imm(4, 0, 3, 0),
            imm(4, 0, 0, 2) | 0x80,
            imm(1, 0, 0, 0),
            0,
        ],
    );
    words.push((4 << 29) | (TWOD << 13) | 0xe00);
    for (offset, value) in [(0x8c4, 1), (0x8cc, 1), (0x8dc, 0)] {
        write(&mut words, TWOD, offset, value);
    }
    // The later CPU reset follows a guest syncpoint boundary. The reference
    // counter command alone does not publish pending texture host-sync actions.
    write(&mut words, THREED, 0x74, 1);
    write(&mut words, THREED, 0x50, 0);
    runtime.enqueue_host_commands(id, &words).unwrap();
    drain(&mut executor, id);

    let results = std::thread::scope(|scope| {
        let reader = scope.spawn(|| {
            let mut results = vec![];
            for (offset, size) in [
                (PAGE_SIZE, 8),
                (2 * PAGE_SIZE, 4),
                (3 * PAGE_SIZE, 4),
                (4 * PAGE_SIZE, 4),
                (5 * PAGE_SIZE, 64),
                (6 * PAGE_SIZE, 4),
            ] {
                let mut bytes = vec![0; size];
                owner.cpu_view().read(cpu + offset, &mut bytes).unwrap();
                results.push(bytes);
            }
            results
        });
        let deadline = Instant::now() + Duration::from_secs(30);
        while !reader.is_finished() {
            executor.dispatch_calls().unwrap();
            assert!(
                Instant::now() < deadline,
                "tracked transfer readback stayed pending"
            );
            std::thread::yield_now();
        }
        reader.join().unwrap()
    });
    assert_eq!(results[0], [71; 8]);
    assert_eq!(results[1], 0x10203040u32.to_le_bytes());
    assert_eq!(results[2], 0x50607080u32.to_le_bytes());
    assert_eq!(results[3], 0x90a0b0c0u32.to_le_bytes());
    for row in results[4].chunks_exact(32) {
        assert_eq!(&row[..16], &[71; 16]);
        assert_eq!(&row[16..], &[3; 16]);
    }
    assert_eq!(results[5], 0x12345678u32.to_le_bytes());

    // Wrapped linear input is detected using the raw width12 before
    // texture lookup reduces it to stride/4=8. Offset 16 then exposes bytes from
    // the next guest row; the second destination row remains untouched.
    owner
        .cpu_view()
        .write(cpu + 5 * PAGE_SIZE, &[3; 64])
        .unwrap();
    let mut words = Vec::new();
    for (offset, value) in [(0x248, 12), (0x8b8, 8), (0x8bc, 1), (0x8d4, 4), (0x8dc, 1)] {
        write(&mut words, TWOD, offset, value);
    }
    write(&mut words, THREED, 0x74, 1);
    write(&mut words, THREED, 0x50, 0);
    runtime.enqueue_host_commands(id, &words).unwrap();
    drain(&mut executor, id);
    let wrapped = std::thread::scope(|scope| {
        let reader = scope.spawn(|| {
            let mut bytes = [0; 64];
            owner
                .cpu_view()
                .read(cpu + 5 * PAGE_SIZE, &mut bytes)
                .unwrap();
            bytes
        });
        let deadline = Instant::now() + Duration::from_secs(30);
        while !reader.is_finished() {
            executor.dispatch_calls().unwrap();
            assert!(
                Instant::now() < deadline,
                "wrapped source readback stayed pending"
            );
            std::thread::yield_now();
        }
        reader.join().unwrap()
    });
    assert_eq!(&wrapped[..16], &[71; 16]);
    assert_eq!(&wrapped[16..32], &[0; 16]);
    assert_eq!(&wrapped[32..], &[3; 32]);

    // Prepared color helpers sample floats; integer storage views follow the
    // existing raw native blit path, with the same cropped transfer fixture.
    owner.cpu_view().write(cpu + PAGE_SIZE, &[71; 64]).unwrap();
    owner
        .cpu_view()
        .write(cpu + 6 * PAGE_SIZE, &[3; 64])
        .unwrap();
    let mut words = Vec::new();
    for (offset, value) in [
        (0x200, 0xd9),
        (0x224, 7 * PAGE_SIZE as u32),
        (0x230, 0xd9),
        (0x248, 8),
        (0x254, 2 * PAGE_SIZE as u32),
        (0x8b8, 4),
        (0x8bc, 2),
        (0x8d4, 0),
        (0x8dc, 0),
    ] {
        write(&mut words, TWOD, offset, value);
    }
    write(&mut words, THREED, 0x74, 1);
    write(&mut words, THREED, 0x50, 0);
    runtime.enqueue_host_commands(id, &words).unwrap();
    drain(&mut executor, id);
    let integer = std::thread::scope(|scope| {
        let reader = scope.spawn(|| {
            let mut bytes = [0; 64];
            owner
                .cpu_view()
                .read(cpu + 6 * PAGE_SIZE, &mut bytes)
                .unwrap();
            bytes
        });
        let deadline = Instant::now() + Duration::from_secs(30);
        while !reader.is_finished() {
            executor.dispatch_calls().unwrap();
            assert!(
                Instant::now() < deadline,
                "integer blit readback stayed pending"
            );
            std::thread::yield_now();
        }
        reader.join().unwrap()
    });
    for row in integer.chunks_exact(32) {
        assert_eq!(&row[..16], &[71; 16]);
        assert_eq!(&row[16..], &[3; 16]);
    }
    let mut words = Vec::new();
    write(&mut words, TWOD, 0x8b8, 8);
    write(&mut words, TWOD, 0x8dc, 0);
    write(&mut words, THREED, 0x74, 1);
    write(&mut words, THREED, 0x50, 0);
    runtime.enqueue_host_commands(id, &words).unwrap();
    drain(&mut executor, id);
    let complete = std::thread::scope(|scope| {
        let reader = scope.spawn(|| {
            let mut bytes = [0; 64];
            owner
                .cpu_view()
                .read(cpu + 6 * PAGE_SIZE, &mut bytes)
                .unwrap();
            bytes
        });
        let deadline = Instant::now() + Duration::from_secs(30);
        while !reader.is_finished() {
            executor.dispatch_calls().unwrap();
            assert!(
                Instant::now() < deadline,
                "complete image copy stayed pending"
            );
            std::thread::yield_now();
        }
        reader.join().unwrap()
    });
    assert_eq!(complete, [71; 64]);
    // A cold complete selection uses a native copy, leaving CPU bytes unchanged
    // until tracked publication/readback.
    owner
        .cpu_view()
        .write(cpu + 7 * PAGE_SIZE, &[71; 64])
        .unwrap();
    owner
        .cpu_view()
        .write(cpu + 8 * PAGE_SIZE, &[3; 64])
        .unwrap();
    let mut words = Vec::new();
    for (offset, value) in [
        (0x200, 0xd5),
        (0x224, 9 * PAGE_SIZE as u32),
        (0x230, 0xd5),
        (0x248, 8),
        (0x254, 8 * PAGE_SIZE as u32),
        (0x8b8, 8),
        (0x8bc, 2),
        (0x8d4, 0),
        (0x8dc, 0),
    ] {
        write(&mut words, TWOD, offset, value);
    }
    runtime.enqueue_host_commands(id, &words).unwrap();
    drain(&mut executor, id);
    let mut before = [0; 64];
    owner
        .device_view()
        .read_untracked(cpu + 8 * PAGE_SIZE, &mut before)
        .unwrap();
    assert_eq!(
        before, [3; 64],
        "disabled fast copy wrote CPU memory directly"
    );
    let mut words = Vec::new();
    write(&mut words, THREED, 0x74, 1);
    write(&mut words, THREED, 0x50, 0);
    runtime.enqueue_host_commands(id, &words).unwrap();
    drain(&mut executor, id);
    let copied = std::thread::scope(|scope| {
        let reader = scope.spawn(|| {
            let mut bytes = [0; 64];
            owner
                .cpu_view()
                .read(cpu + 8 * PAGE_SIZE, &mut bytes)
                .unwrap();
            bytes
        });
        let deadline = Instant::now() + Duration::from_secs(30);
        while !reader.is_finished() {
            executor.dispatch_calls().unwrap();
            assert!(
                Instant::now() < deadline,
                "disabled fast-copy native readback stayed pending"
            );
            std::thread::yield_now();
        }
        reader.join().unwrap()
    });
    assert_eq!(copied, [71; 64]);
    executor.retire().unwrap();
    drop((context, runtime, owner, memory, native, instance));
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

/// Texture copies use a native blit where the format supports it. Otherwise
/// a helper whose program failed writes nothing. Both paths
/// leave the FIFO live to signal the following syncpoint.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn cropped_twod_copy_obeys_native_blit_support_on_failure() {
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let native_blit = device.formats().optimal(
        ash::vk::FormatFeatureFlags::BLIT_SRC | ash::vk::FormatFeatureFlags::BLIT_DST,
        &[Format::R11G11B10Float],
    );
    let logged = failure_log::events();
    let _failing = faults::Armed::times(FaultPoint::TrustedProgram, usize::MAX);
    let mut native = gal::Native::new(device, queue);
    let (memory, cpu) = common::process(9);
    let owner = memory.retained_owner();
    let (runtime, queue) = GpuRuntime::new();
    let id = runtime
        .open_channel(owner.clone(), jinnxd_gpu::EntryFetch::Submission)
        .unwrap();
    let context = runtime.channel_context(id).unwrap();
    context
        .address_space
        .lock()
        .unwrap()
        .map(PAGE_SIZE, cpu, 9 * PAGE_SIZE, MappingKind::PITCH)
        .unwrap();
    // 8x2 R11G11B10 pitch surfaces: the source at GPU PAGE_SIZE, the
    // destination at GPU 6 * PAGE_SIZE. Texture copying selects a native blit
    // or its helper according to the format's device capabilities.
    memory.write(cpu, &[71; 64]).unwrap();
    memory.write(cpu + 5 * PAGE_SIZE, &[3; 64]).unwrap();
    let mut executor = router::Gpu::new(
        NativeEngineExecutor::new_with_settings(
            queue,
            native.take_producer(),
            native.compiler.clone(),
            NativeEngineSettings {
                fast_2d_copy: false,
                ..Default::default()
            },
        )
        .unwrap(),
    );
    let point = runtime.channel_syncpoint(id).unwrap();
    let mut words = Vec::new();
    for (base, address) in [(0x200, 6 * PAGE_SIZE), (0x230, PAGE_SIZE)] {
        for (offset, value) in [
            (0, 0xe0),
            (4, 3),
            (12, 1),
            (20, 32),
            (24, 8),
            (28, 2),
            (32, 0),
            (36, address as u32),
        ] {
            write(&mut words, 3, base + offset, value);
        }
    }
    // Scale the 8x2 source into a 4x2 destination region so the copy takes the blit path.
    for (offset, value) in [(0x8b8, 4), (0x8bc, 2), (0x8c4, 2), (0x8cc, 1), (0x8dc, 0)] {
        write(&mut words, 3, offset, value);
    }
    write(&mut words, 0, 0x74, (point << 8) | 1);
    runtime.enqueue_host_commands(id, &words).unwrap();
    drain(&mut executor, id);
    assert_eq!(runtime.syncpoints().value(point).unwrap(), 1);
    assert!(!failure_log::since(&logged).is_empty());
    let destination = std::thread::scope(|scope| {
        let reader = scope.spawn(|| {
            let mut bytes = [0; 64];
            owner
                .cpu_view()
                .read(cpu + 5 * PAGE_SIZE, &mut bytes)
                .unwrap();
            bytes
        });
        let deadline = Instant::now() + Duration::from_secs(30);
        while !reader.is_finished() {
            executor.dispatch_calls().unwrap();
            assert!(
                Instant::now() < deadline,
                "destination readback stayed pending"
            );
            std::thread::yield_now();
        }
        reader.join().unwrap()
    });
    let mut expected = [3; 64];
    if native_blit {
        for row in expected.chunks_exact_mut(32) {
            row[..16].fill(71);
        }
    }
    assert_eq!(destination, expected);
    executor.retire().unwrap();
    drop((context, runtime, owner, memory, native, instance));
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}
