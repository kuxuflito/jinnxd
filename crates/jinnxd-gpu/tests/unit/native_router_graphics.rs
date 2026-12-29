#[path = "../common/mod.rs"]
mod common;
use crate::failure_log;
#[path = "../common/faults.rs"]
mod faults;
#[path = "../common/gal.rs"]
mod gal;
use crate::router;
use crate::*;
use jinnxd_memory::{GuestMemory, PAGE_SIZE};
use jinnxd_vulkan::{Device, Instance, fault::FaultPoint};
use std::{
    sync::Arc,
    time::{Duration, Instant},
};
fn method(words: &mut Vec<u32>, offset: u32, value: u32) {
    words.extend([(1 << 29) | (1 << 16) | (offset / 4), value]);
}

/// A strict FIFO syncpoint publishes native writes before a guest CPU read.
fn signal_channel(
    runtime: &GpuRuntime,
    id: ChannelId,
    executor: &mut router::Gpu,
    deadline: Instant,
) -> u32 {
    let point = runtime.channel_syncpoint(id).unwrap();
    let target = runtime.syncpoints().value(point).unwrap() + 1;
    runtime
        .enqueue_host_commands(id, &[(1 << 29) | (1 << 16) | (0x74 / 4), (point << 8) | 1])
        .unwrap();
    executor.dispatch_until(point, target, deadline);
    router::dispatch_to_idle(executor, deadline);
    runtime.syncpoints().value(point).unwrap()
}
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn graphics_and_vertex_as_compute_complete_in_fifo_order() {
    const ALIGN: u64 = 65536;
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    // Force the existing vertex-store fixture through the shipping conversion.
    let (device, queue) =
        jinnxd_vulkan::fault::device_for_graphics_transforms(&instance, false, false, true)
            .unwrap();
    let mut native = gal::Native::new(device, queue);
    let (memory, cpu) = common::process(8 * ALIGN / PAGE_SIZE);
    let owner = memory.retained_owner();
    let (runtime, queue) = GpuRuntime::new_with_counter_ordering(
        crate::synchronization::tests::ordering(Duration::from_secs(3600)),
    );
    let id = runtime
        .open_channel(owner.clone(), crate::EntryFetch::Submission)
        .unwrap();
    let context = runtime.channel_context(id).unwrap();
    runtime
        .map_address_space(
            &context.address_space,
            ALIGN,
            cpu,
            8 * ALIGN,
            MappingKind::PITCH,
        )
        .unwrap();
    for (fixture, code_offset) in [
        (
            include_str!("../../../../tests/fixtures/shader-graphics-spirv.jsonl"),
            0,
        ),
        (
            include_str!("../../../../tests/fixtures/shader-graphics-transforms-spirv.jsonl"),
            5 * ALIGN,
        ),
    ] {
        let record: serde_json::Value =
            serde_json::from_str(fixture.lines().next().unwrap()).unwrap();
        for (key, offset) in [("vertex_words", 0), ("fragment_words", 4096)] {
            let bytes: Vec<_> = record["input"][key]
                .as_array()
                .unwrap()
                .iter()
                .flat_map(|word| {
                    u64::from_str_radix(word.as_str().unwrap(), 16)
                        .unwrap()
                        .to_le_bytes()
                })
                .collect();
            memory.write(cpu + code_offset + offset, &bytes).unwrap();
        }
    }
    let vertices: Vec<_> = [-1f32, -1., 0., 1., 3., -1., 0., 1., -1., 3., 0., 1.]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    memory.write(cpu + ALIGN, &vertices).unwrap();
    let descriptor: Vec<_> = [4 * ALIGN as u32, 0, 16, 0]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    memory.write(cpu + 4 * ALIGN, &descriptor).unwrap();
    memory
        .write(cpu + 3 * ALIGN, &0xdead_beefu32.to_le_bytes())
        .unwrap();
    memory.write(cpu + 7 * ALIGN, &[0xff; 16]).unwrap();
    let point = runtime.channel_syncpoint(id).unwrap();
    let mut words = Vec::new();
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
        (0x1c00, 16 | 1 << 12),
        (0x1c04, 0),
        (0x1c08, (2 * ALIGN) as u32),
        (0x1f00, 0),
        (0x1f04, (2 * ALIGN + 47) as u32),
        (0x1160, 1 << 21 | 7 << 27),
        (0xd74, 0),
        (0xd78, 3),
        (0x2380, 16),
        (0x2384, 0),
        (0x2388, (5 * ALIGN) as u32),
        (0x2410, 1),
        (0x1884, 2),
        (0x1c0c, 1),
        (0x1530, 1),
        (0x1618, 4),
        (0x1614, 0),
    ];
    for (offset, value) in crate::test_support::target_clips(4, 2)
        .into_iter()
        .chain(methods)
    {
        method(&mut words, offset, value);
    }
    // Same process, disjoint code/target/storage backings. No transfer, report,
    // UBO upload or synchronization is crossed by shader-only preparation.
    for (offset, value) in [
        (0x160c, (6 * ALIGN) as u32),
        (0x804, (7 * ALIGN) as u32),
        (0x1160, 0x3020_0000),
        // Initialize vertex helper data before the measured VTG draw.
        (0xd78, 0),
        (0x1618, 4),
        (0x1614, 0),
        (0xd78, 3),
        (0x1618, 4),
        (0x1614, 0),
        (0x1b00, 0),
        (0x1b04, (8 * ALIGN) as u32),
        (0x1b0c, 2 | (0x15 << 23)),
    ] {
        method(&mut words, offset, value);
    }
    // FIFO syncpoint signal follows both real draws and their query writeback.
    words.extend([(1 << 29) | (1 << 16) | (0x74 / 4), (point << 8) | 1]);
    let mut executor = router::Gpu::new(
        NativeEngineExecutor::new_with_settings(
            queue,
            native.take_producer(),
            native.compiler.clone(),
            Default::default(),
        )
        .unwrap(),
    );
    runtime.enqueue_host_commands(id, &words).unwrap();
    let deadline = Instant::now() + Duration::from_secs(30);
    while runtime.syncpoints().value(point).unwrap() == 0 {
        executor.dispatch_calls().unwrap();
        assert!(Instant::now() < deadline);
        std::thread::yield_now();
    }
    let (pixels, stored, report) = std::thread::scope(|scope| {
        let reader = scope.spawn(|| {
            let mut pixels = [[0; 32]; 2];
            owner
                .cpu_view()
                .read(cpu + 2 * ALIGN, &mut pixels[0])
                .unwrap();
            owner
                .cpu_view()
                .read(cpu + 6 * ALIGN, &mut pixels[1])
                .unwrap();
            let mut stored = [0; 4];
            owner.cpu_view().read(cpu + 3 * ALIGN, &mut stored).unwrap();
            let mut report = [0; 16];
            owner.cpu_view().read(cpu + 7 * ALIGN, &mut report).unwrap();
            (pixels, stored, report)
        });
        while !reader.is_finished() {
            executor.dispatch_calls().unwrap();
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }
        reader.join().unwrap()
    });
    assert!(
        pixels[0]
            .chunks_exact(4)
            .all(|pixel| pixel == [255, 0, 0, 255]),
        "pixels {pixels:?}; store {}; report {}",
        u32::from_le_bytes(stored),
        u64::from_le_bytes(report[..8].try_into().unwrap())
    );
    assert!(
        pixels[1]
            .chunks_exact(4)
            .all(|pixel| pixel == [64, 0, 0, 255]),
        "{:?}",
        pixels[1]
    );
    assert_eq!(u32::from_le_bytes(stored), 111);
    assert_eq!(u64::from_le_bytes(report[..8].try_into().unwrap()), 16);
    assert_eq!(runtime.syncpoints().value(point).unwrap(), 1);
    runtime.close_channel(id).unwrap();
    executor.dispatch_calls().unwrap();
    executor.retire().unwrap();
    drop((context, runtime, native, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}
/// Flushing a pending conditional query preserves draws in the open interval.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn pending_conditional_query_preserves_open_interval() {
    // Reports accumulate since the counter reset: 8, then 16.
    let [earlier, condition, after] = conditional_on_report(false, 2);
    assert_eq!([earlier, condition], [8, 16]);
    assert_eq!(after, 24);
}
/// A mode 2 pending-query flush preserves the draw before the conditional.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn mode_two_query_flush_preserves_the_open_interval() {
    let [_, condition, after] = conditional_on_report(true, 2);
    assert_eq!([condition, after], [8, 16]);
}
/// Mode 3 reserves a pending host-eligible counter event compared with zero
/// without flushing the pending query. The draw before the conditional stays
/// in the next report, which includes all three draws.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn host_eligible_counter_compare_skips_the_pending_query_flush() {
    let [_, condition, after] = conditional_on_report(true, 3);
    assert_eq!([condition, after], [8, 24]);
}
/// Draws, reports and a render enable in `mode` on the middle report. With
/// `eligible`, that report is the first after the counter reset (a clear
/// event); otherwise an earlier report consumes the reset. Returns the three
/// report slots: the earlier report (unused when eligible), the condition's
/// report and the report after the conditional draw. Mode 2 reads the
/// report's zero high word, so the conditional draw itself is skipped. Mode 3
/// compares the report with the still unwritten next slot, which holds zero.
fn conditional_on_report(eligible: bool, mode: u32) -> [u64; 3] {
    let mut guest = SamplesGuest::new();
    let mut words = std::mem::take(&mut guest.words);
    let earlier = SamplesGuest::REPORTS;
    let first = SamplesGuest::REPORTS + 16;
    let second = SamplesGuest::REPORTS + 32;
    if !eligible {
        // This report takes the reset's clear flag; the next draw counts.
        report_samples_passed(&mut words, earlier);
        draw_triangle(&mut words);
    }
    // The report leaves a pending query copy; the next draw opens a partial.
    report_samples_passed(&mut words, first);
    draw_triangle(&mut words);
    // Render enable on that report's counter event.
    for (offset, value) in [
        (0x1550, (first >> 32) as u32),
        (0x1554, first as u32),
        (0x1558, mode),
    ] {
        method(&mut words, offset, value);
    }
    draw_triangle(&mut words);
    method(&mut words, 0x1558, 1);
    report_samples_passed(&mut words, second);
    let point = guest.point;
    words.extend([(1 << 29) | (1 << 16) | (0x74 / 4), (point << 8) | 1]);
    guest
        .runtime
        .enqueue_host_commands(guest.id, &words)
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(30);
    while guest.runtime.syncpoints().value(point).unwrap() == 0 {
        guest.executor.dispatch_calls().unwrap();
        assert!(Instant::now() < deadline);
        std::thread::yield_now();
    }
    let owner = guest.memory.retained_owner();
    let reports = std::thread::scope(|scope| {
        let reader = scope.spawn(|| {
            let mut reports = [0; 48];
            owner
                .cpu_view()
                .read(guest.cpu + SamplesGuest::REPORTS_OFFSET, &mut reports)
                .unwrap();
            reports
        });
        while !reader.is_finished() {
            guest.executor.dispatch_calls().unwrap();
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }
        reader.join().unwrap()
    });
    let value = |index: usize| u64::from_le_bytes(reports[index * 16..][..8].try_into().unwrap());
    let values = [value(0), value(1), value(2)];
    guest.finish();
    values
}
/// A payload report held behind a samples-passed report reaches guest
/// memory while the guest only polls it and sends nothing more, and the
/// report's value is written before it.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn held_report_arrives_without_further_commands() {
    const PAYLOAD: u32 = 0x1234;
    let mut guest = SamplesGuest::new();
    let report = SamplesGuest::REPORTS + 48;
    let payload = SamplesGuest::REPORTS + 64;
    let report_cpu = guest.cpu + SamplesGuest::REPORTS_OFFSET + 48;
    let payload_cpu = guest.cpu + SamplesGuest::REPORTS_OFFSET + 64;
    guest.memory.write(report_cpu, &[0xff; 32]).unwrap();
    // The setup's draw compiles the program; the increment waits for it.
    let mut words = std::mem::take(&mut guest.words);
    words.extend([(1 << 29) | (1 << 16) | (0x74 / 4), (guest.point << 8) | 1]);
    guest
        .runtime
        .enqueue_host_commands(guest.id, &words)
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(30);
    guest.executor.dispatch_until(guest.point, 1, deadline);
    // The report's query copy is in the open recording when the payload
    // report is held behind it, and no command follows.
    let mut words = Vec::new();
    draw_triangle(&mut words);
    report_samples_passed(&mut words, report);
    for (offset, value) in [
        (0x1b00, (payload >> 32) as u32),
        (0x1b04, payload as u32),
        (0x1b08, PAYLOAD),
        (0x1b0c, 2),
    ] {
        method(&mut words, offset, value);
    }
    guest
        .runtime
        .enqueue_host_commands(guest.id, &words)
        .unwrap();
    router::dispatch_to_idle(&mut guest.executor, deadline);
    // The counter ordering's timeout is an hour; a report whose copy is
    // never submitted is read only after its five-second query timeout.
    let owner = guest.memory.retained_owner();
    let view = owner.device_view();
    let waited = Instant::now();
    loop {
        let mut word = [0; 4];
        view.read_untracked(payload_cpu, &mut word).unwrap();
        if u32::from_le_bytes(word) == PAYLOAD {
            break;
        }
        assert!(
            waited.elapsed() < Duration::from_secs(2),
            "the held payload report did not arrive"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
    let mut value = [0; 8];
    view.read_untracked(report_cpu, &mut value).unwrap();
    // The setup's draw and this one, eight samples each.
    assert_eq!(u64::from_le_bytes(value), 16);
    guest.finish();
}
/// A guest that draws a triangle covering a 4 by 2 target, eight samples a
/// draw, with the samples-passed counter reset. `words` sets the state up
/// and draws once. GPU address `ALIGN` maps CPU offset zero.
struct SamplesGuest {
    instance: Arc<Instance>,
    log: jinnxd_vulkan::ValidationLog,
    native: gal::Native,
    memory: common::ProcessMemory,
    cpu: u64,
    runtime: GpuRuntime,
    id: ChannelId,
    context: ChannelContext,
    executor: router::Gpu,
    /// A syncpoint of the channel.
    point: u32,
    words: Vec<u32>,
}
impl SamplesGuest {
    const ALIGN: u64 = 65536;
    /// The GPU address of the report slots; the first 32 bytes hold 0xff
    /// and the rest zero.
    const REPORTS: u64 = 8 * Self::ALIGN;
    /// The CPU offset of the report slots.
    const REPORTS_OFFSET: u64 = 7 * Self::ALIGN;
    fn new() -> Self {
        const ALIGN: u64 = SamplesGuest::ALIGN;
        let instance = Instance::new(&[], true).unwrap();
        let log = instance.validation_log();
        let (device, queue) =
            jinnxd_vulkan::fault::device_for_graphics_transforms(&instance, false, false, true)
                .unwrap();
        let mut native = gal::Native::new(device, queue);
        let (memory, cpu) = common::process(8 * ALIGN / PAGE_SIZE);
        let owner = memory.retained_owner();
        let (runtime, queue) = GpuRuntime::new_with_counter_ordering(
            crate::synchronization::tests::ordering(Duration::from_secs(3600)),
        );
        let id = runtime
            .open_channel(owner, crate::EntryFetch::Submission)
            .unwrap();
        let context = runtime.channel_context(id).unwrap();
        runtime
            .map_address_space(
                &context.address_space,
                ALIGN,
                cpu,
                8 * ALIGN,
                MappingKind::PITCH,
            )
            .unwrap();
        let record: serde_json::Value = serde_json::from_str(
            include_str!("../../../../tests/fixtures/shader-graphics-spirv.jsonl")
                .lines()
                .next()
                .unwrap(),
        )
        .unwrap();
        for (key, offset) in [("vertex_words", 0), ("fragment_words", 4096)] {
            let bytes: Vec<_> = record["input"][key]
                .as_array()
                .unwrap()
                .iter()
                .flat_map(|word| {
                    u64::from_str_radix(word.as_str().unwrap(), 16)
                        .unwrap()
                        .to_le_bytes()
                })
                .collect();
            memory.write(cpu + offset, &bytes).unwrap();
        }
        let vertices: Vec<_> = [-1f32, -1., 0., 1., 3., -1., 0., 1., -1., 3., 0., 1.]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        memory.write(cpu + ALIGN, &vertices).unwrap();
        let descriptor: Vec<_> = [4 * ALIGN as u32, 0, 16, 0]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        memory.write(cpu + 4 * ALIGN, &descriptor).unwrap();
        // The third slot stays zero: mode 3's compare word.
        memory
            .write(cpu + Self::REPORTS_OFFSET, &[0xff; 32])
            .unwrap();
        let point = runtime.channel_syncpoint(id).unwrap();
        let mut words = Vec::new();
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
            (0x1c00, 16 | 1 << 12),
            (0x1c04, 0),
            (0x1c08, (2 * ALIGN) as u32),
            (0x1f00, 0),
            (0x1f04, (2 * ALIGN + 47) as u32),
            (0x1160, 1 << 21 | 7 << 27),
            (0xd74, 0),
            (0xd78, 3),
            (0x2380, 16),
            (0x2384, 0),
            (0x2388, (5 * ALIGN) as u32),
            (0x2410, 1),
            (0x1884, 2),
            (0x1c0c, 1),
            (0x1530, 1),
            (0x1618, 4),
            (0x1614, 0),
        ];
        for (offset, value) in crate::test_support::target_clips(4, 2)
            .into_iter()
            .chain(methods)
        {
            method(&mut words, offset, value);
        }
        let executor = router::Gpu::new(
            NativeEngineExecutor::new_with_settings(
                queue,
                native.take_producer(),
                native.compiler.clone(),
                Default::default(),
            )
            .unwrap(),
        );
        Self {
            instance,
            log,
            native,
            memory,
            cpu,
            runtime,
            id,
            context,
            executor,
            point,
            words,
        }
    }
    /// Closes the channel, retires the GPU and checks that validation
    /// reported nothing.
    fn finish(mut self) {
        self.runtime.close_channel(self.id).unwrap();
        self.executor.dispatch_calls().unwrap();
        self.executor.retire().unwrap();
        drop((self.context, self.runtime, self.native, self.instance));
        assert!(self.log.messages().is_empty(), "{:?}", self.log.messages());
    }
}
/// A samples-passed report to `address`.
fn report_samples_passed(words: &mut Vec<u32>, address: u64) {
    for (offset, value) in [
        (0x1b00, (address >> 32) as u32),
        (0x1b04, address as u32),
        (0x1b08, 0),
        (0x1b0c, 2 | (0x15 << 23)),
    ] {
        method(words, offset, value);
    }
}
/// A draw of the bound triangle.
fn draw_triangle(words: &mut Vec<u32>) {
    method(words, 0x1618, 4);
    method(words, 0x1614, 0);
}
/// The FIFO idle command leaves a host sync pending. A draw publishes it
/// before drawing; a clear updates only masked state and leaves it pending.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn next_draw_creates_wait_for_idle_sync_and_clear_does_not() {
    const ALIGN: u64 = 65536;
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let mut native = gal::Native::new(device, queue);
    let (memory, cpu) = common::process(7 * ALIGN / PAGE_SIZE);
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
            7 * ALIGN,
            MappingKind::PITCH,
        )
        .unwrap();
    let record: serde_json::Value = serde_json::from_str(
        include_str!("../../../../tests/fixtures/shader-graphics-spirv.jsonl")
            .lines()
            .next()
            .unwrap(),
    )
    .unwrap();
    for (key, offset) in [("vertex_words", 0), ("fragment_words", 4096)] {
        let bytes: Vec<_> = record["input"][key]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|word| {
                u64::from_str_radix(word.as_str().unwrap(), 16)
                    .unwrap()
                    .to_le_bytes()
            })
            .collect();
        memory.write(cpu + offset, &bytes).unwrap();
    }
    let vertices: Vec<_> = [-1f32, -1., 0., 1., 3., -1., 0., 1., -1., 3., 0., 1.]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    memory.write(cpu + ALIGN, &vertices).unwrap();
    // Transform feedback of the first draw is the GPU write under test.
    memory.write(cpu + 5 * ALIGN, &[0xee; 48]).unwrap();
    let mut words = Vec::new();
    for (offset, value) in crate::test_support::target_clips(4, 2).into_iter().chain([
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
        (0x1f00, 0),
        (0x1f04, (2 * ALIGN + 47) as u32),
        (0x1160, 1 << 21 | 7 << 27),
        (0xd74, 0),
        (0xd78, 3),
        (0x744, 1),
        (0x380, 1),
        (0x384, 0),
        (0x388, (6 * ALIGN) as u32),
        (0x38c, 48),
        (0x700, 0),
        (0x704, 4),
        (0x708, 16),
        (0x2800, u32::from_le_bytes([28, 29, 30, 31])),
        (0x1618, 4),
        (0x1614, 0),
        // Transform feedback off, so the second draw does not rewrite the buffer.
        (0x744, 0),
        // FIFO idle barrier, then a red-only clear of the bound target.
        (0x110, 0),
        (0x19d0, 1 << 2),
    ]) {
        method(&mut words, offset, value);
    }
    runtime.enqueue_host_commands(id, &words).unwrap();
    let mut executor = router::Gpu::new(
        NativeEngineExecutor::new_with_settings(
            queue,
            native.take_producer(),
            native.compiler.clone(),
            Default::default(),
        )
        .unwrap(),
    );
    let deadline = Instant::now() + Duration::from_secs(30);
    // Each drain queues a FIFO semaphore release at GPU 7 * ALIGN and waits
    // for its payload: the back applies records in order, and a release,
    // unlike a syncpoint increment, publishes no host sync.
    let mut fences = 0;
    let mut drain = |executor: &mut router::Gpu| {
        fences += 1;
        let mut words = Vec::new();
        let fence = 7 * ALIGN;
        for (offset, value) in [
            (0x10, (fence >> 32) as u32),
            (0x14, fence as u32),
            (0x18, fences),
            (0x1c, 2 | 1 << 24),
        ] {
            method(&mut words, offset, value);
        }
        runtime.enqueue_host_commands(id, &words).unwrap();
        loop {
            executor.dispatch_calls().unwrap();
            let mut payload = [0; 4];
            memory.read(cpu + 6 * ALIGN, &mut payload).unwrap();
            if u32::from_le_bytes(payload) == fences {
                break;
            }
            assert!(Instant::now() < deadline, "the fence was not released");
            std::thread::yield_now();
        }
    };
    let read_feedback = |executor: &mut router::Gpu| {
        std::thread::scope(|scope| {
            let reader = scope.spawn(|| {
                let mut bytes = vec![0; 48];
                owner.cpu_view().read(cpu + 5 * ALIGN, &mut bytes).unwrap();
                bytes
            });
            while !reader.is_finished() {
                executor.dispatch_calls().unwrap();
                assert!(Instant::now() < deadline, "tracked read stayed pending");
                std::thread::yield_now();
            }
            reader.join().unwrap()
        })
    };
    drain(&mut executor);
    assert_eq!(
        read_feedback(&mut executor),
        [0xee; 48],
        "the clear created the WaitForIdle host sync"
    );
    let mut words = Vec::new();
    for (offset, value) in [(0x1618, 4), (0x1614, 0)] {
        method(&mut words, offset, value);
    }
    runtime.enqueue_host_commands(id, &words).unwrap();
    drain(&mut executor);
    assert_eq!(
        read_feedback(&mut executor),
        vertices,
        "the draw did not create the WaitForIdle host sync"
    );
    runtime.close_channel(id).unwrap();
    executor.dispatch_calls().unwrap();
    executor.retire().unwrap();
    drop((context, runtime, native, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}
/// One dispatch pass executes every clear of a command buffer in FIFO order.
/// The tracked guest read observes the last clear after native completion.
#[test]
#[ignore = "requires native Vulkan and Khronos validation"]
fn dispatch_executes_every_clear_in_command_order() {
    const ALIGN: u64 = 65536;
    const CLEARS: u32 = 8;
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let mut native = gal::Native::new(device, queue);
    let (memory, cpu) = common::process(2 * ALIGN / PAGE_SIZE);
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
            2 * ALIGN,
            MappingKind::PITCH,
        )
        .unwrap();
    // A 4x2 RGBA8 render target at GPU 2 * ALIGN, cleared with a red level
    // that identifies each clear.
    let clear = |words: &mut Vec<u32>, red: u32| {
        for (offset, value) in [
            (0xd80, (red as f32 / 255.0).to_bits()),
            (0xd84, 0),
            (0xd88, 0),
            (0xd8c, 1f32.to_bits()),
            (0x19d0, 15 << 2),
        ] {
            method(words, offset, value);
        }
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
    ]) {
        method(&mut words, offset, value);
    }
    clear(&mut words, 0);
    runtime.enqueue_host_commands(id, &words).unwrap();
    let mut executor = router::Gpu::new(
        NativeEngineExecutor::new_with_settings(
            queue,
            native.take_producer(),
            native.compiler.clone(),
            Default::default(),
        )
        .unwrap(),
    );
    let deadline = Instant::now() + Duration::from_secs(30);
    // The first clear creates the target; later clears reuse it.
    loop {
        executor.dispatch_calls().unwrap();
        if !executor
            .runtime()
            .wait_for_commands(std::time::Duration::ZERO)
        {
            break;
        }
        assert!(Instant::now() < deadline, "dispatch did not reach idle");
        std::thread::yield_now();
    }
    let mut words = Vec::new();
    for index in 1..=CLEARS {
        clear(&mut words, index * 16);
    }
    runtime.enqueue_host_commands(id, &words).unwrap();
    // Command dispatch drains the queue before returning.
    executor.dispatch_calls().unwrap();
    assert!(!runtime.wait_for_commands(Duration::ZERO));
    signal_channel(&runtime, id, &mut executor, deadline);
    let pixels = std::thread::scope(|scope| {
        let reader = scope.spawn(|| {
            let mut pixels = [0; 32];
            owner.cpu_view().read(cpu + ALIGN, &mut pixels).unwrap();
            pixels
        });
        while !reader.is_finished() {
            executor.dispatch_calls().unwrap();
            assert!(Instant::now() < deadline, "tracked read stayed pending");
            std::thread::yield_now();
        }
        reader.join().unwrap()
    });
    assert!(
        pixels
            .chunks_exact(4)
            .all(|pixel| pixel == [(CLEARS * 16) as u8, 0, 0, 255]),
        "{pixels:?}"
    );
    runtime.close_channel(id).unwrap();
    executor.dispatch_calls().unwrap();
    executor.retire().unwrap();
    drop((context, runtime, native, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}
/// The constant-red program and a 4x2 RGBA8 pitch target at GPU 3 * ALIGN
/// (CPU + 2 * ALIGN), with the failing vertex shader selected. Code is at GPU
/// ALIGN: the working vertex shader at 0, the fragment shader at 4096, the
/// same vertex shader starting with KIL at 8192 and the working vertex shader
/// again at `SPLIT_VERTEX`. KIL outside the fragment stage is a program the
/// host cannot build.
struct FailedProgram {
    instance: Arc<Instance>,
    log: jinnxd_vulkan::ValidationLog,
    native: gal::Native,
    memory: common::ProcessMemory,
    cpu: u64,
    owner: jinnxd_kernel::RetainedProcessMemory,
    runtime: GpuRuntime,
    id: ChannelId,
    context: ChannelContext,
    executor: router::Gpu,
    deadline: Instant,
}
const FAILED_ALIGN: u64 = 65536;
const DRAW: [(u32, u32); 2] = [(0x1618, 4), (0x1614, 0)];
/// The program header ends at a page boundary, so the first capture of this
/// vertex shader holds only the header. Snapshot workers request its code
/// span; issuing demand translation queries the current code directly.
const SPLIT_VERTEX: u32 = 4 * 4096 - 80;
const RED: [u8; 32] = [
    255, 0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255,
    255, 0, 0, 255, 255, 0, 0, 255,
];
impl FailedProgram {
    fn new() -> Self {
        Self::with_device(Device::headless)
    }
    fn with_device(
        device: impl FnOnce(
            &Arc<Instance>,
        ) -> jinnxd_vulkan::Result<(Arc<Device>, jinnxd_vulkan::Queue)>,
    ) -> Self {
        const ALIGN: u64 = FAILED_ALIGN;
        let instance = Instance::new(&[], true).unwrap();
        let log = instance.validation_log();
        let (device, queue) = device(&instance).unwrap();
        let mut native = gal::Native::new(device, queue);
        let (memory, cpu) = common::process(6 * ALIGN / PAGE_SIZE);
        let owner = memory.retained_owner();
        let (runtime, queue) = GpuRuntime::new_with_counter_ordering(
            crate::synchronization::tests::ordering(Duration::from_secs(3600)),
        );
        let id = runtime
            .open_channel(owner.clone(), crate::EntryFetch::Submission)
            .unwrap();
        let context = runtime.channel_context(id).unwrap();
        runtime
            .map_address_space(
                &context.address_space,
                ALIGN,
                cpu,
                6 * ALIGN,
                MappingKind::PITCH,
            )
            .unwrap();
        let [vertex, fragment] = red_program_code();
        memory.write(cpu, &vertex).unwrap();
        memory
            .write(cpu + u64::from(SPLIT_VERTEX), &vertex)
            .unwrap();
        memory.write(cpu + 4096, &fragment).unwrap();
        let mut failing: Vec<u64> = vertex
            .chunks_exact(8)
            .map(|word| u64::from_le_bytes(word.try_into().unwrap()))
            .collect();
        failing[11] = 0xe330_0000_0007_000f;
        let failing: Vec<u8> = failing.iter().flat_map(|word| word.to_le_bytes()).collect();
        memory.write(cpu + 8192, &failing).unwrap();
        let vertices: Vec<_> = [-1f32, -1., 0., 1., 3., -1., 0., 1., -1., 3., 0., 1.]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        memory.write(cpu + ALIGN, &vertices).unwrap();
        let executor = router::Gpu::new(
            NativeEngineExecutor::new_with_settings(
                queue,
                native.take_producer(),
                native.compiler.clone(),
                Default::default(),
            )
            .unwrap(),
        );
        let mut fixture = Self {
            instance,
            log,
            native,
            memory,
            cpu,
            owner,
            runtime,
            id,
            context,
            executor,
            deadline: Instant::now() + Duration::from_secs(30),
        };
        fixture.enqueue(&crate::test_support::target_clips(4, 2));
        fixture.enqueue(&[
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
            (0x2044, 8192),
            (0x2140, 1),
            (0x2144, 4096),
            (0x1c00, 16 | 1 << 12),
            (0x1c04, 0),
            (0x1c08, (2 * ALIGN) as u32),
            (0x1f00, 0),
            (0x1f04, (2 * ALIGN + 47) as u32),
            (0x1160, 1 << 21 | 7 << 27),
            (0xd74, 0),
            (0xd78, 3),
        ]);
        fixture
    }
    fn enqueue(&mut self, methods: &[(u32, u32)]) {
        let mut commands = Vec::new();
        for &(offset, value) in methods {
            method(&mut commands, offset, value);
        }
        self.runtime
            .enqueue_host_commands(self.id, &commands)
            .unwrap();
    }
    /// Define the target contents and complete initialization before an unsignaled read.
    fn clear_target(&mut self) -> u32 {
        self.enqueue(&crate::test_support::target_clips(4, 2));
        self.enqueue(&[
            (0xd80, 0),
            (0xd84, 0),
            (0xd88, 0),
            (0xd8c, 0),
            (0x19d0, 15 << 2),
        ]);
        self.signal()
    }
    /// Run the FIFO to idle. A failed program must not end GPU processing.
    fn drain(&mut self) {
        router::dispatch_to_idle(&mut self.executor, self.deadline);
    }
    /// Drains and waits until the back has applied the drained commands.
    fn settle(&mut self) {
        self.executor.settle(self.id, self.deadline);
    }
    /// The 4x2 RGBA8 pitch target, 16 bytes per row, as the guest reads it.
    fn pixels(&mut self) -> [u8; 32] {
        self.guest_bytes(2 * FAILED_ALIGN)
    }
    fn guest_bytes<const N: usize>(&mut self, offset: u64) -> [u8; N] {
        let (owner, cpu, deadline) = (self.owner.clone(), self.cpu, self.deadline);
        let executor = &mut self.executor;
        std::thread::scope(|scope| {
            let reader = scope.spawn(|| {
                let mut pixels = [0; N];
                owner.cpu_view().read(cpu + offset, &mut pixels).unwrap();
                pixels
            });
            while !reader.is_finished() {
                executor.dispatch_calls().unwrap();
                assert!(Instant::now() < deadline, "tracked read stayed pending");
                std::thread::yield_now();
            }
            reader.join().unwrap()
        })
    }
    fn signal(&mut self) -> u32 {
        signal_channel(&self.runtime, self.id, &mut self.executor, self.deadline)
    }
    fn finish(mut self) {
        self.runtime.close_channel(self.id).unwrap();
        self.executor.dispatch_calls().unwrap();
        self.executor.retire().unwrap();
        drop((self.context, self.runtime, self.native, self.memory));
        drop(self.instance);
        assert!(self.log.messages().is_empty(), "{:?}", self.log.messages());
    }
}
/// The constant-red program's vertex and fragment code.
fn red_program_code() -> [Vec<u8>; 2] {
    let record: serde_json::Value = serde_json::from_str(
        include_str!("../../../../tests/fixtures/shader-graphics-spirv.jsonl")
            .lines()
            .next()
            .unwrap(),
    )
    .unwrap();
    ["vertex_words", "fragment_words"].map(|key| {
        record["input"][key]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|word| {
                u64::from_str_radix(word.as_str().unwrap(), 16)
                    .unwrap()
                    .to_le_bytes()
            })
            .collect()
    })
}
/// Warm the guest draw and its tracked publication before another FIFO interval.
fn warmed_graphics() -> FailedProgram {
    let mut fixture = FailedProgram::new();
    fixture.enqueue(&[(0x2044, 0), DRAW[0], DRAW[1]]);
    fixture.drain();
    fixture.signal();
    assert_eq!(fixture.pixels(), RED);
    fixture
}

fn fifo_stop_preserves_draws(acquire: bool) {
    let mut fixture = warmed_graphics();
    let point = fixture.runtime.channel_syncpoint(fixture.id).unwrap();
    let threshold = fixture.runtime.syncpoints().value(point).unwrap() + 1;
    fixture.enqueue(&[DRAW[0], DRAW[1], DRAW[0], DRAW[1], DRAW[0], DRAW[1]]);
    if acquire {
        fixture
            .runtime
            .enqueue_host_commands(fixture.id, &[0x2001001c, threshold, 0x2001001d, point << 8])
            .unwrap();
        // The real acquire blocks the GPU thread until this increment,
        // before its one-second limit.
        let syncpoints = fixture.runtime.syncpoints().clone();
        let release = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(50));
            syncpoints.increment(point).unwrap();
        });
        router::dispatch_to_idle(&mut fixture.executor, fixture.deadline);
        release.join().unwrap();
    } else {
        router::dispatch_to_idle(&mut fixture.executor, fixture.deadline);
        // The strict FIFO increment publishes the draw work through its host sync.
        fixture
            .runtime
            .enqueue_host_commands(fixture.id, &[0x2001001d, (point << 8) | 1])
            .unwrap();
        router::dispatch_to_idle(&mut fixture.executor, fixture.deadline);
    }
    fixture
        .executor
        .dispatch_until(point, threshold, fixture.deadline);
    assert_eq!(
        fixture.runtime.syncpoints().value(point).unwrap(),
        threshold
    );
    assert_eq!(fixture.pixels(), RED);
    fixture.finish();
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn fifo_idle_draws_survive_a_strict_host_sync() {
    fifo_stop_preserves_draws(false);
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn fifo_acquire_blocks_and_preserves_draws_after_release() {
    fifo_stop_preserves_draws(true);
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn untextured_reselection_ignores_unused_texture_pool() {
    let mut fixture = warmed_graphics();
    // A mapped texture pool with an invalid maximum ID that no stage uses.
    // Moving the shader base away and back selects the program by address.
    fixture.enqueue(&[
        (0x1574, 0),
        (0x1578, (5 * FAILED_ALIGN) as u32),
        (0x157c, u32::MAX),
        (0x160c, (2 * FAILED_ALIGN) as u32),
        (0x160c, FAILED_ALIGN as u32),
        DRAW[0],
        DRAW[1],
    ]);
    fixture.signal();
    assert_eq!(fixture.pixels(), RED);
    fixture.finish();
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn cpu_reads_observe_draw_after_fifo_idle_and_sync() {
    let mut fixture = warmed_graphics();
    // The clear makes the draw distinguishable from the warmup bytes.
    fixture.enqueue(&[
        (0xd80, 0),
        (0xd84, 0),
        (0xd88, 0),
        (0xd8c, 0),
        (0x19d0, 15 << 2),
        DRAW[0],
        DRAW[1],
    ]);
    router::dispatch_to_idle(&mut fixture.executor, fixture.deadline);
    fixture.signal();
    assert_eq!(fixture.pixels(), RED);
    fixture.finish();
}

/// Prepared programs stay out of the startup load. A matching draw creates
/// the program and adds it to the regular cache for loading on the next launch.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn a_draw_creates_the_prepared_program_it_matches() {
    prepared_draw(0);
}
/// Program lookup reads guest memory beyond the initial vertex shader header
/// capture to find the prepared program.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn page_ending_draw_header_prepares_program() {
    prepared_draw(SPLIT_VERTEX);
}
fn prepared_draw(vertex_address: u32) {
    use crate::shader_prewarm::scanner::StaticStage;
    use crate::shader_prewarm::{StaticProgram, StaticProgramFile};
    use crate::shader_session::*;
    let mut fixture = FailedProgram::new();
    let directory = std::env::temp_dir().join(format!(
        "jdx-prepared-draw-{}-{vertex_address}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&directory);
    std::fs::create_dir_all(&directory).unwrap();
    let static_programs = directory.join("static-programs.bin");
    let [vertex, fragment] = red_program_code();
    StaticProgramFile::write(
        &static_programs,
        &[StaticProgram::Graphics {
            isa: jinnxd_shader::ShaderIsa::Maxwell,
            vertex_a: None,
            stages: vec![
                StaticStage {
                    stage: jinnxd_shader::Stage::Vertex,
                    code: vertex.into(),
                    cb1: Arc::from([]),
                },
                StaticStage {
                    stage: jinnxd_shader::Stage::Fragment,
                    code: fragment.into(),
                    cb1: Arc::from([]),
                },
            ],
            tessellation: None,
            mesh: None,
            primitive_header: None,
        }],
    )
    .unwrap();
    let options = |prewarm| ShaderSessionOptions {
        namespace: Some(ShaderCacheNamespace::program(1)),
        cache_directory: Some(directory.clone()),
        static_programs: Some(static_programs.clone()),
        prewarm,
        ..Default::default()
    };
    let mut prepare = ProcessShaderSession::new(
        fixture.executor.shared_compiler(),
        options(PrewarmMode::Prepare),
    )
    .unwrap();
    prepare.initialize(|| false);
    let progress = prepare.status().poll();
    assert_eq!(
        progress.static_programs.prepared_programs, 1,
        "{:?}",
        progress.last_error
    );
    prepare.shutdown().unwrap();
    drop(prepare);
    let play = ProcessShaderSession::new(
        fixture.executor.shared_compiler(),
        options(PrewarmMode::Stored),
    )
    .unwrap();
    let cache = play.cache_handle().unwrap();
    fixture
        .executor
        .executor()
        .register_shader_session(fixture.owner.clone(), play)
        .unwrap();
    fixture
        .executor
        .start_with(|back| back.initialize_shader_cache(|| false));
    assert_eq!(cache.cached_programs_while(Some, || true).count(), 0);
    // Initialization indexed the prepared program, so the first draw uses it.
    // The draw's state is the one the program was prepared with: depth mode
    // -1..1, point size 1 and float attributes 0-15.
    let attribute = 1 << 21 | 7 << 27;
    let mut state = vec![(0xa14, 0.5f32.to_bits()), (0x1518, 1f32.to_bits())];
    state.extend((1..16).map(|index| (0x1160 + 4 * index, attribute)));
    fixture.enqueue(&state);
    fixture.enqueue(&[(0x2044, vertex_address), DRAW[0], DRAW[1]]);
    fixture.drain();
    fixture.signal();
    assert_eq!(fixture.pixels(), RED);
    let saved = |executor: &mut router::Gpu| {
        executor.dispatch_calls().unwrap();
        cache.flush().unwrap();
        cache
            .cached_programs_while(Some, || true)
            .collect::<Vec<_>>()
    };
    let mut programs = saved(&mut fixture.executor);
    while programs.is_empty() {
        assert!(
            Instant::now() < fixture.deadline,
            "the program was not saved"
        );
        std::thread::yield_now();
        programs = saved(&mut fixture.executor);
    }
    let [program] = programs.as_slice() else {
        panic!("{} programs saved", programs.len());
    };
    assert!(
        program
            .source()
            .captured_input()
            .unwrap()
            .stages()
            .iter()
            .all(|stage| stage.resources().is_static_prewarm()),
        "the draw translated the program instead of creating the prepared one"
    );
    // The next launch's startup load keeps it in the program table.
    let compiler = Arc::new(
        jinnxd_vulkan::compute::ComputeCompiler::new(
            fixture
                .executor
                .shared_compiler()
                .native_device()
                .unwrap()
                .clone(),
            jinnxd_vulkan::compute::CompileLimits::default(),
        )
        .unwrap(),
    );
    let mut next =
        ProcessShaderSession::new(compiler.clone(), options(PrewarmMode::Stored)).unwrap();
    next.initialize(|| false);
    // It is a regular record: the load reads its stored translation.
    let stats = next.cache_handle().unwrap().stats();
    assert_eq!((stats.translation_hits, stats.misses), (1, 0));
    let program = next
        .cache_handle()
        .unwrap()
        .cached_programs_while(Some, || true)
        .next()
        .unwrap();
    assert!(matches!(
        compiler
            .lookup(
                program.source().clone(),
                jinnxd_vulkan::compute::Priority::Demand
            )
            .unwrap(),
        jinnxd_vulkan::compute::ProgramLookup::Ready(_)
    ));
    next.shutdown().unwrap();
    drop(next);
    Arc::try_unwrap(compiler).ok().unwrap().shutdown();
    fixture.finish();
    std::fs::remove_dir_all(directory).unwrap();
}

/// A failed program skips its draws without ending GPU processing, later
/// work runs in FIFO order, and repeated draws do not translate it again.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn failed_graphics_skips_draws_and_later_draws_run() {
    failed_graphics_then_valid(8192, 0);
}

/// Emulated feedback buffers are bound when a draw commits, including when
/// its program failed. The next linked draw writes the buffer selected by
/// the failed draw.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn failed_draw_retains_selected_feedback_buffers() {
    let mut fixture = FailedProgram::with_device(
        jinnxd_vulkan::fault::device_without_feedback_and_primitive_queries,
    );
    assert!(
        !fixture
            .native
            .renderer
            .device()
            .capabilities()
            .transform_feedback
    );
    // Two 48-byte feedback buffers at GPU 5 * ALIGN and 5 * ALIGN + 4 KiB;
    // the varyings are the position's four components.
    let first = 5 * FAILED_ALIGN;
    let second = first + 4096;
    fixture.enqueue(&[
        (0x744, 1),
        (0x380, 1),
        (0x384, 0),
        (0x388, first as u32),
        (0x38c, 48),
        (0x700, 0),
        (0x704, 4),
        (0x708, 16),
        (0x2800, u32::from_le_bytes([28, 29, 30, 31])),
        (0x2044, 0),
        DRAW[0],
        DRAW[1],
        (0x388, second as u32),
        (0x2044, 8192),
        DRAW[0],
        DRAW[1],
        (0x2044, 0),
        DRAW[0],
        DRAW[1],
    ]);
    fixture.signal();
    let vertices: Vec<u8> = [-1f32, -1., 0., 1., 3., -1., 0., 1., -1., 3., 0., 1.]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let written: [u8; 48] = fixture.guest_bytes(4 * FAILED_ALIGN);
    assert_eq!(written.as_slice(), vertices.as_slice());
    let written: [u8; 48] = fixture.guest_bytes(4 * FAILED_ALIGN + 4096);
    assert_eq!(written.as_slice(), vertices.as_slice());
    fixture.finish();
}

/// A draw with unchanged transform feedback buffers records its capture as a
/// GPU write, natively and emulated: after the CPU overwrites the first
/// capture, its read returns the second, which a write pointer load starts
/// at the buffer's start again.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn unchanged_feedback_buffers_record_each_capture() {
    capture_after_cpu_overwrite(Device::headless);
    capture_after_cpu_overwrite(
        jinnxd_vulkan::fault::device_without_feedback_and_primitive_queries,
    );
}

fn capture_after_cpu_overwrite(
    device: impl FnOnce(&Arc<Instance>) -> jinnxd_vulkan::Result<(Arc<Device>, jinnxd_vulkan::Queue)>,
) {
    let mut fixture = FailedProgram::with_device(device);
    // One 48-byte feedback buffer at GPU 5 * ALIGN; the varyings are the
    // position's four components.
    let buffer = 5 * FAILED_ALIGN;
    fixture.enqueue(&[
        (0x744, 1),
        (0x380, 1),
        (0x384, 0),
        (0x388, buffer as u32),
        (0x38c, 48),
        (0x700, 0),
        (0x704, 4),
        (0x708, 16),
        (0x2800, u32::from_le_bytes([28, 29, 30, 31])),
        (0x2044, 0),
        DRAW[0],
        DRAW[1],
    ]);
    fixture.signal();
    let vertices: Vec<u8> = [-1f32, -1., 0., 1., 3., -1., 0., 1., -1., 3., 0., 1.]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let written: [u8; 48] = fixture.guest_bytes(buffer - FAILED_ALIGN);
    assert_eq!(written.as_slice(), vertices.as_slice());
    fixture
        .memory
        .write(fixture.cpu + buffer - FAILED_ALIGN, &[0xaa; 48])
        .unwrap();
    fixture.enqueue(&[(0x390, 0), DRAW[0], DRAW[1]]);
    fixture.signal();
    let written: [u8; 48] = fixture.guest_bytes(buffer - FAILED_ALIGN);
    assert_eq!(written.as_slice(), vertices.as_slice());
    fixture.finish();
}

/// The GPU address of stream-out buffer `index` in the stream-out tests, and
/// of their byte count reports.
const STREAM_OUT: u64 = 5 * FAILED_ALIGN;
const STREAM_OUT_REPORTS: u64 = STREAM_OUT + 0x400;
/// Each stream-out buffer's size; untouched bytes keep `UNTOUCHED`.
const STREAM_OUT_BYTES: usize = 256;
const UNTOUCHED: u8 = 0xa5;

/// Enables stream output into buffer `index` (`STREAM_OUT_BYTES`, at
/// `STREAM_OUT + 512 * index`), capturing the four position components. No
/// write pointer is loaded.
fn stream_out(index: u32) -> Vec<(u32, u32)> {
    let mut methods = vec![(0x744, 1), (0x2044, 0)];
    methods.extend(capture_into(index, true));
    methods.extend([
        (0x384 + 32 * index, 0),
        (
            0x388 + 32 * index,
            (STREAM_OUT + 512 * u64::from(index)) as u32,
        ),
        (0x38c + 32 * index, STREAM_OUT_BYTES as u32),
    ]);
    methods
}
/// Enables buffer `index` with the position as its capture, or disables it
/// with an empty capture. One host output feeds one buffer, so two buffers
/// take turns capturing the position.
fn capture_into(index: u32, enabled: bool) -> [(u32, u32); 5] {
    let enabled = u32::from(enabled);
    [
        (0x380 + 32 * index, enabled),
        (0x700 + 16 * index, 0),
        (0x704 + 16 * index, 4 * enabled),
        (0x708 + 16 * index, 16),
        (0x2800 + 128 * index, 0x1f1e_1d1c),
    ]
}
/// A draw of `DRAW`'s three vertices captures their positions: 48 bytes.
fn captured_vertices() -> Vec<u8> {
    [[-1f32, -1., 0., 1.], [3., -1., 0., 1.], [-1., 3., 0., 1.]]
        .into_iter()
        .flatten()
        .flat_map(f32::to_le_bytes)
        .collect()
}
/// A device constructor of the stream-out tests.
type DeviceFactory =
    fn(&Arc<Instance>) -> jinnxd_vulkan::Result<(Arc<Device>, jinnxd_vulkan::Queue)>;
/// A fixture whose stream-out buffers and reports hold `UNTOUCHED`.
fn stream_out_fixture(device: DeviceFactory) -> FailedProgram {
    let fixture = FailedProgram::with_device(device);
    fixture
        .memory
        .write(fixture.cpu + STREAM_OUT - FAILED_ALIGN, &[UNTOUCHED; 0x500])
        .unwrap();
    fixture
}
/// Stream-out buffer `index`'s bytes.
fn stream_out_bytes(fixture: &mut FailedProgram, index: u64) -> [u8; STREAM_OUT_BYTES] {
    fixture.guest_bytes(STREAM_OUT + 512 * index - FAILED_ALIGN)
}
/// A buffer holding a capture at each byte offset of `at`, untouched
/// elsewhere.
fn captures_at(at: &[usize]) -> [u8; STREAM_OUT_BYTES] {
    let mut bytes = [UNTOUCHED; STREAM_OUT_BYTES];
    for &offset in at {
        bytes[offset..offset + 48].copy_from_slice(&captured_vertices());
    }
    bytes
}

/// As on the console, a write pointer
/// load sets its own buffer's position to the loaded byte offset, and the
/// other buffers keep appending.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn write_pointer_loads_set_their_own_buffer_position() {
    let mut fixture = stream_out_fixture(Device::headless);
    let mut methods = stream_out(0);
    methods.extend(stream_out(1));
    methods.extend(capture_into(1, false));
    methods.extend([(0x390, 32), (0x3b0, 128), DRAW[0], DRAW[1]]);
    let buffer_1 = capture_into(0, false)
        .into_iter()
        .chain(capture_into(1, true));
    let buffer_0 = capture_into(1, false)
        .into_iter()
        .chain(capture_into(0, true));
    methods.extend(buffer_1.clone().chain(DRAW));
    // Buffer 1's load leaves buffer 0 appending.
    methods.extend(buffer_0.chain([(0x3b0, 0)]).chain(DRAW));
    methods.extend(buffer_1.chain(DRAW));
    fixture.enqueue(&methods);
    fixture.signal();
    assert_eq!(stream_out_bytes(&mut fixture, 0), captures_at(&[32, 80]));
    assert_eq!(stream_out_bytes(&mut fixture, 1), captures_at(&[0, 128]));
    fixture.finish();
}

/// As on the console, a draw while the
/// buffer's enable or stream output is off writes nothing and leaves the
/// position, natively and with feedback emulated in vertex stages or run as
/// compute.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn disabled_stream_output_writes_nothing_and_keeps_the_position() {
    let disabled = |device: DeviceFactory| {
        let mut fixture = stream_out_fixture(device);
        let mut methods = stream_out(0);
        methods.extend([(0x390, 0), DRAW[0], DRAW[1]]);
        fixture.enqueue(&methods);
        fixture.signal();
        let after_first = stream_out_bytes(&mut fixture, 0);
        fixture.enqueue(&[(0x380, 0), DRAW[0], DRAW[1], (0x380, 1)]);
        fixture.enqueue(&[(0x744, 0), DRAW[0], DRAW[1], (0x744, 1)]);
        fixture.signal();
        assert_eq!(stream_out_bytes(&mut fixture, 0), after_first);
        fixture.enqueue(&DRAW);
        fixture.signal();
        let last = stream_out_bytes(&mut fixture, 0);
        fixture.finish();
        (after_first, last)
    };
    let (first, last) = disabled(Device::headless);
    assert_eq!(first, captures_at(&[0]));
    assert_eq!(last, captures_at(&[0, 48]));
    // Emulated captures place each draw from the buffer start, so only the
    // dropped captures are compared.
    let emulated = [
        disabled(jinnxd_vulkan::fault::device_without_feedback_and_primitive_queries),
        disabled(|instance| {
            jinnxd_vulkan::fault::device_for_graphics_transforms(instance, false, true, true)
        }),
    ];
    for (first, _) in emulated {
        assert_eq!(first, captures_at(&[0]));
    }
}

/// One stream output buffer of a capture layout: the buffer, the attribute
/// words it captures in order (28 to 31 are the position's x, y, z and w),
/// and its stride in bytes.
struct LayoutBuffer {
    buffer: u32,
    words: &'static [u8],
    stride: u32,
}
/// Enables stream output with `layout`'s buffers, each `STREAM_OUT_BYTES`
/// at `STREAM_OUT + 512 * buffer` with its write pointer loaded to 0, and
/// disables the other buffers.
fn layout_methods(layout: &[LayoutBuffer]) -> Vec<(u32, u32)> {
    let mut methods = vec![(0x744, 1), (0x2044, 0)];
    for index in 0..4 {
        if !layout.iter().any(|buffer| buffer.buffer == index) {
            methods.extend([(0x380 + 32 * index, 0), (0x704 + 16 * index, 0)]);
        }
    }
    for LayoutBuffer {
        buffer,
        words,
        stride,
    } in layout
    {
        let address = STREAM_OUT + 512 * u64::from(*buffer);
        methods.extend([
            (0x380 + 32 * buffer, 1),
            (0x384 + 32 * buffer, (address >> 32) as u32),
            (0x388 + 32 * buffer, address as u32),
            (0x38c + 32 * buffer, STREAM_OUT_BYTES as u32),
            (0x390 + 32 * buffer, 0),
            (0x700 + 16 * buffer, 0),
            (0x704 + 16 * buffer, words.len() as u32),
            (0x708 + 16 * buffer, *stride),
        ]);
        for (register, chunk) in (0..).zip(words.chunks(4)) {
            let mut word = [0; 4];
            word[..chunk.len()].copy_from_slice(chunk);
            methods.push((
                0x2800 + 128 * buffer + 4 * register,
                u32::from_le_bytes(word),
            ));
        }
    }
    methods
}
/// The bytes `draws` draws of `DRAW` leave in `buffer`: each vertex's
/// record at its stride, holding the captured words, untouched elsewhere.
fn layout_bytes(buffer: &LayoutBuffer, draws: usize) -> [u8; STREAM_OUT_BYTES] {
    let positions = [[-1f32, -1., 0., 1.], [3., -1., 0., 1.], [-1., 3., 0., 1.]];
    let mut bytes = [UNTOUCHED; STREAM_OUT_BYTES];
    for vertex in 0..3 * draws {
        for (index, &word) in buffer.words.iter().enumerate() {
            let at = vertex * buffer.stride as usize + 4 * index;
            let value = positions[vertex % 3][usize::from(word - 28)];
            bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
        }
    }
    bytes
}
/// Captures `draws` draws with `layout` on the device of `device` and
/// checks every buffer of the layout against the console's bytes.
fn assert_layout_captures(device: DeviceFactory, layout: &[LayoutBuffer], draws: usize) {
    let mut fixture = stream_out_fixture(device);
    let mut methods = layout_methods(layout);
    for _ in 0..draws {
        methods.extend(DRAW);
    }
    fixture.enqueue(&methods);
    fixture.signal();
    for buffer in layout {
        assert_eq!(
            stream_out_bytes(&mut fixture, u64::from(buffer.buffer)),
            layout_bytes(buffer, draws),
            "buffer {}",
            buffer.buffer
        );
    }
    fixture.finish();
}
/// Checks `layout` natively over `native_draws` draws, and with feedback
/// emulated in vertex stages and run as compute over one draw (emulated
/// captures place each draw from the buffer start).
fn assert_layout_captures_on_every_path(layout: &[LayoutBuffer], native_draws: usize) {
    assert_layout_captures(Device::headless, layout, native_draws);
    assert_layout_captures(
        jinnxd_vulkan::fault::device_without_feedback_and_primitive_queries,
        layout,
        1,
    );
    assert_layout_captures(
        |instance| {
            jinnxd_vulkan::fault::device_for_graphics_transforms(instance, false, true, true)
        },
        layout,
        1,
    );
}

/// As on the console, a capture of part of a vector packs the captured
/// components at the layout's stride: x, y and z of the position at 12
/// bytes, two draws.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn part_of_a_vector_packs_at_the_layout_stride() {
    let layout = [LayoutBuffer {
        buffer: 0,
        words: &[28, 29, 30],
        stride: 12,
    }];
    assert_layout_captures_on_every_path(&layout, 2);
}

/// As on the console, one vector splits across buffers: x and y into
/// buffer 0, z and w into buffer 1, each at 8 bytes.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn one_vector_splits_across_buffers() {
    let layout = [
        LayoutBuffer {
            buffer: 0,
            words: &[28, 29],
            stride: 8,
        },
        LayoutBuffer {
            buffer: 1,
            words: &[30, 31],
            stride: 8,
        },
    ];
    assert_layout_captures_on_every_path(&layout, 1);
}

/// As on the console, one component feeds several buffers: the whole
/// position into buffers 0 and 1, y again after it in buffer 1, and y into
/// buffer 2.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn one_component_feeds_several_buffers() {
    let layout = [
        LayoutBuffer {
            buffer: 0,
            words: &[28, 29, 30, 31],
            stride: 16,
        },
        LayoutBuffer {
            buffer: 1,
            words: &[28, 29, 30, 31, 29],
            stride: 20,
        },
        LayoutBuffer {
            buffer: 2,
            words: &[29],
            stride: 4,
        },
    ];
    assert_layout_captures_on_every_path(&layout, 1);
}

/// Components captured out of order land in the layout's order: w, y, x.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn components_out_of_order_land_in_layout_order() {
    let layout = [LayoutBuffer {
        buffer: 0,
        words: &[31, 29, 28],
        stride: 16,
    }];
    assert_layout_captures_on_every_path(&layout, 1);
}

/// A four-word byte count report into report slot `slot`.
fn byte_count_report(slot: u64) -> [(u32, u32); 4] {
    byte_count_report_of(slot, 0x0d00_5002)
}
/// A byte count report with `SET_REPORT_SEMAPHORE_D` value `operation`
/// into report slot `slot`.
fn byte_count_report_of(slot: u64, operation: u32) -> [(u32, u32); 4] {
    let address = STREAM_OUT_REPORTS + 16 * slot;
    [
        (0x1b00, (address >> 32) as u32),
        (0x1b04, address as u32),
        (0x1b08, 0),
        (0x1b0c, operation),
    ]
}
/// The first two words of the byte count reports of `methods`, which fill
/// `slots` report slots.
fn byte_count_words(methods: &[(u32, u32)], slots: usize) -> Vec<[u32; 2]> {
    let mut fixture = stream_out_fixture(Device::headless);
    fixture.enqueue(&[stream_out(0), methods.to_vec()].concat());
    fixture.signal();
    let reports: [u8; 64] = fixture.guest_bytes(STREAM_OUT_REPORTS - FAILED_ALIGN);
    fixture.finish();
    reports
        .chunks_exact(16)
        .take(slots)
        .map(|report| {
            let word =
                |index: usize| u32::from_le_bytes(report[4 * index..][..4].try_into().unwrap());
            [word(0), word(1)]
        })
        .collect()
}

/// As on the console, a four-word byte count
/// report holds zero, then the byte position, then the timestamp; right
/// after a write pointer load it reads the loaded position.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn byte_count_reports_read_loaded_and_captured_positions() {
    let methods = [
        &[(0x390, 64)][..],
        &byte_count_report(0),
        &DRAW,
        &byte_count_report(1),
        &[(0x390, 16)],
        &byte_count_report(2),
    ]
    .concat();
    assert_eq!(byte_count_words(&methods, 3), [[0, 64], [0, 112], [0, 16]]);
}

/// As on the console, a one-word byte count
/// report writes the position into its one word, after a capture and right
/// after a load, and leaves the next word.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn one_word_byte_count_reports_hold_the_position() {
    let one_word = |slot| byte_count_report_of(slot, 0x0d00_5002 | 1 << 28);
    let methods = [&DRAW[..], &one_word(0), &[(0x390, 32)], &one_word(1)].concat();
    let untouched = u32::from_le_bytes([UNTOUCHED; 4]);
    assert_eq!(
        byte_count_words(&methods, 2),
        [[48, untouched], [32, untouched]]
    );
}

/// Loads of one buffer without a capture between them write its position
/// in order, under synchronization validation: with a report between them
/// (two fills, the second after the first) and back to back (the last
/// value wins).
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn consecutive_loads_of_one_buffer_keep_the_last_value() {
    let methods = [
        &[(0x390, 64)][..],
        &byte_count_report(0),
        &[(0x390, 16)],
        &byte_count_report(1),
        &[(0x390, 8), (0x390, 4)],
        &byte_count_report(2),
    ]
    .concat();
    assert_eq!(byte_count_words(&methods, 3), [[0, 64], [0, 16], [0, 4]]);
}

/// Both vertex programs first capture only the same 80-byte header.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn a_failed_graphics_prefix_does_not_skip_a_valid_suffix() {
    failed_graphics_then_valid(0x2ff8, 0x3ff8);
}

fn failed_graphics_then_valid(failed_offset: u64, working_offset: u64) {
    let mut fixture = FailedProgram::new();
    if failed_offset != 8192 {
        let mut failed = vec![0; 1024];
        let mut working = vec![0; 1024];
        fixture
            .memory
            .read(fixture.cpu + 8192, &mut failed)
            .unwrap();
        fixture.memory.read(fixture.cpu, &mut working).unwrap();
        fixture
            .memory
            .write(fixture.cpu + failed_offset, &failed)
            .unwrap();
        fixture
            .memory
            .write(fixture.cpu + working_offset, &working)
            .unwrap();
        fixture.enqueue(&[(0x2044, failed_offset as u32)]);
    }
    let logged = failure_log::events();
    fixture.enqueue(&DRAW);
    fixture.drain();
    // A second draw of the failed program is answered by the failure record.
    fixture.enqueue(&DRAW);
    fixture.drain();
    // The working program draws next, then the FIFO signals the syncpoint.
    fixture.enqueue(&[(0x2044, working_offset as u32), DRAW[0], DRAW[1]]);
    assert_eq!(fixture.signal(), 1);
    let (owner, cpu) = (fixture.owner.clone(), fixture.cpu);
    let deadline = fixture.deadline;
    let pixels = std::thread::scope(|scope| {
        let reader = scope.spawn(|| {
            // The 4x2 RGBA8 pitch target, 16 bytes per row.
            let mut pixels = [0; 32];
            owner
                .cpu_view()
                .read(cpu + 2 * FAILED_ALIGN, &mut pixels)
                .unwrap();
            pixels
        });
        while !reader.is_finished() {
            fixture.executor.dispatch_calls().unwrap();
            assert!(Instant::now() < deadline, "tracked read stayed pending");
            std::thread::yield_now();
        }
        reader.join().unwrap()
    });
    assert!(
        pixels
            .chunks_exact(4)
            .all(|pixel| pixel == [255, 0, 0, 255]),
        "{pixels:?}"
    );
    assert_eq!(failure_log::since(&logged).len(), 1);
    fixture.finish();
}
/// Program keys contain code and the state queried during translation.
/// Changing an unrelated uniform buffer keeps the failed program key, avoiding
/// another translation and log event.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn uniform_changes_do_not_retranslate_failed_program() {
    let mut fixture = FailedProgram::new();
    let logged = failure_log::events();
    // A 256-byte uniform buffer at GPU 5 * ALIGN bound to vertex slot 3.
    fixture.enqueue(&[
        (0x2380, 256),
        (0x2384, 0),
        (0x2388, (5 * FAILED_ALIGN) as u32),
        (0x2410, 1 | 3 << 4),
        DRAW[0],
        DRAW[1],
    ]);
    fixture.drain();
    fixture
        .memory
        .write(
            fixture.cpu + 4 * FAILED_ALIGN + 8,
            &0x1234_5678u32.to_le_bytes(),
        )
        .unwrap();
    fixture.enqueue(&DRAW);
    // The signal follows the skipped draws, after the failure is reported.
    assert_eq!(fixture.signal(), 1);
    assert_eq!(failure_log::since(&logged).len(), 1);
    fixture.finish();
}
/// A skipped draw publishes its depth target write like any draw, which
/// needs the depth/stencil packing helper for a D24S8 target. The skip waits
/// for the helper, as an ordinary draw does, instead of failing the channel.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn failed_draw_waits_for_packed_depth_helper() {
    let mut fixture = FailedProgram::new();
    // A 4x2 D24S8 depth target at GPU 4 * ALIGN.
    fixture.enqueue(&[
        (0xfe0, 0),
        (0xfe4, (4 * FAILED_ALIGN) as u32),
        (0xfe8, 0x14),
        (0xfec, 0),
        (0xff0, 0),
        (0x1228, 4),
        (0x122c, 2),
        (0x1230, 1),
        (0x1538, 1),
        DRAW[0],
        DRAW[1],
    ]);
    assert_eq!(fixture.signal(), 1);
    fixture.finish();
}
/// A failed depth/stencil packing helper skips dispatches and is retained.
/// The D24S8 draw and later draws run; the failure is logged once.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn a_failed_packing_helper_does_not_end_gpu_processing() {
    let logged = failure_log::events();
    let _failing = faults::Armed::times(FaultPoint::TrustedProgram, usize::MAX);
    let mut fixture = FailedProgram::new();
    // A 4x2 D24S8 depth target at GPU 4 * ALIGN.
    let depth = [
        (0xfe0, 0),
        (0xfe4, (4 * FAILED_ALIGN) as u32),
        (0xfe8, 0x14),
        (0xfec, 0),
        (0xff0, 0),
        (0x1228, 4),
        (0x122c, 2),
        (0x1230, 1),
        (0x1538, 1),
    ];
    fixture.enqueue(&depth);
    fixture.enqueue(&[(0x2044, 0), DRAW[0], DRAW[1]]);
    assert_eq!(fixture.signal(), 1);
    // The process builds all helper programs at once; each failure is
    // logged once and no helper is requested again.
    let failures = failure_log::since(&logged);
    assert!(!failures.is_empty());
    fixture.enqueue(&DRAW);
    assert_eq!(fixture.signal(), 2);
    fixture.enqueue(&[(0x1538, 0), DRAW[0], DRAW[1]]);
    assert_eq!(fixture.signal(), 3);
    assert_eq!(fixture.pixels(), RED);
    assert_eq!(failure_log::since(&logged).len(), failures.len());
    fixture.finish();
}
/// A failed clear helper is retained. The masked clear writes nothing,
/// the failure is logged once and the next draw renders.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn failed_masked_clear_allows_later_draws() {
    let logged = failure_log::events();
    let _failing = faults::Armed::times(FaultPoint::TrustedProgram, usize::MAX);
    let mut fixture = FailedProgram::new();
    // Clear blue without the alpha channel to use the masked-clear helper.
    let clear = [
        (0xd80, 0),
        (0xd84, 0),
        (0xd88, 1f32.to_bits()),
        (0xd8c, 1f32.to_bits()),
        (0x19d0, 7 << 2),
    ];
    fixture.enqueue(&crate::test_support::target_clips(4, 2));
    fixture.enqueue(&clear);
    assert_eq!(fixture.signal(), 1);
    assert_eq!(fixture.pixels(), [0; 32]);
    // The process builds all helper programs at once; each failure is
    // logged once and no helper is requested again.
    let failures = failure_log::since(&logged).len();
    assert!(failures > 0);
    fixture.enqueue(&clear);
    fixture.enqueue(&[(0x2044, 0), DRAW[0], DRAW[1]]);
    assert_eq!(fixture.signal(), 2);
    assert_eq!(fixture.pixels(), RED);
    assert_eq!(failure_log::since(&logged).len(), failures);
    fixture.finish();
}
/// A failed texture scaling helper is retained and its draws are skipped.
/// Rescaling the 32x8 target copies nothing, the failure is logged once,
/// and the draw and later work run.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn a_failed_scaling_helper_does_not_end_gpu_processing() {
    let logged = failure_log::events();
    let _failing = faults::Armed::times(FaultPoint::TrustedProgram, usize::MAX);
    let mut fixture = FailedProgram::new();
    fixture
        .executor
        .executor()
        .render_scale(fixture.owner.clone())
        .unwrap()
        .set(2.0)
        .unwrap();
    // A 32x8 RGBA8 target is eligible for scaling.
    fixture.enqueue(&crate::test_support::target_clips(32, 8));
    fixture.enqueue(&[
        (0x808, 128),
        (0x80c, 8),
        (0xa00, 16f32.to_bits()),
        (0xa04, 4f32.to_bits()),
        (0xa0c, 16f32.to_bits()),
        (0xa10, 4f32.to_bits()),
        (0x2044, 0),
        DRAW[0],
        DRAW[1],
    ]);
    assert_eq!(fixture.signal(), 1);
    // The process builds all helper programs at once; each failure is
    // logged once and no helper is requested again.
    let failures = failure_log::since(&logged);
    assert!(!failures.is_empty());
    fixture.enqueue(&DRAW);
    assert_eq!(fixture.signal(), 2);
    assert_eq!(failure_log::since(&logged).len(), failures.len());
    fixture.finish();
}
/// The 2D texture target of a TIC (word 4, bits 23-26).
const TEXTURE_2D: u32 = 1;
/// What the sampled fragment program writes for the red texel: it scales the
/// sampled red channel by 1/32.
const SAMPLED_RED: [u8; 32] = [
    8, 0, 0, 255, 8, 0, 0, 255, 8, 0, 0, 255, 8, 0, 0, 255, 8, 0, 0, 255, 8, 0, 0, 255, 8, 0, 0,
    255, 8, 0, 0, 255,
];
/// Writes the sampled vertex and fragment programs at code offsets 5 and 6
/// pages, a one-entry texture pool at GPU 6 * ALIGN describing a 1x1 RGBA8 red
/// texture of `target` 4096 bytes later, and a one-entry sampler pool 2048
/// bytes after the texture pool. Returns the methods that select them. The
/// fragment program reads its texture handle from word 0 of the texture
/// buffer slot (0x2608), which the caller sets.
fn sampled_program(fixture: &mut FailedProgram, target: u32) -> Vec<(u32, u32)> {
    let record: serde_json::Value = serde_json::from_str(
        include_str!("../../../../tests/fixtures/shader-graphics-sampled-spirv.jsonl")
            .lines()
            .find(|line| line.contains("\"sampled-fragment-implicit\""))
            .unwrap(),
    )
    .unwrap();
    let bytes = |key: &str| -> Vec<u8> {
        record["input"][key]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|word| {
                u64::from_str_radix(word.as_str().unwrap(), 16)
                    .unwrap()
                    .to_le_bytes()
            })
            .collect()
    };
    let cpu = fixture.cpu;
    fixture
        .memory
        .write(cpu + 5 * 4096, &bytes("vertex_words"))
        .unwrap();
    fixture
        .memory
        .write(cpu + 6 * 4096, &bytes("fragment_words"))
        .unwrap();
    let pool = 6 * FAILED_ALIGN;
    let tic: Vec<u8> = [
        0x24908 | (2 << 19) | (3 << 22) | (4 << 25) | (5 << 28),
        (pool + 4096) as u32,
        2 << 21,
        1,
        target << 23,
        1 << 31,
        0,
        0,
    ]
    .into_iter()
    .flat_map(u32::to_le_bytes)
    .collect();
    fixture
        .memory
        .write(cpu + pool - FAILED_ALIGN, &tic)
        .unwrap();
    fixture
        .memory
        .write(cpu + pool - FAILED_ALIGN + 4096, &[255, 0, 0, 255])
        .unwrap();
    vec![
        (0x1574, 0),
        (0x1578, pool as u32),
        (0x157c, 0),
        (0x155c, 0),
        (0x1560, (pool + 2048) as u32),
        (0x1564, 0),
        (0x2044, 5 * 4096),
        (0x2144, 6 * 4096),
    ]
}

const COMPARISON_POOL: u64 = 6 * FAILED_ALIGN;
const COMPARISON_SAMPLER: u64 = COMPARISON_POOL + 2048;
const COMPARISON_UNIFORMS: u64 = COMPARISON_POOL + 3072;
const COMPARISON_COLOR: u64 = COMPARISON_POOL + 4096;
const COMPARISON_DEPTH: u64 = COMPARISON_POOL + 8192;

/// The space each comparison program's fragment code takes, below the code at 8192.
const COMPARISON_PROGRAM_SPAN: u32 = 256;

#[derive(Clone, Copy)]
enum ComparisonDraw {
    Implicit,
    ImplicitMinified,
    HalfLevel,
    Gather,
}

/// Selects the fragment program of `draw`. Each program has its own code offset, so a switch
/// changes the shader registers.
fn comparison_array_program(fixture: &mut FailedProgram, draw: ComparisonDraw) {
    // The fragment stage reads the layer, coordinates and reference from CB0.
    let mut fragment = vec![0u64; 10];
    fragment[0] = 0x1400;
    fragment[9] = 0xf;
    let uniform = |register: u64, word: u64| 0x4c98_0780_0007_0000 | word << 20 | register;
    let x = match draw {
        ComparisonDraw::ImplicitMinified => 0xefd8_0000_0707_ff05, // ALD R5, FragCoord.x
        _ => uniform(5, 1),
    };
    let mut code = vec![uniform(4, 0), x, uniform(6, 2), uniform(8, 3)];
    match draw {
        ComparisonDraw::Implicit | ComparisonDraw::ImplicitMinified => {
            code.push(0xc004_0000_b087_0400);
        }
        ComparisonDraw::HalfLevel => code.extend([
            0x0103_f000_0007_f007, // MOV32I R7, 0.5
            0xc184_0000_b077_0400, // TEX.LL uses R7 for LOD and R8 for the reference.
        ]),
        ComparisonDraw::Gather => code.push(0xc804_0007_b087_0400),
    }
    if !matches!(draw, ComparisonDraw::Gather) {
        code.extend([
            0x0100_0000_0007_f001,
            0x0100_0000_0007_f002,
            0x0103_f800_0007_f003,
        ]);
    }
    code.push(0xe300_0000_0007_000f);
    fragment.extend(
        code.chunks(3)
            .flat_map(|chunk| std::iter::once(0).chain(chunk.iter().copied())),
    );
    let fragment: Vec<_> = fragment.into_iter().flat_map(u64::to_le_bytes).collect();
    assert!(fragment.len() <= COMPARISON_PROGRAM_SPAN as usize);
    let offset = 4096 + COMPARISON_PROGRAM_SPAN * draw as u32;
    fixture
        .memory
        .write(fixture.cpu + u64::from(offset), &fragment)
        .unwrap();
    fixture.enqueue(&[
        (0x2044, 0),
        (0x2144, offset),
        (0x1578, COMPARISON_POOL as u32),
        (0x157c, 0),
        (0x1560, COMPARISON_SAMPLER as u32),
        (0x1564, 0),
        (0x2608, 5),
        (0x2380, 16),
        (0x2384, 0),
        (0x2388, COMPARISON_UNIFORMS as u32),
        (0x2490, 1),
    ]);
}

const R16_UNORM: u32 = 0x2491b;
const R16_UINT: u32 = 0x4921b;
const RGBA8_UNORM: u32 = 0x24908;
const Z16: u32 = 0x2493a;
const LINEAR_WITHOUT_MIPMAPS: u32 = 2 | (2 << 4) | (1 << 6);
const NEAREST_WITHOUT_MIPMAPS: u32 = 1 | (1 << 4) | (1 << 6);
const NEAREST_MAG_LINEAR_MIN_WITH_MIP_BLEND: u32 = 1 | (2 << 4) | (3 << 6);
const NEAREST_MAG_LINEAR_MIN_NEAREST_MIP: u32 = 1 | (2 << 4) | (2 << 6);
const REPEAT: u32 = 0;
const CLAMP_TO_BORDER: u32 = 3;

/// Writes the sampler; `None` disables its comparison.
fn comparison_sampler(
    fixture: &FailedProgram,
    function: Option<ash::vk::CompareOp>,
    filter_word: u32,
    address_u: u32,
) {
    let compare = function.map_or(0, |function| (1 << 9) | ((function.as_raw() as u32) << 10));
    let sampler: Vec<_> = [
        address_u | (CLAMP_TO_BORDER << 3) | (CLAMP_TO_BORDER << 6) | compare,
        filter_word,
        (1 << 8) << 12, // Maximum LOD 1.0.
        0,
        1f32.to_bits(),
        1f32.to_bits(),
        1f32.to_bits(),
        1f32.to_bits(),
    ]
    .into_iter()
    .flat_map(u32::to_le_bytes)
    .collect();
    fixture
        .memory
        .write(fixture.cpu + COMPARISON_SAMPLER - FAILED_ALIGN, &sampler)
        .unwrap();
}

fn comparison_array(
    fixture: &FailedProgram,
    format: u32,
    address: u64,
    last_level: u32,
    texels: &[u8],
) {
    let words = [
        format | (2 << 19) | (3 << 22) | (4 << 25) | (5 << 28),
        address as u32,
        0,
        last_level << 28,
        1 | (5 << 23),
        1 | (1 << 16) | (1 << 31),
        0,
        last_level << 4,
    ];
    let info = crate::TextureDescriptor::from_words(words)
        .info(crate::GpuArchitecture::Maxwell)
        .unwrap();
    let layout = jinnxd_texture::TextureLayout::new(info.layout_descriptor().unwrap()).unwrap();
    let mut guest = vec![0; layout.guest_size()];
    layout.swizzle(texels, &mut guest).unwrap();
    let descriptor: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    fixture
        .memory
        .write(fixture.cpu + COMPARISON_POOL - FAILED_ALIGN, &descriptor)
        .unwrap();
    fixture
        .memory
        .write(fixture.cpu + address - FAILED_ALIGN, &guest)
        .unwrap();
}

fn comparison_pixels(fixture: &mut FailedProgram, layer: u32, x: f32, reference: f32) -> [u8; 32] {
    let uniforms: Vec<_> = [layer, x.to_bits(), 0.25f32.to_bits(), reference.to_bits()]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    fixture
        .memory
        .write(fixture.cpu + COMPARISON_UNIFORMS - FAILED_ALIGN, &uniforms)
        .unwrap();
    fixture.enqueue(&DRAW);
    fixture.signal();
    fixture.pixels()
}

fn assert_comparison_pixels(pixels: [u8; 32], expected: u8) {
    for pixel in pixels.chunks_exact(4) {
        assert!(pixel[0].abs_diff(expected) <= 2, "{pixel:?}");
        assert_eq!(&pixel[1..], &[0, 0, 255]);
    }
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn color_comparison_filters_texels_like_depth() {
    let mut fixture = FailedProgram::new();
    comparison_array_program(&mut fixture, ComparisonDraw::Implicit);
    comparison_sampler(
        &fixture,
        Some(ash::vk::CompareOp::LESS_OR_EQUAL),
        LINEAR_WITHOUT_MIPMAPS,
        CLAMP_TO_BORDER,
    );
    let base_level = [u16::MAX, 0, 0, 0, 0, u16::MAX, 0, 0];
    // Each layer of the 1×1 mip has a two-byte texel in a four-byte host row.
    let next_level = [u16::MAX, 0, 0, 0];
    let texels: Vec<_> = base_level
        .into_iter()
        .chain(next_level)
        .flat_map(u16::to_le_bytes)
        .collect();
    let positions = [
        (0, 0.25, 255),
        (0, 0.75, 0),
        (0, 0.5, 128),
        (0, 1.0, 128),
        (1, 0.75, 255),
    ];

    // R16_Uint compares its 16-bit value as R16_Unorm does. The border position is left out: a
    // float border colour through an integer view reads a host-defined value.
    comparison_array(&fixture, R16_UINT, COMPARISON_COLOR, 1, &texels);
    for (layer, x, expected) in positions.into_iter().filter(|&(_, x, _)| x < 1.0) {
        assert_comparison_pixels(comparison_pixels(&mut fixture, layer, x, 0.5), expected);
    }
    comparison_array(&fixture, R16_UNORM, COMPARISON_COLOR, 1, &texels);
    let color = positions.map(|(layer, x, expected)| {
        let pixels = comparison_pixels(&mut fixture, layer, x, 0.5);
        assert_comparison_pixels(pixels, expected);
        pixels
    });
    // With comparison disabled, the filtered first channel is returned, whatever the reference.
    comparison_sampler(&fixture, None, LINEAR_WITHOUT_MIPMAPS, CLAMP_TO_BORDER);
    for (layer, x, expected) in positions {
        assert_comparison_pixels(comparison_pixels(&mut fixture, layer, x, 2.0), expected);
    }
    // RGBA8 is not compared: its filtered red channel is returned for any function.
    // A four-byte texel fills the 1×1 mip's host row.
    let rgba: Vec<_> = base_level
        .into_iter()
        .chain([u16::MAX, 0])
        .flat_map(|value| [(value >> 8) as u8, 77, 200, 9])
        .collect();
    comparison_array(&fixture, RGBA8_UNORM, COMPARISON_COLOR, 1, &rgba);
    comparison_sampler(
        &fixture,
        Some(ash::vk::CompareOp::GREATER),
        LINEAR_WITHOUT_MIPMAPS,
        CLAMP_TO_BORDER,
    );
    for (layer, x, expected) in positions {
        assert_comparison_pixels(comparison_pixels(&mut fixture, layer, x, 0.5), expected);
    }
    comparison_array(&fixture, R16_UNORM, COMPARISON_COLOR, 1, &texels);
    comparison_sampler(
        &fixture,
        Some(ash::vk::CompareOp::GREATER),
        LINEAR_WITHOUT_MIPMAPS,
        CLAMP_TO_BORDER,
    );
    assert_comparison_pixels(comparison_pixels(&mut fixture, 0, 0.25, 0.5), 0);
    comparison_sampler(
        &fixture,
        Some(ash::vk::CompareOp::LESS_OR_EQUAL),
        LINEAR_WITHOUT_MIPMAPS,
        CLAMP_TO_BORDER,
    );

    assert_comparison_pixels(comparison_pixels(&mut fixture, 0, 0.25, 0.5), 255);

    comparison_array(&fixture, Z16, COMPARISON_DEPTH, 1, &texels);
    for ((layer, x, _), color) in positions.into_iter().zip(color) {
        let depth = comparison_pixels(&mut fixture, layer, x, 0.5);
        assert!(
            depth
                .into_iter()
                .zip(color)
                .all(|(depth, color)| depth.abs_diff(color) <= 2)
        );
    }
    comparison_sampler(
        &fixture,
        Some(ash::vk::CompareOp::LESS_OR_EQUAL),
        NEAREST_MAG_LINEAR_MIN_WITH_MIP_BLEND,
        CLAMP_TO_BORDER,
    );
    comparison_array_program(&mut fixture, ComparisonDraw::HalfLevel);
    for (format, address) in [(R16_UNORM, COMPARISON_COLOR), (Z16, COMPARISON_DEPTH)] {
        comparison_array(&fixture, format, address, 1, &texels);
        // Linear minification gives 0.5 in level zero and 1.0 in level one.
        assert_comparison_pixels(comparison_pixels(&mut fixture, 0, 0.5, 0.5), 191);
    }
    // Nearest mip selection at level 0.5 takes level one, as the console rounds half up. Vulkan
    // lets a native depth comparison take either level there.
    comparison_sampler(
        &fixture,
        Some(ash::vk::CompareOp::LESS_OR_EQUAL),
        NEAREST_MAG_LINEAR_MIN_NEAREST_MIP,
        CLAMP_TO_BORDER,
    );
    comparison_array(&fixture, R16_UNORM, COMPARISON_COLOR, 1, &texels);
    assert_comparison_pixels(comparison_pixels(&mut fixture, 0, 0.5, 0.5), 255);

    comparison_array_program(&mut fixture, ComparisonDraw::Gather);
    for (format, address) in [(R16_UNORM, COMPARISON_COLOR), (Z16, COMPARISON_DEPTH)] {
        comparison_array(&fixture, format, address, 1, &texels);
        for pixel in comparison_pixels(&mut fixture, 1, 0.5, 0.5).chunks_exact(4) {
            assert_eq!(pixel, &[0, 0, 255, 0]);
        }
    }

    comparison_array_program(&mut fixture, ComparisonDraw::ImplicitMinified);
    // FragCoord.x advances by two base texels per pixel, giving LOD 1 before
    // the -0.25 bias and clamp to [0, 1]. At LOD 0.75, nearest mip reads
    // level one's zero texel and its white border at V = 0.25. Linear mip
    // also reads level zero, where repeated U splits the two top-row texels.
    const NEGATIVE_QUARTER_BIAS: u32 = (0x2000 - 64) << 12;
    for (mode, mipmap_filter) in [("nearest", 2), ("linear", 3)] {
        comparison_sampler(
            &fixture,
            Some(ash::vk::CompareOp::LESS_OR_EQUAL),
            2 | (2 << 4) | (mipmap_filter << 6) | NEGATIVE_QUARTER_BIAS,
            REPEAT,
        );
        let [color, depth] =
            [(R16_UNORM, COMPARISON_COLOR), (Z16, COMPARISON_DEPTH)].map(|(format, address)| {
                comparison_array(&fixture, format, address, 1, &texels);
                comparison_pixels(&mut fixture, 1, 0.5, 0.125)
            });
        assert!(
            color
                .into_iter()
                .zip(depth)
                .all(|(color, depth)| color.abs_diff(depth) <= 2),
            "{mode} implicit mip: color {color:?}, depth {depth:?}",
        );
    }
    fixture.finish();
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn float_color_comparison_uses_the_full_reference_range() {
    let mut fixture = FailedProgram::new();
    comparison_array_program(&mut fixture, ComparisonDraw::Implicit);
    comparison_sampler(
        &fixture,
        Some(ash::vk::CompareOp::LESS_OR_EQUAL),
        NEAREST_WITHOUT_MIPMAPS,
        CLAMP_TO_BORDER,
    );
    let texels: Vec<_> = [2.0f32, 1.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    comparison_array(&fixture, 0x7ff8f, COMPARISON_COLOR, 0, &texels);
    assert_comparison_pixels(comparison_pixels(&mut fixture, 0, 0.25, 1.5), 255);
    assert_comparison_pixels(comparison_pixels(&mut fixture, 0, 0.75, 1.5), 0);
    fixture.finish();
}

#[derive(Clone, Copy)]
enum FeedbackReset {
    None,
    TexturePool,
    SamplerPool,
    ShaderUpdate,
    Channel,
    ZeroCount,
}

/// The ordinary GPU producer samples its own color target with every color
/// write disabled. The unchanged red bytes are defined; no writable feedback
/// value is used as a correctness oracle.
fn feedback_preparation(reset: FeedbackReset) {
    let mut fixture = FailedProgram::new();
    assert!(
        !fixture
            .native
            .renderer
            .device()
            .capabilities()
            .quirks
            .amd_rdna3
    );
    let mut setup = sampled_program(&mut fixture, TEXTURE_2D);
    let pool = 6 * FAILED_ALIGN;
    let tic: Vec<u8> = [
        0x24908 | (2 << 19) | (3 << 22) | (4 << 25) | (5 << 28),
        (3 * FAILED_ALIGN) as u32,
        2 << 21,
        1,
        7 | (TEXTURE_2D << 23),
        1 << 31,
        0,
        0,
    ]
    .into_iter()
    .flat_map(u32::to_le_bytes)
    .collect();
    fixture
        .memory
        .write(fixture.cpu + pool - FAILED_ALIGN, &tic)
        .unwrap();
    fixture
        .memory
        .write(fixture.cpu + pool - FAILED_ALIGN + 1024, &tic)
        .unwrap();
    fixture
        .memory
        .write(fixture.cpu + 2 * FAILED_ALIGN, &RED)
        .unwrap();
    setup.extend(crate::test_support::target_clips(8, 1));
    setup.extend([
        (0x2608, 5),
        (0x808, 32),
        (0x80c, 1),
        (0xa00, 4f32.to_bits()),
        (0xa04, 0.5f32.to_bits()),
        (0xa0c, 4f32.to_bits()),
        (0xa10, 0.5f32.to_bits()),
        (0x1a00, 0),
    ]);
    setup.extend(DRAW);
    fixture.enqueue(&setup);
    fixture.drain();
    fixture.signal();
    assert_eq!(fixture.pixels(), RED);
    let mut methods = DRAW.to_vec();
    let mut other_channel = None;
    match reset {
        FeedbackReset::None => {}
        FeedbackReset::TexturePool => methods.push((0x1578, (pool + 1024) as u32)),
        FeedbackReset::SamplerPool => methods.push((0x1560, (pool + 3072) as u32)),
        FeedbackReset::ShaderUpdate => {
            // Consume a dirty shader selection with the original final code,
            // program, pools and views; the intermediate base is never drawn.
            methods.extend([
                (0x160c, (2 * FAILED_ALIGN) as u32),
                (0x160c, FAILED_ALIGN as u32),
            ]);
        }
        FeedbackReset::Channel | FeedbackReset::ZeroCount => {
            fixture.enqueue(&methods);
            methods.clear();
            let other = fixture
                .runtime
                .open_channel(fixture.owner.clone(), crate::EntryFetch::Submission)
                .unwrap();
            let mut commands = Vec::new();
            method(&mut commands, 0x124, 2);
            fixture
                .runtime
                .enqueue_host_commands(other, &commands)
                .unwrap();
            other_channel = Some(other);
            if matches!(reset, FeedbackReset::ZeroCount) {
                // Keep the pool objects unchanged, so only the live channel
                // reset obligation can order the following nonzero draw.
                methods.extend([(0xd78, 0), DRAW[0], DRAW[1], (0xd78, 3)]);
            }
        }
    }
    methods.extend(DRAW);
    fixture.enqueue(&methods);
    fixture.drain();
    fixture.signal();
    if let Some(other) = other_channel {
        fixture.runtime.close_channel(other).unwrap();
    }
    assert_eq!(fixture.pixels(), RED);
    if matches!(reset, FeedbackReset::TexturePool) {
        // Invalidate the inactive descriptor through a guest write and binding
        // before disposing its pool.
        let mut replacement = tic;
        replacement[4..8].copy_from_slice(&((pool + 4096) as u32).to_le_bytes());
        fixture
            .memory
            .write(fixture.cpu + pool - FAILED_ALIGN, &replacement)
            .unwrap();
        fixture.enqueue(&[(0x1578, pool as u32), DRAW[0], DRAW[1]]);
        fixture.drain();
    }
    let log = fixture.log.clone();
    fixture.finish();
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn unchanged_guest_feedback_bindings_preserve_pixels() {
    feedback_preparation(FeedbackReset::None);
}
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn pool_switch_preserves_guest_feedback_pixels() {
    feedback_preparation(FeedbackReset::TexturePool);
    feedback_preparation(FeedbackReset::SamplerPool);
}
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn shader_update_preserves_guest_feedback_pixels() {
    feedback_preparation(FeedbackReset::ShaderUpdate);
}
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn channel_switch_preserves_guest_feedback_pixels() {
    feedback_preparation(FeedbackReset::Channel);
}
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn zero_count_then_nonzero_draw_preserves_guest_feedback_pixels() {
    feedback_preparation(FeedbackReset::ZeroCount);
}
/// A texture handle read from an unbound constant buffer is zero.
/// The fragment shader samples texture 0, the draw runs and the FIFO continues.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn a_texture_handle_from_an_unbound_constant_buffer_reads_zero() {
    let mut fixture = FailedProgram::new();
    let mut setup = sampled_program(&mut fixture, TEXTURE_2D);
    let logged = failure_log::events();
    // Texture handles are read from constant buffer 5, which no stage binds.
    setup.extend([(0x2608, 5), DRAW[0], DRAW[1]]);
    fixture.enqueue(&setup);
    assert_eq!(fixture.signal(), 1);
    assert_eq!(failure_log::since(&logged), Vec::<String>::new());
    // The draw ran: the fragment shader wrote the target.
    assert_ne!(fixture.pixels(), [0; 32]);
    fixture.finish();
}

/// An instanced draw commits its state when the draw ends and retains it
/// until deferred drawing. A color mask written in between does not affect it.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn an_instanced_draw_draws_later_with_the_state_of_its_draw_end() {
    let mut fixture = FailedProgram::new();
    let initialized = fixture.clear_target();
    // An instanced second vertex buffer makes the draw instanced; the
    // program reads only the first.
    fixture.enqueue(&[
        (0x2044, 0),
        (0x1c10, 16 | 1 << 12),
        (0x1c14, 0),
        (0x1c18, (2 * FAILED_ALIGN) as u32),
        (0x1f08, 0),
        (0x1f0c, (2 * FAILED_ALIGN + 47) as u32),
        (0x1884, 1),
        (0x1c1c, 1),
        DRAW[0],
        DRAW[1],
        (0x1a00, 0),
    ]);
    fixture.drain();
    assert_eq!(fixture.pixels(), [0; 32], "the instanced draw is deferred");
    // The FIFO idle barrier performs the deferred draw.
    fixture.enqueue(&[(0x110, 0)]);
    fixture.drain();
    assert_eq!(fixture.signal(), initialized + 1);
    assert_eq!(fixture.pixels(), RED);
    fixture.finish();
}

/// Transform feedback records of a run of `instances` subsequent-instance
/// points at base instance `stream.0` that the method `split` splits after
/// the first instance. The instance-rate stream holds `stream.1` elements.
/// Each record is the instance-rate position's x (100 plus the element) and
/// the guest instance ID, stored over the position's y. Host
/// feedback appends the continuation's records to the first one's, so
/// instances drawn again add records; emulated feedback places records by
/// instance ID. A draw into an unread region comes first, as a program's
/// first draw as compute captures nothing; a write pointer load then starts
/// the run's region at its start. The vertex
/// program is ALD R0-R3, a[0x90] (location 1); ALD R4, a[0x2f8] (the
/// instance ID); MOV R8, c[0][0x10]; then, when `store`, STG [R8], R4 to the
/// storage buffer that c[0][0x10] describes, which makes a host without
/// vertex stores draw it as compute; AST R0-R3, a[0x70]; AST R4, a[0x74];
/// EXIT.
fn split_instance_records(
    mut fixture: FailedProgram,
    divisor: u32,
    store: bool,
    split: (u32, u32),
    instances: u32,
    stream: (u32, u32),
) -> Vec<(f32, u32)> {
    const REGION: u64 = 4096;
    // The header, then the first scheduling word.
    let mut words = vec![0u64; 11];
    words[0] = 0x400;
    words.extend([
        0xefd9_ff80_0907_ff00,
        0xefd8_7f80_2f87_ff04,
        0x4c98_0780_0040_0008,
        0,
        if store {
            0xeedc_0000_0007_0804
        } else {
            0x50b0_0000_0007_0f00
        },
        0xeff1_8000_0707_ff00,
        0xeff0_0000_0747_ff04,
        0,
        0xe300_0000_0007_000f,
    ]);
    let code: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    fixture.memory.write(fixture.cpu + 12288, &code).unwrap();
    let elements: Vec<u8> = (0..8)
        .flat_map(|element| [100. + element as f32, 0., 0., 1.])
        .flat_map(f32::to_le_bytes)
        .collect();
    fixture
        .memory
        .write(fixture.cpu + 3 * FAILED_ALIGN, &elements)
        .unwrap();
    // Constant buffer 0 at 6 * FAILED_ALIGN; its storage descriptor names
    // the 16 bytes after it.
    let descriptor: Vec<u8> = [0u32, 0, 0, 0, (6 * FAILED_ALIGN + 4096) as u32, 0, 16, 0]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    fixture
        .memory
        .write(fixture.cpu + 5 * FAILED_ALIGN, &descriptor)
        .unwrap();
    let begin = |next: bool| (0x1618, u32::from(next) << 26);
    let end = (0x1614, 0);
    fixture.enqueue(&[
        (0x2380, 32),
        (0x2384, 0),
        (0x2388, (6 * FAILED_ALIGN) as u32),
        (0x2410, 1),
        (0x2044, 12288),
        (0x1164, 1 | 1 << 21 | 7 << 27),
        (0x1c10, 16 | 1 << 12),
        (0x1c14, 0),
        (0x1c18, (4 * FAILED_ALIGN) as u32),
        (0x1f08, 0),
        (
            0x1f0c,
            (4 * FAILED_ALIGN + 16 * u64::from(stream.1) - 1) as u32,
        ),
        (0x1884, 1),
        (0x1c1c, divisor),
        (0x1438, stream.0),
        (0xd78, 1),
        (0x37c, 0),
        (0x744, 1),
        (0x380, 1),
        (0x384, 0),
        (0x388, (5 * FAILED_ALIGN) as u32),
        (0x38c, REGION as u32),
        (0x700, 0),
        (0x704, 4),
        (0x708, 16),
        (0x2800, u32::from_le_bytes([28, 29, 30, 31])),
        (0x388, (5 * FAILED_ALIGN + 3 * REGION) as u32),
        begin(false),
        end,
        (0x110, 0),
        (0x388, (5 * FAILED_ALIGN) as u32),
        (0x390, 0),
        begin(false),
        end,
        split,
    ]);
    for _ in 1..instances {
        fixture.enqueue(&[begin(true), end]);
    }
    fixture.enqueue(&[(0x110, 0)]);
    // A syncpoint split advances the channel syncpoint before the run ends,
    // which the first signal may take as its own; the second signal's
    // target follows the whole run.
    fixture.signal();
    fixture.signal();
    let bytes: [u8; 128] = fixture.guest_bytes(4 * FAILED_ALIGN);
    fixture.finish();
    bytes
        .chunks_exact(16)
        .map(|record| {
            let word =
                |index: usize| u32::from_le_bytes(record[index * 4..][..4].try_into().unwrap());
            (f32::from_bits(word(0)), word(1))
        })
        .take_while(|&record| record != (0.0, 0))
        .collect()
}

/// The stream of most `split_instance_records` runs: base instance 1, eight
/// elements.
const BASE_1_STREAM: (u32, u32) = (1, 8);

/// The FIFO idle barrier, a split point of `split_instance_records`.
const WAIT_FOR_IDLE: (u32, u32) = (0x110, 0);

/// A continuation of an instance run that starts past its instance-rate
/// stream's end fetches zeros, not the stream's last element: a one-element
/// stream at base instance 0, split after its first instance.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn a_continuation_past_its_stream_end_fetches_zeros() {
    assert_eq!(
        split_instance_records(FailedProgram::new(), 1, false, WAIT_FOR_IDLE, 4, (0, 1)),
        [(100., 0), (0., 1), (0., 2), (0., 3)]
    );
}

/// A write pointer load inside a run of subsequent-instance draws follows
/// the run's earlier instances: the first instance's record is captured
/// before the load to byte 0, which the later instances then overwrite.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn a_load_inside_an_instance_run_follows_its_earlier_instances() {
    assert_eq!(
        split_instance_records(FailedProgram::new(), 1, false, (0x390, 0), 4, BASE_1_STREAM),
        [(102., 1), (103., 2), (104., 3)]
    );
}

/// A flush inside a run of subsequent-instance draws must not draw the run's
/// earlier instances again: at a FIFO idle barrier and at a 3D syncpoint
/// increment, which issues the deferred draw before it. The capture of the
/// whole run is contiguous, the divisor pieces' too.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn split_instance_runs_draw_each_instance_once() {
    assert_eq!(
        split_instance_records(
            FailedProgram::new(),
            1,
            false,
            WAIT_FOR_IDLE,
            4,
            BASE_1_STREAM
        ),
        [(101., 0), (102., 1), (103., 2), (104., 3)]
    );
    let fixture = FailedProgram::new();
    let point = fixture.runtime.channel_syncpoint(fixture.id).unwrap();
    assert_eq!(
        split_instance_records(fixture, 1, false, (0x2c8, point), 4, BASE_1_STREAM),
        [(101., 0), (102., 1), (103., 2), (104., 3)]
    );
    assert_eq!(
        split_instance_records(
            FailedProgram::new(),
            2,
            false,
            WAIT_FOR_IDLE,
            4,
            BASE_1_STREAM
        ),
        [(101., 0), (101., 1), (102., 2), (102., 3)]
    );
}

/// Native transform feedback appends each capture to the previous one, as
/// the console's write pointer does: across a clear, which ends rendering,
/// until a write pointer load starts the buffer again.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn feedback_captures_append_until_a_write_pointer_load() {
    let mut fixture = FailedProgram::new();
    let buffer = 5 * FAILED_ALIGN;
    fixture.enqueue(&[
        (0x744, 1),
        (0x380, 1),
        (0x384, 0),
        (0x388, buffer as u32),
        (0x38c, 96),
        (0x390, 0),
        (0x700, 0),
        (0x704, 4),
        (0x708, 16),
        (0x2800, u32::from_le_bytes([28, 29, 30, 31])),
        (0x2044, 0),
        DRAW[0],
        DRAW[1],
        (0x19d0, 15 << 2),
        DRAW[0],
        DRAW[1],
    ]);
    fixture.signal();
    let vertices: Vec<u8> = [-1f32, -1., 0., 1., 3., -1., 0., 1., -1., 3., 0., 1.]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let written: [u8; 96] = fixture.guest_bytes(buffer - FAILED_ALIGN);
    assert_eq!(written.as_slice(), vertices.repeat(2).as_slice());
    fixture
        .memory
        .write(fixture.cpu + buffer - FAILED_ALIGN, &[0xaa; 96])
        .unwrap();
    fixture.enqueue(&[(0x390, 0), DRAW[0], DRAW[1]]);
    fixture.signal();
    let written: [u8; 96] = fixture.guest_bytes(buffer - FAILED_ALIGN);
    assert_eq!(&written[..48], vertices.as_slice());
    assert_eq!(&written[48..], &[0xaa; 48]);
    fixture.finish();
}

/// The instances after a split keep their guest instance IDs and their
/// instance-rate elements: base instance 1 plus the instance ID, or plus
/// half of it for a divisor-2 stream, as the unsplit run fetches. Emulated
/// feedback places each record by the instance ID, so the records do not
/// depend on whether the host keeps rendering between the draws of a split
/// run's divisor pieces.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn split_instance_runs_keep_guest_ids_and_divided_elements() {
    let emulated = || {
        FailedProgram::with_device(
            jinnxd_vulkan::fault::device_without_feedback_and_primitive_queries,
        )
    };
    assert_eq!(
        split_instance_records(emulated(), 1, false, WAIT_FOR_IDLE, 4, BASE_1_STREAM),
        [(101., 0), (102., 1), (103., 2), (104., 3)]
    );
    assert_eq!(
        split_instance_records(emulated(), 2, false, WAIT_FOR_IDLE, 4, BASE_1_STREAM),
        [(101., 0), (101., 1), (102., 2), (102., 3)]
    );
    // A one-instance continuation places its record after the first too.
    assert_eq!(
        split_instance_records(emulated(), 1, false, WAIT_FOR_IDLE, 2, BASE_1_STREAM),
        [(101., 0), (102., 1)]
    );
}

/// A run drawn as compute fetches the instance-rate elements and passes the
/// guest instance IDs of the unsplit run.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn split_runs_drawn_as_compute_keep_ids_and_elements() {
    let fixture = FailedProgram::with_device(|instance| {
        jinnxd_vulkan::fault::device_for_graphics_transforms(instance, false, true, true)
    });
    assert_eq!(
        split_instance_records(fixture, 1, true, WAIT_FOR_IDLE, 4, BASE_1_STREAM),
        [(101., 0), (102., 1), (103., 2), (104., 3)]
    );
}
/// A 3D syncpoint increment after an instanced draw follows the draw: the
/// deferred draw is issued first, so the guest that waits for the
/// syncpoint reads what the draw wrote.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn a_threed_syncpoint_increment_follows_a_deferred_draw() {
    let mut fixture = FailedProgram::new();
    fixture.clear_target();
    fixture.enqueue(&[
        (0x2044, 0),
        (0x1c10, 16 | 1 << 12),
        (0x1c14, 0),
        (0x1c18, (2 * FAILED_ALIGN) as u32),
        (0x1f08, 0),
        (0x1f0c, (2 * FAILED_ALIGN + 47) as u32),
        (0x1884, 1),
        (0x1c1c, 1),
        DRAW[0],
        DRAW[1],
    ]);
    let point = fixture.runtime.channel_syncpoint(fixture.id).unwrap();
    let target = fixture.runtime.syncpoints().value(point).unwrap() + 1;
    fixture.enqueue(&[(0x2c8, point)]);
    fixture
        .executor
        .dispatch_until(point, target, fixture.deadline);
    assert_eq!(fixture.pixels(), RED);
    fixture.finish();
}

/// Failed topology helpers are retained while the converted draw and FIFO
/// continue. Repeated use leaves later draws live.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn failed_index_helpers_keep_conversion_work_and_fifo_live() {
    let logged = failure_log::events();
    let failing = faults::Armed::times(FaultPoint::ComputeShaderCreate, usize::MAX);
    let mut fixture = FailedProgram::new();
    // Capture vertex output to prove the converted draw still executes when
    // its zeroed indices produce degenerate triangles and no target pixels.
    fixture.enqueue(&[
        (0x744, 1),
        (0x380, 1),
        (0x384, 0),
        (0x388, (5 * FAILED_ALIGN) as u32),
        (0x38c, 96),
        (0x700, 0),
        (0x704, 4),
        (0x708, 16),
        (0x2800, u32::from_le_bytes([28, 29, 30, 31])),
    ]);
    // Reuse the valid fixture shader and inline indices for one quad.
    let quad = [
        (0x2044, 0),
        (0x17d8, 0),
        (0x15f0, 1 << 16),
        (0x15f0, 2),
        (0x17e8, (7 << 28) | (4 << 16)),
    ];
    fixture.enqueue(&quad);
    assert_eq!(fixture.signal(), 1);
    let first_vertex: Vec<u8> = [-1f32, -1., 0., 1.]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    assert_eq!(
        fixture.guest_bytes::<96>(4 * FAILED_ALIGN).as_slice(),
        first_vertex.repeat(6)
    );
    // The renderer admits every helper program at creation: the
    // topology, indirect and stride-change conversions and the compute image
    // helpers. This fault fails all of them; the quad uses only the index pair.
    // The compiler logs an unrecorded failure once per message, so the count
    // depends on which helpers the device builds and how each failure is
    // recorded (5 on lavapipe); reuse must add none.
    let admitted = failure_log::since(&logged).len();
    assert!(admitted > 0, "helper admission failures are reported");
    fixture.enqueue(&quad);
    assert_eq!(fixture.signal(), 2);
    assert_eq!(failure_log::since(&logged).len(), admitted);
    drop(failing);
    fixture.enqueue(&[(0x744, 0), DRAW[0], DRAW[1]]);
    assert_eq!(fixture.signal(), 3);
    assert_eq!(fixture.pixels(), RED);
    fixture.finish();
}

/// The failed buffer specialization must not suppress the same sampled
/// fragment program after its handle resolves to a 2D texture.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn graphics_rechecks_descriptor_after_specialization_failure() {
    let mut fixture = FailedProgram::new();
    let initialized = fixture.clear_target();
    let cpu = fixture.cpu;
    let pool = 6 * FAILED_ALIGN;
    // A texel-buffer TIC (target 6) fails the program.
    let mut setup = sampled_program(&mut fixture, 6);
    let logged = failure_log::events();
    // Texture handles are read from constant buffer 5, which no stage binds.
    setup.extend([(0x2608, 5), DRAW[0], DRAW[1]]);
    fixture.enqueue(&setup);
    fixture.settle();
    assert_eq!(fixture.pixels(), [0; 32]);
    let messages = failure_log::since(&logged);
    assert_eq!(messages.len(), 1, "{messages:?}");
    fixture.enqueue(&DRAW);
    fixture.settle();
    assert_eq!(failure_log::since(&logged).len(), 1);
    fixture
        .memory
        .write(
            cpu + pool - FAILED_ALIGN + 16,
            &(TEXTURE_2D << 23).to_le_bytes(),
        )
        .unwrap();
    fixture.enqueue(&DRAW);
    assert_eq!(fixture.signal(), initialized + 1);
    assert_eq!(fixture.pixels(), SAMPLED_RED);
    assert_eq!(failure_log::since(&logged).len(), 1);
    fixture.finish();
}

/// A ready selection is checked against the descriptor selected by binding,
/// before its old sampler type can be used to create an incompatible view.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn retained_graphics_rechecks_texture_specialization() {
    let mut fixture = FailedProgram::new();
    let mut setup = sampled_program(&mut fixture, TEXTURE_2D);
    setup.extend([(0x2608, 5), DRAW[0], DRAW[1]]);
    fixture.enqueue(&setup);
    fixture.signal();
    assert_eq!(fixture.pixels(), SAMPLED_RED);
    fixture.enqueue(&DRAW);
    fixture.signal();
    let descriptor_target = fixture.cpu + 5 * FAILED_ALIGN + 16;
    fixture
        .memory
        .write(descriptor_target, &(6u32 << 23).to_le_bytes())
        .unwrap();
    fixture.enqueue(&DRAW);
    fixture.signal();
    fixture
        .memory
        .write(descriptor_target, &(TEXTURE_2D << 23).to_le_bytes())
        .unwrap();
    fixture.enqueue(&DRAW);
    fixture.signal();
    assert_eq!(fixture.pixels(), SAMPLED_RED);
    fixture.finish();
}

/// A texture whose target changes from 2D to a 2D array no longer matches
/// the program's texture specialization. The draw selects the program again
/// and draws it with the textures it already committed.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn texture_reselection_draws_with_the_committed_textures() {
    const TEXTURE_2D_ARRAY: u32 = 5;
    let mut fixture = FailedProgram::new();
    let mut setup = sampled_program(&mut fixture, TEXTURE_2D);
    setup.extend([(0x2608, 5), DRAW[0], DRAW[1]]);
    fixture.enqueue(&setup);
    fixture.signal();
    assert_eq!(fixture.pixels(), SAMPLED_RED);
    fixture
        .memory
        .write(
            fixture.cpu + 5 * FAILED_ALIGN + 16,
            &(TEXTURE_2D_ARRAY << 23).to_le_bytes(),
        )
        .unwrap();
    // Clear the target to zero, so only the second draw can write red.
    fixture.enqueue(&crate::test_support::target_clips(4, 2));
    fixture.enqueue(&[
        (0xd80, 0),
        (0xd84, 0),
        (0xd88, 0),
        (0xd8c, 0),
        (0x19d0, 15 << 2),
    ]);
    fixture.signal();
    assert_eq!(fixture.pixels(), [0; 32]);
    fixture.enqueue(&DRAW);
    fixture.signal();
    assert_eq!(fixture.pixels(), SAMPLED_RED);
    fixture.finish();
}

/// What the sampled fragment program writes for a texel of `red`.
fn sampled(red: u8) -> [u8; 32] {
    let red = (f32::from(red) / 32.0).round() as u8;
    [red, 0, 0, 255].repeat(8).try_into().unwrap()
}

/// A commit keeps a texture binding only while its handle and texture pool
/// entry are unchanged: the draw loads the kept texture's new data, and a
/// changed handle or pool entry selects another texture.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn texture_bindings_follow_handle_pool_and_data_changes() {
    const FRAGMENT_UNIFORMS: u64 = 5 * FAILED_ALIGN + 0x1000;
    let mut fixture = FailedProgram::new();
    let pool = 6 * FAILED_ALIGN;
    let pool_cpu = fixture.cpu + pool - FAILED_ALIGN;
    let mut setup = sampled_program(&mut fixture, TEXTURE_2D);
    // Entry 1 describes entry 0's texture two pages after the pool.
    let mut entry = [0; 32];
    fixture.memory.read(pool_cpu, &mut entry).unwrap();
    entry[4..8].copy_from_slice(&((pool + 2 * 4096) as u32).to_le_bytes());
    fixture.memory.write(pool_cpu + 32, &entry).unwrap();
    fixture
        .memory
        .write(pool_cpu + 2 * 4096, &[64, 0, 0, 255])
        .unwrap();
    let select = [
        (0x2380, 256),
        (0x2384, 0),
        (0x2388, FRAGMENT_UNIFORMS as u32),
    ];
    setup.push((0x157c, 1));
    setup.extend(select);
    setup.extend([(0x2490, 1 | 3 << 4), (0x2608, 3), DRAW[0], DRAW[1]]);
    fixture.enqueue(&setup);
    fixture.signal();
    assert_eq!(fixture.pixels(), SAMPLED_RED);
    fixture
        .memory
        .write(pool_cpu + 4096, &[128, 0, 0, 255])
        .unwrap();
    fixture.enqueue(&DRAW);
    fixture.signal();
    assert_eq!(fixture.pixels(), sampled(128));
    // The handle selects texture 1.
    let mut methods = select.to_vec();
    methods.extend([(0x238c, 0), (0x2390, 1), DRAW[0], DRAW[1]]);
    fixture.enqueue(&methods);
    fixture.signal();
    assert_eq!(fixture.pixels(), sampled(64));
    // Entry 1 describes a texture three pages after the pool.
    fixture
        .memory
        .write(pool_cpu + 3 * 4096, &[192, 0, 0, 255])
        .unwrap();
    fixture
        .memory
        .write(pool_cpu + 32 + 4, &((pool + 3 * 4096) as u32).to_le_bytes())
        .unwrap();
    fixture.enqueue(&DRAW);
    fixture.signal();
    assert_eq!(fixture.pixels(), sampled(192));
    fixture.finish();
}

/// The same vertex code discovers different blocks through its CB1 table.
/// A failure reached by one table must not answer the repaired table.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn a_changed_cb1_branch_table_recovers_a_failed_vertex_program() {
    let record: serde_json::Value =
        include_str!("../../../../tests/fixtures/shader-program-flow-spirv.jsonl")
            .lines()
            .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
            .find(|record| record["input"]["id"] == "program-flow-brx-chain-choice0")
            .unwrap();
    let mut code: Vec<u64> = record["input"]["vertex_words"]
        .as_array()
        .unwrap()
        .iter()
        .map(|word| u64::from_str_radix(word.as_str().unwrap(), 16).unwrap())
        .collect();
    code[23] = 0xe330_0000_0007_000f;
    let mut fixture = FailedProgram::new();
    let initialized = fixture.clear_target();
    fixture
        .memory
        .write(
            fixture.cpu + 5 * 4096,
            &code
                .into_iter()
                .flat_map(u64::to_le_bytes)
                .collect::<Vec<_>>(),
        )
        .unwrap();
    let table = |target: u32| -> Vec<u8> {
        [0, 0, 0, 0, target, target, target]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect()
    };
    fixture
        .memory
        .write(fixture.cpu + 4 * FAILED_ALIGN, &table(8))
        .unwrap();
    let logged = failure_log::events();
    fixture.enqueue(&[
        (0x2380, 28),
        (0x2384, 0),
        (0x2388, (5 * FAILED_ALIGN) as u32),
        (0x2410, 1 | 1 << 4),
        (0x2044, 5 * 4096),
        DRAW[0],
        DRAW[1],
    ]);
    fixture.drain();
    assert_eq!(fixture.pixels(), [0; 32]);
    fixture.enqueue(&DRAW);
    fixture.drain();
    fixture
        .memory
        .write(fixture.cpu + 4 * FAILED_ALIGN, &table(72))
        .unwrap();
    fixture.enqueue(&DRAW);
    assert_eq!(fixture.signal(), initialized + 1);
    assert_eq!(fixture.pixels(), RED);
    assert_eq!(failure_log::since(&logged).len(), 1);
    fixture.finish();
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn retained_graphics_follows_storage_alignment() {
    const ALIGN: u64 = FAILED_ALIGN;
    let mut fixture = FailedProgram::new();
    let alignment = fixture
        .native
        .renderer
        .device()
        .capabilities()
        .storage_buffer_offset_alignment;
    assert!(alignment.is_power_of_two());
    let (cb, aligned, shifted) = (5 * ALIGN, 5 * ALIGN + 0x1000, 5 * ALIGN + 0x2004);
    assert_eq!(aligned & (alignment - 1), 0);
    assert_eq!(shifted & (alignment - 1) != 0, alignment > 4);
    // The maintained atomic fixture's four instructions precede the ordinary
    // position load/export. Scheduling words precede each three opcodes.
    // R8/R9 hold CB0's storage address; R3/R4 are dead before position export.
    let mut vertex = vec![0u64; 10];
    vertex[0] = 0x400;
    vertex.extend([
        0,
        0x4c98_0000_0007_0008,
        0x0100_0000_0017_f003,
        0xed00_0000_0037_0804,
        0,
        0xeedc_0000_0047_0804,
        0xefd9_8000_0807_ff00,
        0xeff1_8000_0707_ff00,
        0,
        0xe300_0000_0007_000f,
    ]);
    let vertex: Vec<u8> = vertex.into_iter().flat_map(u64::to_le_bytes).collect();
    fixture.memory.write(fixture.cpu, &vertex).unwrap();
    let write_descriptor = |fixture: &mut FailedProgram, address: u64| {
        let mut bytes = [0u8; 16];
        bytes[..8].copy_from_slice(&address.to_le_bytes());
        bytes[8..12].copy_from_slice(&16u32.to_le_bytes());
        fixture
            .memory
            .write(fixture.cpu + cb - ALIGN, &bytes)
            .unwrap();
        bytes
    };
    for (address, initial) in [(aligned, 37u32), (shifted, 53u32)] {
        let bytes: Vec<u8> = [0xface_cafe, initial, 0xdead_beef, 0xbad0_0000, 0xfeed_beef]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        fixture
            .memory
            .write(fixture.cpu + address - ALIGN - 4, &bytes)
            .unwrap();
    }
    write_descriptor(&mut fixture, aligned);
    fixture.enqueue(&[
        (0x2044, 0),
        (0x2380, 16),
        (0x2384, 0),
        (0x2388, cb as u32),
        (0x2410, 1),
        DRAW[0],
        DRAW[1],
    ]);
    assert_eq!(fixture.signal(), 1);
    assert_eq!(fixture.pixels(), RED);
    assert_eq!(
        u32::from_le_bytes(fixture.guest_bytes::<4>(aligned - ALIGN)),
        40
    );
    fixture.enqueue(&DRAW);
    assert_eq!(fixture.signal(), 2);
    assert_eq!(fixture.pixels(), RED);
    // The second draw's binding is unchanged; its write is recorded and
    // flushed all the same.
    assert_eq!(
        u32::from_le_bytes(fixture.guest_bytes::<4>(aligned - ALIGN)),
        43
    );
    let vertex_before = fixture.guest_bytes::<256>(0);
    let fragment_before = fixture.guest_bytes::<256>(4096);
    // Change runtime descriptor data without changing shader registers or CB
    // binding. Binding updates discover the address and select an unaligned
    // specialization in the same draw when the host alignment requires it.
    let descriptor = write_descriptor(&mut fixture, shifted);
    assert_eq!(fixture.guest_bytes::<16>(cb - ALIGN), descriptor);
    assert_eq!(
        u32::from_le_bytes(fixture.guest_bytes::<4>(shifted - ALIGN)),
        53
    );
    assert!(
        fixture.log.messages().is_empty(),
        "{:?}",
        fixture.log.messages()
    );
    fixture.enqueue(&DRAW);
    assert_eq!(fixture.signal(), 3);
    assert_eq!(fixture.pixels(), RED);
    let scratch = fixture.guest_bytes::<20>(shifted - ALIGN - 4);
    let scratch: Vec<u32> = scratch
        .chunks_exact(4)
        .map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap()))
        .collect();
    assert_eq!(scratch[0], 0xface_cafe);
    assert_eq!(scratch[1], 56);
    assert!((53..56).contains(&scratch[2]));
    assert_eq!(&scratch[3..], &[0xbad0_0000, 0xfeed_beef]);
    assert_eq!(fixture.guest_bytes::<256>(0), vertex_before);
    assert_eq!(fixture.guest_bytes::<256>(4096), fragment_before);
    assert_eq!(fixture.guest_bytes::<16>(cb - ALIGN), descriptor);
    fixture.enqueue(&DRAW);
    assert_eq!(fixture.signal(), 4);
    assert_eq!(fixture.pixels(), RED);
    fixture.finish();
}

/// The program whose first instruction a compute dispatch overwrites.
struct WrittenStage {
    /// Stage methods before the draws.
    setup: &'static [(u32, u32)],
    /// Code offset of the program in the code region.
    program: u64,
}
const FRAGMENT: WrittenStage = WrittenStage {
    setup: &[(0x2044, 0)],
    program: 4096,
};
/// A copy of the vertex program at 0x7000 as vertex A.
const VERTEX_A: WrittenStage = WrittenStage {
    setup: &[(0x2000, 1), (0x2004, 0x7000), (0x2044, 0)],
    program: 0x7000,
};
/// The split vertex program's first instruction is in a discovery span.
const SPLIT_SPAN: WrittenStage = WrittenStage {
    setup: &[(0x2044, SPLIT_VERTEX)],
    program: SPLIT_VERTEX as u64,
};

/// A guest read flushes the compute-written instruction before drawing again.
fn gpu_written_graphics_code(stage: WrittenStage) {
    const ALIGN: u64 = FAILED_ALIGN;
    let mut fixture = FailedProgram::new();
    let mut vertex = [0u8; 112];
    fixture.memory.read(fixture.cpu, &mut vertex).unwrap();
    fixture.memory.write(fixture.cpu + 0x7000, &vertex).unwrap();
    // The compute atomic program adds one to the low half of the word at
    // CB0[0] and stores the old value over its high half.
    let record: serde_json::Value =
        include_str!("../../../../tests/fixtures/shader-instruction-spirv.jsonl")
            .lines()
            .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
            .find(|record| record["input"]["id"] == "atomic-0-unsigned")
            .unwrap();
    let atomic: Vec<u8> = record["input"]["words"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|word| {
            u64::from_str_radix(word.as_str().unwrap(), 16)
                .unwrap()
                .to_le_bytes()
        })
        .collect();
    let (qmd, cb, code) = (5 * ALIGN, 5 * ALIGN + 0x1000, 5 * ALIGN + 0x2000);
    let cpu = fixture.cpu - ALIGN;
    let mut words = [0u32; 64];
    words[12] = 1;
    words[13] = 1 | (1 << 16);
    words[18] = 1 << 16;
    words[19] = 1 | (1 << 16);
    words[20] = 1;
    words[29] = cb as u32;
    words[30] = 16 << 15;
    let words: Vec<u8> = words.iter().copied().flat_map(u32::to_le_bytes).collect();
    fixture.memory.write(cpu + qmd, &words).unwrap();
    fixture.memory.write(cpu + code, &atomic).unwrap();
    let write_word = |fixture: &mut FailedProgram, target: u64| {
        let mut buffer = [0u8; 16];
        buffer[..8].copy_from_slice(&target.to_le_bytes());
        buffer[8..12].copy_from_slice(&16u32.to_le_bytes());
        fixture.memory.write(cpu + cb, &buffer).unwrap();
        let mut launch = Vec::new();
        for (offset, value) in [
            (0x2b4, (qmd >> 8) as u32),
            (0x160c, code as u32),
            (0x2bc, 0),
        ] {
            launch.extend([(1 << 29) | (1 << 16) | (1 << 13) | (offset / 4), value]);
        }
        fixture
            .runtime
            .enqueue_host_commands(fixture.id, &launch)
            .unwrap();
        fixture.signal();
    };
    // Offset 88 follows the 80-byte header and a scheduling word: the first
    // instruction. A first write to a scratch word with the same storage
    // alignment keeps the graphics specialization equal for every draw.
    let target = ALIGN + stage.program + 88;
    write_word(&mut fixture, 5 * ALIGN + 0x3000 + 88);
    fixture.enqueue(stage.setup);
    fixture.enqueue(&DRAW);
    fixture.signal();
    assert_eq!(fixture.pixels(), RED);
    let mut original = [0u8; 8];
    fixture.memory.read(cpu + target, &mut original).unwrap();

    write_word(&mut fixture, target);
    let written: [u8; 8] = fixture.guest_bytes(target - ALIGN);
    assert_ne!(written, original);
    fixture.enqueue(&DRAW);
    fixture.signal();
    let written: [u8; 8] = fixture.guest_bytes(target - ALIGN);
    assert_ne!(
        written, original,
        "the dispatch changed the selected instruction"
    );

    // Shader lookup checks code. Restoring bytes alone does not dirty the
    // retained selection; changing the shader-base group does.
    fixture.memory.write(cpu + target, &original).unwrap();
    fixture.enqueue(&[(0x160c, (2 * ALIGN) as u32), (0x160c, ALIGN as u32)]);
    fixture.enqueue(&DRAW);
    fixture.signal();
    assert_eq!(fixture.pixels(), RED);
    fixture.finish();
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn flushed_graphics_code_writes_change_program() {
    gpu_written_graphics_code(FRAGMENT);
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn flushed_gpu_writes_to_vertex_a_code_change_its_program() {
    gpu_written_graphics_code(VERTEX_A);
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn flushed_retained_graphics_span_changes_program() {
    gpu_written_graphics_code(SPLIT_SPAN);
}

/// CB_DATA writes to each stage's bound uniform buffer are visible to later
/// draws while the retained program and texture binding remain usable.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn uniform_updates_between_draws_preserve_stage_bindings() {
    const ALIGN: u64 = FAILED_ALIGN;
    const DRAWS: u32 = 4;
    // GPU addresses of 256-byte uniform buffers on different pages.
    const VERTEX_UNIFORMS: u64 = 5 * ALIGN;
    const FRAGMENT_UNIFORMS: u64 = 5 * ALIGN + 0x1000;
    let select = |address: u64| {
        [
            (0x2380, 256),
            (0x2384, (address >> 32) as u32),
            (0x2388, address as u32),
        ]
    };
    let mut fixture = FailedProgram::new();
    let mut setup = sampled_program(&mut fixture, TEXTURE_2D);
    setup.extend(select(FRAGMENT_UNIFORMS));
    setup.push((0x2490, 1 | 3 << 4));
    setup.extend(select(VERTEX_UNIFORMS));
    // Both draws use the same suffix and its live handle/descriptor queries.
    setup.extend([(0x2410, 1 | 3 << 4), (0x2608, 3), DRAW[0], DRAW[1]]);
    setup.extend(DRAW);
    fixture.enqueue(&setup);
    assert_eq!(fixture.signal(), 1);
    assert_eq!(fixture.pixels(), SAMPLED_RED);
    for value in 1..=DRAWS {
        // Fragment word 8 shares a page with the handle at word 0.
        let mut methods = select(FRAGMENT_UNIFORMS).to_vec();
        methods.extend([(0x238c, 32), (0x2390, value)]);
        methods.extend(select(VERTEX_UNIFORMS));
        methods.extend([(0x238c, 0), (0x2390, value), DRAW[0], DRAW[1]]);
        fixture.enqueue(&methods);
        fixture.signal();
    }
    assert_eq!(fixture.pixels(), SAMPLED_RED);
    let mut uniform = [0; 4];
    fixture
        .memory
        .read(fixture.cpu + 4 * ALIGN, &mut uniform)
        .unwrap();
    assert_eq!(u32::from_le_bytes(uniform), DRAWS);
    fixture.finish();
}

/// A uniform update to a never-mapped GPU address names the operation in
/// its channel error.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn unmapped_uniform_update_identifies_channel_operation() {
    let mut fixture = FailedProgram::new();
    let address = 0x15_9667_f000u64;
    fixture.enqueue(&[
        (0x2380, 0x100),
        (0x2384, (address >> 32) as u32),
        (0x2388, address as u32),
        (0x238c, 0),
        (0x2390, 0x1234_5678),
    ]);
    let error = fixture.executor.dispatch_to_failure(fixture.deadline);
    let text = format!("{error:?}");
    assert!(text.contains("uniform update translation"), "{text}");
    assert!(
        text.contains(&format!("Unmapped {{ address: {address} }}")),
        "{text}"
    );
    // The channel error names the FIFO action and prints every layer's
    // Display, which tells a GPU address from a guest CPU address.
    assert!(text.contains("ChannelFailure"), "{text}");
    assert!(text.contains("engine: Some(Threed)"), "{text}");
    assert!(
        text.contains(&format!("unmapped GPU byte at {address:#x}")),
        "{text}"
    );
    eprintln!("{text}");
    // The failed channel stays failed; tear down without polling it again.
    fixture.runtime.close_channel(fixture.id).unwrap();
    let _ = fixture.executor.dispatch_calls();
    let _ = fixture.executor.retire();
}

/// A back that fails while the front waits for room in the full ring still
/// takes the front's stop and retirement, and releases its resources.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn a_back_failing_in_a_full_ring_still_retires() {
    let mut fixture = FailedProgram::new();
    let address = 0x15_9667_f000u64;
    // The unmapped uniform update fails the back at its first records; the
    // writes after it fill the ring.
    let mut methods = vec![
        (0x2380, 0x100),
        (0x2384, (address >> 32) as u32),
        (0x2388, address as u32),
        (0x238c, 0),
        (0x2390, 0x1234_5678),
    ];
    methods.extend(std::iter::repeat_n((0xd80, 0), 300_000));
    fixture.enqueue(&methods);
    let error = fixture.executor.dispatch_to_failure(fixture.deadline);
    assert!(matches!(error, ChannelError::Backend(_)), "{error:?}");
    fixture.runtime.close_channel(fixture.id).unwrap();
    // `retire` requires the back to retire within its deadline.
    fixture.executor.retire().unwrap();
}

/// Without a depth target, enabled depth and stencil tests do not block the
/// draw, and the FIFO continues.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn depth_and_stencil_state_without_a_depth_target_draws() {
    let mut fixture = FailedProgram::new();
    fixture.enqueue(&[
        (0x2044, 0),
        // Depth test, depth write, LESS, and a stencil test, with zeta off.
        (0x12cc, 1),
        (0x12e8, 1),
        (0x130c, 0x201),
        (0x1380, 1),
        DRAW[0],
        DRAW[1],
    ]);
    assert_eq!(fixture.signal(), 1);
    let pixels = fixture.pixels();
    assert!(
        pixels
            .chunks_exact(4)
            .all(|pixel| pixel == [255, 0, 0, 255]),
        "{pixels:?}"
    );
    fixture.finish();
}

/// A 64 KiB constant buffer 1 binding starting on the last mapped page permits
/// drawing when the shader reads only mapped words.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn a_constant_buffer_1_ending_at_the_cpu_mapping_draws() {
    let mut fixture = FailedProgram::new();
    // The GPU window [ALIGN, 7 * ALIGN) covers the whole process mapping.
    let last_page = 7 * FAILED_ALIGN - 4096;
    fixture.enqueue(&[
        (0x2044, 0),
        (0x2380, 0x10000),
        (0x2384, (last_page >> 32) as u32),
        (0x2388, last_page as u32),
        (0x2410, (1 << 4) | 1),
        DRAW[0],
        DRAW[1],
    ]);
    assert_eq!(fixture.signal(), 1);
    assert!(
        fixture
            .pixels()
            .chunks_exact(4)
            .all(|pixel| pixel == [255, 0, 0, 255])
    );
    fixture.finish();
}

/// A patch-list draw without a tessellation shader is skipped and the FIFO
/// continues.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn a_patch_draw_without_tessellation_is_skipped() {
    let mut fixture = FailedProgram::new();
    fixture.enqueue(&[(0x2044, 0), (0x1618, 0xe), (0x1614, 0), DRAW[0], DRAW[1]]);
    assert_eq!(fixture.signal(), 1);
    let pixels = fixture.pixels();
    assert!(
        pixels
            .chunks_exact(4)
            .all(|pixel| pixel == [255, 0, 0, 255]),
        "{pixels:?}"
    );
    fixture.finish();
}

/// The command words at `COMMANDS`, a syncpoint increment, that `write`
/// stores, followed by a GPFIFO entry with the sync flag that runs them.
/// The register writes before keep the back busy while the front reaches
/// the entry, which must run the stored words: the console's Host fetches it
/// after the methods before it ran.
fn sync_entry_runs_words_written_by(write: impl FnOnce(&mut Vec<u32>, [u32; 2])) {
    const COMMANDS: u64 = 0x10000;
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let mut native = gal::Native::new(device, queue);
    let (memory, cpu) = common::process(1);
    let owner = memory.retained_owner();
    let (runtime, queue) = GpuRuntime::new();
    let id = runtime
        .open_channel(owner.clone(), crate::EntryFetch::Submission)
        .unwrap();
    let context = runtime.channel_context(id).unwrap();
    runtime
        .map_address_space(
            &context.address_space,
            COMMANDS,
            cpu,
            PAGE_SIZE,
            MappingKind::PITCH,
        )
        .unwrap();
    let point = runtime.channel_syncpoint(id).unwrap();
    let mut words = Vec::new();
    for _ in 0..20_000 {
        method(&mut words, 0xd80, 0);
    }
    write(
        &mut words,
        [(1 << 29) | (1 << 16) | (0x74 / 4), (point << 8) | 1],
    );
    let sync = 1u32 << 31;
    let entry = COMMANDS | u64::from(2 << 10 | sync) << 32;
    let mut executor = router::Gpu::new(
        NativeEngineExecutor::new_with_settings(
            queue,
            native.take_producer(),
            native.compiler.clone(),
            Default::default(),
        )
        .unwrap(),
    );
    runtime
        .submit_gpfifo_with_host(id, &words, &[entry], &[], 0)
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    while runtime.syncpoints().value(point).unwrap() == 0 {
        executor.dispatch_calls().unwrap();
        assert!(
            Instant::now() < deadline,
            "the entry ran the words it held before they were written"
        );
        std::thread::yield_now();
    }
    runtime.close_channel(id).unwrap();
    executor.dispatch_calls().unwrap();
    executor.retire().unwrap();
    drop((context, runtime, native, memory, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}
/// A GPFIFO entry with the sync flag runs command words that a 3D clear
/// wrote before a Host wait-for-idle (0x78): the fetch reads the cleared
/// pixels from guest memory, as the console's fetch after the method does.
/// Each pixel of the 4x2 target is one immediate syncpoint increment.
/// Clears to zero before it keep the host GPU behind the back, so that the
/// fetch reads stale words unless it waits for the host GPU.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn sync_entry_runs_words_a_clear_wrote_before_a_host_wfi() {
    const BACKLOG_CLEARS: usize = 2000;
    // As in a session, the back is the GPU thread and the front reads
    // through the paths of another thread: the thread that builds the
    // fixture binds the GPU thread until it exits.
    let mut fixture = std::thread::spawn(FailedProgram::new).join().unwrap();
    fixture
        .executor
        .start_with(|back| back.renderer().bind_gpu_thread());
    fixture.settle();
    let point = fixture.runtime.channel_syncpoint(fixture.id).unwrap();
    assert!(point < 32, "the increment's value fits an immediate method");
    let increment = (4 << 29) | ((point << 8 | 1) << 16) | (0x74 / 4);
    let [r, g, b, a] = increment
        .to_le_bytes()
        .map(|byte| (f32::from(byte) / 255.0).to_bits());
    let before = fixture.runtime.syncpoints().value(point).unwrap();
    let mut words = Vec::new();
    let target = crate::test_support::target_clips(4, 2);
    let black = [(0xd80, 0), (0xd84, 0), (0xd88, 0), (0xd8c, 0)];
    for (offset, value) in target.into_iter().chain(black) {
        method(&mut words, offset, value);
    }
    for _ in 0..BACKLOG_CLEARS {
        method(&mut words, 0x19d0, 15 << 2);
    }
    for (offset, value) in [
        (0xd80, r),
        (0xd84, g),
        (0xd88, b),
        (0xd8c, a),
        (0x19d0, 15 << 2),
        (0x78, 0),
    ] {
        method(&mut words, offset, value);
    }
    let sync = 1u32 << 31;
    let entry = (3 * FAILED_ALIGN) | (u64::from(8 << 10 | sync) << 32);
    fixture
        .runtime
        .submit_gpfifo_with_host(fixture.id, &words, &[entry], &[], 0)
        .unwrap();
    fixture
        .executor
        .dispatch_until(point, before + 8, fixture.deadline);
    fixture.finish();
}
/// A FIFO semaphore release that stores `value` at GPU `address`, with or
/// without its wait for idle.
fn release(words: &mut Vec<u32>, address: u64, value: u32, wait_for_idle: bool) {
    method(words, 0x10, 0);
    method(words, 0x14, address as u32);
    method(words, 0x18, value);
    // A four-byte release; bit 20 disables the wait for idle.
    method(words, 0x1c, 2 | 1 << 24 | u32::from(!wait_for_idle) << 20);
}
/// The inline-to-memory engine (subchannel 2) stores `words` at GPU
/// `address`: engine work the front's Host writes do not include.
fn inline_store(commands: &mut Vec<u32>, address: u64, words: [u32; 2]) {
    for (offset, value) in [
        (0x180, 8),
        (0x184, 1),
        (0x188, 0),
        (0x18c, address as u32),
        (0x1b0, 1),
    ] {
        commands.extend([(1 << 29) | (1 << 16) | (2 << 13) | (offset / 4), value]);
    }
    commands.extend([
        (3 << 29) | (2 << 16) | (2 << 13) | (0x1b4 / 4),
        words[0],
        words[1],
    ]);
}
#[test]
#[ignore = "requires headless Vulkan"]
fn sync_entry_runs_words_a_fifo_semaphore_wrote() {
    sync_entry_runs_words_written_by(|words, increment| {
        for (index, word) in increment.into_iter().enumerate() {
            release(words, 0x10000 + 4 * index as u64, word, false);
        }
    });
}
#[test]
#[ignore = "requires headless Vulkan"]
fn sync_entry_runs_engine_writes_before_a_host_wfi() {
    sync_entry_runs_words_written_by(|words, increment| {
        inline_store(words, 0x10000, increment);
        method(words, 0x78, 0);
    });
}
#[test]
#[ignore = "requires headless Vulkan"]
fn sync_entry_runs_engine_writes_before_set_ref() {
    sync_entry_runs_words_written_by(|words, increment| {
        inline_store(words, 0x10000, increment);
        method(words, 0x50, 0);
    });
}
#[test]
#[ignore = "requires headless Vulkan"]
fn sync_entry_runs_engine_writes_before_a_wfi_release() {
    sync_entry_runs_words_written_by(|words, increment| {
        inline_store(words, 0x10000, increment);
        // A release elsewhere in the page, outside the fetched words.
        release(words, 0x10800, 1, true);
    });
}
