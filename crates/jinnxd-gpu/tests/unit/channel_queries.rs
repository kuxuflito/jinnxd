#[path = "../common/mod.rs"]
mod common;
#[path = "../common/dispatch.rs"]
mod dispatch;
#[path = "../common/gal.rs"]
mod gal;
use crate::{GpuRuntime, MappingKind, report_semaphore::Structure};
use dispatch::{Dispatcher, RunMethods};
use jinnxd_vulkan::{Device, Instance, graphics::CounterKind};

#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn native_query_writeback_precedes_guest_fifo_signal() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let native = gal::Native::new(device.clone(), queue);
    let (memory, cpu) = common::process(1);
    let (runtime, mut queue) = GpuRuntime::new();
    queue.bind_counter_renderer(&native.renderer).unwrap();
    let runtime = Dispatcher::new((runtime, queue));
    let id = runtime
        .open_channel(memory.retained_owner(), crate::EntryFetch::Submission)
        .unwrap();
    let context = runtime.channel_context(id).unwrap();
    context
        .address_space
        .lock()
        .unwrap()
        .map(0x1000, cpu, 0x1000, MappingKind::PITCH)
        .unwrap();
    context
        .memory
        .device_view()
        .write(cpu, &[0xff; 16])
        .unwrap();
    let report = native
        .renderer
        .register_counter_report(CounterKind::SamplesPassed, || {
            context.reports.enqueue(
                &context,
                CounterKind::SamplesPassed,
                0x1000,
                Structure::FourWords,
                0x1234,
                1.0,
            )
        })
        .unwrap();
    report.submit().unwrap();
    native.renderer.flush_pending_query().unwrap();
    let point = runtime.channel_syncpoint(id).unwrap();
    runtime
        .enqueue_host_commands(id, &[0x2001001d, (point << 8) | 1])
        .unwrap();
    context
        .reports
        .flush(&context, &context.current_address_space(), 0x1000)
        .unwrap();
    let mut bytes = [0; 16];
    runtime.run_methods(|_, _, _| Ok(())).unwrap();
    context
        .memory
        .device_view()
        .read_untracked(cpu, &mut bytes)
        .unwrap();
    assert_eq!(u64::from_le_bytes(bytes[..8].try_into().unwrap()), 0);
    assert_eq!(u64::from_le_bytes(bytes[8..].try_into().unwrap()), 0x1234);
    assert_eq!(runtime.syncpoints().value(point).unwrap(), 1);
    // Renderer accumulation crosses channel/process switches, while each
    // report writes the issuing owner's memory at its own AS translation.
    let (other_memory, other_cpu) = common::process(1);
    let other_id = runtime
        .open_channel(other_memory.retained_owner(), crate::EntryFetch::Submission)
        .unwrap();
    let other = runtime.channel_context(other_id).unwrap();
    runtime
        .map_address_space(
            &other.address_space,
            0x1000,
            other_cpu,
            0x1000,
            MappingKind::PITCH,
        )
        .unwrap();
    let report = native
        .renderer
        .register_counter_report(CounterKind::SamplesPassed, || {
            context.reports.enqueue(
                &context,
                CounterKind::SamplesPassed,
                0x1000,
                Structure::FourWords,
                1,
                4.0,
            )
        })
        .unwrap();
    report.submit().unwrap();
    let report = native
        .renderer
        .register_counter_report(CounterKind::SamplesPassed, || {
            other.reports.enqueue(
                &other,
                CounterKind::SamplesPassed,
                0x1000,
                Structure::FourWords,
                2,
                1.0,
            )
        })
        .unwrap();
    report.submit().unwrap();
    native.renderer.flush_pending_query().unwrap();
    context
        .reports
        .flush(&context, &context.current_address_space(), 0x1000)
        .unwrap();
    other
        .reports
        .flush(&other, &other.current_address_space(), 0x1000)
        .unwrap();
    context
        .memory
        .device_view()
        .read_untracked(cpu, &mut bytes)
        .unwrap();
    assert_eq!(u64::from_le_bytes(bytes[..8].try_into().unwrap()), 0);
    other
        .memory
        .device_view()
        .read_untracked(other_cpu, &mut bytes)
        .unwrap();
    assert_eq!(u64::from_le_bytes(bytes[..8].try_into().unwrap()), 0);
    other.reports.reset(CounterKind::SamplesPassed);
    let report = native
        .renderer
        .register_counter_report(CounterKind::SamplesPassed, || {
            context.reports.enqueue(
                &context,
                CounterKind::SamplesPassed,
                0x1000,
                Structure::FourWords,
                3,
                1.0,
            )
        })
        .unwrap();
    report.submit().unwrap();
    native.renderer.flush_pending_query().unwrap();
    context
        .reports
        .flush(&context, &context.current_address_space(), 0x1000)
        .unwrap();
    context
        .memory
        .device_view()
        .read_untracked(cpu, &mut bytes)
        .unwrap();
    assert_eq!(u64::from_le_bytes(bytes[..8].try_into().unwrap()), 0);
    let report = native
        .renderer
        .register_counter_report(CounterKind::TransformFeedbackPrimitivesWritten, || {
            context.reports.enqueue(
                &context,
                CounterKind::TransformFeedbackPrimitivesWritten,
                0x1000,
                Structure::FourWords,
                4,
                1.0,
            )
        })
        .unwrap();
    report.submit().unwrap();
    native.renderer.flush_pending_query().unwrap();
    context
        .reports
        .flush(&context, &context.current_address_space(), 0x1000)
        .unwrap();
    context
        .memory
        .device_view()
        .read_untracked(cpu, &mut bytes)
        .unwrap();
    assert_eq!(u64::from_le_bytes(bytes[..8].try_into().unwrap()), 0);

    let report = native
        .renderer
        .register_counter_report(CounterKind::SamplesPassed, || {
            context.reports.enqueue(
                &context,
                CounterKind::SamplesPassed,
                0x1000,
                Structure::FourWords,
                5,
                1.0,
            )
        })
        .unwrap();
    drop(report);
    assert!(
        context
            .reports
            .flush(&context, &context.current_address_space(), 0x1000)
            .is_err()
    );
    let mut after_discard = [0; 16];
    context
        .memory
        .device_view()
        .read_untracked(cpu, &mut after_discard)
        .unwrap();
    assert_eq!(after_discard, bytes);

    runtime.shutdown();
    drop((
        other,
        other_memory,
        context,
        runtime,
        native,
        device,
        instance,
    ));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}
