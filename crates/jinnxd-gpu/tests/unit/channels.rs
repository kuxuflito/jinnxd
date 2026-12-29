#[path = "../common/mod.rs"]
mod common;
#[path = "../common/dispatch.rs"]
mod dispatch;
use crate::{ChannelError, GpuRuntime, MappingKind, SyncpointManager};
use dispatch::{Dispatcher, Method, Pass, RunMethods};
use std::{
    sync::{Arc, Mutex},
    time::Duration,
};

#[test]
fn wait_fetches_later_and_snapshots_preceding_proceed() {
    let (memory, cpu) = common::process(1);
    let runtime = Dispatcher::new(GpuRuntime::new());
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
    memory
        .retained_owner()
        .device_view()
        .write(cpu, &((4u32 << 29) | (11 << 16) | 0x100).to_le_bytes())
        .unwrap();
    let entry = 0x1000u64 | (1u64 << 42);
    runtime
        .submit_gpfifo(id, &[entry, entry | (1u64 << 63)])
        .unwrap();
    memory
        .retained_owner()
        .device_view()
        .write(cpu, &((4u32 << 29) | (22 << 16) | 0x100).to_le_bytes())
        .unwrap();
    let mut observed = Vec::new();
    runtime
        .run_methods(|_, _, action| {
            if let Method::Write { value, .. } = action {
                observed.push(value)
            }
            Ok(())
        })
        .unwrap();
    assert_eq!(observed, [11, 22]);
}
#[test]
fn contiguous_commands_read_guest_words_during_processing() {
    let (memory, cpu) = common::process(1);
    let runtime = Dispatcher::new(GpuRuntime::new());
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
    let immediate = |value: u32| (4u32 << 29) | (value << 16) | 0x100;
    let owner = memory.retained_owner();
    owner
        .device_view()
        .write(cpu, bytemuck::cast_slice(&[immediate(1), immediate(2)]))
        .unwrap();
    // A wait entry, which is not prefetched.
    runtime
        .submit_gpfifo(id, &[0x1000 | (2u64 << 42) | (1u64 << 63)])
        .unwrap();
    let mut observed = Vec::new();
    runtime
        .run_methods(|_, _, action| {
            if let Method::Write { value, .. } = action {
                // A guest write to a word the processor has not reached yet.
                if value == 1 {
                    owner
                        .device_view()
                        .write(cpu + 4, &immediate(3).to_le_bytes())
                        .unwrap();
                }
                observed.push(value)
            }
            Ok(())
        })
        .unwrap();
    assert_eq!(observed, [1, 3]);
}
#[test]
fn admission_fault_publishes_and_reserves_nothing() {
    let (memory, _) = common::process(1);
    let runtime = Dispatcher::new(GpuRuntime::new());
    let id = runtime
        .open_channel(memory.retained_owner(), crate::EntryFetch::Submission)
        .unwrap();
    let point = runtime.channel_syncpoint(id).unwrap();
    // The entry is fetched at submission from an unmapped GPU address.
    assert!(matches!(
        runtime.submit_gpfifo_with_host(id, &[0], &[0x1000 | (1u64 << 42)], &[], 2),
        Err(ChannelError::Memory(_))
    ));
    assert_eq!(runtime.syncpoints().max_value(point).unwrap(), 0);
    assert_eq!(
        runtime
            .run_methods(|_, _, _| panic!("rejected batch was dispatched"))
            .unwrap(),
        Pass::Idle
    );
}
#[test]
fn descriptor_read_fault_publishes_and_reserves_nothing() {
    let (memory, _) = common::process(1);
    let runtime = Dispatcher::new(GpuRuntime::new());
    let id = runtime
        .open_channel(memory.retained_owner(), crate::EntryFetch::Submission)
        .unwrap();
    let point = runtime.channel_syncpoint(id).unwrap();
    let words = [
        Ok(1u64 << 63),
        Err(ChannelError::Engine("descriptor read failed")),
    ];
    assert!(matches!(
        runtime.submit_gpfifo_with_host_words(id, &[0], words.into_iter(), &[0], 2),
        Err(ChannelError::Engine("descriptor read failed"))
    ));
    assert_eq!(runtime.syncpoints().max_value(point).unwrap(), 0);
    assert_eq!(
        runtime
            .run_methods(|_, _, _| panic!("failed submission was published"))
            .unwrap(),
        Pass::Idle
    );
}
#[test]
fn counter_signals_follow_writeback_in_issue_order() {
    let ordering = crate::synchronization::tests::ordering(Duration::from_secs(10));
    let observed = Arc::new(Mutex::new(Vec::new()));
    let first = ordering.report();
    let second = ordering.report();
    for n in [1, 2] {
        let observed = observed.clone();
        assert!(ordering.signal(move || observed.lock().unwrap().push(n)));
    }
    ordering.complete(second);
    assert!(observed.lock().unwrap().is_empty());
    ordering.complete(first);
    assert_eq!(*observed.lock().unwrap(), [1, 2]);
}
#[test]
fn counter_signal_callback_observes_report_bytes() {
    let (memory, cpu) = common::process(1);
    let ordering = crate::synchronization::tests::ordering(Duration::from_secs(10));
    let (runtime, _queue) = GpuRuntime::new_with_counter_ordering(ordering);
    let id = runtime
        .open_channel(memory.retained_owner(), crate::EntryFetch::Submission)
        .unwrap();
    let context = runtime.channel_context(id).unwrap();
    runtime
        .map_address_space(
            &context.address_space,
            0x1000,
            cpu,
            0x1000,
            MappingKind::PITCH,
        )
        .unwrap();
    context
        .memory
        .device_view()
        .write_untracked(cpu, &[0xff; 16])
        .unwrap();
    crate::counter_reports::tests::enqueue(
        &context.reports,
        &context,
        jinnxd_vulkan::graphics::CounterKind::SamplesPassed,
        5,
        0x1000,
        0x1234,
        1.0,
    )
    .unwrap();
    let observed = Arc::new(Mutex::new(None));
    let snapshot = observed.clone();
    let owner = context.memory.clone();
    context.counters.signal(move || {
        let mut bytes = [0; 16];
        owner.device_view().read_untracked(cpu, &mut bytes).unwrap();
        *snapshot.lock().unwrap() = Some(bytes);
    });
    context
        .reports
        .flush(&context, &context.current_address_space(), 0x1000)
        .unwrap();
    let bytes = observed
        .lock()
        .unwrap()
        .expect("report completion must release the signal");
    assert_eq!(u64::from_le_bytes(bytes[..8].try_into().unwrap()), 5);
    assert_eq!(u64::from_le_bytes(bytes[8..].try_into().unwrap()), 0x1234);
}

#[test]
fn syncpoint_callbacks_can_reenter_and_cancel() {
    let manager = SyncpointManager::default();
    let id = manager.allocate(false).unwrap();
    manager.reserve(id, 2).unwrap();
    let value = Arc::new(Mutex::new(0));
    let result = value.clone();
    let reentrant = manager.clone();
    let _waiter = manager
        .register(id, 1, move || {
            *result.lock().unwrap() = reentrant.value(id).unwrap()
        })
        .unwrap();
    let cancelled = manager
        .register(id, 2, || panic!("cancelled waiter"))
        .unwrap();
    drop(cancelled);
    assert_eq!(manager.increment(id).unwrap(), 1);
    assert_eq!(*value.lock().unwrap(), 1);
    assert_eq!(manager.increment(id).unwrap(), 2);
}
#[test]
fn interrupted_queue_resumes_without_consuming_input() {
    let (memory, _) = common::process(1);
    let runtime = Dispatcher::new(GpuRuntime::new());
    let id = runtime
        .open_channel(memory.retained_owner(), crate::EntryFetch::Submission)
        .unwrap();
    runtime.enqueue_host_commands(id, &[0]).unwrap();
    runtime.interrupt();
    assert_eq!(
        runtime
            .run_methods(|_, _, _| panic!("interrupted"))
            .unwrap(),
        Pass::Interrupted
    );
    assert_eq!(runtime.run_methods(|_, _, _| Ok(())).unwrap(), Pass::Idle);
}

#[test]
fn shutdown_during_dispatch_retires_without_underflow() {
    let (memory, _) = common::process(1);
    let runtime = Dispatcher::new(GpuRuntime::new());
    let id = runtime
        .open_channel(memory.retained_owner(), crate::EntryFetch::Submission)
        .unwrap();
    runtime
        .enqueue_host_commands(id, &[(4 << 29) | (11 << 16) | 0x100])
        .unwrap();
    let (started_tx, started_rx) = std::sync::mpsc::channel();
    let (resume_tx, resume_rx) = std::sync::mpsc::channel();
    let runner = runtime.clone();
    let worker = std::thread::spawn(move || {
        runner.run_methods(|_, _, action| {
            if matches!(action, Method::Write { .. }) {
                started_tx.send(()).unwrap();
                resume_rx.recv().unwrap();
            }
            Ok(())
        })
    });
    started_rx.recv_timeout(Duration::from_secs(2)).unwrap();
    runtime.shutdown();
    resume_tx.send(()).unwrap();
    assert_eq!(worker.join().unwrap().unwrap(), Pass::Idle);
    assert_eq!(
        runtime
            .run_methods(|_, _, _| panic!("shutdown dispatch"))
            .unwrap(),
        Pass::Idle
    );
}
#[test]
fn held_signal_timeout_runs_without_new_commands() {
    let ordering = crate::synchronization::tests::ordering(Duration::from_millis(10));
    let _report = ordering.report();
    let (tx, rx) = std::sync::mpsc::channel();
    ordering.signal(move || tx.send(()).unwrap());
    rx.recv_timeout(Duration::from_secs(2)).unwrap();
}
#[test]
fn hardware_and_cpu_increment_have_distinct_maximum_updates() {
    let manager = SyncpointManager::default();
    assert!(manager.is_client_managed(26).unwrap());
    manager.increment(26).unwrap();
    assert_eq!(manager.max_value(26).unwrap(), 0);
    manager.increment_cpu(26).unwrap();
    assert_eq!(manager.max_value(26).unwrap(), 1);
    let ids: Vec<_> = (0..40).map(|_| manager.allocate(false).unwrap()).collect();
    assert!(!ids.contains(&26));
    assert!(!ids.contains(&27));
}

#[test]
fn released_client_points_reset_max_but_keep_hardware_value() {
    let manager = SyncpointManager::default();
    let id = manager.allocate(true).unwrap();
    manager.reserve(id, 7).unwrap();
    manager.increment(id).unwrap();
    manager.release(id).unwrap();
    assert!(!manager.is_client_managed(id).unwrap());
    assert_eq!(manager.max_value(id).unwrap(), 1);
    assert_eq!(manager.value(id).unwrap(), 1);
    assert_eq!(manager.allocate(false).unwrap(), id);
}

#[test]
fn prefetched_command_tracking_can_reenter_gpu_mapping() {
    let (memory, cpu) = common::process(2);
    let runtime = Dispatcher::new(GpuRuntime::new());
    let id = runtime
        .open_channel(memory.retained_owner(), crate::EntryFetch::Submission)
        .unwrap();
    let context = runtime.channel_context(id).unwrap();
    runtime
        .map_address_space(
            &context.address_space,
            0x1000,
            cpu,
            0x1000,
            MappingKind::PITCH,
        )
        .unwrap();
    context
        .memory
        .device_view()
        .write(cpu, &((4u32 << 29) | (11 << 16) | 0x100).to_le_bytes())
        .unwrap();
    context
        .memory
        .device_view()
        .write(
            cpu + 0x1000,
            &((4u32 << 29) | (22 << 16) | 0x100).to_le_bytes(),
        )
        .unwrap();
    let tracking = context
        .memory
        .begin_tracking(cpu, 4, 0, jinnxd_memory::RegionFlags::NONE)
        .unwrap();
    let maps = context.address_space.clone();
    let owner = runtime.clone();
    tracking
        .register_action(Some(std::sync::Arc::new(move |_, _| {
            assert!(
                maps.try_lock().is_ok(),
                "mapping lock held during command read callback"
            );
            owner
                .map_address_space(&maps, 0x1000, cpu + 0x1000, 0x1000, MappingKind::PITCH)
                .unwrap();
        })))
        .unwrap();
    runtime.submit_gpfifo(id, &[0x1000 | (1u64 << 42)]).unwrap();
    let mut values = Vec::new();
    runtime
        .run_methods(|_, _, action| {
            if let Method::Write { value, .. } = action {
                values.push(value)
            }
            Ok(())
        })
        .unwrap();
    assert_eq!(values, [11]);
}
#[test]
fn report_remap_cancels_writeback_outside_gpu_map_lock() {
    use jinnxd_vulkan::graphics::CounterKind;
    let (memory, cpu) = common::process(2);
    let runtime = Dispatcher::new(GpuRuntime::new());
    let id = runtime
        .open_channel(memory.retained_owner(), crate::EntryFetch::Submission)
        .unwrap();
    let context = runtime.channel_context(id).unwrap();
    runtime
        .map_address_space(
            &context.address_space,
            0x1000,
            cpu,
            0x1000,
            MappingKind::PITCH,
        )
        .unwrap();
    context
        .memory
        .device_view()
        .write(cpu, &[0xff; 16])
        .unwrap();
    context
        .memory
        .device_view()
        .write(cpu + 0x1000, &[0xee; 16])
        .unwrap();
    let tracking = context
        .memory
        .begin_tracking(cpu, 16, 0, jinnxd_memory::RegionFlags::NONE)
        .unwrap();
    let maps = context.address_space.clone();
    let owner = runtime.clone();
    tracking
        .register_action(Some(std::sync::Arc::new(move |_, _| {
            assert!(
                maps.try_lock().is_ok(),
                "mapping lock held during counter write callback"
            );
            owner
                .map_address_space(&maps, 0x1000, cpu + 0x1000, 0x1000, MappingKind::PITCH)
                .unwrap();
        })))
        .unwrap();
    crate::counter_reports::tests::enqueue(
        &context.reports,
        &context,
        CounterKind::SamplesPassed,
        0,
        0x1000,
        0x1234,
        1.0,
    )
    .unwrap();
    context
        .reports
        .flush(&context, &context.current_address_space(), 0x1000)
        .unwrap();
    let mut old = [0; 16];
    let mut new = [0; 16];
    let view = context.memory.device_view();
    view.read_untracked(cpu, &mut old).unwrap();
    view.read_untracked(cpu + 0x1000, &mut new).unwrap();
    assert_eq!(old, [0xff; 16]);
    assert_eq!(new, [0xee; 16]);
    // A report callback may request close and reach the next dispatch's Destroy
    // boundary before the mapped write begins. Retire the result once and fault.
    let closed_id = runtime
        .open_channel(memory.retained_owner(), crate::EntryFetch::Submission)
        .unwrap();
    let closed_context = runtime.channel_context(closed_id).unwrap();
    runtime
        .map_address_space(
            &closed_context.address_space,
            0x1000,
            cpu + 0x1000,
            0x1000,
            MappingKind::PITCH,
        )
        .unwrap();
    let completed = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let observed = completed.clone();
    closed_context
        .counters
        .signal(move || observed.store(true, std::sync::atomic::Ordering::Release));
    let tracking = closed_context
        .memory
        .begin_tracking(cpu + 0x1000, 16, 0, jinnxd_memory::RegionFlags::NONE)
        .unwrap();
    let maps = closed_context.address_space.clone();
    let owner = runtime.clone();
    tracking
        .register_action(Some(std::sync::Arc::new(move |_, _| {
            assert!(maps.try_lock().is_ok());
            owner.close_channel(closed_id).unwrap();
            assert_eq!(owner.run_methods(|_, _, _| Ok(())).unwrap(), Pass::Idle);
        })))
        .unwrap();
    crate::counter_reports::tests::enqueue(
        &closed_context.reports,
        &closed_context,
        CounterKind::SamplesPassed,
        5,
        0x1000,
        0x5678,
        1.0,
    )
    .unwrap();
    assert!(matches!(
        closed_context.reports.flush(
            &closed_context,
            &closed_context.current_address_space(),
            0x1000
        ),
        Err(ChannelError::Closed)
    ));
    assert!(completed.load(std::sync::atomic::Ordering::Acquire));
    let view = context.memory.device_view();
    view.read_untracked(cpu + 0x1000, &mut new).unwrap();
    assert_eq!(new, [0xee; 16]);
}
#[test]
fn fifo_semaphore_tracking_does_not_hold_gpu_map_lock() {
    let (memory, cpu) = common::process(1);
    let runtime = Dispatcher::new(GpuRuntime::new());
    let id = runtime
        .open_channel(memory.retained_owner(), crate::EntryFetch::Submission)
        .unwrap();
    let context = runtime.channel_context(id).unwrap();
    runtime
        .map_address_space(
            &context.address_space,
            0x1000,
            cpu,
            0x1000,
            MappingKind::PITCH,
        )
        .unwrap();
    let tracking = context
        .memory
        .begin_tracking(cpu, 4, 0, jinnxd_memory::RegionFlags::NONE)
        .unwrap();
    let maps = context.address_space.clone();
    tracking
        .register_action(Some(std::sync::Arc::new(move |_, _| {
            assert!(
                maps.try_lock().is_ok(),
                "mapping lock held during semaphore write callback"
            );
        })))
        .unwrap();
    runtime
        .enqueue_host_commands(
            id,
            &[(1 << 29) | (4 << 16) | 4, 0, 0x1000, 0xabcdef, 0x1000002],
        )
        .unwrap();
    runtime.run_methods(|_, _, _| Ok(())).unwrap();
    let mut bytes = [0; 4];
    context
        .memory
        .device_view()
        .read_untracked(cpu, &mut bytes)
        .unwrap();
    assert_eq!(u32::from_le_bytes(bytes), 0xabcdef);
}

#[test]
fn fifo_syncpoint_wait_does_not_complete_on_timeout() {
    use std::sync::atomic::Ordering;
    let (memory, _) = common::process(1);
    let runtime = Dispatcher::new(GpuRuntime::new());
    let first = runtime
        .open_channel(memory.retained_owner(), crate::EntryFetch::Submission)
        .unwrap();
    let second = runtime
        .open_channel(memory.retained_owner(), crate::EntryFetch::Submission)
        .unwrap();
    let a = runtime.channel_context(first).unwrap();
    let b = runtime.channel_context(second).unwrap();
    let point = runtime.channel_syncpoint(first).unwrap();
    runtime
        .enqueue_host_commands(first, &[0x2001001c, 2, 0x2001001d, point << 8])
        .unwrap();
    let incrementer = {
        let runtime = runtime.clone();
        let sequence = a.sequence.clone();
        std::thread::spawn(move || {
            for _ in 0..2 {
                std::thread::sleep(Duration::from_millis(20));
                assert_eq!(sequence.load(Ordering::Acquire), 0, "the wait is not done");
                runtime.syncpoints().increment(point).unwrap();
            }
        })
    };
    let start = std::time::Instant::now();
    assert_eq!(runtime.run_methods(|_, _, _| Ok(())).unwrap(), Pass::Idle);
    assert!(start.elapsed() < Duration::from_secs(1));
    incrementer.join().unwrap();
    assert_eq!(a.sequence.load(Ordering::Acquire), 1);
    assert_eq!(b.sequence.load(Ordering::Acquire), 1);
    runtime
        .enqueue_host_commands(first, &[0x2001001c, 3, 0x2001001d, point << 8])
        .unwrap();
    let incrementer = {
        let runtime = runtime.clone();
        let sequence = a.sequence.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(1500));
            let before_increment = sequence.load(Ordering::Acquire);
            runtime.syncpoints().increment(point).unwrap();
            before_increment
        })
    };
    assert_eq!(runtime.run_methods(|_, _, _| Ok(())).unwrap(), Pass::Idle);
    assert_eq!(incrementer.join().unwrap(), 1);
    assert_eq!(a.sequence.load(Ordering::Acquire), 2);
}

/// An immediate 3D method write of `value`, which tests observe in order.
fn immediate_write(value: u32) -> u32 {
    (4 << 29) | (value << 16) | 0x100
}

/// Values of the 3D method writes of a run, with their channels.
fn observed_writes(
    runtime: &Dispatcher,
    mut each: impl FnMut(crate::ChannelId),
) -> (Pass, Vec<(crate::ChannelId, u32)>) {
    let mut observed = Vec::new();
    let pass = runtime
        .run_methods(|id, _, action| {
            if let Method::Write {
                engine: crate::Engine::Threed,
                value,
                ..
            } = action
            {
                observed.push((id, value));
                each(id);
            }
            Ok(())
        })
        .unwrap();
    (pass, observed)
}

#[test]
fn waiting_channel_lets_others_run_and_resumes_in_place() {
    let (memory, cpu) = common::process(1);
    let runtime = Dispatcher::new(GpuRuntime::new());
    let first = runtime
        .open_channel(memory.retained_owner(), crate::EntryFetch::Submission)
        .unwrap();
    let second = runtime
        .open_channel(memory.retained_owner(), crate::EntryFetch::Submission)
        .unwrap();
    let point = runtime.channel_syncpoint(first).unwrap();
    let context = runtime.channel_context(first).unwrap();
    context
        .address_space
        .lock()
        .unwrap()
        .map(0x1000, cpu, 0x1000, MappingKind::PITCH)
        .unwrap();
    // The first channel's guest entry, read in place at dispatch, waits in
    // the middle of a packet for an increment that only the second channel's
    // later buffer makes. The packet's last word looks like a write header
    // but is register data.
    let words = [
        immediate_write(10),
        0x2003001c,
        1,
        point << 8,
        immediate_write(99),
        immediate_write(11),
    ];
    let owner = memory.retained_owner();
    let view = owner.device_view();
    view.write(cpu, bytemuck::cast_slice(&words)).unwrap();
    let entry = 0x1000 | ((words.len() as u64) << 42) | (1 << 63);
    runtime.submit_gpfifo(first, &[entry]).unwrap();
    runtime
        .enqueue_host_commands(second, &[0x2001001d, (point << 8) | 1, immediate_write(22)])
        .unwrap();
    let start = std::time::Instant::now();
    // The rest of the parked entry runs from the words read when it parked.
    let last = cpu + 4 * (words.len() as u64 - 1);
    let (pass, observed) = observed_writes(&runtime, |id| {
        if id == second {
            view.write(last, &immediate_write(66).to_le_bytes())
                .unwrap();
        }
    });
    assert!(start.elapsed() < Duration::from_secs(1));
    assert_eq!(pass, Pass::Idle);
    assert_eq!(observed, [(first, 10), (second, 22), (first, 11)]);
}

/// Buffers of several channels run in submission order: a channel's later
/// buffer waits for another channel's buffer submitted before it.
#[test]
fn channels_run_in_submission_order() {
    let (memory, _) = common::process(1);
    let runtime = Dispatcher::new(GpuRuntime::new());
    let first = runtime
        .open_channel(memory.retained_owner(), crate::EntryFetch::Submission)
        .unwrap();
    let second = runtime
        .open_channel(memory.retained_owner(), crate::EntryFetch::Submission)
        .unwrap();
    for (channel, value) in [(first, 1), (second, 21), (first, 2)] {
        runtime
            .enqueue_host_commands(channel, &[immediate_write(value)])
            .unwrap();
    }
    let (_, observed) = observed_writes(&runtime, |_| {});
    assert_eq!(observed, [(first, 1), (second, 21), (first, 2)]);
}

#[test]
fn parked_channel_outlives_interrupts_and_drops_on_close() {
    let (memory, _) = common::process(1);
    let runtime = Dispatcher::new(GpuRuntime::new());
    let id = runtime
        .open_channel(memory.retained_owner(), crate::EntryFetch::Submission)
        .unwrap();
    let context = runtime.channel_context(id).unwrap();
    let point = runtime.channel_syncpoint(id).unwrap();
    let after = |delay, action: fn(&Dispatcher, crate::ChannelId)| {
        let runtime = runtime.clone();
        std::thread::spawn(move || {
            std::thread::sleep(delay);
            action(&runtime, id);
        })
    };
    runtime
        .enqueue_host_commands(id, &[0x2002001c, 1, point << 8, immediate_write(11)])
        .unwrap();
    // An interrupt ends the pass while the channel is parked.
    let interrupter = after(Duration::from_millis(20), |runtime, _| runtime.interrupt());
    let start = std::time::Instant::now();
    let (pass, observed) = observed_writes(&runtime, |_| {});
    interrupter.join().unwrap();
    assert!(start.elapsed() < Duration::from_secs(1));
    assert_eq!((pass, observed), (Pass::Interrupted, vec![]));
    // The next pass resumes the parked buffer once the wait can end.
    runtime.syncpoints().increment(point).unwrap();
    assert_eq!(
        observed_writes(&runtime, |_| {}),
        (Pass::Idle, vec![(id, 11)])
    );
    // Closing a parked channel ends the pass; the next one drops the rest of
    // its buffer.
    runtime
        .enqueue_host_commands(id, &[0x2002001c, 2, point << 8, immediate_write(12)])
        .unwrap();
    let closer = after(Duration::from_millis(20), |runtime, id| {
        runtime.close_channel(id).unwrap()
    });
    let start = std::time::Instant::now();
    let (pass, observed) = observed_writes(&runtime, |_| {});
    closer.join().unwrap();
    assert!(start.elapsed() < Duration::from_secs(1));
    assert_eq!((pass, observed), (Pass::Interrupted, vec![]));
    assert_eq!(observed_writes(&runtime, |_| {}), (Pass::Idle, vec![]));
    assert!(context.is_destroyed());
}

#[test]
fn held_fifo_signal_publishes_one_host_sync() {
    let (memory, _) = common::process(1);
    let runtime = Dispatcher::new(GpuRuntime::new());
    let id = runtime
        .open_channel(memory.retained_owner(), crate::EntryFetch::Submission)
        .unwrap();
    let context = runtime.channel_context(id).unwrap();
    let report = context.counters.report();
    let point = runtime.channel_syncpoint(id).unwrap();
    let words = [(1 << 29) | (1 << 16) | (0x74 / 4), (point << 8) | 1];
    runtime
        .submit_gpfifo_with_host(id, &words, &[], &[], 0)
        .unwrap();
    let mut increments = 0;
    let mut publications = 0;
    assert_eq!(
        runtime
            .run_methods(|_, _, action| {
                match action {
                    Method::SyncpointIncrement { .. } => increments += 1,
                    Method::HostSync { .. } => publications += 1,
                    _ => {}
                }
                Ok(())
            })
            .unwrap(),
        Pass::Idle
    );
    assert_eq!((increments, publications), (1, 1));
    // The signal is retained by renderer-wide counter ordering until its
    // report completes, which delivers it exactly once.
    assert_eq!(context.syncpoints.value(point).unwrap(), 0);
    context.counters.complete(report);
    assert_eq!(context.syncpoints.value(point).unwrap(), 1);
}

#[test]
fn retained_buffer_observes_reentrant_bind_submit_and_close() {
    let (memory, _) = common::process(1);
    let runtime = Dispatcher::new(GpuRuntime::new());
    let first = runtime
        .open_channel(memory.retained_owner(), crate::EntryFetch::Submission)
        .unwrap();
    let second = runtime
        .open_channel(memory.retained_owner(), crate::EntryFetch::Submission)
        .unwrap();
    let replacement = Arc::new(Mutex::new(crate::GpuAddressSpace::default()));
    runtime
        .enqueue_host_commands(first, &[(1 << 29) | (3 << 16) | 0x100, 11, 22, 33])
        .unwrap();
    let mut observed = Vec::new();
    assert_eq!(
        runtime
            .run_methods(|id, context, action| {
                if let Method::Write { value, .. } = action {
                    observed.push((id, value));
                    match value {
                        11 => {
                            runtime
                                .bind_address_space(first, replacement.clone())
                                .unwrap();
                            runtime
                                .enqueue_host_commands(second, &[(4 << 29) | (44 << 16) | 0x100])
                                .unwrap();
                        }
                        22 => {
                            assert!(Arc::ptr_eq(&context.current_address_space(), &replacement));
                            runtime.close_channel(first).unwrap();
                        }
                        _ => {}
                    }
                }
                Ok(())
            })
            .unwrap(),
        Pass::Idle
    );
    assert_eq!(
        observed,
        [(first, 11), (first, 22), (first, 33), (second, 44)]
    );
}

#[test]
fn interrupt_requested_by_method_waits_for_final_buffer_flush() {
    let (memory, _) = common::process(1);
    let runtime = Dispatcher::new(GpuRuntime::new());
    let id = runtime
        .open_channel(memory.retained_owner(), crate::EntryFetch::Submission)
        .unwrap();
    runtime
        .enqueue_host_commands(id, &[(1 << 29) | (2 << 16) | 0x100, 11, 22])
        .unwrap();
    runtime
        .enqueue_host_commands(id, &[(4 << 29) | (33 << 16) | 0x100])
        .unwrap();
    let mut values = Vec::new();
    let mut flushed = false;
    assert_eq!(
        runtime
            .run_methods(|_, _, action| {
                match action {
                    Method::Write { value, .. } => {
                        values.push(value);
                        runtime.interrupt();
                    }
                    Method::FlushUniformBuffer => flushed = true,
                    _ => {}
                }
                Ok(())
            })
            .unwrap(),
        Pass::Interrupted
    );
    assert_eq!(values, [11, 22]);
    assert!(flushed);
}

#[test]
fn memory_selection_after_reentrant_tracking_uses_live_binding() {
    let (memory, cpu) = common::process(2);
    let (runtime, _queue) = GpuRuntime::new();
    let id = runtime
        .open_channel(memory.retained_owner(), crate::EntryFetch::Submission)
        .unwrap();
    let context = runtime.channel_context(id).unwrap();
    runtime
        .map_address_space(
            &context.address_space,
            0x1000,
            cpu,
            0x1000,
            MappingKind::PITCH,
        )
        .unwrap();
    let replacement = Arc::new(Mutex::new(crate::GpuAddressSpace::default()));
    runtime
        .map_address_space(
            &replacement,
            0x1000,
            cpu + 0x1000,
            0x1000,
            MappingKind::PITCH,
        )
        .unwrap();
    let view = context.memory.device_view();
    view.write(cpu, &11u32.to_le_bytes()).unwrap();
    view.write(cpu + 0x1000, &22u32.to_le_bytes()).unwrap();
    let owner = runtime.clone();
    let tracking = context
        .memory
        .begin_tracking(cpu, 4, 0, jinnxd_memory::RegionFlags::NONE)
        .unwrap();
    tracking
        .register_action(Some(std::sync::Arc::new(move |_, _| {
            owner.bind_address_space(id, replacement.clone()).unwrap();
        })))
        .unwrap();
    // The first operation keeps its selected mapping through the callback;
    // the next operation in the same method resolves the exchanged binding.
    let first = context
        .current_address_space()
        .lock()
        .unwrap()
        .translate(0x1000)
        .unwrap();
    let mut bytes = [0; 4];
    view.read_tracked(first, &mut bytes).unwrap();
    assert_eq!(u32::from_le_bytes(bytes), 11);
    let second = context
        .current_address_space()
        .lock()
        .unwrap()
        .translate(0x1000)
        .unwrap();
    view.read_untracked(second, &mut bytes).unwrap();
    assert_eq!(u32::from_le_bytes(bytes), 22);
}

#[test]
fn fifo_memory_access_does_not_wait_for_mapping_writer_lock() {
    let (memory, cpu) = common::process(1);
    let runtime = Dispatcher::new(GpuRuntime::new());
    let id = runtime
        .open_channel(memory.retained_owner(), crate::EntryFetch::Submission)
        .unwrap();
    let context = runtime.channel_context(id).unwrap();
    runtime
        .map_address_space(
            &context.address_space,
            0x1000,
            cpu,
            0x1000,
            MappingKind::PITCH,
        )
        .unwrap();
    runtime
        .enqueue_host_commands(
            id,
            &[(1 << 29) | (4 << 16) | 4, 0, 0x1000, 0xabcdef, 0x1000002],
        )
        .unwrap();
    let writer = context.address_space.lock().unwrap();
    let (sent, received) = std::sync::mpsc::channel();
    let worker = std::thread::spawn(move || {
        runtime
            .bind_address_space(id, runtime.channel_context(id).unwrap().address_space)
            .unwrap();
        sent.send(runtime.run_methods(|_, _, _| Ok(()))).unwrap();
    });
    let completed = received.recv_timeout(Duration::from_secs(2));
    drop(writer);
    worker.join().unwrap();
    assert_eq!(
        completed
            .expect("memory access waited for mapping writer")
            .unwrap(),
        Pass::Idle
    );
    let mut bytes = [0; 4];
    context
        .memory
        .device_view()
        .read_untracked(cpu, &mut bytes)
        .unwrap();
    assert_eq!(u32::from_le_bytes(bytes), 0xabcdef);
}

#[test]
fn close_drains_queued_buffers_and_rejects_new_work() {
    let (memory, _) = common::process(1);
    let runtime = Dispatcher::new(GpuRuntime::new());
    let id = runtime
        .open_channel(memory.retained_owner(), crate::EntryFetch::Submission)
        .unwrap();
    let context = runtime.channel_context(id).unwrap();
    for value in [11, 22] {
        runtime
            .enqueue_host_commands(id, &[(4 << 29) | (value << 16) | 0x100])
            .unwrap();
    }
    let mut values = Vec::new();
    let mut flushes = 0;
    assert_eq!(
        runtime
            .run_methods(|_, _, action| {
                match action {
                    Method::Write { value, .. } => {
                        values.push(value);
                        if value == 11 {
                            runtime.close_channel(id).unwrap();
                            assert!(matches!(
                                runtime.enqueue_host_commands(id, &[0]),
                                Err(ChannelError::InvalidChannel)
                            ));
                        }
                    }
                    Method::FlushUniformBuffer => flushes += 1,
                    _ => {}
                }
                Ok(())
            })
            .unwrap(),
        Pass::Idle
    );
    assert_eq!(values, [11, 22]);
    assert_eq!(flushes, 2);
    // Deferred destruction runs at the next command pass.
    assert!(!context.is_destroyed());
    assert_eq!(
        runtime.run_methods(|_, _, _| unreachable!()).unwrap(),
        Pass::Idle
    );
    assert!(context.is_destroyed());
}

#[test]
fn competing_binds_keep_writer_and_fifo_on_same_owner() {
    let (memory, cpu) = common::process(2);
    let runtime = Dispatcher::new(GpuRuntime::new());
    let id = runtime
        .open_channel(memory.retained_owner(), crate::EntryFetch::Submission)
        .unwrap();
    let a = runtime.channel_context(id).unwrap().address_space;
    let b = Arc::new(Mutex::new(crate::GpuAddressSpace::default()));
    for (space, physical) in [(&a, cpu), (&b, cpu + 0x1000)] {
        runtime
            .map_address_space(space, 0x1000, physical, 0x1000, MappingKind::PITCH)
            .unwrap();
    }
    let barrier = Arc::new(std::sync::Barrier::new(3));
    let mut mismatches = Vec::new();
    std::thread::scope(|scope| {
        for space in [&a, &b] {
            let runtime = &runtime;
            let barrier = &barrier;
            scope.spawn(move || {
                for _ in 0..1000 {
                    barrier.wait();
                    for _ in 0..8 {
                        runtime.bind_address_space(id, space.clone()).unwrap();
                    }
                    barrier.wait();
                }
            });
        }
        for _ in 0..1000 {
            barrier.wait();
            barrier.wait();
            // Publishers are parked until the next round. Compare the public
            // owner and actual FIFO read selection without a concurrent rebind.
            let context = runtime.channel_context(id).unwrap();
            let owners_agree =
                Arc::ptr_eq(&context.address_space, &context.current_address_space());
            let expected = if Arc::ptr_eq(&context.address_space, &a) {
                11
            } else {
                22
            };
            for (physical, value) in [(cpu, 11u32), (cpu + 0x1000, 22u32)] {
                let command = (4u32 << 29) | (value << 16) | 0x100;
                memory
                    .retained_owner()
                    .device_view()
                    .write(physical, &command.to_le_bytes())
                    .unwrap();
            }
            runtime.submit_gpfifo(id, &[0x1000 | (1u64 << 42)]).unwrap();
            let mut observed = Vec::new();
            runtime
                .run_methods(|_, _, action| {
                    if let Method::Write { value, .. } = action {
                        observed.push(value);
                    }
                    Ok(())
                })
                .unwrap();
            if !owners_agree || observed != [expected] {
                mismatches.push((owners_agree, expected, observed));
            }
        }
    });
    assert!(mismatches.is_empty(), "binding mismatches: {mismatches:?}");
}

/// A queue allocation failure is an allocation error, not
/// backpressure that a caller would retry, and queues nothing.
#[test]
fn queue_allocation_failure_leaves_queue_empty() {
    struct Huge;
    impl Iterator for Huge {
        type Item = Result<u64, ChannelError>;
        fn next(&mut self) -> Option<Self::Item> {
            unreachable!("the queue is reserved before entries are read")
        }
        fn size_hint(&self) -> (usize, Option<usize>) {
            (usize::MAX / 8, Some(usize::MAX / 8))
        }
    }
    impl ExactSizeIterator for Huge {}
    let (memory, _) = common::process(1);
    let runtime = Dispatcher::new(GpuRuntime::new());
    let id = runtime
        .open_channel(memory.retained_owner(), crate::EntryFetch::Submission)
        .unwrap();
    let result = runtime.submit_gpfifo_with_host_words(id, &[0x2001001c, 0], Huge, &[], 1);
    assert!(
        matches!(result, Err(ChannelError::Allocation(_))),
        "{result:?}"
    );
    let mut actions = 0;
    assert_eq!(
        runtime
            .run_methods(|_, _, _| {
                actions += 1;
                Ok(())
            })
            .unwrap(),
        Pass::Idle
    );
    assert_eq!(actions, 0);
}

#[test]
fn counter_ordering_switch_keeps_writeback_and_bypasses_waits() {
    const CHILD: &str = "JINNXD_COUNTER_ORDERING_TEST_CHILD";
    if let Ok(mode) = std::env::var(CHILD) {
        let disabled = mode == "disabled";
        let mut observations = Vec::new();
        for incomplete in [false, true] {
            let (memory, cpu) = common::process(1);
            // The production constructor reads the switch; a long timeout
            // prevents scheduler delays from masquerading as immediate signals.
            let ordering = crate::synchronization::tests::ordering(Duration::from_secs(3600));
            let runtime = Dispatcher::new(GpuRuntime::new_with_counter_ordering(ordering));
            let id = runtime
                .open_channel(memory.retained_owner(), crate::EntryFetch::Submission)
                .unwrap();
            let context = runtime.channel_context(id).unwrap();
            runtime
                .map_address_space(
                    &context.address_space,
                    0x1000,
                    cpu,
                    0x1000,
                    MappingKind::PITCH,
                )
                .unwrap();
            let point = runtime.channel_syncpoint(id).unwrap();
            runtime
                .enqueue_host_commands(
                    id,
                    &[
                        (1 << 29) | (1 << 16) | 0x100,
                        7,
                        (1 << 29) | (1 << 16) | (0x74 / 4),
                        (point << 8) | 1,
                        (1 << 29) | (4 << 16) | 4,
                        0,
                        0x1000,
                        0xabcdef,
                        0x1000002,
                    ],
                )
                .unwrap();
            let mut registered = false;
            assert_eq!(
                runtime
                    .run_methods(|_, _, action| {
                        if matches!(
                            action,
                            Method::Write {
                                byte_offset: 0x400,
                                ..
                            }
                        ) {
                            assert!(!registered);
                            registered = true;
                            if incomplete {
                                // A report whose value never arrives holds later signals.
                                context.counters.report();
                            } else {
                                crate::counter_reports::tests::enqueue(
                                    &context.reports,
                                    &context,
                                    jinnxd_vulkan::graphics::CounterKind::SamplesPassed,
                                    5,
                                    0x1010,
                                    0x1234,
                                    1.0,
                                )
                                .unwrap();
                            }
                        }
                        Ok(())
                    })
                    .unwrap(),
                Pass::Idle
            );
            assert!(registered);
            let mut semaphore = [0; 4];
            context
                .memory
                .device_view()
                .read_untracked(cpu, &mut semaphore)
                .unwrap();
            if !incomplete {
                context
                    .reports
                    .flush(&context, &context.current_address_space(), 0x1010)
                    .unwrap();
                let mut report = [0; 16];
                context
                    .memory
                    .device_view()
                    .read_untracked(cpu + 16, &mut report)
                    .unwrap();
                assert_eq!(u64::from_le_bytes(report[..8].try_into().unwrap()), 5);
                assert_eq!(u64::from_le_bytes(report[8..].try_into().unwrap()), 0x1234);
                assert_eq!(context.syncpoints.value(point).unwrap(), 1);
                context
                    .memory
                    .device_view()
                    .read_untracked(cpu, &mut semaphore)
                    .unwrap();
                assert_eq!(u32::from_le_bytes(semaphore), 0xabcdef);
            }
            observations.push((
                incomplete,
                context.syncpoints.value(point).unwrap(),
                u32::from_le_bytes(semaphore),
            ));
            context.counters.cancel_signals();
        }
        let expected = if disabled { (1, 0xabcdef) } else { (0, 0) };
        assert_eq!(
            observations,
            vec![(false, 1, 0xabcdef), (true, expected.0, expected.1),],
            "both report paths must obey the process switch"
        );
        return;
    }
    let mut failures = Vec::new();
    for value in [
        None,
        Some("0"),
        Some(""),
        Some("1"),
        Some("00"),
        Some("false"),
    ] {
        let mut child = std::process::Command::new(std::env::current_exe().unwrap());
        child
            .args([
                "--exact",
                "channel::channels_tests::counter_ordering_switch_keeps_writeback_and_bypasses_waits",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(
                CHILD,
                if value == Some("0") {
                    "disabled"
                } else {
                    "enabled"
                },
            )
            .env_remove("JINNXD_COUNTER_ORDERING");
        if let Some(value) = value {
            child.env("JINNXD_COUNTER_ORDERING", value);
        }
        if !child.status().unwrap().success() {
            failures.push(value);
        }
    }
    assert!(failures.is_empty(), "switch scenarios failed: {failures:?}");
}

/// Switch 2 Host semaphores through the channel queue.
mod ampere_semaphores {
    use super::{common, dispatch};
    use crate::{ChannelId, GpuArchitecture, GpuRuntime, MappingKind};
    use dispatch::{Dispatcher, Method, Pass, RunMethods};
    use std::time::{Duration, Instant};

    const GPU: u64 = 0x1000;
    const ACQUIRE_EQUAL: u32 = 0;
    const RELEASE: u32 = 1;
    const ACQUIRE_STRICT_GEQ: u32 = 2;
    const ACQUIRE_CIRCULAR_GEQ: u32 = 3;
    const REDUCTION: u32 = 6;
    const PAYLOAD_64: u32 = 1 << 24;
    const UNSIGNED: u32 = 1 << 31;

    /// An Ampere dispatcher, a process and one channel mapping its page at
    /// [`GPU`].
    fn setup() -> (Dispatcher, common::ProcessMemory, u64, ChannelId) {
        let (memory, cpu) = common::process(1);
        let runtime = Dispatcher::with_architecture(GpuRuntime::new(), GpuArchitecture::Ampere);
        let id = channel(&runtime, &memory, cpu);
        (runtime, memory, cpu, id)
    }
    fn channel(runtime: &Dispatcher, memory: &common::ProcessMemory, cpu: u64) -> ChannelId {
        let id = runtime
            .open_channel(memory.retained_owner(), crate::EntryFetch::Submission)
            .unwrap();
        let context = runtime.channel_context(id).unwrap();
        context
            .address_space
            .lock()
            .unwrap()
            .map(GPU, cpu, 0x1000, MappingKind::PITCH)
            .unwrap();
        id
    }
    /// `SEM_EXECUTE` of `operation` on `address` with `payload`.
    fn semaphore(address: u64, payload: u64, operation: u32) -> [u32; 6] {
        [
            (1 << 29) | (5 << 16) | (0x5c / 4),
            address as u32,
            (address >> 32) as u32,
            payload as u32,
            (payload >> 32) as u32,
            operation,
        ]
    }
    fn reduction(field: u32) -> u32 {
        REDUCTION | field << 27
    }
    /// Binds the Switch 2 3D class to subchannel 0, which the immediate
    /// writes use.
    const BIND_THREED: [u32; 2] = [(1 << 29) | (1 << 16), 0xc797];
    /// An immediate 3D method write of `value`, which tests observe in order.
    fn immediate_write(value: u32) -> u32 {
        (4 << 29) | (value << 16) | 0x100
    }
    fn observed_writes(runtime: &Dispatcher) -> (Pass, Vec<(ChannelId, u32)>) {
        let mut observed = Vec::new();
        let pass = runtime
            .run_methods(|id, _, action| {
                if let Method::Write { value, .. } = action {
                    observed.push((id, value));
                }
                Ok(())
            })
            .unwrap();
        (pass, observed)
    }
    fn write(memory: &common::ProcessMemory, cpu: u64, bytes: &[u8]) {
        memory
            .retained_owner()
            .device_view()
            .write(cpu, bytes)
            .unwrap();
    }
    fn read(memory: &common::ProcessMemory, cpu: u64) -> [u8; 16] {
        let mut bytes = [0; 16];
        memory
            .retained_owner()
            .device_view()
            .read_untracked(cpu, &mut bytes)
            .unwrap();
        bytes
    }

    #[test]
    fn acquire_parks_until_another_channel_releases() {
        let (runtime, memory, cpu, first) = setup();
        let second = channel(&runtime, &memory, cpu);
        let mut words = BIND_THREED.to_vec();
        words.extend(semaphore(GPU, 1, ACQUIRE_EQUAL));
        words.push(immediate_write(11));
        runtime.enqueue_host_commands(first, &words).unwrap();
        let mut words = BIND_THREED.to_vec();
        words.push(immediate_write(22));
        words.extend(semaphore(GPU, 1, RELEASE));
        runtime.enqueue_host_commands(second, &words).unwrap();
        let start = Instant::now();
        let observed = observed_writes(&runtime);
        assert!(start.elapsed() < Duration::from_secs(1));
        assert_eq!(observed, (Pass::Idle, vec![(second, 22), (first, 11)]));
    }

    /// A value a release replaces before the owner reads the parked acquire
    /// again still meets it: the releasing channel writes 1 and then 2 in
    /// one buffer, as the back publishes a frame counter's releases in a row
    /// after a drain, and the channel waiting for 1 resumes.
    #[test]
    fn acquire_meets_a_value_replaced_before_its_next_read() {
        let (runtime, memory, cpu, waiting) = setup();
        let releasing = channel(&runtime, &memory, cpu);
        let mut words = BIND_THREED.to_vec();
        words.extend(semaphore(GPU, 1, ACQUIRE_EQUAL));
        words.push(immediate_write(11));
        runtime.enqueue_host_commands(waiting, &words).unwrap();
        let mut words = semaphore(GPU, 1, RELEASE).to_vec();
        words.extend(semaphore(GPU, 2, RELEASE));
        runtime.enqueue_host_commands(releasing, &words).unwrap();
        let shutdown = {
            let runtime = runtime.clone();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(200));
                runtime.shutdown();
            })
        };
        let observed = observed_writes(&runtime);
        shutdown.join().unwrap();
        assert_eq!(observed.1, [(waiting, 11)]);
    }

    #[test]
    fn four_byte_release_keeps_the_adjacent_word() {
        let (runtime, memory, cpu, id) = setup();
        write(&memory, cpu, &[0x5a; 16]);
        runtime
            .enqueue_host_commands(id, &semaphore(GPU, 0x1234_5678, RELEASE))
            .unwrap();
        observed_writes(&runtime);
        let mut expected = [0x5a; 16];
        expected[..4].copy_from_slice(&0x1234_5678u32.to_le_bytes());
        assert_eq!(read(&memory, cpu), expected);
    }

    /// Each reduction at its edge: the increment and decrement wraps, a signed
    /// minimum and a 64-bit addition that carries into the upper word.
    #[test]
    fn reductions_follow_the_host_definitions() {
        let (runtime, memory, cpu, id) = setup();
        let initial: [u32; 4] = [7, 0, (-5i32) as u32, u32::MAX];
        write(&memory, cpu, bytemuck::cast_slice(&initial));
        let mut words = Vec::new();
        // Increment of 7 with the limit 7 wraps to 0.
        words.extend(semaphore(GPU, 7, reduction(6) | UNSIGNED));
        // Decrement of 0 wraps to the limit 9.
        words.extend(semaphore(GPU + 4, 9, reduction(7) | UNSIGNED));
        // The signed minimum of -5 and 3.
        words.extend(semaphore(GPU + 8, 3, reduction(0)));
        // A 64-bit unsigned addition of 1 to 0xffff_ffff.
        words.extend(semaphore(GPU + 16, 1, reduction(5) | UNSIGNED | PAYLOAD_64));
        runtime.enqueue_host_commands(id, &words).unwrap();
        write(&memory, cpu + 16, &u32::MAX.to_le_bytes());
        observed_writes(&runtime);
        let result: [u32; 4] = bytemuck::cast(read(&memory, cpu));
        assert_eq!(result, [0, 9, (-5i32) as u32, u32::MAX]);
        let wide: [u32; 4] = bytemuck::cast(read(&memory, cpu + 16));
        assert_eq!(wide[..2], [0, 1]);
    }

    /// A value that passed the payload by wrapping meets the circular
    /// comparison, which the strict comparison does not.
    #[test]
    fn circular_acquire_passes_across_wraparound() {
        let (runtime, memory, cpu, id) = setup();
        write(&memory, cpu, &2u32.to_le_bytes());
        let mut words = BIND_THREED.to_vec();
        words.extend(semaphore(GPU, 0xffff_fffe, ACQUIRE_CIRCULAR_GEQ));
        words.push(immediate_write(11));
        words.extend(semaphore(GPU, 0xffff_fffe, ACQUIRE_STRICT_GEQ));
        words.push(immediate_write(12));
        runtime.enqueue_host_commands(id, &words).unwrap();
        let start = Instant::now();
        let shutdown = {
            let runtime = runtime.clone();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(50));
                runtime.shutdown();
            })
        };
        let observed = observed_writes(&runtime);
        shutdown.join().unwrap();
        assert!(start.elapsed() < Duration::from_secs(1));
        assert_eq!(observed.1, [(id, 11)]);
    }

    /// Shutdown ends the wait of a parked acquire without performing it or the
    /// methods after it.
    #[test]
    fn shutdown_wakes_a_parked_acquire() {
        let (runtime, memory, cpu, id) = setup();
        let mut words = semaphore(GPU, 1, ACQUIRE_EQUAL).to_vec();
        words.extend(semaphore(GPU + 4, 2, RELEASE));
        runtime.enqueue_host_commands(id, &words).unwrap();
        let shutdown = {
            let runtime = runtime.clone();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(20));
                runtime.shutdown();
            })
        };
        let start = Instant::now();
        let observed = observed_writes(&runtime);
        shutdown.join().unwrap();
        assert!(start.elapsed() < Duration::from_secs(1));
        assert_eq!(observed.1, []);
        assert_eq!(read(&memory, cpu), [0; 16]);
    }

    /// A CPU write of the value releases a parked acquire.
    #[test]
    fn cpu_write_releases_a_parked_acquire() {
        let (runtime, memory, cpu, id) = setup();
        let mut words = BIND_THREED.to_vec();
        words.extend(semaphore(GPU, 1, ACQUIRE_EQUAL));
        words.push(immediate_write(11));
        runtime.enqueue_host_commands(id, &words).unwrap();
        let writer = {
            let owner = memory.retained_owner();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(20));
                owner.device_view().write(cpu, &1u32.to_le_bytes()).unwrap();
            })
        };
        let start = Instant::now();
        let observed = observed_writes(&runtime);
        writer.join().unwrap();
        assert!(start.elapsed() < Duration::from_secs(1));
        assert_eq!(observed.1.last(), Some(&(id, 11)));
    }

    /// An increment that lands while the owner parks a shim acquire, after
    /// the schedule checked it and before its waiter is registered, still
    /// wakes the channel. The rounds move the increment across that window.
    #[test]
    fn shim_acquire_wakes_for_an_increment_while_it_parks() {
        use std::sync::{
            Arc, Barrier,
            atomic::{AtomicBool, Ordering},
        };
        const ROUNDS: u32 = 2000;
        let (runtime, _memory, _cpu, id) = setup();
        let point = runtime.channel_syncpoint(id).unwrap();
        let shim = crate::SYNCPOINT_SHIM + u64::from(point) * crate::SYNCPOINT_SHIM_STRIDE;
        for round in 1..=ROUNDS {
            let start = Arc::new(Barrier::new(2));
            let done = Arc::new(AtomicBool::new(false));
            let incrementer = {
                let (runtime, start, done) = (runtime.clone(), start.clone(), done.clone());
                std::thread::spawn(move || {
                    start.wait();
                    for _ in 0..(round % 200) * 20 {
                        std::hint::spin_loop();
                    }
                    runtime.syncpoints().increment(point).unwrap();
                    let deadline = Instant::now() + Duration::from_secs(1);
                    while !done.load(Ordering::Acquire) {
                        if Instant::now() > deadline {
                            // The wake-up was lost: a second increment ends the
                            // wait so that the test reports it.
                            runtime.syncpoints().increment(point).unwrap();
                            return false;
                        }
                        std::thread::yield_now();
                    }
                    true
                })
            };
            let mut words = BIND_THREED.to_vec();
            words.extend(semaphore(shim, u64::from(round), ACQUIRE_CIRCULAR_GEQ));
            words.push(immediate_write(11));
            runtime.enqueue_host_commands(id, &words).unwrap();
            start.wait();
            let observed = observed_writes(&runtime);
            done.store(true, Ordering::Release);
            assert!(
                incrementer.join().unwrap(),
                "round {round} lost its wake-up"
            );
            assert_eq!(observed.1.last(), Some(&(id, 11)));
        }
    }
}
