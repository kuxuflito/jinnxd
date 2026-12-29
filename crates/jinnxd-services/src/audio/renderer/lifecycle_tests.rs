//! The live manager and processor threads: guest memory changes during
//! rendering, native output failures, and updates and closes while paused.
use super::receiver_fixture::{Receiver, session};
use super::worker_tests::{decode, records, renderer_with, update_result};
use super::*;
use jinnxd_audio::test_support::fake_output::FakeOutput;
use jinnxd_audio::{
    device::{DirectOutput, PcmPlaybackQueue, PlaybackControl},
    native::{NativePlayback, StreamEvent},
};
use jinnxd_kernel::{PageState, Permission};
use jinnxd_memory::GuestMemory;
use std::sync::mpsc::channel;
use std::time::{Duration, Instant};

const WAIT: Duration = Duration::from_secs(5);

/// Runs `test` on its own thread and fails if it does not finish, so a
/// deadlock fails the test instead of hanging it.
fn bounded(test: impl FnOnce() + Send + 'static) {
    let (done, finished) = channel();
    let runner = std::thread::spawn(move || {
        test();
        done.send(()).unwrap();
    });
    match finished.recv_timeout(Duration::from_secs(30)) {
        Ok(()) => runner.join().unwrap(),
        Err(_) if runner.is_finished() => std::panic::resume_unwind(runner.join().unwrap_err()),
        Err(_) => panic!("test deadlocked"),
    }
}
/// Waits for the manager thread to send `count` more command lists of
/// `object`, each of which signals the session's event.
fn wait_quanta(object: &RendererSession, count: u64) {
    let deadline = Instant::now() + WAIT;
    for _ in 0..count {
        object.event.readable.clear();
        while !object.event.readable.is_signaled() {
            assert!(
                Instant::now() < deadline,
                "renderer stopped sending commands"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}

fn queue_opener() -> RendererOpener {
    Arc::new(|channels| {
        let (queue, _consumer) = PcmPlaybackQueue::new(channels, 512)?;
        Ok(queue)
    })
}
fn remap(memory: &RetainedProcessMemory, address: u64) {
    let pages = memory.resolve_pages(address, 0x1000).unwrap();
    memory
        .unmap_pages(address, &pages, PageState::Heap)
        .unwrap();
    memory
        .map_pages(address, &pages, PageState::Heap, Permission::ReadWrite)
        .unwrap();
}
fn start(receiver: &mut Receiver, renderer: &mut jinnxd_ipc::ServiceSession) {
    let record = &records()[0];
    receiver
        .memory
        .write(receiver.heap + 0x10000, &decode(record, "memory"))
        .unwrap();
    assert_eq!(update_result(receiver, renderer, record), 0);
    assert_eq!(receiver.call(renderer, 5, &[], &[], &[], &[]).result, 0);
}

/// Waits until both sessions' command lists stay sent across several quanta,
/// which only a paused processor leaves unprocessed.
fn wait_for_parked_lists(runtime: &RendererRuntime) {
    let sent = || {
        let running = runtime.running.lock().unwrap();
        let lists = running.as_ref().unwrap().processor.command_lists();
        (0..SESSION_COUNT_MAX).all(|id| lists.has_remaining_commands(id))
    };
    let deadline = Instant::now() + WAIT;
    loop {
        assert!(
            Instant::now() < deadline,
            "the paused processor kept no lists"
        );
        if sent() {
            std::thread::sleep(Duration::from_millis(20));
            if sent() {
                return;
            }
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}
/// Another unregistered session of `runtime` for `record`.
fn open_session(
    runtime: &Arc<RendererRuntime>,
    receiver: &Receiver,
    record: &serde_json::Value,
) -> Arc<RendererSession> {
    let configuration = RendererConfiguration::parse(&decode(record, "configuration")).unwrap();
    Arc::new(RendererSession::new(
        runtime.acquire().unwrap(),
        runtime,
        &receiver.server,
        runtime
            .open_graph(
                configuration,
                RendererPlatform::Switch,
                configuration.work_buffer_size(),
            )
            .unwrap(),
        receiver.memory.clone(),
        0,
        receiver
            .server
            .export_process(receiver.process.clone())
            .unwrap(),
    ))
}

/// While paused, the processor holds both sessions' sent command lists
/// unprocessed. An Update and closing the first session (the second keeps
/// the threads running) must not wait for those lists. The resume and
/// shutdown at the end only release the threads.
#[test]
fn paused_update_and_close_do_not_wait_for_sent_lists() {
    bounded(|| {
        let mut receiver = Receiver::new();
        let records = records();
        let (runtime, first) = renderer_with(
            &receiver,
            &records[0],
            queue_opener(),
            DeviceChannels::Stereo,
        );
        let second = open_session(&runtime, &receiver, &records[0]);
        let mut first_renderer = session(first.clone());
        let mut second_renderer = session(second.clone());
        runtime.register(first.clone()).unwrap();
        runtime.register(second.clone()).unwrap();
        start(&mut receiver, &mut first_renderer);
        start(&mut receiver, &mut second_renderer);
        wait_quanta(&first, 2);
        wait_quanta(&second, 2);
        runtime.shared.control.set_paused(true);
        wait_for_parked_lists(&runtime);
        assert_eq!(
            update_result(&mut receiver, &mut second_renderer, &records[1]),
            0
        );
        first_renderer.close().unwrap();
        assert!(runtime.running.lock().unwrap().is_some());
        runtime.shared.control.set_paused(false);
        runtime.shutdown().unwrap();
        assert!(runtime.running.lock().unwrap().is_none());
    });
}

#[test]
fn live_rendering_survives_concurrent_map_unmap_and_cpu_reads() {
    bounded(|| {
        let mut receiver = Receiver::new();
        let records = records();
        let (runtime, object) = renderer_with(
            &receiver,
            &records[0],
            queue_opener(),
            DeviceChannels::Stereo,
        );
        let mut renderer = session(object.clone());
        runtime.register(object.clone()).unwrap();
        start(&mut receiver, &mut renderer);
        let stop = Arc::new(AtomicBool::new(false));
        let (done, finished) = channel();
        let workers = [0x100000u64, 0x101000]
            .into_iter()
            .map(|offset| {
                let memory = receiver.memory.clone();
                let address = receiver.heap + offset;
                let voice = receiver.heap + 0x10000;
                let stop = stop.clone();
                let done = done.clone();
                std::thread::spawn(move || {
                    let mut rounds = 0u32;
                    let mut bytes = [0; 64];
                    while !stop.load(Ordering::Relaxed) {
                        remap(&memory, address);
                        memory.read(voice, &mut bytes).unwrap();
                        rounds += 1;
                    }
                    done.send(rounds).unwrap();
                })
            })
            .collect::<Vec<_>>();
        wait_quanta(&object, 50);
        stop.store(true, Ordering::Relaxed);
        for _ in &workers {
            assert!(finished.recv_timeout(WAIT).expect("guest thread stalled") > 0);
        }
        for worker in workers {
            worker.join().unwrap();
        }
        assert!(object.inner.lock().unwrap().retired.is_none());
        assert_eq!(update_result(&mut receiver, &mut renderer, &records[1]), 0);
        renderer.close().unwrap();
        runtime.shutdown().unwrap();
    });
}

#[test]
fn failing_device_status_does_not_reach_renderer_commands() {
    let mut receiver = Receiver::new();
    let records = records();
    let outputs = Arc::new(Mutex::new(Vec::new()));
    let opened = outputs.clone();
    let (runtime, object) = renderer_with(
        &receiver,
        &records[0],
        Arc::new(move |channels| {
            let (queue, _consumer) = PcmPlaybackQueue::new(channels, 512)?;
            opened.lock().unwrap().push(queue.clone());
            Ok(queue)
        }),
        DeviceChannels::Stereo,
    );
    let mut renderer = session(object.clone());
    runtime.register(object.clone()).unwrap();
    start(&mut receiver, &mut renderer);
    for output in outputs.lock().unwrap().iter() {
        output.close();
        assert!(output.status().is_err());
    }
    wait_quanta(&object, 2);
    // Commands continue after a native device disconnects.
    assert_eq!(update_result(&mut receiver, &mut renderer, &records[1]), 0);
    let state = receiver.call(&mut renderer, 3, &[], &[], &[], &[]);
    assert_eq!(state.data, 0u32.to_le_bytes());
    assert_eq!(
        receiver.call(&mut renderer, 0, &[], &[], &[], &[]).data,
        48_000u32.to_le_bytes()
    );
    renderer.close().unwrap();
    runtime.shutdown().unwrap();
}

#[test]
fn native_output_loss_and_default_changes_never_reach_the_guest() {
    let mut receiver = Receiver::new();
    let records = records();
    let host = FakeOutput::new(Some(2));
    let opener_host = host.clone();
    let (runtime, object) = renderer_with(
        &receiver,
        &records[0],
        Arc::new(move |channels| {
            NativePlayback::open_with(opener_host.clone(), channels, 4800)
                .map(|output| output as Arc<dyn RendererOutput>)
        }),
        DeviceChannels::Stereo,
    );
    let mut renderer = session(object.clone());
    runtime.register(object.clone()).unwrap();
    start(&mut receiver, &mut renderer);
    let first = host.wait_stream(2, WAIT);
    // Lose both outputs with no replacement, then offer a surround default.
    host.set_default(None);
    for stream in host.streams() {
        stream.sink.report(StreamEvent::Lost);
    }
    let deadline = Instant::now() + WAIT;
    while host.streams().iter().any(|stream| stream.live()) {
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(1));
    }
    for _ in 0..3 {
        wait_quanta(&object, 1);
        assert_eq!(update_result(&mut receiver, &mut renderer, &records[1]), 0);
    }
    wait_quanta(&object, 2);
    assert!(object.event.readable.is_signaled());
    host.set_default(Some(6));
    let replaced = host.wait_stream(4, WAIT);
    assert_eq!(replaced.channels, 6);
    assert!(!first.live());
    assert_eq!(update_result(&mut receiver, &mut renderer, &records[1]), 0);
    let state = receiver.call(&mut renderer, 3, &[], &[], &[], &[]);
    assert_eq!(state.data, 0u32.to_le_bytes());
    renderer.close().unwrap();
    runtime.shutdown().unwrap();
    assert!(host.streams().iter().all(|stream| !stream.live()));
}
