use jinnxd_audio::test_support::fake_output::FakeOutput;
use jinnxd_audio::{
    device::{DirectOutput, PcmPlaybackQueue, PlaybackControl},
    native::{NativePlayback, StreamEvent},
};
use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
};
thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
    static DEALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}
struct CountingAllocator;
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        COUNTING.with(|enabled| {
            if enabled.get() {
                ALLOCATIONS.with(|n| n.set(n.get() + 1));
            }
        });
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        COUNTING.with(|enabled| {
            if enabled.get() {
                DEALLOCATIONS.with(|n| n.set(n.get() + 1));
            }
        });
        unsafe { System.dealloc(pointer, layout) }
    }
}
#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

#[test]
fn native_consumer_formats_and_terminal_states_do_not_allocate() {
    let (queue, mut consumer) = PcmPlaybackQueue::new(6, 720).unwrap();
    queue.append_pcm16(&[700; 1440], 2).unwrap();
    // Completions and the space wanted by a full append call the wake.
    let waiter = std::thread::current();
    queue.wake_on_progress(std::sync::Arc::new(move || waiter.unpark()));
    assert!(queue.append_pcm16(&[700; 2], 2).is_err());
    // Stopped sessions can retain an arbitrary zero-frame descriptor backlog.
    // All nodes are allocated/published by the producer before the callback.
    for address in 1..=2048 {
        let prepared = queue.prepare_direct_buffer(address, 0).unwrap();
        queue.publish_direct_buffer(prepared).unwrap();
    }
    for address in 2049..=2051 {
        let prepared = queue.prepare_direct_buffer(address, 240).unwrap();
        queue.publish_direct_buffer(prepared).unwrap();
    }
    queue.start().unwrap();
    let mut output = [0; 1440];
    let mut float_output = [0.0; 1440];
    let mut unsigned_output = [0; 1440];
    ALLOCATIONS.with(|n| n.set(0));
    DEALLOCATIONS.with(|n| n.set(0));
    COUNTING.with(|enabled| enabled.set(true));
    consumer.render_i16(&mut output);
    consumer.render_f32(&mut float_output);
    consumer.render_u16(&mut unsigned_output);
    let float_sample = float_output[0];
    let unsigned_sample = unsigned_output[0];
    consumer.render_i16(&mut output);
    consumer.render_f32(&mut float_output);
    consumer.render_u16(&mut unsigned_output);
    queue.stop().unwrap();
    consumer.render_i16(&mut output);
    consumer.render_f32(&mut float_output);
    consumer.render_u16(&mut unsigned_output);
    queue.close();
    consumer.render_i16(&mut output);
    consumer.render_f32(&mut float_output);
    consumer.render_u16(&mut unsigned_output);
    COUNTING.with(|enabled| enabled.set(false));
    assert_eq!(ALLOCATIONS.with(Cell::get), 0);
    assert_eq!(DEALLOCATIONS.with(Cell::get), 0);
    let progress = queue.direct_progress();
    assert_eq!(progress.played_frames, 720);
    assert_eq!(progress.playing_address, None);
    assert_eq!(queue.consumed_frames(), 720);
    assert_eq!(queue.underrun_frames(), 720);
    assert_eq!(float_sample, 700.0 / 32767.0);
    assert_eq!(unsigned_sample, 33468);
    assert_eq!(output, [0; 1440]);
    assert_eq!(float_output, [0.0; 1440]);
    assert_eq!(unsigned_output, [32768; 1440]);
}

#[test]
fn native_sink_renders_remixes_and_reports_without_allocation() {
    let host = FakeOutput::new(Some(6));
    let output = NativePlayback::open_with(host.clone(), 6, 960).unwrap();
    let first = host.wait_stream(1, std::time::Duration::from_secs(5));
    assert_eq!((first.channels, output.channel_count()), (6, 6));
    output.append_pcm16(&[900; 1440], 6).unwrap();
    for address in 1..=4 {
        let prepared = output.prepare_direct_buffer(address, 60).unwrap();
        output.publish_direct_buffer(prepared).unwrap();
    }
    output.start().unwrap();
    let mut surround = [0i16; 360];
    let mut stereo = [0.0f32; 120];
    let mut mono = [0u16; 60];
    ALLOCATIONS.with(|n| n.set(0));
    DEALLOCATIONS.with(|n| n.set(0));
    COUNTING.with(|enabled| enabled.set(true));
    first.sink.render(&mut surround, 6);
    first.sink.render(&mut stereo, 2);
    first.sink.render(&mut mono, 1);
    first.sink.report(StreamEvent::Recovered);
    COUNTING.with(|enabled| enabled.set(false));
    // Stopping keeps the reopen gap's real-time consumption from draining
    // the queue before the replacement stream renders.
    output.stop().unwrap();
    COUNTING.with(|enabled| enabled.set(true));
    first.sink.report(StreamEvent::Lost);
    COUNTING.with(|enabled| enabled.set(false));
    assert_eq!(ALLOCATIONS.with(Cell::get), 0);
    assert_eq!(DEALLOCATIONS.with(Cell::get), 0);
    assert_eq!(output.consumed_frames(), 180);
    assert_eq!(output.direct_progress().played_frames, 180);
    assert_eq!(stereo[0], 2398.0 / 32767.0);
    assert_eq!(mono[0], 32768 + 2402);
    assert_eq!(output.recovered_errors(), 1);
    let second = host.wait_stream(2, std::time::Duration::from_secs(5));
    output.start().unwrap();
    COUNTING.with(|enabled| enabled.set(true));
    // The replaced stream renders silence without consuming.
    first.sink.render(&mut surround, 6);
    first.sink.report(StreamEvent::Lost);
    let stale = surround;
    second.sink.render(&mut surround, 6);
    COUNTING.with(|enabled| enabled.set(false));
    assert_eq!(ALLOCATIONS.with(Cell::get), 0);
    assert_eq!(DEALLOCATIONS.with(Cell::get), 0);
    assert_eq!(stale, [0; 360]);
    assert_eq!(surround, [900; 360]);
    output.close();
}

#[test]
fn stopped_backlog_drops_without_recursive_successor_cleanup() {
    std::thread::Builder::new()
        .stack_size(64 * 1024)
        .spawn(|| {
            let (queue, consumer) = PcmPlaybackQueue::new(2, 1).unwrap();
            for address in 1..=4096 {
                let prepared = queue.prepare_direct_buffer(address, 0).unwrap();
                queue.publish_direct_buffer(prepared).unwrap();
            }
            queue.close();
            // Exercise the last-controller-reference ordering as well as a
            // backlog that no real frame ever consumed.
            drop(queue);
            drop(consumer);
        })
        .unwrap()
        .join()
        .unwrap();
}
