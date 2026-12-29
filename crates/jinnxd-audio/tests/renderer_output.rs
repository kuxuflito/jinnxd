//! Renderer quanta on a bounded output queue. When the device clock runs
//! slower than the renderer, the oldest frames are dropped so that latency
//! stays bounded.
use jinnxd_audio::device::{
    PcmPlaybackQueue, PlaybackControl, RENDERER_TARGET_FRAMES, RendererOutput,
};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

fn quantum(index: i16) -> [i16; 480] {
    [index; 480]
}

#[test]
fn full_queue_drops_oldest_frames_down_to_the_target() {
    let (queue, mut consumer) = PcmPlaybackQueue::new(2, 4800).unwrap();
    queue.start().unwrap();
    for index in 0..20 {
        queue.append_quantum(&quantum(index), 2);
    }
    assert_eq!((queue.queued_frames(), queue.dropped_frames()), (4800, 0));
    queue.append_quantum(&quantum(20), 2);
    assert_eq!(queue.queued_frames(), RENDERER_TARGET_FRAMES + 240);
    assert_eq!(queue.dropped_frames(), 4800 - RENDERER_TARGET_FRAMES);
    let mut output = vec![0i16; 960 * 2];
    consumer.render_i16(&mut output);
    let order: Vec<i16> = output.chunks_exact(480).map(|period| period[0]).collect();
    assert_eq!(order, [17, 18, 19, 20]);
    assert!(
        output
            .chunks_exact(480)
            .all(|period| period.iter().all(|s| *s == period[0]))
    );
    assert_eq!(queue.queued_frames(), 0);
    assert_eq!(queue.underrun_frames(), 0);
}

#[test]
fn closed_or_invalid_quanta_are_dropped_without_errors() {
    let (queue, _consumer) = PcmPlaybackQueue::new(2, 960).unwrap();
    queue.append_quantum(&[1; 1440], 6);
    queue.append_quantum(&[1; 3], 2);
    assert_eq!(queue.queued_frames(), 0);
    assert_eq!(queue.dropped_frames(), 240 + 1);
    queue.close();
    queue.append_quantum(&quantum(1), 2);
    assert_eq!(queue.dropped_frames(), 240 + 1 + 240);
    assert_eq!(queue.queued_frames(), 0);
}

#[test]
fn concurrent_trim_and_callback_keep_queue_consistent() {
    let (queue, mut consumer) = PcmPlaybackQueue::new(2, 1200).unwrap();
    queue.start().unwrap();
    let done = Arc::new(AtomicBool::new(false));
    let callback = {
        let queue = queue.clone();
        let done = done.clone();
        std::thread::spawn(move || {
            let mut period = [0i16; 96];
            let mut previous = 0;
            while !done.load(Ordering::Relaxed) {
                consumer.render_i16(&mut period);
                let consumed = queue.consumed_frames();
                assert!(consumed >= previous);
                previous = consumed;
            }
        })
    };
    // The producer outruns the callback, so most appends trim.
    for index in 0..20_000 {
        queue.append_quantum(&quantum(index as i16), 2);
        assert!(queue.queued_frames() <= 1200);
    }
    done.store(true, Ordering::Relaxed);
    callback.join().unwrap();
    assert!(queue.dropped_frames() > 0);
    assert!(queue.queued_frames() <= 1200);
    assert!(queue.consumed_frames() + queue.queued_frames() == 20_000 * 240);
}
