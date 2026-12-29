//! Native output lifecycle against a scripted default device. When the default
//! device is lost or replaced, the guest sees no errors, queued samples are
//! retained and buffer completion keeps advancing.
use jinnxd_audio::test_support::fake_output::FakeOutput;
use jinnxd_audio::{
    device::{DeviceError, DirectOutput, PlaybackControl, RendererOutput},
    native::{NativePlayback, StreamEvent},
};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
    mpsc::channel,
};
use std::time::{Duration, Instant};

const WAIT: Duration = Duration::from_secs(5);

fn ramp(frames: usize, channels: usize) -> Vec<i16> {
    (0..frames * channels)
        .map(|index| index as i16 + 1)
        .collect()
}
fn wait_until(mut condition: impl FnMut() -> bool) {
    let deadline = Instant::now() + WAIT;
    while !condition() {
        assert!(Instant::now() < deadline, "condition not reached");
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn lost_stream_reopens_on_default_and_continues_the_queue() {
    let host = FakeOutput::new(Some(2));
    let output = NativePlayback::open_with(host.clone(), 2, 960).unwrap();
    let first = host.wait_stream(1, WAIT);
    assert_eq!(output.route(), Some(2));
    let samples = ramp(480, 2);
    let prepared = output.prepare_direct_buffer(0x1000, 480).unwrap();
    output.append_pcm16(&samples, 2).unwrap();
    output.publish_direct_buffer(prepared).unwrap();
    output.start().unwrap();
    let mut period = [0i16; 480];
    first.sink.render(&mut period, 2);
    assert_eq!(period[..], samples[..480]);

    // Stopped, so that the reopen gap's real-time consumption keeps the rest.
    output.stop().unwrap();
    first.sink.report(StreamEvent::Lost);
    let second = host.wait_stream(2, WAIT);
    wait_until(|| !first.live() && output.reopens() == 1);
    assert_eq!(output.route(), Some(2));
    // The replaced stream's callback consumes nothing.
    first.sink.render(&mut period, 2);
    assert_eq!(period, [0; 480]);
    assert_eq!(output.consumed_frames(), 240);
    // A late report from the replaced stream does not drop the new one.
    first.sink.report(StreamEvent::Lost);
    std::thread::sleep(Duration::from_millis(50));
    assert!(second.live(), "stale report dropped the replacement stream");
    assert_eq!(output.route(), Some(2));
    assert_eq!(host.attempts(), 2);

    assert_eq!(output.status(), Ok(()));
    assert_eq!(output.direct_progress().playing_address, Some(0x1000));
    output.start().unwrap();
    second.sink.render(&mut period, 2);
    assert_eq!(period[..], samples[480..]);
    assert_eq!(output.direct_progress().played_frames, 480);
    assert_eq!(output.direct_progress().playing_address, None);
    output.close();
    assert!(!second.live());
}

#[test]
fn recovered_errors_keep_the_stream() {
    let host = FakeOutput::new(Some(2));
    let output = NativePlayback::open_with(host.clone(), 2, 240).unwrap();
    let stream = host.wait_stream(1, WAIT);
    for _ in 0..3 {
        stream.sink.report(StreamEvent::Recovered);
    }
    std::thread::sleep(Duration::from_millis(20));
    assert_eq!(output.recovered_errors(), 3);
    assert_eq!(host.attempts(), 1);
    assert!(stream.live());
    assert_eq!(output.reopens(), 0);
}

#[test]
fn missing_device_consumes_in_real_time_and_remixes_on_attach() {
    let host = FakeOutput::new(None);
    let output = NativePlayback::open_with(host.clone(), 2, 9600).unwrap();
    assert_eq!(output.route(), None);
    assert_eq!(output.channel_count(), 2);
    let prepared = output.prepare_direct_buffer(0x2000, 4800).unwrap();
    output.append_pcm16(&ramp(4800, 2), 2).unwrap();
    output.publish_direct_buffer(prepared).unwrap();
    output.start().unwrap();
    let started = Instant::now();
    std::thread::sleep(Duration::from_millis(60));
    let consumed = output.consumed_frames();
    let expected = started.elapsed().as_secs_f64() * 48_000.0;
    // Detached consumption follows the output rate, neither stalling nor
    // completing instantly.
    // At most one detached wake-up's worth (480 frames) may already be due
    // when the queue starts.
    assert!(
        (consumed as f64) <= expected + 600.0,
        "detached output ran ahead: {consumed} > {expected}"
    );
    wait_until(|| output.direct_progress().played_frames == 4800);
    assert!(started.elapsed() >= Duration::from_millis(85));
    assert_eq!(output.direct_progress().playing_address, None);
    assert!(output.underrun_frames() > 0);

    // A surround default appears; the stereo queue is remixed onto it.
    output.stop().unwrap();
    output.append_pcm16(&[1000, -1000], 2).unwrap();
    host.set_default(Some(6));
    let stream = host.wait_stream(1, WAIT);
    assert_eq!(stream.channels, 6);
    wait_until(|| output.route() == Some(6));
    assert_eq!(output.reopens(), 1);
    assert_eq!(output.channel_count(), 2);
    output.start().unwrap();
    let mut frame = [0i16; 6];
    stream.sink.render(&mut frame, 6);
    assert_eq!(frame, [1000, -1000, 0, 0, 0, 0]);
    assert_eq!(output.consumed_frames(), 4801);
}

#[test]
fn loss_without_replacement_detaches_until_a_default_returns() {
    let host = FakeOutput::new(Some(2));
    let output = NativePlayback::open_with(host.clone(), 2, 9600).unwrap();
    let first = host.wait_stream(1, WAIT);
    output.append_pcm16(&ramp(2400, 2), 2).unwrap();
    output.start().unwrap();
    host.set_default(None);
    first.sink.report(StreamEvent::Lost);
    wait_until(|| output.route().is_none() && !first.live());
    // Detached consumption completes the 50 ms backlog without a device.
    wait_until(|| output.consumed_frames() == 2400);
    assert_eq!(
        output
            .append_pcm16(&[5, 6], 2)
            .map(|ticket| ticket.end_frame),
        Ok(2401)
    );
    host.set_default(Some(2));
    let second = host.wait_stream(2, WAIT);
    wait_until(|| output.route() == Some(2));
    assert_eq!(output.reopens(), 1);
    output.stop().unwrap();
    output.append_pcm16(&[7, 8], 2).unwrap();
    output.start().unwrap();
    let mut period = [0i16; 4];
    second.sink.render(&mut period, 2);
    assert!(period == [7, 8, 0, 0] || period == [5, 6, 7, 8]);
}

#[test]
fn close_under_load_stops_supervision_and_every_stream() {
    let host = FakeOutput::new(Some(2));
    let output = NativePlayback::open_with(host.clone(), 2, 960).unwrap();
    host.wait_stream(1, WAIT);
    output.start().unwrap();
    let done = Arc::new(AtomicBool::new(false));
    let producer = {
        let output = output.clone();
        std::thread::spawn(move || {
            let samples = [3i16; 480];
            loop {
                match output.append_pcm16(&samples, 2) {
                    Ok(_) | Err(DeviceError::QueueFull) => std::thread::yield_now(),
                    Err(error) => return error,
                }
            }
        })
    };
    let callback = {
        let host = host.clone();
        let done = done.clone();
        std::thread::spawn(move || {
            let mut period = [0i16; 480];
            while !done.load(Ordering::SeqCst) {
                if let Some(stream) = host.streams().last() {
                    stream.sink.render(&mut period, 2);
                }
            }
        })
    };
    let chaos = {
        let host = host.clone();
        let done = done.clone();
        std::thread::spawn(move || {
            let mut toggle = false;
            while !done.load(Ordering::SeqCst) {
                toggle = !toggle;
                host.set_default(toggle.then_some(2));
                if let Some(stream) = host.streams().last() {
                    stream.sink.report(StreamEvent::Lost);
                }
                std::thread::sleep(Duration::from_millis(1));
            }
        })
    };
    std::thread::sleep(Duration::from_millis(300));
    let (closed, closing) = channel();
    let closer = {
        let output = output.clone();
        std::thread::spawn(move || {
            output.close();
            closed.send(()).unwrap();
        })
    };
    closing
        .recv_timeout(WAIT)
        .expect("close did not finish under load");
    closer.join().unwrap();
    assert_eq!(producer.join().unwrap(), DeviceError::Closed);
    let attempts = host.attempts();
    std::thread::sleep(Duration::from_millis(50));
    done.store(true, Ordering::SeqCst);
    callback.join().unwrap();
    chaos.join().unwrap();
    assert_eq!(host.attempts(), attempts, "supervision outlived close");
    assert!(host.streams().iter().all(|stream| !stream.live()));
    assert_eq!(output.route(), None);
    assert_eq!(output.start(), Err(DeviceError::Closed));
}

/// The queue keeps the requested stereo or 5.1 layout whatever the default
/// device offers. Stereo fills front left and right, 5.1 the first six
/// channels; a narrower device receives the down-mix.
#[test]
fn requested_layout_plays_on_mono_four_and_eight_channels() {
    let stereo = [1000i16, 600];
    let surround = [100i16, 200, 300, 400, 500, 600];
    for (requested, device, frame, expected) in [
        (2, 1, &stereo[..], &[801i16][..]),
        (2, 4, &stereo[..], &[1000, 600, 0, 0][..]),
        (2, 8, &stereo[..], &[1000, 600, 0, 0, 0, 0, 0, 0][..]),
        (6, 1, &surround[..], &[853][..]),
        (6, 4, &surround[..], &[766, 937, 0, 0][..]),
        (
            6,
            8,
            &surround[..],
            &[100, 200, 300, 400, 500, 600, 0, 0][..],
        ),
    ] {
        let host = FakeOutput::new(Some(device));
        let output = NativePlayback::open_with(host.clone(), requested, 960).unwrap();
        let stream = host.wait_stream(1, WAIT);
        assert_eq!(
            (stream.channels, output.channel_count()),
            (device, requested)
        );
        output.append_quantum(&frame.repeat(240), requested);
        output.start().unwrap();
        let mut rendered = vec![0i16; 240 * device as usize];
        stream.sink.render(&mut rendered, device as usize);
        assert_eq!(output.consumed_frames(), 240, "{requested} on {device}");
        for (index, sample) in rendered.chunks_exact(device as usize).enumerate() {
            assert_eq!(sample, expected, "{requested} on {device}, frame {index}");
        }
        output.close();
    }
}
