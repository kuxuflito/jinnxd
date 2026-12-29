use jinnxd_audio::{
    device::{DeviceError, DirectOutput, PlaybackControl},
    native::NativePlayback,
};
use std::time::{Duration, Instant};

#[test]
fn invalid_native_channels_fail_before_host_access() {
    assert!(matches!(
        NativePlayback::open(3, 480),
        Err(DeviceError::InvalidChannels)
    ));
}

#[test]
#[ignore = "requires explicit ALSA null configuration or a real playback device"]
fn native_device_drains_frames_and_close_refuses_new_work() {
    let device = NativePlayback::open(2, 480).unwrap();
    assert!(device.route().is_some(), "no native stream opened");
    let prepared = device.prepare_direct_buffer(0x1000, 240).unwrap();
    let ticket = device.append_pcm16(&[0; 480], 2).unwrap();
    device.publish_direct_buffer(prepared).unwrap();
    device.start().unwrap();
    let deadline = Instant::now() + Duration::from_secs(2);
    while device.consumed_frames() < ticket.end_frame
        || device.direct_progress().played_frames < 240
    {
        assert!(
            Instant::now() < deadline,
            "native callback did not consume frames"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
    device.stop().unwrap();
    assert_eq!(device.direct_progress().played_frames, 240);
    assert_eq!(device.direct_progress().playing_address, None);
    device.close();
    assert_eq!(device.start(), Err(DeviceError::Closed));
    assert_eq!(device.append_pcm16(&[0; 2], 2), Err(DeviceError::Closed));
    assert!(matches!(
        device.prepare_direct_buffer(0x2000, 1),
        Err(DeviceError::Closed)
    ));
}

/// Manual measurement on the host's default output: plays a quiet 440 Hz tone
/// fed in 5 ms renderer-sized periods and reports the consumption rate, CPAL
/// callback latency, underruns and stream events. `PLAYBACK_SECONDS` sets the
/// duration (default 3).
#[test]
#[ignore = "plays audio on the host's default output device"]
fn physical_playback_rate_latency_and_underruns() {
    let seconds: u64 = std::env::var("PLAYBACK_SECONDS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(3);
    let device = NativePlayback::open(2, 9600).unwrap();
    let route = device.route();
    assert!(route.is_some(), "no default output device");
    device.start().unwrap();
    let mut period = [0i16; 480];
    let mut phase = 0f32;
    let start = Instant::now();
    let mut next = start;
    let mut appended = 0u64;
    let mut steady_underruns = None;
    let mut last_report = start;
    while start.elapsed() < Duration::from_secs(seconds) {
        // Keep about 40 ms queued, as the renderer's grid does.
        while appended < device.consumed_frames() + 1920 {
            for frame in period.chunks_exact_mut(2) {
                let sample = (phase.sin() * 330.0) as i16;
                frame.fill(sample);
                phase = (phase + 440.0 * std::f32::consts::TAU / 48_000.0) % std::f32::consts::TAU;
            }
            device.append_pcm16(&period, 2).unwrap();
            appended += 240;
        }
        if steady_underruns.is_none() && start.elapsed() >= Duration::from_millis(500) {
            steady_underruns = Some((
                Instant::now(),
                device.underrun_frames(),
                device.consumed_frames(),
            ));
        }
        if last_report.elapsed() >= Duration::from_secs(1) {
            last_report = Instant::now();
            eprintln!(
                "t={:.1}s consumed={} underrun={} latency={:?} route={:?} reopens={} recovered={}",
                start.elapsed().as_secs_f64(),
                device.consumed_frames(),
                device.underrun_frames(),
                device.latency(),
                device.route(),
                device.reopens(),
                device.recovered_errors()
            );
        }
        next += Duration::from_millis(5);
        std::thread::sleep(next.saturating_duration_since(Instant::now()));
    }
    let (since, underruns, consumed) = steady_underruns.unwrap();
    let elapsed = since.elapsed().as_secs_f64();
    let rate = (device.consumed_frames() - consumed) as f64 / elapsed;
    eprintln!(
        "route={route:?} rate={rate:.1} Hz latency={:?} steady underrun frames={} reopens={} recovered={}",
        device.latency(),
        device.underrun_frames() - underruns,
        device.reopens(),
        device.recovered_errors()
    );
    device.stop().unwrap();
    device.close();
}
