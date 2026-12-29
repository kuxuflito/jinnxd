//! Replays the recorded Update, command generation and processing of
//! fixed-seed mix graphs and compares update replies, host faults and every mix
//! buffer sample.
#[path = "support/graph_replay.rs"]
mod graph_replay;
use graph_replay::{ALLOCATIONS, COUNTING, replay};
use jinnxd_audio::renderer::{DeviceChannels, RendererConfiguration, RendererState};
use jinnxd_audio::test_support::mix_fixture::WAVE_ADDRESS;
use jinnxd_memory::{GuestAddressSpace, GuestBacking};

#[test]
fn mix_graphs_match_the_recorded_updates_faults_and_samples() {
    let summary = replay(include_str!(
        "../../../tests/fixtures/audio-renderer-mixes.jsonl"
    ));
    println!("{summary:?}");
    // Each outcome class must occur so a replay cannot pass by skipping it.
    assert!(summary.compared > 100, "{summary:?}");
    assert!(summary.rejected_updates > 0, "{summary:?}");
    assert!(summary.update_faults > 0, "{summary:?}");
    assert!(summary.generation_faults > 0, "{summary:?}");
    assert!(summary.process_faults > 0, "{summary:?}");
    assert!(summary.skipped_quanta > 0, "{summary:?}");
}

/// The full corpus, recorded from a reference implementation into
/// `target/renderer-reference`.
#[test]
#[ignore = "requires the regenerated full corpus under target/renderer-reference"]
fn full_mix_corpus_matches_the_recording() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../target/renderer-reference/audio-renderer-mixes-full.jsonl"
    );
    let records = std::fs::read_to_string(path).unwrap();
    let summary = replay(&records);
    println!("{summary:?}");
    assert!(summary.compared > 1000, "{summary:?}");
    assert!(summary.process_faults > 0, "{summary:?}");
    assert!(summary.skipped_quanta > 0, "{summary:?}");
    assert!(summary.filtered_quanta > 0, "{summary:?}");
}

/// Guest address of the dense graph's circular buffer, inside its pool.
const CIRCULAR_ADDRESS: u64 = WAVE_ADDRESS + 0x4000;

/// Six six-channel voices with both biquad filters ramp into a six-buffer sub
/// mix; two full 24 by 24 sub mixes and a scaled 24-buffer final mix follow.
/// A six-channel biquad filter effect runs in the six-buffer sub mix and a
/// 24-entry buffer mix effect in the final mix. Every voice channel, mix and
/// effect generates its maximum command count. At 32 kHz two six-input device
/// sinks down-mix, upsample and interleave the final mix (six channels on a
/// surround device), and a six-input circular buffer sink writes it to guest
/// memory.
fn dense_request() -> (RendererConfiguration, Vec<u8>) {
    const VOICES: usize = 6;
    const MIXES: usize = 4;
    const SINKS: usize = 3;
    const EFFECTS: usize = 2;
    // Q14 low-pass coefficients: three numerator, then two denominator values.
    const LOW_PASS: [i16; 5] = [1024, 2048, 1024, 18432, -6656];
    let mut config = [0; RendererConfiguration::WIRE_SIZE];
    for (offset, value) in [
        (0, 32_000u32),
        (4, 160),
        (8, 78),
        (12, 3),
        (16, 6),
        (20, SINKS as u32),
        (24, EFFECTS as u32),
    ] {
        config[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }
    config[48..].copy_from_slice(b"REV1");
    let config = RendererConfiguration::parse(&config).unwrap();
    let pool_size = (VOICES * 4 + EFFECTS) * 32;
    let sections = [
        16,
        pool_size,
        VOICES * 112,
        VOICES * 368,
        EFFECTS * 192,
        MIXES * 2352,
        SINKS * 320,
        16,
    ];
    let total = 64 + sections.iter().sum::<usize>();
    let mut request = vec![0; total];
    let mut put = |offset: usize, bytes: &[u8]| {
        request[offset..offset + bytes.len()].copy_from_slice(bytes);
    };
    put(0, b"REV1");
    for (offset, size) in [
        (4, 16),
        (8, pool_size),
        (16, 672),
        (12, 2208),
        (20, EFFECTS * 192),
        (24, 9408),
        (28, SINKS * 320),
        (32, 16),
    ] {
        put(offset, &(size as u32).to_le_bytes());
    }
    put(60, &(total as u32).to_le_bytes());
    put(64, b"REV1");
    let pools = 80;
    put(pools, &WAVE_ADDRESS.to_le_bytes());
    put(pools + 8, &0x10000u64.to_le_bytes());
    put(pools + 16, &4u32.to_le_bytes());
    let resources = pools + pool_size;
    for i in 0..VOICES {
        let resource = resources + i * 112;
        for buffer in 0..6 {
            put(
                resource + 4 + buffer * 4,
                &(1.0f32 - 0.1 * buffer as f32).to_le_bytes(),
            );
        }
        put(resource + 100, &[1]);
    }
    let voices = resources + 672;
    for i in 0..VOICES {
        let voice = voices + i * 368;
        put(voice + 8, &[1, 1, 0, 2]);
        put(voice + 12, &48_000u32.to_le_bytes());
        put(voice + 24, &6u32.to_le_bytes());
        put(voice + 28, &1.0f32.to_le_bytes());
        put(voice + 32, &1.0f32.to_le_bytes());
        put(voice + 60, &1u32.to_le_bytes());
        put(voice + 88, &3i32.to_le_bytes());
        put(voice + 96, &WAVE_ADDRESS.to_le_bytes());
        put(voice + 104, &0x1000u64.to_le_bytes());
        put(voice + 116, &300u32.to_le_bytes());
        put(voice + 120, &[1]);
        for wave in 1..4 {
            put(voice + 96 + wave * 56 + 26, &[1]);
        }
        for channel in 0..6 {
            put(voice + 320 + channel * 4, &(channel as u32).to_le_bytes());
        }
        // Both filters: REV1 places 12-byte Q14 parameters at 36 and 48.
        for filter in [voice + 36, voice + 48] {
            put(filter, &[1]);
            for (k, coefficient) in LOW_PASS.iter().enumerate() {
                put(filter + 2 + k * 2, &coefficient.to_le_bytes());
            }
        }
    }
    let effects = voices + 2208;
    // A biquad filter effect on the six channels of sub mix 3.
    put(effects, &[6, 1, 1]);
    put(effects + 4, &3i32.to_le_bytes());
    for (k, coefficient) in LOW_PASS.iter().enumerate() {
        put(effects + 32 + 12 + k * 2, &coefficient.to_le_bytes());
    }
    put(effects + 32, &[0, 1, 2, 3, 4, 5, 5, 4, 3, 2, 1, 0]);
    put(effects + 32 + 22, &[6]);
    // A buffer mix effect moving all 24 buffers of the final mix.
    let buffer_mix = effects + 192;
    put(buffer_mix, &[1, 1, 1]);
    for i in 0..24 {
        put(buffer_mix + 32 + i, &[i as u8]);
        put(buffer_mix + 56 + i, &[(23 - i) as u8]);
        put(buffer_mix + 80 + i * 4, &0.5f32.to_le_bytes());
    }
    put(buffer_mix + 176, &24u32.to_le_bytes());
    let mixes = effects + EFFECTS * 192;
    // Index, buffer count, destination, volume, populated source buffers.
    for (index, count, destination, volume, sources) in [
        (0, 24u32, i32::MAX, 0.5f32, 0),
        (1, 24, 0, 1.0, 24),
        (2, 24, 1, 1.0, 24),
        (3, 6, 0, 1.0, 6),
    ] {
        let mix = mixes + index * 2352;
        put(mix, &volume.to_le_bytes());
        put(mix + 4, &48_000u32.to_le_bytes());
        put(mix + 8, &count.to_le_bytes());
        put(mix + 12, &[1]);
        put(mix + 16, &(index as i32).to_le_bytes());
        for volume in 0..sources * 24 {
            put(mix + 36 + volume * 4, &0.5f32.to_le_bytes());
        }
        put(mix + 2340, &destination.to_le_bytes());
        put(mix + 2344, &u32::MAX.to_le_bytes());
    }
    let sinks = mixes + MIXES * 2352;
    let inputs = [0, 1, 2, 3, 4, 5];
    // Used device sinks with six inputs and their own down-mix coefficients.
    for device in [sinks, sinks + 320] {
        put(device, &[1, 1]);
        put(device + 32 + 0x100, &6u32.to_le_bytes());
        put(device + 32 + 0x104, &inputs);
        put(device + 32 + 0x10B, &[1]);
        for (i, coefficient) in [0.5f32, 0.5, 0.25, 1.0].iter().enumerate() {
            put(device + 32 + 0x10C + i * 4, &coefficient.to_le_bytes());
        }
    }
    // A used circular buffer sink with six inputs.
    let circular = sinks + 640;
    put(circular, &[2, 1]);
    put(circular + 32, &CIRCULAR_ADDRESS.to_le_bytes());
    put(circular + 40, &0x1000u32.to_le_bytes());
    put(circular + 44, &6u32.to_le_bytes());
    put(circular + 48, &160u32.to_le_bytes());
    put(circular + 60, &inputs);
    (config, request)
}

#[test]
fn densest_graph_renders_without_allocating() {
    let (config, request) = dense_request();
    let mut state = RendererState::new(
        config,
        jinnxd_audio::renderer::RendererPlatform::Switch,
        config.work_buffer_size(),
    )
    .unwrap();
    let data: Vec<u8> = (0..2048i16)
        .flat_map(|i| (i % 200 * 97 - 9000).to_le_bytes())
        .collect();
    let mut memory = GuestAddressSpace::new(GuestBacking::new(0x10000).unwrap(), 32).unwrap();
    memory.map(WAVE_ADDRESS, 0, 0x10000).unwrap();
    memory.write(WAVE_ADDRESS, &data).unwrap();
    assert_eq!(state.update(&request, &mut [0; 4096], &mut []).unwrap(), 0);
    // A stereo device adds the down-mix commands, a surround device the widest buffers.
    for channels in [
        DeviceChannels::Stereo,
        DeviceChannels::Stereo,
        DeviceChannels::Surround,
        DeviceChannels::Surround,
    ] {
        state.set_device_channels(channels);
        ALLOCATIONS.set(0);
        COUNTING.set(true);
        let audible = state
            .render_quantum(&memory)
            .map(|samples| samples[..16].iter().any(|sample| *sample != 0.0));
        COUNTING.set(false);
        assert_eq!(ALLOCATIONS.get(), 0);
        // The final mix carries the voices through every sub mix to both sinks.
        assert!(audible.unwrap());
        let buffers: Vec<_> = state.device_buffers().collect();
        assert_eq!(buffers.len(), 2);
        for buffer in buffers {
            assert_eq!(buffer.channel_count, channels.count());
            assert!(buffer.samples.iter().any(|sample| *sample != 0));
        }
        assert_eq!(state.upsampler_states(1).map(<[_]>::len), Some(6));
        // Both voice filters and every effect channel ran.
        let filtered = |states: &[jinnxd_audio::renderer::BiquadState]| {
            states
                .iter()
                .all(|state| state.iter().any(|value| *value != 0.0))
        };
        assert!(filtered(state.voice_biquad_states(5).unwrap()));
        assert!(filtered(&state.effect_biquad_states(0).unwrap()));
        let mut written = [0; 320];
        memory.read(CIRCULAR_ADDRESS, &mut written).unwrap();
        assert!(written.iter().any(|byte| *byte != 0));
    }
}
