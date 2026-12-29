//! Replays the recorded Update, command generation and processing of graphs routed
//! through splitters and compares update replies, host faults and samples.
#[path = "support/graph_replay.rs"]
mod graph_replay;
use graph_replay::{ALLOCATIONS, COUNTING, replay};
use jinnxd_audio::renderer::{DeviceChannels, RendererConfiguration, RendererState};
use jinnxd_audio::test_support::mix_fixture::WAVE_ADDRESS;
use jinnxd_memory::{GuestAddressSpace, GuestBacking};

#[test]
fn splitter_graphs_replay_updates_faults_and_samples() {
    let summary = replay(include_str!(
        "../../../tests/fixtures/audio-renderer-splitters.jsonl"
    ));
    println!("{summary:?}");
    // Each outcome class must occur so a replay cannot pass by skipping it.
    assert!(summary.compared > 100, "{summary:?}");
    assert!(summary.rejected_updates > 0, "{summary:?}");
    assert!(summary.update_faults > 0, "{summary:?}");
    assert!(summary.generation_faults > 1, "{summary:?}");
    assert!(summary.unrecorded_filter_quanta > 1, "{summary:?}");
}

/// The full corpus, recorded from a reference implementation into
/// `target/renderer-reference`.
#[test]
#[ignore = "requires the regenerated full corpus under target/renderer-reference"]
fn full_splitter_corpus_matches_the_recording() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../target/renderer-reference/audio-renderer-splitters-full.jsonl"
    );
    let records = std::fs::read_to_string(path).unwrap();
    let summary = replay(&records);
    println!("{summary:?}");
    assert!(summary.compared > 1000, "{summary:?}");
    assert!(summary.generation_faults > 0, "{summary:?}");
    assert!(summary.unrecorded_filter_quanta > 0, "{summary:?}");
}

#[test]
fn splitter_biquads_replay_commands_and_samples() {
    let summary = replay(include_str!(
        "../../../tests/fixtures/audio-renderer-splitter-biquad.jsonl"
    ));
    println!("{summary:?}");
    assert!(summary.compared > 80, "{summary:?}");
    assert!(summary.fused_filter_commands > 300, "{summary:?}");
    assert_eq!(summary.unrecorded_filter_quanta, 0, "{summary:?}");
    assert!(summary.skipped_quanta > 0, "{summary:?}");
    assert!(summary.nan_samples > 0, "{summary:?}");
}

/// The full corpus, recorded from a reference implementation into
/// `target/renderer-reference`.
#[test]
#[ignore = "requires the regenerated full corpus under target/renderer-reference"]
fn full_splitter_biquad_corpus_matches_the_recording() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../target/renderer-reference/audio-renderer-splitter-biquad-full.jsonl"
    );
    let records = std::fs::read_to_string(path).unwrap();
    let summary = replay(&records);
    println!("{summary:?}");
    assert!(summary.compared > 1000, "{summary:?}");
    assert!(summary.fused_filter_commands > 2000, "{summary:?}");
    assert!(summary.generation_faults > 0, "{summary:?}");
}

const VOICES: usize = 6;
/// Two device sinks and a circular buffer sink read the final mix.
const SINKS: usize = 3;
/// Guest address of the circular buffer, inside the wave's pool.
const CIRCULAR_ADDRESS: u64 = WAVE_ADDRESS + 0x4000;
/// One destination per voice channel, then three per buffer of the routed sub mix.
const DESTINATIONS: usize = VOICES * 6 + 72;

/// Six six-channel voices each route every channel through their own
/// splitter into a six-buffer sub mix. A 24-buffer sub mix routes through a
/// seventh splitter whose 72 destinations each mix into all 24 final mix
/// buffers, more than the per-mix reservation without splitters. Every
/// destination generates its maximum command count. At 32 kHz two six-input
/// device sinks down-mix, upsample and interleave the final mix and a six-input
/// circular buffer sink writes it to guest memory. With `shared`, every
/// voice routes through the 72-destination list instead: each channel takes
/// twelve grouped ramps, and stopping prepares depop over all 72 per channel.
fn dense_splitter_request(play: u8, shared: bool) -> (RendererConfiguration, Vec<u8>) {
    let mut config = [0; RendererConfiguration::WIRE_SIZE];
    for (offset, value) in [
        (0, 32_000u32),
        (4, 160),
        (8, 54),
        (12, 2),
        (16, VOICES as u32),
        (20, SINKS as u32),
        (36, VOICES as u32 + 1),
        (40, DESTINATIONS as u32),
    ] {
        config[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }
    config[48..].copy_from_slice(b"REV5");
    let config = RendererConfiguration::parse(&config).unwrap();
    let mut splitters = Vec::new();
    let word = |bytes: &mut Vec<u8>, value: u32| bytes.extend_from_slice(&value.to_le_bytes());
    for value in [
        u32::from_le_bytes(*b"SNDH"),
        VOICES as u32 + 1,
        DESTINATIONS as u32,
    ] {
        word(&mut splitters, value);
    }
    splitters.extend_from_slice(&[0; 20]);
    for splitter in 0..=VOICES {
        let ids: Vec<u32> = if splitter < VOICES {
            (0..6)
                .map(|channel| (splitter * 6 + channel) as u32)
                .collect()
        } else {
            (VOICES * 6..DESTINATIONS).map(|id| id as u32).collect()
        };
        for value in [
            u32::from_le_bytes(*b"SNDI"),
            splitter as u32,
            48_000,
            ids.len() as u32,
        ] {
            word(&mut splitters, value);
        }
        for id in ids {
            word(&mut splitters, id);
        }
        splitters.extend_from_slice(&[0; 12]);
    }
    for id in 0..DESTINATIONS {
        let (mix, buffers) = if id < VOICES * 6 { (2u32, 6) } else { (0, 24) };
        word(&mut splitters, u32::from_le_bytes(*b"SNDD"));
        word(&mut splitters, id as u32);
        for buffer in 0..24 {
            let volume = if buffer < buffers { 0.5f32 } else { 0.0 };
            splitters.extend_from_slice(&volume.to_le_bytes());
        }
        word(&mut splitters, mix);
        splitters.extend_from_slice(&[1, 0, 0, 0]);
    }
    let sections = [
        16,
        VOICES * 4 * 32,
        VOICES * 112,
        VOICES * 368,
        splitters.len(),
        3 * 2352,
        SINKS * 320,
        16,
    ];
    let total = 64 + sections.iter().sum::<usize>();
    let mut request = vec![0; total];
    let mut put = |offset: usize, bytes: &[u8]| {
        request[offset..offset + bytes.len()].copy_from_slice(bytes);
    };
    put(0, b"REV5");
    for (offset, size) in [
        (4, 16),
        (8, VOICES * 128),
        (16, VOICES * 112),
        (12, VOICES * 368),
        (36, splitters.len()),
        (24, 3 * 2352),
        (28, SINKS * 320),
        (32, 16),
    ] {
        put(offset, &(size as u32).to_le_bytes());
    }
    put(60, &(total as u32).to_le_bytes());
    put(64, b"REV5");
    let pools = 80;
    put(pools, &WAVE_ADDRESS.to_le_bytes());
    put(pools + 8, &0x10000u64.to_le_bytes());
    put(pools + 16, &4u32.to_le_bytes());
    let voices = pools + VOICES * 128 + VOICES * 112;
    for i in 0..VOICES {
        let voice = voices + i * 368;
        // Started voices are sent as new; a stop keeps their play history.
        put(voice + 8, &[u8::from(play == 0), 1, play, 2]);
        put(voice + 12, &48_000u32.to_le_bytes());
        put(voice + 24, &6u32.to_le_bytes());
        put(voice + 28, &1.0f32.to_le_bytes());
        put(voice + 32, &1.0f32.to_le_bytes());
        put(voice + 60, &1u32.to_le_bytes());
        put(voice + 88, &i32::MAX.to_le_bytes());
        let splitter = if shared { VOICES } else { i };
        put(voice + 92, &(splitter as u32).to_le_bytes());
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
    }
    let splitter_start = voices + VOICES * 368;
    put(splitter_start, &splitters);
    let mixes = splitter_start + splitters.len();
    // Index, buffer count, destination mix, destination splitter.
    for (index, count, destination, splitter) in [
        (0, 24u32, i32::MAX, u32::MAX),
        (1, 24, i32::MAX, VOICES as u32),
        (2, 6, 1, u32::MAX),
    ] {
        let mix = mixes + index * 2352;
        put(mix, &1.0f32.to_le_bytes());
        put(mix + 4, &48_000u32.to_le_bytes());
        put(mix + 8, &count.to_le_bytes());
        put(mix + 12, &[1]);
        put(mix + 16, &(index as i32).to_le_bytes());
        for volume in 0..6 * 24 {
            put(mix + 36 + volume * 4, &0.5f32.to_le_bytes());
        }
        put(mix + 2340, &destination.to_le_bytes());
        put(mix + 2344, &splitter.to_le_bytes());
    }
    let sinks = mixes + 3 * 2352;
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

fn wave_memory() -> GuestAddressSpace {
    let data: Vec<u8> = (0..2048i16)
        .flat_map(|i| (i % 200 * 97 - 9000).to_le_bytes())
        .collect();
    let mut memory = GuestAddressSpace::new(GuestBacking::new(0x10000).unwrap(), 32).unwrap();
    memory.map(WAVE_ADDRESS, 0, 0x10000).unwrap();
    memory.write(WAVE_ADDRESS, &data).unwrap();
    memory
}

/// Renders one quantum on a stereo or surround device, asserting it allocates
/// nothing; returns whether the final mix is audible. Both device sinks hand
/// over a buffer in the device layout every quantum.
fn render_without_allocating(
    state: &mut RendererState,
    memory: &GuestAddressSpace,
    channels: DeviceChannels,
) -> bool {
    state.set_device_channels(channels);
    ALLOCATIONS.set(0);
    COUNTING.set(true);
    let audible = state
        .render_quantum(memory)
        .map(|samples| samples[..16].iter().any(|sample| *sample != 0.0));
    COUNTING.set(false);
    assert_eq!(ALLOCATIONS.get(), 0);
    let buffers: Vec<_> = state.device_buffers().collect();
    assert_eq!(buffers.len(), 2);
    for buffer in buffers {
        assert_eq!(buffer.channel_count, channels.count());
    }
    audible.unwrap()
}

/// Whether the circular buffer sink has written the final mix.
fn circular_written(memory: &GuestAddressSpace) -> bool {
    let mut written = [0; 320];
    memory.read(CIRCULAR_ADDRESS, &mut written).unwrap();
    written.iter().any(|byte| *byte != 0)
}

fn update(state: &mut RendererState, play: u8, shared: bool) {
    let (_, request) = dense_splitter_request(play, shared);
    assert_eq!(state.update(&request, &mut [0; 4096], &mut []).unwrap(), 0);
}

/// Plays two quanta of a graph, then stops it into depop, without allocating.
fn play_and_stop(shared: bool) {
    let (config, _) = dense_splitter_request(0, shared);
    let mut state = RendererState::new(
        config,
        jinnxd_audio::renderer::RendererPlatform::Switch,
        config.work_buffer_size(),
    )
    .unwrap();
    let memory = wave_memory();
    update(&mut state, 0, shared);
    for channels in [DeviceChannels::Stereo, DeviceChannels::Surround] {
        // The final mix carries the voices through the splitters to the sinks.
        assert!(render_without_allocating(&mut state, &memory, channels));
    }
    assert!(circular_written(&memory));
    update(&mut state, 1, shared);
    render_without_allocating(&mut state, &memory, DeviceChannels::Surround);
}

#[test]
fn densest_splitter_graph_renders_without_allocating() {
    play_and_stop(false);
}

#[test]
fn shared_splitter_list_renders_without_allocating() {
    play_and_stop(true);
}

#[test]
fn routing_growth_between_updates_is_reserved_by_the_update() {
    let (config, _) = dense_splitter_request(0, false);
    let mut state = RendererState::new(
        config,
        jinnxd_audio::renderer::RendererPlatform::Switch,
        config.work_buffer_size(),
    )
    .unwrap();
    let memory = wave_memory();
    update(&mut state, 0, false);
    assert!(render_without_allocating(
        &mut state,
        &memory,
        DeviceChannels::Stereo
    ));
    // Every voice moves onto the long list.
    update(&mut state, 0, true);
    assert!(render_without_allocating(
        &mut state,
        &memory,
        DeviceChannels::Surround
    ));
    update(&mut state, 1, true);
    render_without_allocating(&mut state, &memory, DeviceChannels::Surround);
}

/// One six-channel voice playing through a list of `destinations`
/// destinations, each mixing into all six buffers of the final mix. Every
/// channel prepares depop over the whole list, disabled while the voice
/// plays, and ramps its own elements into six buffers: twelve commands per
/// list element. With `filtered`, a REV12 graph whose destinations enable
/// both biquad filters mixes into all 24 buffers of the final mix, so each
/// element takes 24 multi-tap filter-and-mix commands instead of its ramps.
fn long_list_request(destinations: usize, filtered: bool) -> (RendererConfiguration, Vec<u8>) {
    let (revision, buffers, destination_size) = if filtered {
        // The revision digit is b'0' plus the revision.
        (*b"REV<", 24usize, 144)
    } else {
        (*b"REV5", 6, 112)
    };
    let mut config = [0; RendererConfiguration::WIRE_SIZE];
    for (offset, value) in [
        (0, 48_000u32),
        (4, 240),
        (8, buffers as u32),
        (12, 0),
        (16, 6),
        (20, 1),
        (36, 1),
        (40, destinations as u32),
    ] {
        config[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }
    config[48..].copy_from_slice(&revision);
    let config = RendererConfiguration::parse(&config).unwrap();
    let mut splitters = Vec::new();
    let word = |bytes: &mut Vec<u8>, value: u32| bytes.extend_from_slice(&value.to_le_bytes());
    for value in [u32::from_le_bytes(*b"SNDH"), 1, destinations as u32] {
        word(&mut splitters, value);
    }
    splitters.extend_from_slice(&[0; 20]);
    for value in [u32::from_le_bytes(*b"SNDI"), 0, 48_000, destinations as u32] {
        word(&mut splitters, value);
    }
    for id in 0..destinations {
        word(&mut splitters, id as u32);
    }
    splitters.extend_from_slice(&[0; 12]);
    for id in 0..destinations {
        let start = splitters.len();
        word(&mut splitters, u32::from_le_bytes(*b"SNDD"));
        word(&mut splitters, id as u32);
        for buffer in 0..24 {
            let volume = if buffer < buffers { 0.5f32 } else { 0.0 };
            splitters.extend_from_slice(&volume.to_le_bytes());
        }
        word(&mut splitters, 0);
        if filtered {
            // Two enabled Q14 filters passing half of the input.
            for _ in 0..2 {
                splitters.extend_from_slice(&[1, 0]);
                splitters.extend_from_slice(&8192i16.to_le_bytes());
                splitters.extend_from_slice(&[0; 8]);
            }
        }
        splitters.extend_from_slice(&[1, 0]);
        splitters.resize(start + destination_size, 0);
    }
    splitters.resize(splitters.len().next_multiple_of(16), 0);
    let voices = 6;
    let sections = [
        (4, 16),
        (8, voices * 128),
        (16, voices * 112),
        (12, voices * 368),
        (36, splitters.len()),
        // From REV7 the mixes follow a 32-byte header with their count.
        (24, if filtered { 32 + 2352 } else { 2352 }),
        (28, 320),
        (32, 16),
    ];
    let total = 64 + sections.iter().map(|(_, size)| size).sum::<usize>();
    let mut request = vec![0; total];
    let mut put = |offset: usize, bytes: &[u8]| {
        request[offset..offset + bytes.len()].copy_from_slice(bytes);
    };
    put(0, &revision);
    for (offset, size) in sections {
        put(offset, &(size as u32).to_le_bytes());
    }
    put(60, &(total as u32).to_le_bytes());
    put(64, &revision);
    let pools = 80;
    put(pools, &WAVE_ADDRESS.to_le_bytes());
    put(pools + 8, &0x10000u64.to_le_bytes());
    put(pools + 16, &4u32.to_le_bytes());
    let voice = pools + voices * 128 + voices * 112;
    put(voice + 8, &[1, 1, 0, 2]);
    put(voice + 12, &48_000u32.to_le_bytes());
    put(voice + 24, &6u32.to_le_bytes());
    put(voice + 28, &1.0f32.to_le_bytes());
    put(voice + 32, &1.0f32.to_le_bytes());
    put(voice + 60, &1u32.to_le_bytes());
    put(voice + 88, &i32::MAX.to_le_bytes());
    put(voice + 92, &0u32.to_le_bytes());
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
    let mut mix = voice + voices * 368 + splitters.len();
    put(voice + voices * 368, &splitters);
    if filtered {
        put(mix + 4, &1u32.to_le_bytes());
        mix += 32;
    }
    put(mix, &1.0f32.to_le_bytes());
    put(mix + 4, &48_000u32.to_le_bytes());
    put(mix + 8, &(buffers as u32).to_le_bytes());
    put(mix + 12, &[1]);
    put(mix + 2340, &i32::MAX.to_le_bytes());
    put(mix + 2344, &u32::MAX.to_le_bytes());
    (config, request)
}

/// A playing voice's channels each prepare depop over its whole splitter
/// list besides ramping their own elements, so the update reserves both.
#[test]
fn long_splitter_voice_renders_without_allocation() {
    let (config, request) = long_list_request(400, false);
    let mut state = RendererState::new(
        config,
        jinnxd_audio::renderer::RendererPlatform::Switch,
        config.work_buffer_size(),
    )
    .unwrap();
    let memory = wave_memory();
    state.start();
    assert_eq!(
        state.update(&request, &mut [0; 0x4000], &mut []).unwrap(),
        0
    );
    for _ in 0..2 {
        ALLOCATIONS.set(0);
        COUNTING.set(true);
        let rendered = state.render_quantum(&memory).map(|_| ());
        COUNTING.set(false);
        rendered.unwrap();
        assert_eq!(ALLOCATIONS.get(), 0);
    }
    let ramps = state
        .command_trace()
        .filter(|command| command.kind == "MixRamp")
        .count();
    assert_eq!(ramps, 400 * 6);
    let depops = state
        .command_trace()
        .filter(|command| command.kind == "DepopPrepare" && !command.enabled)
        .count();
    assert_eq!(depops, 400 * 6);
    // The update reserves exactly what the list generates.
    assert_eq!(state.update_reserved_commands(), ramps + depops);
}

/// Filtering destinations have no grouped form: each element of a playing
/// voice's list takes one filter-and-mix command per audible buffer, up to
/// 24, besides the six depop preparations, and the update reserves exactly that.
#[test]
fn filtered_splitter_voice_renders_without_allocation() {
    let (config, request) = long_list_request(100, true);
    let mut state = RendererState::new(
        config,
        jinnxd_audio::renderer::RendererPlatform::Switch,
        config.work_buffer_size(),
    )
    .unwrap();
    let memory = wave_memory();
    state.start();
    assert_eq!(
        state.update(&request, &mut [0; 0x4000], &mut []).unwrap(),
        0
    );
    let mut audible = false;
    for _ in 0..2 {
        ALLOCATIONS.set(0);
        COUNTING.set(true);
        let rendered = state
            .render_quantum(&memory)
            .map(|samples| samples.iter().any(|sample| *sample != 0.0));
        COUNTING.set(false);
        audible |= rendered.unwrap();
        assert_eq!(ALLOCATIONS.get(), 0);
    }
    assert!(audible);
    let filters = state
        .command_trace()
        .filter(|command| command.kind == "MultiTapBiquadFilterAndMix")
        .count();
    assert_eq!(filters, 100 * 24);
    let depops = state
        .command_trace()
        .filter(|command| command.kind == "DepopPrepare" && !command.enabled)
        .count();
    assert_eq!(depops, 100 * 6);
    assert_eq!(state.update_reserved_commands(), filters + depops);
}
