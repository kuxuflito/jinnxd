use jinnxd_audio::renderer::{RendererConfiguration, RendererState};
use serde_json::Value;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}
struct CountingAllocator;
#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNTING.get() {
            ALLOCATIONS.set(ALLOCATIONS.get() + 1);
        }
        // Forward the unchanged request to the system allocator.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        // The pointer and layout belong to the matching system allocation.
        unsafe { System.dealloc(pointer, layout) }
    }
}

fn bytes(record: &Value, field: &str) -> Vec<u8> {
    record[field]
        .as_array()
        .unwrap()
        .iter()
        .map(|value| value.as_u64().unwrap() as u8)
        .collect()
}

#[test]
fn mapped_voice_update_accepts_the_recorded_wave_descriptors() {
    let mut cases = 0;
    for line in include_str!("../../../tests/fixtures/audio-renderer-voices.jsonl").lines() {
        let record: Value = serde_json::from_str(line).unwrap();
        if record["quantum"] != 0 {
            continue;
        }
        let config = RendererConfiguration::parse(&bytes(&record, "configuration")).unwrap();
        let mut state = RendererState::new(
            config,
            jinnxd_audio::renderer::RendererPlatform::Switch,
            config.work_buffer_size(),
        )
        .unwrap();
        let expected = bytes(&record, "output");
        let mut output = vec![0xa5; expected.len()];
        let result = state
            .update(&bytes(&record, "input"), &mut output, &mut [])
            .unwrap_or_else(|error| {
                panic!("REV{} {}: {error}", record["revision"], record["test"])
            });
        assert_eq!(result, record["result"].as_u64().unwrap() as u32);
        assert_eq!(
            output, expected,
            "REV{} {}",
            record["revision"], record["test"]
        );
        cases += 1;
    }
    assert_eq!(cases, 48);
}

#[test]
fn voice_samples_and_next_update_progress_match_the_recording() {
    use jinnxd_memory::{GuestAddressSpace, GuestBacking};
    let mut state = None;
    let mut memory = None;
    let mut cases = 0;
    for line in include_str!("../../../tests/fixtures/audio-renderer-voices.jsonl").lines() {
        let record: Value = serde_json::from_str(line).unwrap();
        if record["quantum"] == 0 {
            let config = RendererConfiguration::parse(&bytes(&record, "configuration")).unwrap();
            state = Some(
                RendererState::new(
                    config,
                    jinnxd_audio::renderer::RendererPlatform::Switch,
                    config.work_buffer_size(),
                )
                .unwrap(),
            );
            let data = bytes(&record, "memory");
            let backing = GuestBacking::new(data.len()).unwrap();
            let mut mapped = GuestAddressSpace::new(backing, 32).unwrap();
            mapped.map(0x200000, 0, data.len() as u64).unwrap();
            mapped.write(0x200000, &data).unwrap();
            memory = Some(mapped);
        }
        let state = state.as_mut().unwrap();
        let expected = bytes(&record, "output");
        let mut output = vec![0x5a; expected.len()];
        assert_eq!(
            state
                .update(&bytes(&record, "input"), &mut output, &mut [])
                .unwrap(),
            record["result"].as_u64().unwrap() as u32
        );
        assert_eq!(
            output, expected,
            "update REV{} {} quantum{}",
            record["revision"], record["test"], record["quantum"]
        );
        ALLOCATIONS.set(0);
        COUNTING.set(true);
        let submitted = Cell::new(false);
        let result = state.render_quantum_with_submission(memory.as_ref().unwrap(), 0, || {
            submitted.set(true);
        });
        COUNTING.set(false);
        assert_eq!(ALLOCATIONS.get(), 0, "voice quantum allocated");
        assert!(submitted.get());
        let actual = result.unwrap();
        let expected = record["samples"].as_array().unwrap();
        assert_eq!(actual.len(), expected.len());
        for (i, (sample, expected)) in actual.iter().zip(expected).enumerate() {
            assert_eq!(
                sample.to_bits() as i32,
                expected.as_i64().unwrap() as i32,
                "sample{i} REV{} {} quantum{}",
                record["revision"],
                record["test"],
                record["quantum"]
            );
        }
        cases += 1;
    }
    assert_eq!(cases, 240);
}

#[test]
fn pool_errors_and_memory_remaps_match_recorded_updates() {
    use jinnxd_audio::renderer::RenderFault;
    use jinnxd_memory::{GuestAddressSpace, GuestBacking, GuestMemoryError};
    let mut state = None;
    let mut memory = None;
    let mut cases = 0;
    let mut faults = 0;
    for line in [
        include_str!("../../../tests/fixtures/audio-renderer-voice-boundaries.jsonl"),
        include_str!("../../../tests/fixtures/audio-renderer-voice-order.jsonl"),
    ]
    .into_iter()
    .flat_map(str::lines)
    {
        let record: Value = serde_json::from_str(line).unwrap();
        if record["quantum"] == 0 {
            let config = RendererConfiguration::parse(&bytes(&record, "configuration")).unwrap();
            state = Some(
                RendererState::new(
                    config,
                    jinnxd_audio::renderer::RendererPlatform::Switch,
                    config.work_buffer_size(),
                )
                .unwrap(),
            );
            let data = bytes(&record, "memory");
            let backing = GuestBacking::new(data.len()).unwrap();
            let mut mapped = GuestAddressSpace::new(backing, 32).unwrap();
            mapped.map(0x200000, 0, data.len() as u64).unwrap();
            mapped.write(0x200000, &data).unwrap();
            memory = Some(mapped);
        }
        let memory = memory.as_mut().unwrap();
        if record["unmap"] == true {
            memory.unmap(0x200000, 0x1000).unwrap();
        }
        if record["remap"] == true {
            memory.map(0x200000, 0, 0x1000).unwrap();
        }
        let state = state.as_mut().unwrap();
        let expected = bytes(&record, "output");
        let mut output = vec![0x5a; expected.len()];
        assert_eq!(
            state
                .update(&bytes(&record, "input"), &mut output, &mut [])
                .unwrap(),
            record["result"].as_u64().unwrap() as u32
        );
        let mismatch = output.iter().zip(&expected).position(|(a, b)| a != b);
        assert!(
            mismatch.is_none(),
            "update REV{} {} quantum{} byte{mismatch:?}",
            record["revision"],
            record["test"],
            record["quantum"]
        );
        ALLOCATIONS.set(0);
        COUNTING.set(true);
        let result = state.render_quantum(memory);
        COUNTING.set(false);
        assert_eq!(ALLOCATIONS.get(), 0, "voice quantum allocated");
        if record["fault"].is_null() {
            let actual = result.unwrap_or_else(|error| {
                panic!(
                    "REV{} {} quantum{}: {error}",
                    record["revision"], record["test"], record["quantum"]
                )
            });
            let expected = record["samples"].as_array().unwrap();
            assert_eq!(actual.len(), expected.len());
            for (i, (sample, expected)) in actual.iter().zip(expected).enumerate() {
                assert_eq!(
                    sample.to_bits() as i32,
                    expected.as_i64().unwrap() as i32,
                    "sample{i} REV{} {} quantum{}",
                    record["revision"],
                    record["test"],
                    record["quantum"]
                );
            }
        } else {
            // The recorded exception is a host memory fault, not a guest result code.
            assert!(
                matches!(
                    result,
                    Err(RenderFault::Memory(GuestMemoryError::Unmapped { .. }))
                ),
                "expected host memory fault REV{} {} quantum{}",
                record["revision"],
                record["test"],
                record["quantum"]
            );
            faults += 1;
        }
        cases += 1;
    }
    assert_eq!(cases, 260);
    assert_eq!(faults, 68);
}

#[test]
fn adpcm_accepts_full_declarations_and_copies_consumed_bytes() {
    use jinnxd_audio::renderer::AudioMemory;
    use jinnxd_memory::{GuestAddressSpace, GuestBacking, GuestMemoryError};
    struct CountedMemory {
        memory: GuestAddressSpace,
        admitted: Cell<u64>,
        copied: Cell<usize>,
    }
    impl AudioMemory for CountedMemory {
        fn admit_range(&self, address: u64, size: u64) -> Result<(), GuestMemoryError> {
            self.admitted.set(self.admitted.get() + size);
            self.memory.validate_mapped_range(address, size)
        }
        fn read(&self, address: u64, output: &mut [u8]) -> Result<(), GuestMemoryError> {
            self.copied.set(self.copied.get() + output.len());
            self.memory.read(address, output)
        }
        fn write(&self, address: u64, input: &[u8]) -> Result<(), GuestMemoryError> {
            self.memory.write(address, input)
        }
    }
    let record: Value = include_str!("../../../tests/fixtures/audio-renderer-voices.jsonl")
        .lines()
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .find(|record| {
            record["test"] == "adpcm" && record["revision"] == 8 && record["quantum"] == 0
        })
        .unwrap();
    let config = RendererConfiguration::parse(&bytes(&record, "configuration")).unwrap();
    let mut state = RendererState::new(
        config,
        jinnxd_audio::renderer::RendererPlatform::Switch,
        config.work_buffer_size(),
    )
    .unwrap();
    let data = bytes(&record, "memory");
    let backing = GuestBacking::new(data.len()).unwrap();
    let mut memory = GuestAddressSpace::new(backing, 32).unwrap();
    memory.map(0x200000, 0, data.len() as u64).unwrap();
    memory.write(0x200000, &data).unwrap();
    let memory = CountedMemory {
        memory,
        admitted: Cell::new(0),
        copied: Cell::new(0),
    };
    state
        .update(&bytes(&record, "input"), &mut [0; 4096], &mut [])
        .unwrap();
    let samples = state.render_quantum(&memory).unwrap();
    assert!(samples.iter().any(|sample| *sample != 0.0));
    assert_eq!(memory.admitted.get(), 576 + 32);
    assert!(memory.copied.get() < memory.admitted.get() as usize);
}

fn compare_selected_traces(selected: &[&str]) {
    use jinnxd_audio::renderer::RenderFault;
    use jinnxd_memory::{GuestAddressSpace, GuestBacking, GuestMemoryError};
    let mut state = None;
    let mut memory = None;
    let mut cases = 0;
    for line in include_str!("../../../tests/fixtures/audio-renderer-voice-review.jsonl").lines() {
        let record: Value = serde_json::from_str(line).unwrap();
        if !selected.contains(&record["test"].as_str().unwrap()) {
            continue;
        }
        if record["quantum"] == 0 {
            let config = RendererConfiguration::parse(&bytes(&record, "configuration")).unwrap();
            state = Some(
                RendererState::new(
                    config,
                    jinnxd_audio::renderer::RendererPlatform::Switch,
                    config.work_buffer_size(),
                )
                .unwrap(),
            );
            let data = bytes(&record, "memory");
            let backing = GuestBacking::new(data.len()).unwrap();
            let mut mapped = GuestAddressSpace::new(backing, 32).unwrap();
            mapped.map(0x200000, 0, data.len() as u64).unwrap();
            mapped.write(0x200000, &data).unwrap();
            memory = Some(mapped);
        }
        let state = state.as_mut().unwrap();
        let expected = bytes(&record, "output");
        let mut output = vec![0x5a; expected.len()];
        assert_eq!(
            state
                .update(&bytes(&record, "input"), &mut output, &mut [])
                .unwrap(),
            record["result"].as_u64().unwrap() as u32
        );
        assert_eq!(
            output, expected,
            "update REV{} {} quantum{}",
            record["revision"], record["test"], record["quantum"]
        );
        ALLOCATIONS.set(0);
        COUNTING.set(true);
        let result = state.render_quantum(memory.as_ref().unwrap());
        COUNTING.set(false);
        assert_eq!(ALLOCATIONS.get(), 0, "voice quantum allocated");
        if record["fault"].is_null() {
            let samples = result.unwrap();
            let expected = record["samples"].as_array().unwrap();
            assert_eq!(samples.len(), expected.len());
            for (i, (sample, expected)) in samples.iter().zip(expected).enumerate() {
                assert_eq!(
                    sample.to_bits() as i32,
                    expected.as_i64().unwrap() as i32,
                    "sample{i} REV{} {} quantum{}",
                    record["revision"],
                    record["test"],
                    record["quantum"]
                );
            }
        } else {
            assert_eq!(record["fault"], "OverflowException");
            // A negative native span length faults before committing local DSP progress.
            assert!(
                matches!(
                    result,
                    Err(RenderFault::Memory(GuestMemoryError::OutOfRange))
                ),
                "expected host span fault REV{} {} quantum{}",
                record["revision"],
                record["test"],
                record["quantum"]
            );
        }
        cases += 1;
    }
    assert_eq!(cases, selected.len() * 20);
}

#[test]
fn inactive_slots_keep_the_default_priority_during_voice_sort() {
    compare_selected_traces(&["inactive-order"]);
}

#[test]
fn force_mode_drops_fallback_after_real_pool_attachment() {
    compare_selected_traces(&["forced-attached"]);
}

#[test]
fn shrinking_pcm_faults_preserve_progress_and_allow_recovery() {
    compare_selected_traces(&["pcm-shrink", "float-shrink"]);
}

#[test]
fn version_one_adpcm_commands_share_the_base_scratch_channel() {
    compare_selected_traces(&["adpcm-stereo"]);
}

#[test]
fn extreme_pitches_match_the_recorded_resampling() {
    use jinnxd_audio::renderer::RenderFault;
    use jinnxd_memory::{GuestAddressSpace, GuestBacking};
    let mut state = None;
    let mut memory = None;
    let mut cases = 0;
    let mut faults = 0;
    for line in include_str!("../../../tests/fixtures/audio-renderer-voice-pitch.jsonl").lines() {
        let record: Value = serde_json::from_str(line).unwrap();
        let name = format!(
            "REV{} {} quantum{}",
            record["revision"], record["test"], record["quantum"]
        );
        if record["quantum"] == 0 {
            let config = RendererConfiguration::parse(&bytes(&record, "configuration")).unwrap();
            state = Some(
                RendererState::new(
                    config,
                    jinnxd_audio::renderer::RendererPlatform::Switch,
                    config.work_buffer_size(),
                )
                .unwrap(),
            );
            let data = bytes(&record, "memory");
            let backing = GuestBacking::new(data.len()).unwrap();
            let mut mapped = GuestAddressSpace::new(backing, 32).unwrap();
            mapped.map(0x200000, 0, data.len() as u64).unwrap();
            mapped.write(0x200000, &data).unwrap();
            memory = Some(mapped);
        }
        let state = state.as_mut().unwrap();
        let expected = bytes(&record, "output");
        let mut output = vec![0x5a; expected.len()];
        assert_eq!(
            state
                .update(&bytes(&record, "input"), &mut output, &mut [])
                .unwrap(),
            record["result"].as_u64().unwrap() as u32
        );
        assert_eq!(output, expected, "update {name}");
        ALLOCATIONS.set(0);
        COUNTING.set(true);
        let result = state.render_quantum(memory.as_ref().unwrap());
        COUNTING.set(false);
        assert_eq!(ALLOCATIONS.get(), 0, "voice quantum allocated");
        if record["fault"].is_null() {
            let samples = result.unwrap_or_else(|error| panic!("{name}: {error}"));
            let expected = record["samples"].as_array().unwrap();
            assert_eq!(samples.len(), expected.len());
            for (i, (sample, expected)) in samples.iter().zip(expected).enumerate() {
                assert_eq!(
                    sample.to_bits() as i32,
                    expected.as_i64().unwrap() as i32,
                    "sample{i} {name}"
                );
            }
        } else {
            // Negative ratios needing no samples slice past a buffer end and fault.
            assert_eq!(record["fault"], "ArgumentOutOfRangeException", "{name}");
            assert!(
                matches!(result, Err(RenderFault::InputRange)),
                "expected a range fault {name}"
            );
            faults += 1;
        }
        cases += 1;
    }
    assert_eq!(cases, 40);
    assert_eq!(faults, 2);
}
