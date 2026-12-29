//! Ring commands over guest memory: conversions, offsets and faults.
use super::{Addresses, Parameter, Ring, RingCommand, RingEffect, Role};
use crate::renderer::RenderFault;
use crate::renderer::command::Buffers;
use jinnxd_memory::{GuestAddressSpace, GuestBacking};

const BASE: u64 = 0x1_0000;
const SEND: u64 = BASE;
const RETURN: u64 = BASE + 0x1000;
const SAMPLES: usize = 12;

fn memory() -> GuestAddressSpace {
    let mut memory = GuestAddressSpace::new(GuestBacking::new(0x1_0000).unwrap(), 32).unwrap();
    memory.map(BASE, 0, 0x1_0000).unwrap();
    memory
}

fn read_words(memory: &GuestAddressSpace, address: u64, count: usize) -> Vec<u32> {
    let mut bytes = vec![0; count * 4];
    memory.read(address, &mut bytes).unwrap();
    bytes
        .chunks_exact(4)
        .map(|chunk| u32::from_le_bytes(chunk.try_into().unwrap()))
        .collect()
}

fn write_words(memory: &GuestAddressSpace, address: u64, words: &[u32]) {
    let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    memory.write(address, &bytes).unwrap();
}

/// The resolved addresses of rings at `SEND` and `RETURN`.
fn auxiliary_addresses() -> Addresses {
    Addresses {
        send_info: SEND + 0x40,
        send_base: SEND + 0x80,
        return_info: RETURN + 0x40,
        return_base: RETURN + 0x80,
    }
}

fn auxiliary(input: u32, output: u32, size: u32, advance: u32) -> RingCommand {
    RingCommand::Auxiliary {
        input,
        output,
        addresses: auxiliary_addresses(),
        ring: Ring {
            size,
            advance,
            channel_offset: 0,
        },
    }
}

/// Runs `command` over `buffer_count` buffers of `SAMPLES` samples.
fn run(
    command: &RingCommand,
    enabled: bool,
    samples: &mut [f32],
    memory: &GuestAddressSpace,
) -> Result<(), RenderFault> {
    let buffer_count = (samples.len() / SAMPLES) as u64;
    command.process(
        enabled,
        &mut Buffers {
            samples,
            sample_count: SAMPLES,
            buffer_count,
        },
        memory,
    )
}

/// Full blocks of eight samples round half to even and turn NaN and
/// out-of-range values into `i32::MIN`; the rest truncate and saturate. The
/// input keeps the converted values; the output takes the return ring.
#[test]
fn auxiliary_sends_converted_samples_and_takes_the_return_ring() {
    let memory = memory();
    let returned: Vec<u32> = (0..SAMPLES as u32).map(|i| i * 1000).collect();
    write_words(&memory, RETURN + 0x80, &returned);
    let block = [2.5, -2.5, 1e10, f32::NAN, 0.5, 1.5, -0.5, 3.7];
    let tail = [2.5, -2.5, 1e10, f32::NAN];
    let mut samples: Vec<f32> = block.iter().chain(&tail).copied().collect();
    samples.resize(2 * SAMPLES, 0.0);
    run(&auxiliary(0, 1, 64, 12), true, &mut samples, &memory).unwrap();

    let sent: Vec<i32> = read_words(&memory, SEND + 0x80, SAMPLES)
        .into_iter()
        .map(|word| word as i32)
        .collect();
    let min = i32::MIN;
    assert_eq!(
        sent,
        [2, -2, min, min, 0, 2, 0, 4, 2, -2, i32::MAX, 0],
        "sent samples"
    );
    let input: Vec<i32> = samples[..SAMPLES].iter().map(|s| *s as i32).collect();
    assert_eq!(input, sent, "the input keeps the sent values");
    let output: Vec<u32> = samples[SAMPLES..].iter().map(|s| *s as u32).collect();
    assert_eq!(output, returned);
    assert_eq!(
        read_words(&memory, SEND + 0x44, 1),
        [12],
        "send write offset"
    );
    assert_eq!(
        read_words(&memory, RETURN + 0x40, 1),
        [12],
        "return read offset"
    );
}

/// Commands of all but the last channel leave the offsets, and a channel
/// starting past the ring's end is neither written nor read: the last
/// channel's command then never advances the offsets, and the ring stops.
#[test]
fn a_channel_starting_past_the_end_stalls_the_ring() {
    let memory = memory();
    let mut effect = RingEffect::new(Role::Auxiliary);
    let mut specific = vec![0; 160];
    specific[..24].copy_from_slice(&[0, 1].repeat(12));
    specific[24..48].copy_from_slice(&[0, 1].repeat(12));
    specific[48..52].copy_from_slice(&2u32.to_le_bytes());
    specific[56..60].copy_from_slice(&30u32.to_le_bytes());
    effect.parameter = Parameter::decode(&specific);
    effect.addresses = auxiliary_addresses();
    write_words(&memory, RETURN + 0x80, &[9; 30]);
    let mut offsets = Vec::new();
    let mut returned = Vec::new();
    for _ in 0..4 {
        let mut commands = Vec::new();
        effect
            .generate(0, SAMPLES as u32, |command| {
                commands.push(command);
                Ok(())
            })
            .unwrap();
        let mut samples = vec![1.0; 2 * SAMPLES];
        for command in &commands {
            run(command, true, &mut samples, &memory).unwrap();
        }
        offsets.push(read_words(&memory, SEND + 0x44, 1)[0]);
        returned.push(samples[SAMPLES..].iter().all(|s| *s == 9.0));
    }
    assert_eq!(offsets, [24, 24, 24, 24]);
    // From the second quantum the second channel starts past the end.
    assert_eq!(returned, [true, false, false, false]);
}

/// A capture command finds its DSP info a whole header past the CPU info, at
/// the first samples, so the offsets and counts it writes replace samples.
#[test]
fn capture_counts_overwrite_the_first_samples() {
    let memory = memory();
    let command = RingCommand::Capture {
        input: 0,
        cpu_info: SEND,
        output_buffer: SEND + 0x80,
        ring: Ring {
            size: 64,
            advance: 12,
            channel_offset: 0,
        },
    };
    let mut samples: Vec<f32> = (0..SAMPLES).map(|i| (i * 100 + 50) as f32).collect();
    run(&command, true, &mut samples, &memory).unwrap();
    let data = read_words(&memory, SEND + 0x80, SAMPLES);
    // Sample 1 held 150, so the write offset advances from 150.
    assert_eq!(data[1], (150 + 12) % 64, "write offset over sample 1");
    // The DSP total, sample 3 (350), is ahead of the CPU total (0) by more
    // than the ring: the lost count over sample 2 takes 250 - 0 + 12.
    assert_eq!(data[2], 262, "lost count over sample 2");
    assert_eq!(data[3], 350 + (150 + 12) % 64, "total over sample 3");
    assert_eq!(data[4..], [450, 550, 650, 750, 850, 950, 1050, 1150]);
}

/// Disabled, the auxiliary buffer resets both DSP infos, keeping the lost
/// counts, and copies its input to its output.
#[test]
fn disabled_auxiliary_resets_infos_and_passes_input_through() {
    let memory = memory();
    for info in [SEND + 0x40, RETURN + 0x40] {
        write_words(&memory, info, &[5, 6, 7, 8]);
    }
    let mut samples: Vec<f32> = (0..2 * SAMPLES).map(|i| i as f32 + 0.25).collect();
    run(&auxiliary(0, 1, 64, 12), false, &mut samples, &memory).unwrap();
    for info in [SEND + 0x40, RETURN + 0x40] {
        assert_eq!(read_words(&memory, info, 4), [0, 0, 7, 0]);
    }
    assert_eq!(samples[..SAMPLES], samples[SAMPLES..]);
    assert_eq!(samples[0], 0.25, "a disabled ring does not convert");
}

/// A buffer index past the buffers is an empty buffer: commands fault only
/// where they read or write its samples.
#[test]
fn missing_buffers_fault_where_their_samples_are_used() {
    let memory = memory();
    let mut samples = vec![1.0; 2 * SAMPLES];
    let output_missing = |size| auxiliary(0, 40, size, 12);
    for size in [64, 0] {
        let fault = run(&output_missing(size), true, &mut samples, &memory);
        assert!(
            matches!(fault, Err(RenderFault::IndexRange(_))),
            "{size}: {fault:?}"
        );
    }
    let fault = run(&output_missing(64), false, &mut samples, &memory);
    assert!(
        matches!(fault, Err(RenderFault::IndexRange(_))),
        "{fault:?}"
    );
    // An empty input copies nothing.
    run(&auxiliary(40, 1, 64, 12), false, &mut samples, &memory).unwrap();
    assert!(samples.iter().all(|s| *s == 1.0));
    // An empty input faults once a sample would be sent.
    let fault = run(&auxiliary(40, 1, 64, 12), true, &mut samples, &memory);
    assert!(
        matches!(fault, Err(RenderFault::IndexRange(_))),
        "{fault:?}"
    );
}

/// Offsets are multiplied by the sample size in 32 bits: a ring offset of
/// 2^30 samples addresses the ring's start.
#[test]
fn byte_offsets_wrap_in_32_bits() {
    let memory = memory();
    write_words(&memory, SEND + 0x44, &[0x4000_0000]);
    let mut samples = vec![7.0; 2 * SAMPLES];
    run(
        &auxiliary(0, 0, 0x4000_0004, 12),
        true,
        &mut samples,
        &memory,
    )
    .unwrap();
    // Four samples fit before the end at the wrapped byte offset 0; the
    // other eight wrap to offset 0 and overwrite them.
    assert_eq!(
        read_words(&memory, SEND + 0x80, 9),
        [7, 7, 7, 7, 7, 7, 7, 7, 0]
    );
    assert_eq!(read_words(&memory, SEND + 0x44, 1), [8]);
}

/// A guest address outside guest memory faults the command.
#[test]
fn unmapped_rings_fault() {
    let memory = memory();
    let command = RingCommand::Capture {
        input: 0,
        cpu_info: 0x50_0000,
        output_buffer: 0x50_0080,
        ring: Ring {
            size: 64,
            advance: 12,
            channel_offset: 0,
        },
    };
    let mut samples = vec![1.0; SAMPLES];
    let fault = run(&command, true, &mut samples, &memory);
    assert!(matches!(fault, Err(RenderFault::Memory(_))), "{fault:?}");
}

#[test]
fn page_fault_keeps_written_bytes_without_quantizing_input() {
    let mut memory = memory();
    memory.unmap(SEND + 0x1000, 0x1000).unwrap();
    let command = RingCommand::Capture {
        input: 0,
        cpu_info: SEND,
        output_buffer: SEND + 0xff9,
        ring: Ring {
            size: 64,
            advance: 12,
            channel_offset: 0,
        },
    };
    let mut samples = vec![1.5; SAMPLES];
    let fault = run(&command, true, &mut samples, &memory);
    assert!(matches!(fault, Err(RenderFault::Memory(_))), "{fault:?}");
    assert_eq!(samples, vec![1.5; SAMPLES]);
    let mut prefix = [0; 7];
    memory.read(SEND + 0xff9, &mut prefix).unwrap();
    assert_eq!(prefix, [2, 0, 0, 0, 2, 0, 0]);
    assert_eq!(
        read_words(&memory, SEND + super::HEADER_SIZE + super::WRITE_OFFSET, 3),
        [0; 3]
    );
}

#[test]
fn ring_wrap_keeps_vector_rounding_until_the_command_tail() {
    let memory = memory();
    write_words(
        &memory,
        SEND + super::HEADER_SIZE + super::WRITE_OFFSET,
        &[6],
    );
    let mut samples = vec![1.5; SAMPLES];
    let command = RingCommand::Capture {
        input: 0,
        cpu_info: SEND,
        output_buffer: SEND + 0x80,
        ring: Ring {
            size: 10,
            advance: 0,
            channel_offset: 0,
        },
    };
    run(&command, true, &mut samples, &memory).unwrap();
    assert_eq!(
        read_words(&memory, SEND + 0x80, 10),
        [2, 2, 2, 2, 1, 1, 1, 1, 2, 2]
    );
    assert_eq!(samples, [vec![2.0; 8], vec![1.0; 4]].concat());
}

#[test]
#[cfg(target_arch = "x86_64")]
fn capture_quantum_counts_native_send_and_input_quantization() {
    if !std::arch::is_x86_feature_detected!("avx") {
        return;
    }
    super::super::arithmetic::reset_native_activity();
    let memory = memory();
    let command = RingCommand::Capture {
        input: 0,
        cpu_info: SEND,
        output_buffer: SEND + 0x80,
        ring: Ring {
            size: 1024,
            advance: 0,
            channel_offset: 0,
        },
    };
    let mut samples = [1.5; 240];
    command
        .process(
            true,
            &mut Buffers {
                samples: &mut samples,
                sample_count: 240,
                buffer_count: 1,
            },
            &memory,
        )
        .unwrap();
    assert_eq!(samples, [2.0; 240]);
    assert_eq!(read_words(&memory, SEND + 0x80, 240), [2; 240]);
    let counts = super::super::arithmetic::native_activity();
    assert_eq!(counts, [0, 0, 0, 480, 240]);
    eprintln!(
        "capture quantum native lanes (mix, volume, dot, float-to-int, int-to-float): {counts:?}; send converts 240 samples instead of 960 byte conversions"
    );
}
