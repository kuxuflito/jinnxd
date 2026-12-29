//! Auxiliary buffer and capture buffer effects: ring buffers in guest memory.
//!
//! An auxiliary buffer effect sends a mix's channels to a guest send buffer
//! and replaces them with samples the guest left in its return buffer; a
//! capture buffer effect only sends. Each buffer starts with a 128-byte
//! header, a CPU info followed by a DSP info, then holds 32-bit samples. The
//! renderer reads and advances the offsets in the headers, so the buffers
//! need no host storage: commands carry guest addresses resolved when the
//! buffers attach, and processing reads and writes guest memory directly.
use super::command::{Buffers, MIX_BUFFER_MAX};
use super::memory::AudioMemory;
use super::pool::{Address, MemoryPool};
use super::state::{wide, word};
use super::voice::Errors;
use super::{RenderFault, sink::PAGE_SIZE};
use std::ops::Range;

/// Size of a buffer's header: the CPU info, then the DSP info.
const HEADER_SIZE: u64 = 0x80;
/// Size of one info, the offset of the DSP info in the header.
const INFO_SIZE: u64 = 0x40;
/// Fields of an info.
const READ_OFFSET: u64 = 0x0;
const WRITE_OFFSET: u64 = 0x4;
const LOST_SAMPLE_COUNT: u64 = 0x8;
const TOTAL_SAMPLE_COUNT: u64 = 0xC;

/// The fields of an auxiliary buffer or capture buffer parameter the renderer reads.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Parameter {
    input: [u8; MIX_BUFFER_MAX],
    output: [u8; MIX_BUFFER_MAX],
    channel_count: u32,
    /// Samples each buffer holds: the ring's length.
    storage_size: u32,
    send_address: u64,
    return_address: u64,
}

impl Parameter {
    pub fn decode(specific: &[u8]) -> Self {
        Self {
            input: specific[..24].try_into().unwrap(),
            output: specific[24..48].try_into().unwrap(),
            channel_count: word(specific, 48),
            storage_size: word(specific, 56),
            send_address: wide(specific, 64),
            return_address: wide(specific, 80),
        }
    }

    /// Bytes attached for each buffer: its samples and its header.
    fn buffer_size(&self) -> u64 {
        4 * u64::from(self.storage_size) + HEADER_SIZE
    }
}

/// The infos the commands read and update, and where the send and return
/// samples start.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Addresses {
    pub send_info: u64,
    pub send_base: u64,
    pub return_info: u64,
    pub return_base: u64,
}

/// Which of the two effect types a [`RingEffect`] is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Role {
    /// Sends to the send buffer and reads back from the return buffer.
    Auxiliary,
    /// Only sends.
    Capture,
}

/// An auxiliary buffer or capture buffer effect's parameter and buffers.
/// The send buffer is the effect's work buffer.
#[derive(Clone, Copy, Debug)]
pub(super) struct RingEffect {
    pub role: Role,
    pub parameter: Parameter,
    /// Resolved when the buffers attach, kept until they attach again.
    pub addresses: Addresses,
    pub return_buffer: Address,
}

impl RingEffect {
    pub fn new(role: Role) -> Self {
        Self {
            role,
            parameter: Parameter::default(),
            addresses: Addresses::default(),
            return_buffer: Address::EMPTY,
        }
    }

    /// Attaches the buffers of an unmapped or new effect and, when attached,
    /// resolves the addresses. Returns whether the effect is unmapped.
    ///
    /// The auxiliary buffer is unmapped only when neither buffer attaches,
    /// and only the return buffer's failure is recorded. An address that did
    /// not attach resolves to zero, so its info and samples then sit at the
    /// start of guest memory.
    pub fn attach(
        &mut self,
        send_buffer: &mut Address,
        pools: &[MemoryPool],
        force_mapping: bool,
        errors: &mut Errors,
    ) -> bool {
        let size = self.parameter.buffer_size();
        match self.role {
            Role::Auxiliary => {
                let send = send_buffer.attach(
                    self.parameter.send_address,
                    size,
                    pools,
                    force_mapping,
                    &mut Errors::default(),
                );
                let returned = self.return_buffer.attach(
                    self.parameter.return_address,
                    size,
                    pools,
                    force_mapping,
                    errors,
                );
                if !send && !returned {
                    return true;
                }
                let send = send_buffer.resolve(pools);
                let returned = self.return_buffer.resolve(pools);
                self.addresses = Addresses {
                    send_info: send.wrapping_add(INFO_SIZE),
                    send_base: send.wrapping_add(HEADER_SIZE),
                    return_info: returned.wrapping_add(INFO_SIZE),
                    return_base: returned.wrapping_add(HEADER_SIZE),
                };
            }
            Role::Capture => {
                if !send_buffer.attach(
                    self.parameter.send_address,
                    size,
                    pools,
                    force_mapping,
                    errors,
                ) {
                    return true;
                }
                // Capture commands take the CPU info, not the DSP info.
                let send = send_buffer.resolve(pools);
                self.addresses = Addresses {
                    send_info: send,
                    send_base: send.wrapping_add(HEADER_SIZE),
                    return_info: 0,
                    return_base: 0,
                };
            }
        }
        false
    }

    /// Commands one entry of a mix's effect order generates at most: one per
    /// channel, and a channel past the parameter's 24 faults generation.
    pub fn command_count(&self) -> usize {
        (self.parameter.channel_count as usize).min(MIX_BUFFER_MAX)
    }

    /// Generates one command per channel once the buffers have attached.
    /// Channel `i` reads and writes the ring `i` quanta past the info's
    /// offset; the last channel's command advances the offsets past all
    /// channels. A capture buffer whose CPU info resolved to zero generates no
    /// commands but still faults on a channel past 24.
    pub fn generate(
        &self,
        buffer_offset: u32,
        sample_count: u32,
        mut push: impl FnMut(RingCommand) -> Result<(), RenderFault>,
    ) -> Result<(), RenderFault> {
        let addresses = self.addresses;
        let generates = match self.role {
            Role::Auxiliary => addresses.send_base != 0 && addresses.return_base != 0,
            Role::Capture => addresses.send_base != 0,
        };
        if !generates {
            return Ok(());
        }
        let mut channel_offset = 0u32;
        let channels = self.parameter.channel_count;
        for channel in 0..channels {
            let next = channel_offset.wrapping_add(sample_count);
            let advance = if channel + 1 == channels { next } else { 0 };
            let (Some(&input), Some(&output)) = (
                self.parameter.input.get(channel as usize),
                self.parameter.output.get(channel as usize),
            ) else {
                return Err(RenderFault::IndexRange("auxiliary buffer channel"));
            };
            let ring = Ring {
                size: self.parameter.storage_size,
                advance,
                channel_offset,
            };
            let input = buffer_offset.wrapping_add(input.into());
            match self.role {
                Role::Auxiliary => push(RingCommand::Auxiliary {
                    input,
                    output: buffer_offset.wrapping_add(output.into()),
                    addresses,
                    ring,
                })?,
                Role::Capture if addresses.send_info != 0 => push(RingCommand::Capture {
                    input,
                    cpu_info: addresses.send_info,
                    output_buffer: addresses.send_base,
                    ring,
                })?,
                Role::Capture => {}
            }
            channel_offset = next;
        }
        Ok(())
    }
}

/// A command's place in its ring.
#[derive(Clone, Copy, Debug)]
pub(super) struct Ring {
    /// The ring's length in samples.
    size: u32,
    /// What the last channel's command adds to the info's offset; zero for
    /// the other channels.
    advance: u32,
    /// The channel's distance from the info's offset.
    channel_offset: u32,
}

/// One channel's auxiliary buffer or capture buffer command. Buffer indices
/// are 32-bit sums, without the 16-bit truncation of the other effects.
#[derive(Clone, Copy, Debug)]
pub(super) enum RingCommand {
    Auxiliary {
        input: u32,
        output: u32,
        addresses: Addresses,
        ring: Ring,
    },
    Capture {
        input: u32,
        /// The CPU info. The command's DSP info follows a whole header later,
        /// at the start of the samples, where it overlaps the first samples
        /// written; this matches the recorded runs.
        cpu_info: u64,
        output_buffer: u64,
        ring: Ring,
    },
}

impl RingCommand {
    /// Runs the command. A buffer index past the mix and voice channel
    /// buffers is an empty buffer, so the command faults only where it reads or
    /// writes that buffer's samples. Indices are bounded by the buffer count,
    /// not by the number of samples in all buffers, so no index reaches the
    /// memory after the mix buffers.
    pub fn process(
        &self,
        enabled: bool,
        buffers: &mut Buffers<'_>,
        memory: &dyn AudioMemory,
    ) -> Result<(), RenderFault> {
        let count = buffers.sample_count;
        match *self {
            RingCommand::Auxiliary {
                input,
                output,
                addresses,
                ring,
            } => {
                let input_range = buffers.range(input);
                let output_range = buffers.range(output);
                if !enabled {
                    reset(memory, addresses.send_info)?;
                    reset(memory, addresses.return_info)?;
                    if input != output {
                        match (input_range, output_range) {
                            (Some(source), Some(target)) => {
                                buffers.samples.copy_within(source, target.start)
                            }
                            (None, _) => {}
                            // Copying into an empty buffer faults.
                            (Some(_), None) => {
                                return Err(RenderFault::IndexRange("auxiliary buffer output"));
                            }
                        }
                    }
                    return Ok(());
                }
                send(
                    memory,
                    addresses.send_base,
                    addresses.send_info,
                    ring,
                    buffers,
                    input_range.clone(),
                    None,
                )?;
                quantize(buffers, input_range);
                let read = receive(memory, addresses, ring, buffers, output_range.clone())?;
                if read != count {
                    // The samples not read are cleared; clearing an output
                    // buffer that does not exist faults.
                    let target =
                        output_range.ok_or(RenderFault::IndexRange("auxiliary buffer output"))?;
                    buffers.samples[target][read..].fill(0.0);
                }
            }
            RingCommand::Capture {
                input,
                cpu_info,
                output_buffer,
                ring,
            } => {
                let dsp_info = cpu_info.wrapping_add(HEADER_SIZE);
                if !enabled {
                    return reset(memory, dsp_info);
                }
                let input_range = buffers.range(input);
                send(
                    memory,
                    output_buffer,
                    dsp_info,
                    ring,
                    buffers,
                    input_range.clone(),
                    Some(cpu_info),
                )?;
                quantize(buffers, input_range);
            }
        }
        Ok(())
    }
}

impl Buffers<'_> {
    /// The samples of a buffer, or `None` past the mix and voice channel buffers.
    fn range(&self, index: u32) -> Option<Range<usize>> {
        self.start(index)
            .map(|start| start..start + self.sample_count)
    }
}

/// Sending leaves the input buffer holding its samples converted to integers
/// and back to floats. A failed send leaves the input unchanged.
fn quantize(buffers: &mut Buffers<'_>, input: Option<Range<usize>>) {
    if let Some(input) = input {
        let vector_end = buffers.sample_count / 8 * 8;
        let mut integers = [0; 128];
        for (index, samples) in buffers.samples[input].chunks_mut(128).enumerate() {
            let integers = &mut integers[..samples.len()];
            super::arithmetic::to_int(samples, integers, index * 128, vector_end);
            super::arithmetic::to_float(integers, samples);
        }
    }
}

fn read_u32(memory: &dyn AudioMemory, address: u64) -> Result<u32, RenderFault> {
    let mut bytes = [0; 4];
    memory
        .read(address, &mut bytes)
        .map_err(RenderFault::Memory)?;
    Ok(u32::from_le_bytes(bytes))
}

fn write_u32(memory: &dyn AudioMemory, address: u64, value: u32) -> Result<(), RenderFault> {
    memory
        .write(address, &value.to_le_bytes())
        .map_err(RenderFault::Memory)
}

/// Resets an info: the read and write offsets and the total sample count
/// become zero; the lost sample count stays.
fn reset(memory: &dyn AudioMemory, info: u64) -> Result<(), RenderFault> {
    memory
        .write(info.wrapping_add(READ_OFFSET), &[0; 8])
        .map_err(RenderFault::Memory)?;
    write_u32(memory, info.wrapping_add(TOTAL_SAMPLE_COUNT), 0)
}

/// Where sample `offset` of a ring starts. The offset is multiplied by the
/// sample size in 32-bit arithmetic.
fn sample_address(base: u64, offset: u32) -> u64 {
    base.wrapping_add(u64::from(offset.wrapping_mul(4)))
}

/// The send of both commands: the input's samples as integers from the
/// channel's offset past the info's write offset, wrapping at the ring's end. A
/// channel whose start lies past the end is not written. The last channel's
/// command advances the write offset; for a capture buffer (`cpu_info`) it
/// first updates the lost and total sample counts.
fn send(
    memory: &dyn AudioMemory,
    base: u64,
    info: u64,
    ring: Ring,
    buffers: &Buffers<'_>,
    input: Option<Range<usize>>,
    cpu_info: Option<u64>,
) -> Result<(), RenderFault> {
    let size = ring.size;
    if size == 0 || base == 0 {
        return Ok(());
    }
    let mut target = ring
        .channel_offset
        .wrapping_add(read_u32(memory, info.wrapping_add(WRITE_OFFSET))?);
    if target > size {
        return Ok(());
    }
    let count = buffers.sample_count;
    let vector_end = count / 8 * 8;
    let mut written = 0usize;
    while written < count {
        let length = ((size - target) as usize).min(count - written);
        if length > 0 {
            let samples = input
                .clone()
                .map(|input| &buffers.samples[input])
                .ok_or(RenderFault::IndexRange("auxiliary buffer input"))?;
            write_samples(
                memory,
                sample_address(base, target),
                &samples[written..written + length],
                written,
                vector_end,
            )?;
        }
        target = (target + length as u32) % size;
        written += length;
    }
    if ring.advance == 0 {
        return Ok(());
    }
    if let Some(cpu_info) = cpu_info {
        update_capture_counts(memory, info, cpu_info, ring)?;
        return Ok(());
    }
    let write_offset = info.wrapping_add(WRITE_OFFSET);
    let offset = read_u32(memory, write_offset)?.wrapping_add(ring.advance) % size;
    write_u32(memory, write_offset, offset)
}

/// The capture buffer's header update after its last channel, in this
/// order: when the DSP total is at least a ring ahead of the CPU total, the
/// lost sample count takes the difference of the lost counts plus the
/// advance; the write offset advances; the DSP total becomes the difference
/// of the totals plus the new write offset.
fn update_capture_counts(
    memory: &dyn AudioMemory,
    dsp_info: u64,
    cpu_info: u64,
    ring: Ring,
) -> Result<(), RenderFault> {
    let dsp_total = read_u32(memory, dsp_info.wrapping_add(TOTAL_SAMPLE_COUNT))?;
    let cpu_total = read_u32(memory, cpu_info.wrapping_add(TOTAL_SAMPLE_COUNT))?;
    let total_difference = dsp_total.wrapping_sub(cpu_total);
    if total_difference >= ring.size {
        let dsp_lost = read_u32(memory, dsp_info.wrapping_add(LOST_SAMPLE_COUNT))?;
        let cpu_lost = read_u32(memory, cpu_info.wrapping_add(LOST_SAMPLE_COUNT))?;
        let lost_difference = dsp_lost.wrapping_sub(cpu_lost);
        let mut lost = lost_difference.wrapping_add(ring.advance);
        if lost_difference > lost {
            lost = cpu_lost.wrapping_sub(1);
        }
        write_u32(memory, dsp_info.wrapping_add(LOST_SAMPLE_COUNT), lost)?;
    }
    let write_offset = dsp_info.wrapping_add(WRITE_OFFSET);
    let offset = read_u32(memory, write_offset)?.wrapping_add(ring.advance) % ring.size;
    write_u32(memory, write_offset, offset)?;
    write_u32(
        memory,
        dsp_info.wrapping_add(TOTAL_SAMPLE_COUNT),
        total_difference.wrapping_add(offset),
    )
}

/// The auxiliary buffer's read: as `send`, from the return buffer's read offset
/// into the output buffer. Returns the samples read, all or none; the last
/// channel's command advances the read offset.
fn receive(
    memory: &dyn AudioMemory,
    addresses: Addresses,
    ring: Ring,
    buffers: &mut Buffers<'_>,
    output: Option<Range<usize>>,
) -> Result<usize, RenderFault> {
    let size = ring.size;
    let base = addresses.return_base;
    if size == 0 || base == 0 {
        return Ok(0);
    }
    let read_offset = addresses.return_info.wrapping_add(READ_OFFSET);
    let mut target = ring
        .channel_offset
        .wrapping_add(read_u32(memory, read_offset)?);
    if target > size {
        return Ok(0);
    }
    let count = buffers.sample_count;
    let mut read = 0usize;
    while read < count {
        let length = ((size - target) as usize).min(count - read);
        if length > 0 {
            let output = output
                .clone()
                .ok_or(RenderFault::IndexRange("auxiliary buffer output"))?;
            read_samples(
                memory,
                sample_address(base, target),
                &mut buffers.samples[output][read..read + length],
            )?;
        }
        target = (target + length as u32) % size;
        read += length;
    }
    if ring.advance != 0 {
        let offset = read_u32(memory, read_offset)?.wrapping_add(ring.advance) % size;
        write_u32(memory, read_offset, offset)?;
    }
    Ok(count)
}

/// Writes samples as little-endian integers. Writes stop at page boundaries
/// so that a fault leaves the pages before it written.
fn write_samples(
    memory: &dyn AudioMemory,
    address: u64,
    samples: &[f32],
    first: usize,
    vector_end: usize,
) -> Result<(), RenderFault> {
    let total = samples.len() * 4;
    // An unaligned 512-byte write can touch 129 samples.
    let mut integers = [0; 129];
    let mut bytes = [0u8; 516];
    let mut written = 0;
    while written < total {
        let target = address.wrapping_add(written as u64);
        let length = (total - written)
            .min(512)
            .min((PAGE_SIZE - target % PAGE_SIZE) as usize);
        let start = written / 4;
        let end = (written + length).div_ceil(4);
        let integers = &mut integers[..end - start];
        super::arithmetic::to_int(&samples[start..end], integers, first + start, vector_end);
        for (target, sample) in bytes.chunks_exact_mut(4).zip(integers) {
            target.copy_from_slice(&sample.to_le_bytes());
        }
        let offset = written % 4;
        memory
            .write(target, &bytes[offset..offset + length])
            .map_err(RenderFault::Memory)?;
        written += length;
    }
    Ok(())
}

/// Reads little-endian integers into floats.
fn read_samples(
    memory: &dyn AudioMemory,
    address: u64,
    output: &mut [f32],
) -> Result<(), RenderFault> {
    let mut bytes = [0u8; 512];
    let mut integers = [0; 128];
    for (index, chunk) in output.chunks_mut(bytes.len() / 4).enumerate() {
        let bytes = &mut bytes[..chunk.len() * 4];
        let offset = (index * 512) as u64;
        memory
            .read(address.wrapping_add(offset), bytes)
            .map_err(RenderFault::Memory)?;
        let integers = &mut integers[..chunk.len()];
        for (sample, value) in integers.iter_mut().zip(bytes.chunks_exact(4)) {
            *sample = i32::from_le_bytes(value.try_into().unwrap());
        }
        super::arithmetic::to_float(integers, chunk);
    }
    Ok(())
}

#[cfg(test)]
#[path = "auxiliary_tests.rs"]
mod tests;
