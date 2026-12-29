//! Switch 2 hardware audio codec (`nn::codec::hwacod`) manager sessions
//! opened from `hwopus` command 100.
//!
//! The layouts are those the SDK's client writes and reads, read in 21.4.4
//! (`nn::codec::hwacod::shim::HardwareAudioCodecManager::Initialize`,
//! `Execute`, `UpdateProcessResult`, `TaskProducer::RegisterTask`,
//! `WorkBufferSizeCalculator::GetSharedMemoryParameter`). The shared memory
//! lies in the client's own work buffer, which the server reaches through
//! the client's process handle.
use super::wire;
use jinnxd_audio::{
    opus::{Check, Decoder, DecoderParameters, StreamLayout},
    result::{
        INVALID_CHANNEL_COUNT, INVALID_LENGTH, INVALID_NUMBER_OF_STREAMS, INVALID_SAMPLE_RATE,
    },
};
use jinnxd_ipc::{
    BufferArgument, BufferTransport, CommandSpec, Protocol, RequestContext, Service, ServiceFault,
    ServiceReply,
};
use jinnxd_kernel::{
    DeviceMemoryView, ReadableEvent, RetainedProcessMemory, WritableEvent, event_pair,
    service_host::HostedServer,
};
use std::{
    sync::{
        Arc, Mutex, Weak,
        atomic::{AtomicU32, Ordering},
    },
    time::Instant,
};

const INSTANCE_PARAM_SIZE: usize = 0x120;
/// `OpenManagerSession`'s request: the shared memory parameter, then `{u64
/// work memory size at 0x60, u64 shared memory address at 0x68, u64 shared
/// memory size at 0x70, u64 manager properties at 0x78}`.
const OPEN_SESSION_INPUT_SIZE: usize = 0x80;
/// The shared memory parameter's fields: `{u32 version, ..., u32 IO buffer
/// bytes at 0x20, u32 IO buffer offset at 0x24, u32 result ring bytes at
/// 0x28, u32 result ring offset at 0x2c, u32 shared memory bytes at 0x30,
/// u32 instance work size at 0x34, u32 instance count at 0x38, u32 IO input
/// size at 0x3c, u32 IO output size at 0x40, u32 IO buffer count at 0x44}`.
const SHARED_VERSION: usize = 0x00;
const SHARED_IO_BUFFERS_OFFSET: usize = 0x24;
const SHARED_RESULT_RING_OFFSET: usize = 0x2c;
const SHARED_TOTAL_SIZE: usize = 0x30;
const SHARED_INSTANCE_COUNT: usize = 0x38;
const SHARED_IO_INPUT_SIZE: usize = 0x3c;
const SHARED_IO_OUTPUT_SIZE: usize = 0x40;
const SHARED_IO_BUFFER_COUNT: usize = 0x44;
const SHARED_MEMORY_ADDRESS: usize = 0x68;
const SHARED_MEMORY_SIZE: usize = 0x70;
/// A task: `{u16 manager id, u16 instance, u16 IO buffer, u16 sequence, u32
/// input size, u8 reset, u8 signal}`.
const TASK_ENTRY_SIZE: usize = 16;
/// The result ring: a header with the write index at 4 and the read index,
/// which the client advances, at 0x44, then entries of `{u16 manager id,
/// u16 instance, u16 IO buffer, u16 sequence, u64 nanoseconds, u32 output
/// size, u32 result}`, one more than the IO buffers.
const RESULT_RING_HEADER_SIZE: u64 = 0x80;
const RESULT_ENTRY_SIZE: u64 = 0x40;
const RESULT_WRITE_INDEX_OFFSET: u64 = 0x04;
const RESULT_READ_INDEX_OFFSET: u64 = 0x44;
const SHARED_MEMORY_VERSION: u32 = 1;
/// The work size command 1 reports, and the least command 0 reports. The
/// server's own sizes are not known; the software decoder needs no server
/// work memory.
const ADSP_MANAGER_WORK_SIZE: u32 = 0x1000;
const MIN_INSTANCE_WORK_SIZE: i32 = 0x40;
const MAX_INSTANCES: usize = 4096;
const MAX_IO_BUFFERS: usize = 4096;
const MAX_IO_SLOT_BYTES: usize = 1 << 20;
/// The result of the SDK's own parameter check
/// (`nn::codec::hwacod::detail::ValidateInstanceParameter`) for a frame
/// duration other than 2.5, 5, 10 or 20 ms. Its other results equal the
/// hwopus ones imported here.
const CODEC_INVALID_FRAME_DURATION: u32 = 111 | (1003 << 9);
/// The instance kinds: `nn::codec::hwacod::StubDecoderParameter`, whose
/// server output is not known, so such instances are refused, then
/// `OpusDecoderParameter` and `OpusMultiStreamDecoderParameter`.
const STUB_DECODER_KIND: u64 = 0;
const OPUS_KIND: u64 = 1;
const OPUS_MULTISTREAM_KIND: u64 = 2;

/// `nn::codec::hwacod::IClientSession`, returned by `hwopus` command 100 on
/// Switch 2.
pub(super) struct ClientSession {
    receiver: Weak<HostedServer>,
    next_manager_id: AtomicU32,
}

impl ClientSession {
    pub(super) fn new(receiver: Weak<HostedServer>) -> Self {
        Self {
            receiver,
            next_manager_id: AtomicU32::new(1),
        }
    }

    fn host(&self) -> Result<Arc<HostedServer>, ServiceFault> {
        self.receiver
            .upgrade()
            .ok_or_else(|| wire::native("hwacod receiver retired"))
    }
}

impl Service for ClientSession {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        if protocol != Protocol::Cmif {
            return None;
        }
        match id {
            0 => Some(CommandSpec {
                input_size: Some(0),
                buffers: vec![BufferArgument {
                    input: true,
                    transport: BufferTransport::Pointer {
                        fixed_size: Some(INSTANCE_PARAM_SIZE as u16),
                    },
                }],
                ..Default::default()
            }),
            1 => Some(CommandSpec {
                input_size: Some(4),
                ..Default::default()
            }),
            10 => Some(CommandSpec {
                input_size: Some(OPEN_SESSION_INPUT_SIZE),
                copy_handles: 2,
                output_objects: 1,
                ..Default::default()
            }),
            _ => None,
        }
    }

    fn dispatch(&self, context: &mut RequestContext<'_>) -> ServiceReply {
        let mut reply = ServiceReply::default();
        let result = match context.command_id {
            0 => self.get_instance_work_size(context, &mut reply),
            // The size does not depend on the request's IO buffer count.
            1 => {
                reply.data.extend(ADSP_MANAGER_WORK_SIZE.to_le_bytes());
                Ok(())
            }
            10 => self.open_manager_session(context, &mut reply),
            _ => unreachable!("command() only admits 0, 1 and 10"),
        };
        if let Err(error) = result {
            reply.fault = Some(error);
        }
        reply
    }
}

impl ClientSession {
    fn get_instance_work_size(
        &self,
        context: &mut RequestContext<'_>,
        reply: &mut ServiceReply,
    ) -> Result<(), ServiceFault> {
        let mut bytes = [0u8; INSTANCE_PARAM_SIZE];
        context
            .read_buffer(0, 0, &mut bytes)
            .map_err(ServiceFault::Host)?;
        let size = parse_instance_parameter(&bytes)?.and_then(|params| {
            let size = params.work_buffer_size(false)?;
            u32::try_from(size.max(MIN_INSTANCE_WORK_SIZE)).map_err(|_| INVALID_LENGTH)
        });
        match size {
            Ok(bytes) => reply.data.extend(bytes.to_le_bytes()),
            Err(code) => {
                reply.result = code;
                reply.data.extend(0u32.to_le_bytes());
            }
        }
        Ok(())
    }

    fn open_manager_session(
        &self,
        context: &mut RequestContext<'_>,
        reply: &mut ServiceReply,
    ) -> Result<(), ServiceFault> {
        // The transfer memory over the manager's work buffer, then the
        // client's process handle.
        let mut handles = context.message.copy_handles();
        let work_handle = handles
            .next()
            .ok_or_else(|| wire::native("missing hwacod work handle"))?;
        let process_handle = handles
            .next()
            .ok_or_else(|| wire::native("missing hwacod process handle"))?;
        let host = self.host()?;
        let process = host.process_from_handle(process_handle);
        let close_process = host.close_handle(process_handle);
        let close_work = |host: &HostedServer| {
            if let Err(error) = host.close_handle(work_handle) {
                log::warn!(target: "ServiceAudio", "hwacod work handle not closed: {error:?}");
            }
        };
        close_process.inspect_err(|_| close_work(&host))?;
        let Some(process) = process else {
            close_work(&host);
            return Err(wire::native("hwacod process handle names no process"));
        };
        let layout = match SharedLayout::parse(context.data) {
            Ok(layout) => layout,
            Err(error) => {
                close_work(&host);
                return Err(error);
            }
        };
        let (readable, writable) = event_pair(&host.scheduler_wake());
        let event_handle = match host.export_readable_event(&readable) {
            Ok(handle) => handle,
            Err(_) => {
                close_work(&host);
                return Err(wire::native("hwacod event handle allocation failed"));
            }
        };
        let manager_id = self.next_manager_id.fetch_add(1, Ordering::Relaxed);
        let session = Arc::new(ManagerSession {
            receiver: self.receiver.clone(),
            memory: process.resources.memory.clone(),
            layout,
            handles: Mutex::new(SessionHandles {
                work: Some(work_handle),
                event: Some(event_handle),
                readable: Some(readable),
            }),
            writable,
            state: Mutex::new(ManagerState::new(layout.instance_count)),
        });
        reply.data.extend(manager_id.to_le_bytes());
        reply.copy_handles.push(event_handle);
        reply.objects.push(Some(session));
        Ok(())
    }
}

/// Validated guest shared-memory layout for one manager session.
#[derive(Clone, Copy)]
struct SharedLayout {
    shared_address: u64,
    io_buffers_offset: u64,
    result_ring_offset: u64,
    instance_count: usize,
    io_input_size: usize,
    io_output_size: usize,
    io_buffer_count: usize,
}

impl SharedLayout {
    fn parse(data: &[u8]) -> Result<Self, ServiceFault> {
        let u32_at = |offset: usize| -> u32 {
            u32::from_le_bytes(data[offset..offset + 4].try_into().unwrap())
        };
        let u64_at = |offset: usize| -> u64 {
            u64::from_le_bytes(data[offset..offset + 8].try_into().unwrap())
        };
        let version = u32_at(SHARED_VERSION);
        if version != SHARED_MEMORY_VERSION {
            return Err(wire::native_owned(format!(
                "unsupported hwacod shared memory version {version}"
            )));
        }
        let io_buffers_offset = u64::from(u32_at(SHARED_IO_BUFFERS_OFFSET));
        let result_ring_offset = u64::from(u32_at(SHARED_RESULT_RING_OFFSET));
        let shared_total = u64::from(u32_at(SHARED_TOTAL_SIZE));
        let instance_count = u32_at(SHARED_INSTANCE_COUNT) as usize;
        let io_input_size = u32_at(SHARED_IO_INPUT_SIZE) as usize;
        let io_output_size = u32_at(SHARED_IO_OUTPUT_SIZE) as usize;
        let io_buffer_count = u32_at(SHARED_IO_BUFFER_COUNT) as usize;
        let shared_address = u64_at(SHARED_MEMORY_ADDRESS);
        let shared_size = u64_at(SHARED_MEMORY_SIZE);

        if instance_count == 0
            || instance_count > MAX_INSTANCES
            || io_buffer_count == 0
            || io_buffer_count > MAX_IO_BUFFERS
            || io_input_size == 0
            || io_output_size == 0
            || io_input_size > MAX_IO_SLOT_BYTES
            || io_output_size > MAX_IO_SLOT_BYTES
        {
            return Err(wire::native("hwacod shared memory counts out of range"));
        }
        let slot_stride = (io_input_size as u64)
            .checked_add(io_output_size as u64)
            .ok_or_else(|| wire::native("hwacod IO slot stride overflow"))?;
        let io_end = slot_stride
            .checked_mul(io_buffer_count as u64)
            .and_then(|bytes| io_buffers_offset.checked_add(bytes))
            .ok_or_else(|| wire::native("hwacod IO buffer range overflow"))?;
        let ring_capacity = (io_buffer_count as u64)
            .checked_add(1)
            .ok_or_else(|| wire::native("hwacod result ring capacity overflow"))?;
        let ring_end = ring_capacity
            .checked_mul(RESULT_ENTRY_SIZE)
            .and_then(|bytes| RESULT_RING_HEADER_SIZE.checked_add(bytes))
            .and_then(|bytes| result_ring_offset.checked_add(bytes))
            .ok_or_else(|| wire::native("hwacod result ring range overflow"))?;
        if shared_total > shared_size
            || io_end > shared_size
            || ring_end > shared_size
            || shared_address.checked_add(shared_size).is_none()
        {
            return Err(wire::native("hwacod shared memory layout exceeds mapping"));
        }
        Ok(Self {
            shared_address,
            io_buffers_offset,
            result_ring_offset,
            instance_count,
            io_input_size,
            io_output_size,
            io_buffer_count,
        })
    }

    fn slot_addresses(&self, index: usize) -> Option<(u64, u64)> {
        if index >= self.io_buffer_count {
            return None;
        }
        let stride = (self.io_input_size + self.io_output_size) as u64;
        let input = self.shared_address + self.io_buffers_offset + (index as u64) * stride;
        Some((input, input + self.io_input_size as u64))
    }

    fn result_ring_base(&self) -> u64 {
        self.shared_address + self.result_ring_offset
    }

    fn ring_capacity(&self) -> u32 {
        (self.io_buffer_count + 1) as u32
    }
}

struct SessionHandles {
    work: Option<u32>,
    event: Option<u32>,
    readable: Option<ReadableEvent>,
}

struct CodecInstance {
    decoder: Decoder,
    channels: usize,
}

struct ManagerState {
    instances: Vec<Option<CodecInstance>>,
    write_index: u32,
    tasks: Vec<u8>,
    input: Vec<u8>,
    pcm: Vec<i16>,
    output: Vec<u8>,
}

impl ManagerState {
    fn new(instance_count: usize) -> Self {
        Self {
            instances: (0..instance_count).map(|_| None).collect(),
            write_index: 0,
            tasks: Vec::new(),
            input: Vec::new(),
            pcm: Vec::new(),
            output: Vec::new(),
        }
    }
}

/// `nn::codec::hwacod::IHardwareAudioCodecManagerSession`.
struct ManagerSession {
    receiver: Weak<HostedServer>,
    memory: RetainedProcessMemory,
    layout: SharedLayout,
    handles: Mutex<SessionHandles>,
    writable: WritableEvent,
    state: Mutex<ManagerState>,
}

impl ManagerSession {
    fn release(&self) -> Result<(), ServiceFault> {
        let (work, event) = {
            let mut handles = self.handles.lock().unwrap();
            handles.readable = None;
            (handles.work.take(), handles.event.take())
        };
        if let Some(host) = self.receiver.upgrade() {
            let work_res = work.map(|handle| host.close_handle(handle)).transpose();
            let event_res = event.map(|handle| host.close_handle(handle)).transpose();
            work_res?;
            event_res?;
        }
        Ok(())
    }

    fn initialize_instance(
        &self,
        context: &mut RequestContext<'_>,
        reply: &mut ServiceReply,
    ) -> Result<(), ServiceFault> {
        let instance_id = context.u32(0).map_err(ServiceFault::Host)? as usize;
        let mut bytes = [0u8; INSTANCE_PARAM_SIZE];
        context
            .read_buffer(0, 0, &mut bytes)
            .map_err(ServiceFault::Host)?;
        if instance_id >= self.layout.instance_count {
            reply.result = INVALID_LENGTH;
            return Ok(());
        }
        let checked = parse_instance_parameter(&bytes)?
            .and_then(|params| params.validate(Check::Open).map(|()| params));
        let params = match checked {
            Ok(params) => params,
            Err(code) => {
                reply.result = code;
                return Ok(());
            }
        };
        let decoder = Decoder::new(&params).map_err(|code| {
            wire::native_owned(format!("hwacod Opus decoder construction failed: {code}"))
        })?;
        let instance = CodecInstance {
            decoder,
            channels: params.channels as usize,
        };
        self.state.lock().unwrap().instances[instance_id] = Some(instance);
        Ok(())
    }

    fn finalize_instance(
        &self,
        context: &mut RequestContext<'_>,
        reply: &mut ServiceReply,
    ) -> Result<(), ServiceFault> {
        let instance_id = context.u32(0).map_err(ServiceFault::Host)? as usize;
        if instance_id >= self.layout.instance_count {
            reply.result = INVALID_LENGTH;
            return Ok(());
        }
        self.state.lock().unwrap().instances[instance_id] = None;
        Ok(())
    }

    fn submit_tasks(&self, context: &mut RequestContext<'_>) -> Result<(), ServiceFault> {
        let buffer = context.buffers[0];
        let max_task_bytes = MAX_IO_BUFFERS * TASK_ENTRY_SIZE;
        let total_size = usize::try_from(buffer.size)
            .ok()
            .filter(|&size| size <= max_task_bytes)
            .ok_or_else(|| wire::native("hwacod task buffer exceeds maximum task batch size"))?;
        if total_size % TASK_ENTRY_SIZE != 0 {
            return Err(wire::native("hwacod task buffer size not multiple of 16"));
        }
        let view = self.memory.device_view();
        let ring_base = self.layout.result_ring_base();
        let ring_capacity = self.layout.ring_capacity();
        let mut state = self.state.lock().unwrap();
        state.tasks.resize(total_size, 0);
        if total_size > 0 {
            context
                .read_buffer(0, 0, &mut state.tasks)
                .map_err(ServiceFault::Host)?;
        }
        let mut should_signal = false;

        let task_count = total_size / TASK_ENTRY_SIZE;
        for task_index in 0..task_count {
            let offset = task_index * TASK_ENTRY_SIZE;
            let chunk: [u8; TASK_ENTRY_SIZE] = state.tasks[offset..offset + TASK_ENTRY_SIZE]
                .try_into()
                .unwrap();
            let manager_id = u16::from_le_bytes(chunk[0..2].try_into().unwrap());
            let instance_id = u16::from_le_bytes(chunk[2..4].try_into().unwrap());
            let io_buffer_index = u16::from_le_bytes(chunk[4..6].try_into().unwrap());
            let sequence = u16::from_le_bytes(chunk[6..8].try_into().unwrap());
            let input_size = u32::from_le_bytes(chunk[8..12].try_into().unwrap()) as usize;
            let reset = chunk[12] != 0;
            let signal = chunk[13] != 0;

            let started = Instant::now();
            let (output_size, status) = self.execute_task(
                &view,
                &mut state,
                instance_id as usize,
                io_buffer_index as usize,
                input_size,
                reset,
            )?;
            let elapsed_ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);

            let mut read_index_bytes = [0u8; 4];
            view.read_untracked(ring_base + RESULT_READ_INDEX_OFFSET, &mut read_index_bytes)
                .map_err(|error| wire::native_owned(format!("hwacod read_index: {error}")))?;
            let read_index = u32::from_le_bytes(read_index_bytes);
            let next_write = (state.write_index + 1) % ring_capacity;
            if next_write == read_index {
                return Err(wire::native("hwacod result ring full"));
            }

            let mut entry = [0u8; RESULT_ENTRY_SIZE as usize];
            entry[0..2].copy_from_slice(&manager_id.to_le_bytes());
            entry[2..4].copy_from_slice(&instance_id.to_le_bytes());
            entry[4..6].copy_from_slice(&io_buffer_index.to_le_bytes());
            entry[6..8].copy_from_slice(&sequence.to_le_bytes());
            entry[8..16].copy_from_slice(&elapsed_ns.to_le_bytes());
            entry[16..20].copy_from_slice(&output_size.to_le_bytes());
            entry[20..24].copy_from_slice(&status.to_le_bytes());
            let entry_addr = ring_base
                + RESULT_RING_HEADER_SIZE
                + u64::from(state.write_index) * RESULT_ENTRY_SIZE;
            view.write(entry_addr, &entry)
                .map_err(|error| wire::native_owned(format!("hwacod result entry: {error}")))?;
            state.write_index = next_write;
            view.write(
                ring_base + RESULT_WRITE_INDEX_OFFSET,
                &state.write_index.to_le_bytes(),
            )
            .map_err(|error| wire::native_owned(format!("hwacod write_index: {error}")))?;
            should_signal |= signal;
        }
        drop(state);
        if should_signal {
            self.writable.signal();
        }
        Ok(())
    }

    fn execute_task(
        &self,
        view: &DeviceMemoryView,
        state: &mut ManagerState,
        instance_id: usize,
        io_buffer_index: usize,
        input_size: usize,
        reset: bool,
    ) -> Result<(u32, u32), ServiceFault> {
        let Some((input_addr, output_addr)) = self.layout.slot_addresses(io_buffer_index) else {
            return Ok((0, INVALID_LENGTH));
        };
        if input_size > self.layout.io_input_size {
            return Ok((0, INVALID_LENGTH));
        }
        let Some(instance) = state
            .instances
            .get_mut(instance_id)
            .and_then(Option::as_mut)
        else {
            return Ok((0, INVALID_LENGTH));
        };
        state.input.resize(input_size, 0);
        if input_size > 0 {
            view.read_untracked(input_addr, &mut state.input)
                .map_err(|error| wire::native_owned(format!("hwacod input read: {error}")))?;
        }
        let CodecInstance { decoder, channels } = instance;
        let max_samples = self.layout.io_output_size / 2;
        state.pcm.resize(max_samples, 0);
        let outcome = decoder
            .decode(&state.input, &mut state.pcm, reset)
            .map_err(|error| wire::native_owned(format!("hwacod Opus decode: {error}")))?;
        if outcome.result != 0 {
            return Ok((0, outcome.result));
        }
        let sample_count = (outcome.samples as usize).saturating_mul(*channels);
        let byte_count = sample_count
            .saturating_mul(2)
            .min(self.layout.io_output_size);
        state.output.resize(byte_count, 0);
        for (dst, &sample) in state
            .output
            .chunks_exact_mut(2)
            .zip(state.pcm.iter().take(byte_count / 2))
        {
            dst.copy_from_slice(&sample.to_le_bytes());
        }
        if byte_count > 0 {
            view.write(output_addr, &state.output)
                .map_err(|error| wire::native_owned(format!("hwacod PCM write: {error}")))?;
        }
        Ok((byte_count as u32, 0))
    }
}

impl Service for ManagerSession {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        if protocol != Protocol::Cmif {
            return None;
        }
        match id {
            0 => Some(CommandSpec {
                input_size: Some(4),
                buffers: vec![BufferArgument {
                    input: true,
                    transport: BufferTransport::Pointer {
                        fixed_size: Some(INSTANCE_PARAM_SIZE as u16),
                    },
                }],
                ..Default::default()
            }),
            1 => Some(CommandSpec {
                input_size: Some(4),
                ..Default::default()
            }),
            10 => Some(CommandSpec {
                input_size: Some(0),
                buffers: vec![BufferArgument {
                    input: true,
                    transport: BufferTransport::Auto {
                        mode: 0,
                        fixed_size: None,
                    },
                }],
                ..Default::default()
            }),
            _ => None,
        }
    }

    fn dispatch(&self, context: &mut RequestContext<'_>) -> ServiceReply {
        let mut reply = ServiceReply::default();
        let result = match context.command_id {
            0 => self.initialize_instance(context, &mut reply),
            1 => self.finalize_instance(context, &mut reply),
            10 => self.submit_tasks(context),
            _ => unreachable!("command() only admits 0, 1 and 10"),
        };
        if let Err(error) = result {
            reply.fault = Some(error);
        }
        reply
    }

    fn close(&self) -> Result<(), ServiceFault> {
        self.release()
    }

    fn destroy_at_exit(&self) -> Result<(), ServiceFault> {
        self.release()
    }
}

/// The Opus decoder parameters of an instance parameter `{u64 kind, i32
/// sample rate, i32 channels, i64 frame duration in nanoseconds, ...}`, or
/// the result the SDK's own check gives them. Kind 1 is Opus and 2 Opus
/// multistream, with `{i32 streams at 0x18, i32 coupled streams at 0x1c,
/// u8 channel mapping[255] at 0x20}`.
///
/// # Errors
/// A stub decoder instance, kind 0, which jinnxd does not run.
fn parse_instance_parameter(
    bytes: &[u8; INSTANCE_PARAM_SIZE],
) -> Result<Result<DecoderParameters, u32>, ServiceFault> {
    let u64_at = |offset: usize| u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap());
    let kind = u64_at(0x00);
    if kind == STUB_DECODER_KIND {
        return Err(wire::native(
            "hwacod stub decoder instances are not supported",
        ));
    }
    Ok(opus_parameters(bytes, kind))
}

/// The Opus parameters of an instance parameter of `kind`, checked as the
/// SDK checks them.
fn opus_parameters(bytes: &[u8; INSTANCE_PARAM_SIZE], kind: u64) -> Result<DecoderParameters, u32> {
    let i32_at = |offset: usize| i32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
    let i64_at = |offset: usize| i64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap());
    let sample_rate = i32_at(0x08);
    let channels = i32_at(0x0c);
    let duration_us = i64_at(0x10) / 1000;
    if kind != OPUS_KIND && kind != OPUS_MULTISTREAM_KIND {
        return Err(INVALID_NUMBER_OF_STREAMS);
    }
    if !matches!(sample_rate, 8000 | 12000 | 16000 | 24000 | 48000) {
        return Err(INVALID_SAMPLE_RATE);
    }
    let streams = if kind == OPUS_KIND {
        if !(1..=2).contains(&channels) {
            return Err(INVALID_CHANNEL_COUNT);
        }
        None
    } else {
        if !(1..=255).contains(&channels) {
            return Err(INVALID_CHANNEL_COUNT);
        }
        Some(stream_layout(bytes, channels)?)
    };
    if !matches!(duration_us, 2500 | 5000 | 10_000 | 20_000) {
        return Err(CODEC_INVALID_FRAME_DURATION);
    }
    Ok(DecoderParameters {
        sample_rate,
        channels,
        streams,
        large_frame: false,
    })
}

/// The stream counts and channel mapping of a multistream instance of
/// `channels` channels.
fn stream_layout(bytes: &[u8; INSTANCE_PARAM_SIZE], channels: i32) -> Result<StreamLayout, u32> {
    let i32_at = |offset: usize| i32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
    let streams = i32_at(0x18);
    let coupled = i32_at(0x1c);
    if !(1..=255).contains(&streams) || coupled < 0 || coupled > streams {
        return Err(INVALID_CHANNEL_COUNT);
    }
    let total = streams.saturating_add(coupled);
    if total > channels {
        return Err(INVALID_CHANNEL_COUNT);
    }
    let mut mapping = [0u8; 256];
    mapping[..255].copy_from_slice(&bytes[0x20..0x11f]);
    if mapping[..channels as usize]
        .iter()
        .any(|&entry| entry != 0xff && i32::from(entry) >= total)
    {
        return Err(INVALID_NUMBER_OF_STREAMS);
    }
    Ok(StreamLayout {
        streams,
        coupled,
        mapping,
    })
}
