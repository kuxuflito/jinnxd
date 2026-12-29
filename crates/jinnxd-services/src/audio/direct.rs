//! Direct PCM playback and zero-filling input sessions.
use super::{event::AudioEvent, wire};
use jinnxd_audio::{
    device::{DeviceError, DirectOutput, ProgressWake},
    result::{BUFFER_RING_FULL, OPERATION_FAILED},
};
use jinnxd_ipc::{CommandSpec, Protocol, RequestContext, Service, ServiceFault, ServiceReply};
use jinnxd_kernel::{RetainedProcessMemory, service_host::HostedServer};
use jinnxd_memory::GuestMemory;
use std::{
    collections::VecDeque,
    sync::{Arc, Mutex, Weak},
};
struct Buffer {
    tag: u64,
    address: u64,
    size: usize,
    data: StagedPcm,
}
#[derive(Default)]
enum StagedPcm {
    #[default]
    Empty,
    Raw(Vec<u8>),
    Converted(Vec<i16>),
}
struct Upload {
    samples: Vec<i16>,
    offset: usize,
}
struct State {
    memory: Option<RetainedProcessMemory>,
    started: bool,
    closed: bool,
    pending: VecDeque<Buffer>,
    hardware: VecDeque<Buffer>,
    released: VecDeque<Buffer>,
    uploads: VecDeque<Upload>,
    raw_tail: Vec<u8>,
    desired_volume: f32,
    input_volume: f32,
    event_handle: Option<u32>,
    process_handle: Option<u32>,
    host: Option<Weak<HostedServer>>,
}
pub struct DirectAudioSession {
    device: Option<Arc<dyn DirectOutput>>,
    channels: u32,
    state: Mutex<State>,
    event: Arc<AudioEvent>,
    on_close: Option<Arc<dyn Fn() + Send + Sync>>,
    /// Wakes the completion worker that calls `update` when a release may be
    /// due: from the device when a buffer completes or queue space frees, and
    /// here when the session starts or queues a buffer.
    wake: Option<ProgressWake>,
}
/// Sessions outside a manager, for tests that drive one session directly.
/// Each owns its event and closes it with the session.
#[cfg(feature = "test-support")]
impl DirectAudioSession {
    pub fn output(
        wake: &jinnxd_kernel::SchedulerWake,
        device: Arc<dyn DirectOutput>,
        memory: RetainedProcessMemory,
    ) -> Arc<Self> {
        let channels = device.channel_count();
        Self::standalone(wake, Some(device), memory, channels)
    }
    pub fn output_channels(
        wake: &jinnxd_kernel::SchedulerWake,
        device: Arc<dyn DirectOutput>,
        memory: RetainedProcessMemory,
        channels: u32,
    ) -> Arc<Self> {
        Self::standalone(wake, Some(device), memory, channels)
    }
    pub fn input(
        wake: &jinnxd_kernel::SchedulerWake,
        memory: RetainedProcessMemory,
        channels: u32,
    ) -> Arc<Self> {
        Self::standalone(wake, None, memory, channels)
    }
    fn standalone(
        wake: &jinnxd_kernel::SchedulerWake,
        device: Option<Arc<dyn DirectOutput>>,
        memory: RetainedProcessMemory,
        channels: u32,
    ) -> Arc<Self> {
        let event = AudioEvent::new(wake);
        let owned = event.clone();
        Self::with_event(
            device,
            memory,
            channels,
            event,
            Some(Arc::new(move || owned.close())),
            None,
        )
    }
}
impl DirectAudioSession {
    /// `event` belongs to the session's manager slot and outlives the session;
    /// `on_close` runs once, after Close released the session's resources.
    pub(super) fn with_event(
        device: Option<Arc<dyn DirectOutput>>,
        memory: RetainedProcessMemory,
        channels: u32,
        event: Arc<AudioEvent>,
        on_close: Option<Arc<dyn Fn() + Send + Sync>>,
        wake: Option<ProgressWake>,
    ) -> Arc<Self> {
        let volume = device.as_ref().map_or(1.0, |device| device.volume());
        if let (Some(device), Some(wake)) = (&device, &wake) {
            device.wake_on_progress(wake.clone());
        }
        Arc::new(Self {
            device,
            channels,
            event,
            on_close,
            wake,
            state: Mutex::new(State {
                memory: Some(memory),
                started: false,
                closed: false,
                pending: VecDeque::new(),
                hardware: VecDeque::new(),
                released: VecDeque::new(),
                uploads: VecDeque::new(),
                raw_tail: Vec::new(),
                desired_volume: volume,
                input_volume: volume,
                event_handle: None,
                process_handle: None,
                host: None,
            }),
        })
    }
    /// Attach the receiving process and transferred client process handle.
    /// Event endpoints belong to this session or its direct manager.
    pub fn attach_host(
        &self,
        host: &HostedServer,
        process_handle: u32,
    ) -> Result<(), ServiceFault> {
        let mut state = self.state.lock().unwrap();
        if state.closed || state.host.is_some() {
            return Err(wire::native("audio session already attached or closed"));
        }
        let read = self.event.attach(host)?;
        state.host = Some(host.downgrade());
        state.process_handle = Some(process_handle);
        state.event_handle = Some(read);
        Ok(())
    }
    fn flush_to_hardware(&self, state: &mut State) -> Result<(), ServiceFault> {
        while state.hardware.len() < 4 {
            let Some(mut buffer) = state.pending.pop_front() else {
                break;
            };
            if let Some(device) = &self.device {
                let bytes_per_frame = self.upload_channels() as usize * 2;
                // Raw snapshots carry incomplete frames across descriptors;
                // converted snapshots already discarded their partial source frame.
                let (samples, raw_tail, frames) = match std::mem::take(&mut buffer.data) {
                    StagedPcm::Raw(bytes) => {
                        let frames = (bytes.len() / bytes_per_frame) as u64;
                        let tail = std::mem::take(&mut state.raw_tail);
                        let (samples, tail) = decode_raw(&bytes, tail, bytes_per_frame)?;
                        (samples, tail, frames)
                    }
                    StagedPcm::Converted(samples) => {
                        let frames = (samples.len() / self.upload_channels() as usize) as u64;
                        (samples, std::mem::take(&mut state.raw_tail), frames)
                    }
                    StagedPcm::Empty => unreachable!("output buffer has no snapshot"),
                };
                // Reserve producer storage before publishing PCM. Backend
                // failures after an upload remain errors with owned PCM queued.
                let prepared = device
                    .prepare_direct_buffer(buffer.address, frames)
                    .map_err(|error| ServiceFault::Native(Box::new(error)))?;
                state.raw_tail = raw_tail;
                if !samples.is_empty() {
                    state.uploads.push_back(Upload { samples, offset: 0 });
                }
                self.pump_uploads(state);
                device
                    .publish_direct_buffer(prepared)
                    .map_err(|error| ServiceFault::Native(Box::new(error)))?;
            } else {
                let memory = state
                    .memory
                    .as_ref()
                    .ok_or_else(|| wire::native("closed audio input"))?;
                let zeros = [0; 4096];
                for offset in (0..buffer.size).step_by(zeros.len()) {
                    memory
                        .write(
                            buffer.address.wrapping_add(offset as u64),
                            &zeros[..(buffer.size - offset).min(zeros.len())],
                        )
                        .map_err(|e| ServiceFault::Native(Box::new(e)))?;
                }
            }
            state.hardware.push_back(buffer);
        }
        self.pump_uploads(state);
        Ok(())
    }
    fn upload_channels(&self) -> u32 {
        self.device.as_ref().map_or(self.channels, |device| {
            self.channels.min(device.channel_count())
        })
    }
    fn pump_uploads(&self, state: &mut State) {
        let Some(device) = &self.device else {
            return;
        };
        while let Some(upload) = state.uploads.front_mut() {
            let remaining = upload.samples.len() - upload.offset;
            let mut count = remaining.min(self.upload_channels() as usize * 240);
            loop {
                match device.append_pcm16(
                    &upload.samples[upload.offset..upload.offset + count],
                    self.upload_channels(),
                ) {
                    Ok(_) => break,
                    Err(DeviceError::QueueFull) if count > self.upload_channels() as usize => {
                        count = (count / self.upload_channels() as usize / 2)
                            * self.upload_channels() as usize;
                    }
                    Err(DeviceError::QueueFull) => return,
                    Err(_) => {
                        self.event.writable.signal();
                        return;
                    }
                }
            }
            upload.offset += count;
            if upload.offset == upload.samples.len() {
                state.uploads.pop_front();
            }
        }
    }
    fn wake_worker(&self) {
        if let Some(wake) = &self.wake {
            wake();
        }
    }
    pub fn update(&self) {
        let mut state = self.state.lock().unwrap();
        if state.closed || !state.started {
            return;
        }
        if self
            .device
            .as_ref()
            .is_some_and(|device| device.status().is_err())
        {
            self.event.writable.signal();
            return;
        }
        self.pump_uploads(&mut state);
        let playing_address = self
            .device
            .as_ref()
            .and_then(|device| device.direct_progress().playing_address);
        let mut released = false;
        while state
            .hardware
            .front()
            .is_some_and(|buffer| self.device.is_none() || playing_address != Some(buffer.address))
        {
            let buffer = state.hardware.pop_front().unwrap();
            state.released.push_back(buffer);
            released = true;
        }
        if released {
            self.event.writable.signal();
        }
        if self.flush_to_hardware(&mut state).is_err() {
            self.event.writable.signal();
        }
    }
    fn handle(&self, c: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        let mut state = self.state.lock().unwrap();
        if state.closed {
            return Ok(ServiceReply::error(OPERATION_FAILED));
        }
        let input = self.device.is_none();
        let id = c.command_id;
        match id {
            0 => Ok(wire::data(u32::from(!state.started).to_le_bytes())),
            1 => {
                if state.started {
                    return Ok(ServiceReply::error(OPERATION_FAILED));
                }
                if let Some(device) = &self.device {
                    if device.start().is_err() {
                        self.event.writable.signal();
                        return Ok(ServiceReply::error(OPERATION_FAILED));
                    }
                    device.set_volume(state.desired_volume);
                } else {
                    state.input_volume = state.desired_volume;
                }
                state.started = true;
                self.flush_to_hardware(&mut state)?;
                self.wake_worker();
                Ok(ServiceReply::default())
            }
            2 => {
                if state.started {
                    if let Some(device) = &self.device {
                        let _ = device.stop();
                    }
                    state.started = false;
                    let released = !state.hardware.is_empty();
                    while let Some(buffer) = state.hardware.pop_front() {
                        state.released.push_back(buffer);
                    }
                    if released {
                        self.event.writable.signal();
                    }
                }
                Ok(ServiceReply::default())
            }
            3 | 7 | 8 | 10 if id == 3 || (!input && id == 7) || (input && id == 8) => {
                let tag = u64::from_le_bytes(wire::input(c, 0)?);
                let range = wire::buffer(c, 0);
                let mut descriptor = [0; 40];
                if range.size >= 40 {
                    c.host
                        .read(range.address, &mut descriptor)
                        .map_err(ServiceFault::Host)?;
                }
                let address = u64::from_le_bytes(descriptor[8..16].try_into().unwrap());
                let size =
                    usize::try_from(u64::from_le_bytes(descriptor[24..32].try_into().unwrap()))
                        .map_err(|e| ServiceFault::Native(Box::new(e)))?;
                if address == 0 {
                    return Ok(ServiceReply::error(BUFFER_RING_FULL));
                }
                let data = if input {
                    StagedPcm::Empty
                } else {
                    let mut bytes = Vec::new();
                    bytes
                        .try_reserve_exact(size)
                        .map_err(|e| ServiceFault::Native(Box::new(e)))?;
                    bytes.resize(size, 0);
                    state
                        .memory
                        .as_ref()
                        .unwrap()
                        .read(address, &mut bytes)
                        .map_err(|e| ServiceFault::Native(Box::new(e)))?;
                    if self.channels == self.upload_channels() {
                        StagedPcm::Raw(bytes)
                    } else {
                        StagedPcm::Converted(convert_channels(
                            &bytes,
                            self.channels,
                            self.upload_channels(),
                        )?)
                    }
                };
                if state.pending.len() + state.hardware.len() + state.released.len() == 32 {
                    return Ok(ServiceReply::error(BUFFER_RING_FULL));
                }
                let buffer = Buffer {
                    tag,
                    address,
                    size,
                    data,
                };
                state.pending.push_back(buffer);
                self.flush_to_hardware(&mut state)?;
                // Wake the completion worker for each queued buffer so input
                // buffers can be released immediately.
                self.wake_worker();
                Ok(ServiceReply::default())
            }
            4 => {
                let handle = state
                    .event_handle
                    .ok_or_else(|| wire::native("audio session has no receiving event owner"))?;
                Ok(ServiceReply {
                    copy_handles: vec![handle],
                    ..ServiceReply::default()
                })
            }
            5 | 8 | 9 if id == 5 || (!input && id == 8) || (input && id == 9) => {
                let range = wire::buffer(c, 0);
                let count = state.released.len().min((range.size / 8) as usize);
                if range.size >= 8 {
                    c.host
                        .write(range.address, &0u64.to_le_bytes())
                        .map_err(ServiceFault::Host)?;
                }
                for index in 0..count {
                    let buffer = state.released.pop_front().unwrap();
                    c.host
                        .write(
                            range.address.wrapping_add(index as u64 * 8),
                            &buffer.tag.to_le_bytes(),
                        )
                        .map_err(ServiceFault::Host)?;
                }
                Ok(wire::data((count as u32).to_le_bytes()))
            }
            6 => {
                let tag = u64::from_le_bytes(wire::input(c, 0)?);
                Ok(wire::data([u8::from(
                    state
                        .pending
                        .iter()
                        .chain(state.hardware.iter())
                        .chain(state.released.iter())
                        .any(|buffer| buffer.tag == tag),
                )]))
            }
            7 | 10 if input => Ok(ServiceReply::error(BUFFER_RING_FULL)),
            9 | 11 if (!input && id == 9) || (input && id == 11) => Ok(wire::data(
                ((state.pending.len() + state.hardware.len()) as u32).to_le_bytes(),
            )),
            10 if !input => Ok(wire::data(
                if state.started {
                    self.device
                        .as_ref()
                        .unwrap()
                        .direct_progress()
                        .played_frames
                } else {
                    0
                }
                .to_le_bytes(),
            )),
            11 | 14 if (!input && id == 11) || (input && id == 14) => {
                if state.started {
                    state.released.clear();
                    state.hardware.clear();
                }
                // No registered entries remain after flushing.
                Ok(wire::data([0]))
            }
            12 => {
                state.desired_volume = f32::from_le_bytes(wire::input(c, 0)?);
                if state.started {
                    if let Some(device) = &self.device {
                        device.set_volume(state.desired_volume);
                    } else {
                        state.input_volume = state.desired_volume;
                    }
                }
                Ok(ServiceReply::default())
            }
            13 => Ok(wire::data(
                self.device
                    .as_ref()
                    .map_or(state.input_volume, |device| device.volume())
                    .to_le_bytes(),
            )),
            _ => unreachable!("command table accepted an unknown direct audio command"),
        }
    }
}
impl Service for DirectAudioSession {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        if protocol == Protocol::Cmif {
            super::contracts::direct(self.device.is_none(), id)
        } else {
            None
        }
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        self.handle(c).unwrap_or_else(crate::fault_reply)
    }
    fn close(&self) -> Result<(), ServiceFault> {
        let mut state = self.state.lock().unwrap();
        if state.closed {
            return Ok(());
        }
        state.closed = true;
        if let Some(device) = &self.device {
            device.close();
        }
        state.memory.take();
        state.pending.clear();
        state.hardware.clear();
        state.released.clear();
        state.uploads.clear();
        state.raw_tail.clear();
        self.event.writable.signal();
        if let Some(handle) = state.process_handle.take()
            && let Some(host) = state.host.take().and_then(|host| host.upgrade())
        {
            drop(host.close_handle(handle));
        }
        if let Some(on_close) = &self.on_close {
            on_close();
        }
        Ok(())
    }
    fn destroy_at_exit(&self) -> Result<(), ServiceFault> {
        self.close()
    }
}
impl Drop for DirectAudioSession {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

/// Decode complete frames without copying the descriptor into the carry.
/// Only the first frame can span two owned snapshots.
fn decode_raw(
    bytes: &[u8],
    mut tail: Vec<u8>,
    bytes_per_frame: usize,
) -> Result<(Vec<i16>, Vec<u8>), ServiceFault> {
    let whole_bytes = (tail.len() + bytes.len()) / bytes_per_frame * bytes_per_frame;
    let mut samples = Vec::new();
    samples
        .try_reserve_exact(whole_bytes / 2)
        .map_err(|error| ServiceFault::Native(Box::new(error)))?;
    if whole_bytes == 0 {
        tail.try_reserve_exact(bytes.len())
            .map_err(|error| ServiceFault::Native(Box::new(error)))?;
        tail.extend_from_slice(bytes);
        return Ok((samples, tail));
    }
    let end = whole_bytes - tail.len();
    let mut start = 0;
    if !tail.is_empty() {
        start = bytes_per_frame - tail.len();
        let mut frame = tail.iter().chain(bytes[..start].iter());
        for _ in 0..bytes_per_frame / 2 {
            samples.push(i16::from_le_bytes([
                *frame.next().unwrap(),
                *frame.next().unwrap(),
            ]));
        }
    }
    samples.extend(
        bytes[start..end]
            .chunks_exact(2)
            .map(|sample| i16::from_le_bytes([sample[0], sample[1]])),
    );
    tail.clear();
    tail.try_reserve_exact(bytes.len() - end)
        .map_err(|error| ServiceFault::Native(Box::new(error)))?;
    tail.extend_from_slice(&bytes[end..]);
    Ok((samples, tail))
}

/// Convert complete source frames directly into the owned upload. Surround
/// channels saturate to stereo before mono mixing.
fn convert_channels(bytes: &[u8], from: u32, to: u32) -> Result<Vec<i16>, ServiceFault> {
    let mut converted = Vec::new();
    converted
        .try_reserve_exact(bytes.len() / (from as usize * 2) * to as usize)
        .map_err(|error| ServiceFault::Native(Box::new(error)))?;
    for frame in bytes.chunks_exact(from as usize * 2) {
        let sample =
            |channel: usize| i16::from_le_bytes([frame[channel * 2], frame[channel * 2 + 1]]);
        let (left, right) = if from == 6 {
            let center = i64::from(sample(2)) * 46333;
            let lfe = i64::from(sample(3)) * 16449;
            let mix = |front, back| {
                ((i64::from(sample(front)) * 65536
                    + center
                    + lfe
                    + i64::from(sample(back)) * 46333
                    + 32768)
                    >> 16)
                    .clamp(-32768, 32767) as i16
            };
            (mix(0, 4), mix(1, 5))
        } else {
            (sample(0), sample(1))
        };
        if to == 1 {
            converted.push(
                ((i64::from(left) * 32833 + i64::from(right) * 32833) >> 16).clamp(-32768, 32767)
                    as i16,
            );
        } else {
            converted.extend_from_slice(&[left, right]);
        }
    }
    Ok(converted)
}
