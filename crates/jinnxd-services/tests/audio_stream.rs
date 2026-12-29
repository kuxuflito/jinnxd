//! Switch 2 output streams through `auddmg:u` and the `audsmx:u` domain.
#[path = "../../jinnxd-kernel/tests/support/registry.rs"]
mod registry;
mod support;
use jinnxd_audio::{
    device::{DirectOutput, PcmPlaybackQueue, PlaybackConsumer},
    renderer::DeviceChannels,
};
use jinnxd_content::GuestTarget;
use jinnxd_ipc::{CmifAlignment, Message, sm::ServiceName};
use jinnxd_kernel::{HostedThread, SvcCall, service_host::HostedRunError};
use jinnxd_memory::GuestMemory;
use jinnxd_services::sdk::{AudioSettings, start_audio};
use std::sync::{Arc, Mutex};
use support::GuestRuntime;

const FRAMES: u32 = 960;
/// Frames plus the slot a full ring keeps empty.
const SLOTS: u32 = FRAMES + 1;
const WRITTEN: u32 = 480;
/// A device period longer than the ring and than the worker's reserve.
const DEVICE_PERIOD: u32 = 1024;
const RING_SIZE: u64 = 0x2000;
const READ_INDEX: u64 = 0x44;
const WRITE_INDEX: u64 = 0x1004;
const DATA: u64 = 0x1040;

#[derive(Default)]
struct Request<'a> {
    id: u32,
    data: &'a [u8],
    pid: bool,
    copies: &'a [u32],
    input: Option<(u64, u64)>,
    output: Option<(u64, u64)>,
    /// The domain object the request goes to.
    object: Option<u32>,
}

/// A CMIF request with map-alias buffers; its reply's raw data after the
/// CMIF header, and for a domain request the reply's object ids.
fn request(
    thread: &mut HostedThread,
    handle: u32,
    r: Request<'_>,
) -> Result<Reply, HostedRunError> {
    let context = thread.ipc_context().clone();
    let mut bytes = vec![0; 0x100];
    let domain = if r.object.is_some() { 16 } else { 0 };
    bytes[..4].copy_from_slice(
        &(4 | (u32::from(r.input.is_some()) << 20) | (u32::from(r.output.is_some()) << 24))
            .to_le_bytes(),
    );
    let handles = r.pid || !r.copies.is_empty();
    bytes[4..8].copy_from_slice(
        &(((32 + domain + r.data.len()).div_ceil(4) as u32) | (u32::from(handles) << 31))
            .to_le_bytes(),
    );
    let mut position = 8;
    if handles {
        bytes[position..position + 4]
            .copy_from_slice(&(u32::from(r.pid) | ((r.copies.len() as u32) << 1)).to_le_bytes());
        position += 4 + if r.pid { 8 } else { 0 };
        for handle in r.copies {
            bytes[position..position + 4].copy_from_slice(&handle.to_le_bytes());
            position += 4;
        }
    }
    for (address, size) in r.input.into_iter().chain(r.output) {
        for word in [
            size as u32,
            address as u32,
            (((address >> 32) as u32 & 15) << 28) | (((address >> 36) as u32 & 7) << 2),
        ] {
            bytes[position..position + 4].copy_from_slice(&word.to_le_bytes());
            position += 4;
        }
    }
    let mut cmif = position.next_multiple_of(16);
    if let Some(object) = r.object {
        bytes[cmif] = 1;
        bytes[cmif + 2..cmif + 4].copy_from_slice(&((16 + r.data.len()) as u16).to_le_bytes());
        bytes[cmif + 4..cmif + 8].copy_from_slice(&object.to_le_bytes());
        cmif += 16;
    }
    bytes[cmif..cmif + 4].copy_from_slice(b"SFCI");
    bytes[cmif + 8..cmif + 12].copy_from_slice(&r.id.to_le_bytes());
    bytes[cmif + 16..cmif + 16 + r.data.len()].copy_from_slice(r.data);
    context
        .process
        .memory
        .write(context.tls_address, &bytes)
        .unwrap();
    let sent = thread.call(SvcCall::SendSyncRequest {
        handle: handle as i32,
    })?;
    assert_eq!(sent.result, 0);
    context
        .process
        .memory
        .read(context.tls_address, &mut bytes)
        .unwrap();
    let message = Message::decode(&bytes).unwrap();
    let raw = message.cmif_data(CmifAlignment::MessageStart).unwrap();
    let raw = &raw[domain..];
    assert_eq!(&raw[..4], b"SFCO");
    Ok(Reply {
        result: u32::from_le_bytes(raw[8..12].try_into().unwrap()),
        data: raw[16..].to_vec(),
        copied: message.copy_handles().next(),
        moved: message.move_handles().next(),
    })
}

struct Reply {
    result: u32,
    data: Vec<u8>,
    copied: Option<u32>,
    moved: Option<u32>,
}

impl Reply {
    fn word(&self, offset: usize) -> u32 {
        u32::from_le_bytes(self.data[offset..offset + 4].try_into().unwrap())
    }
}

/// `ConvertCurrentObjectToDomain`: the session's object id.
fn convert_to_domain(thread: &mut HostedThread, handle: u32) -> Result<u32, HostedRunError> {
    let context = thread.ipc_context().clone();
    let mut bytes = vec![0; 0x100];
    bytes[..4].copy_from_slice(&5u32.to_le_bytes());
    bytes[4..8].copy_from_slice(&8u32.to_le_bytes());
    bytes[16..20].copy_from_slice(b"SFCI");
    context
        .process
        .memory
        .write(context.tls_address, &bytes)
        .unwrap();
    assert_eq!(
        thread
            .call(SvcCall::SendSyncRequest {
                handle: handle as i32
            })?
            .result,
        0
    );
    context
        .process
        .memory
        .read(context.tls_address, &mut bytes)
        .unwrap();
    let raw = Message::decode(&bytes)
        .unwrap()
        .cmif_data(CmifAlignment::MessageStart)
        .unwrap()
        .to_vec();
    assert_eq!(u32::from_le_bytes(raw[8..12].try_into().unwrap()), 0);
    Ok(u32::from_le_bytes(raw[16..20].try_into().unwrap()))
}

fn read_word(memory: &impl GuestMemory, address: u64) -> u32 {
    let mut bytes = [0; 4];
    memory.read(address, &mut bytes).unwrap();
    u32::from_le_bytes(bytes)
}

fn sample(index: u32) -> i16 {
    (index as i16).wrapping_mul(37)
}

#[test]
fn stream_plays_ring_frames_and_publishes_its_read_index() {
    let guest = GuestRuntime::new();
    let consumer: Arc<Mutex<Option<PlaybackConsumer>>> = Arc::default();
    let opened = consumer.clone();
    let owner = start_audio(
        &guest.processes,
        AudioSettings {
            firmware_major: 19,
            target: GuestTarget::Nx2,
            renderer_control: Arc::default(),
            renderer_ticks: jinnxd_services::audio::renderer::monotonic_renderer_ticks(
                jinnxd_content::GuestTarget::Nx1,
            ),
            layout: DeviceChannels::Stereo,
            renderer_output: Arc::new(|channels| {
                let (queue, _consumer) = PcmPlaybackQueue::new(channels, 512)?;
                Ok(queue)
            }),
            direct_output: Arc::new(move |channels| {
                let (queue, playback) = PcmPlaybackQueue::new(channels, 4800)?;
                *opened.lock().unwrap() = Some(playback);
                Ok(queue as Arc<dyn DirectOutput>)
            }),
        },
    )
    .unwrap();
    let (client, thread) = guest.client();
    guest.execute(&client, thread, move |thread, sm| {
        let heap = thread
            .call(SvcCall::SetHeapSize { size: 0x200000 })?
            .outputs[0];
        let memory = thread.ipc_context().process.memory.clone();
        let (name, ring) = (heap, heap + 0x10000);

        let devices = sm.get_service(thread, ServiceName(*b"auddmg:u"))?;
        let mut open = [0; 0x18];
        open[..4].copy_from_slice(&1u32.to_le_bytes());
        let reply = request(
            thread,
            devices,
            Request {
                data: &open,
                pid: true,
                ..Request::default()
            },
        )?;
        let devices = reply.moved.unwrap();
        let reply = request(
            thread,
            devices,
            Request {
                id: 100,
                data: &1u32.to_le_bytes(),
                output: Some((name, 0x100)),
                ..Request::default()
            },
        )?;
        assert_eq!(reply.result, 0);
        let mut bytes = [0; 0x100];
        memory.read(name, &mut bytes).unwrap();
        let length = bytes.iter().position(|&b| b == 0).unwrap() as u64;
        let profile = heap + 0x1000;
        let reply = request(
            thread,
            devices,
            Request {
                id: 401,
                data: &1u32.to_le_bytes(),
                output: Some((profile, 0x228)),
                input: Some((name, length)),
                ..Request::default()
            },
        )?;
        assert_eq!(reply.result, 0);
        assert_eq!(read_word(&memory, profile + 0x108), 2);
        let device = read_word(&memory, profile + 0x220);
        let mut latency = [0; 8];
        memory.read(profile + 0x218, &mut latency).unwrap();
        // The SDK opens streams whose capacity covers the output latency.
        assert!(u64::from_le_bytes(latency) * 48_000 / 1_000_000_000 <= u64::from(FRAMES));

        let mixer = sm.get_service(thread, ServiceName(*b"audsmx:u"))?;
        let root = convert_to_domain(thread, mixer)?;
        let mut open = [0; 0x10];
        open[..4].copy_from_slice(&1u32.to_le_bytes());
        let reply = request(
            thread,
            mixer,
            Request {
                data: &open,
                pid: true,
                copies: &[jinnxd_kernel::SELF_PROCESS_HANDLE],
                object: Some(root),
                ..Request::default()
            },
        )?;
        assert_eq!(reply.result, 0);
        let session = reply.word(0);
        let mut create = [0; 0x20];
        create[..4].copy_from_slice(&device.to_le_bytes());
        create[4..8].copy_from_slice(&0x24u32.to_le_bytes());
        create[0x10..0x18].copy_from_slice(&ring.to_le_bytes());
        create[0x18..0x20].copy_from_slice(&RING_SIZE.to_le_bytes());
        let reply = request(
            thread,
            mixer,
            Request {
                id: 1,
                data: &create,
                pid: true,
                input: Some((name, length)),
                object: Some(session),
                ..Request::default()
            },
        )?;
        assert_eq!(reply.result, 0);
        let (stream_id, stream) = (reply.word(0), reply.word(4));

        let mut format = [0; 0x18];
        for (offset, value) in [(0, 2u32), (4, 2), (8, 48_000), (12, FRAMES)] {
            format[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        }
        let reply = request(
            thread,
            mixer,
            Request {
                data: &format,
                object: Some(stream),
                ..Request::default()
            },
        )?;
        assert_eq!(reply.result, 0);
        let frames: Vec<u8> = (0..WRITTEN * 2)
            .flat_map(|i| sample(i).to_le_bytes())
            .collect();
        memory.write(ring + DATA, &frames).unwrap();
        memory
            .write(ring + WRITE_INDEX, &WRITTEN.to_le_bytes())
            .unwrap();
        let mut event = [0; 8];
        event[..4].copy_from_slice(&2u32.to_le_bytes());
        event[4..].copy_from_slice(&720u32.to_le_bytes());
        let reply = request(
            thread,
            mixer,
            Request {
                id: 7,
                data: &event,
                object: Some(stream),
                ..Request::default()
            },
        )?;
        assert_eq!(reply.result, 0);
        let data_event = reply.copied.unwrap();

        let mut attach = [0; 8];
        attach[..4].copy_from_slice(&stream_id.to_le_bytes());
        attach[4..].copy_from_slice(&1u32.to_le_bytes());
        let reply = request(
            thread,
            devices,
            Request {
                id: 700,
                data: &attach,
                input: Some((name, length)),
                ..Request::default()
            },
        )?;
        assert_eq!(reply.result, 0);
        let state = request(
            thread,
            mixer,
            Request {
                id: 2,
                object: Some(stream),
                ..Request::default()
            },
        )?;
        assert_eq!((state.result, state.word(0)), (0, 2));
        // `SetStreamGain {f32, u32, s64 ramp}`: a ramp is refused, a step is not.
        for (ramp, accepted) in [(1_000_000i64, false), (0, true)] {
            let mut gain = [0; 0x10];
            gain[..4].copy_from_slice(&1.0f32.to_le_bytes());
            gain[8..].copy_from_slice(&ramp.to_le_bytes());
            let reply = request(
                thread,
                mixer,
                Request {
                    id: 4,
                    data: &gain,
                    object: Some(stream),
                    ..Request::default()
                },
            )?;
            assert_eq!(reply.result == 0, accepted);
        }

        // The worker takes the written frames and publishes its read index
        // past them.
        let mut read = 0;
        for _ in 0..2000 {
            read = read_word(&memory, ring + READ_INDEX);
            if read == WRITTEN {
                break;
            }
            thread.call(SvcCall::SleepThread { timeout: 1_000_000 })?;
        }
        assert_eq!(read, WRITTEN);
        // The ring is empty, so the 720-frame threshold is met.
        let context = thread.ipc_context().clone();
        let scratch = context.tls_address + 0x180;
        context
            .process
            .memory
            .write(scratch, &data_event.to_le_bytes())
            .unwrap();
        let waited = thread.call(SvcCall::WaitSynchronization {
            handles_ptr: scratch,
            handles_count: 1,
            timeout: 1_000_000_000,
        })?;
        assert_eq!(waited.result, 0);

        // A device that takes more frames at once than the worker's reserve
        // plays the ring without gaps while the guest keeps it filled.
        let mut written = WRITTEN;
        let mut taken = WRITTEN;
        let mut played = 0;
        for frames in [WRITTEN, DEVICE_PERIOD, DEVICE_PERIOD, DEVICE_PERIOD] {
            for _ in 0..2000 {
                if taken - played >= frames {
                    break;
                }
                let read = read_word(&memory, ring + READ_INDEX);
                taken += (read + SLOTS - taken % SLOTS) % SLOTS;
                while written - taken < FRAMES {
                    let frame = [sample(written * 2), sample(written * 2 + 1)];
                    memory
                        .write(
                            ring + DATA + u64::from(written % SLOTS) * 4,
                            &frame.map(i16::to_le_bytes).concat(),
                        )
                        .unwrap();
                    written += 1;
                }
                memory
                    .write(ring + WRITE_INDEX, &(written % SLOTS).to_le_bytes())
                    .unwrap();
                thread.call(SvcCall::SleepThread { timeout: 1_000_000 })?;
            }
            // The first call plays the written frames and shows the queue the
            // device's period.
            let mut output = vec![0i16; DEVICE_PERIOD as usize * 2];
            consumer
                .lock()
                .unwrap()
                .as_mut()
                .unwrap()
                .render_i16(&mut output);
            let expected: Vec<i16> = (played * 2..(played + frames) * 2).map(sample).collect();
            assert_eq!(output[..frames as usize * 2], expected);
            played += frames;
        }

        let reply = request(
            thread,
            devices,
            Request {
                id: 800,
                data: &stream_id.to_le_bytes(),
                ..Request::default()
            },
        )?;
        assert_eq!(reply.result, 0);
        // An open stream that does not play detaches again.
        let reply = request(
            thread,
            devices,
            Request {
                id: 800,
                data: &stream_id.to_le_bytes(),
                ..Request::default()
            },
        )?;
        assert_eq!(reply.result, 0);
        // An id that names no stream is not found.
        let reply = request(
            thread,
            devices,
            Request {
                id: 800,
                data: &(stream_id + 1).to_le_bytes(),
                ..Request::default()
            },
        )?;
        assert_eq!(reply.result, 0x299);
        let reply = request(
            thread,
            devices,
            Request {
                id: 500,
                data: &[0; 0x10],
                input: Some((name, length)),
                ..Request::default()
            },
        )?;
        assert!(reply.result == 0 && reply.copied.is_some());

        // The state event signals as the sound mixer engages and disengages
        // the streams a buffer of ids names.
        let state_event = request(
            thread,
            mixer,
            Request {
                id: 5,
                object: Some(stream),
                ..Request::default()
            },
        )?
        .copied
        .unwrap();
        let ids = heap + 0x2000;
        memory.write(ids, &stream_id.to_le_bytes()).unwrap();
        for (command, size, result, state) in [(2, 4, 0, 2), (2, 3, 0x70899, 2), (3, 4, 0, 1)] {
            assert_eq!(
                thread
                    .call(SvcCall::ClearEvent {
                        handle: state_event as i32
                    })?
                    .result,
                0
            );
            let reply = request(
                thread,
                mixer,
                Request {
                    id: command,
                    input: Some((ids, size)),
                    object: Some(session),
                    ..Request::default()
                },
            )?;
            assert_eq!(reply.result, result);
            let reply = request(
                thread,
                mixer,
                Request {
                    id: 2,
                    object: Some(stream),
                    ..Request::default()
                },
            )?;
            assert_eq!(reply.word(0), state);
            context
                .process
                .memory
                .write(scratch, &state_event.to_le_bytes())
                .unwrap();
            let waited = thread.call(SvcCall::WaitSynchronization {
                handles_ptr: scratch,
                handles_count: 1,
                timeout: 0,
            })?;
            assert_eq!(waited.result == 0, result == 0);
        }
        let reply = request(
            thread,
            mixer,
            Request {
                id: 1,
                object: Some(stream),
                ..Request::default()
            },
        )?;
        assert_eq!(reply.result, 0);
        Ok(())
    });
    owner.shutdown().unwrap();
}
