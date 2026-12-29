#[path = "support/audio_receiver.rs"]
mod receiver;
#[path = "../../jinnxd-kernel/tests/support/registry.rs"]
mod registry;
mod support;

use jinnxd_audio::{
    opus::{Decoder, DecoderParameters, StreamLayout},
    result::{INVALID_CHANNEL_COUNT, INVALID_LENGTH, INVALID_SAMPLE_RATE},
};
use jinnxd_ipc::{CmifAlignment, Message, sm::ServiceName};
use jinnxd_kernel::{HostedThread, KernelError, SvcCall, service_host::HostedRunError};
use jinnxd_memory::GuestMemory;
use jinnxd_services::sdk::start_hwopus;
use serde_json::Value;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use support::GuestRuntime;

// Count packet, PCM and output-sized storage during the SDK request. Fragmented
// receive backing also requires one output-sized region snapshot on each call.
const INPUT_SIZE: usize = 8193;
const OVERFLOW_INPUT_SIZE: usize = 16385;
const OUTPUT_SIZE: usize = 65535;
static COUNT_STAGING: AtomicBool = AtomicBool::new(false);
static STAGING_ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);
struct CountingAllocator;
#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;
fn count_staging(size: usize) {
    if COUNT_STAGING.load(Ordering::Relaxed)
        && (matches!(size, INPUT_SIZE | OVERFLOW_INPUT_SIZE | OUTPUT_SIZE)
            || size == OUTPUT_SIZE / 2 * 2)
    {
        STAGING_ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
    }
}
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count_staging(layout.size());
        // SAFETY: forwards the original allocation contract unchanged.
        unsafe { System.alloc(layout) }
    }
    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        count_staging(size);
        // SAFETY: forwards the original reallocation contract unchanged.
        unsafe { System.realloc(pointer, layout, size) }
    }
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        // SAFETY: forwards the original deallocation contract unchanged.
        unsafe { System.dealloc(pointer, layout) }
    }
}

fn raw(bytes: &[u8]) -> Vec<u8> {
    Message::decode(bytes)
        .unwrap()
        .cmif_data(CmifAlignment::MessageStart)
        .unwrap()
        .to_vec()
}
fn result(bytes: &[u8]) -> u32 {
    u32::from_le_bytes(raw(bytes)[8..12].try_into().unwrap())
}
// Keep the distinct HIPC descriptor classes visible at each wire request.
#[expect(
    clippy::too_many_arguments,
    reason = "wire requests specify scalar data, copied handles and each independent HIPC descriptor family"
)]
fn request(
    thread: &mut HostedThread,
    handle: u32,
    command: u32,
    data: &[u8],
    copies: &[u32],
    pointers: &[(u64, u16)],
    send: &[(u64, u64, u32)],
    receive: &[(u64, u64, u32)],
) -> Result<Vec<u8>, HostedRunError> {
    let context = thread.ipc_context().clone();
    let mut wire = vec![0; 0x100];
    wire[..4].copy_from_slice(
        &(4u32
            | (pointers.len() as u32) << 16
            | (send.len() as u32) << 20
            | (receive.len() as u32) << 24)
            .to_le_bytes(),
    );
    wire[4..8].copy_from_slice(
        &(((32 + data.len()).div_ceil(4) as u32) | (u32::from(!copies.is_empty()) << 31))
            .to_le_bytes(),
    );
    let mut position = 8;
    if !copies.is_empty() {
        wire[position..position + 4].copy_from_slice(&((copies.len() as u32) << 1).to_le_bytes());
        position += 4;
        for handle in copies {
            wire[position..position + 4].copy_from_slice(&handle.to_le_bytes());
            position += 4;
        }
    }
    for &(address, size) in pointers {
        let bits = (u32::from(size) << 16)
            | (((address >> 32) as u32 & 15) << 12)
            | (((address >> 36) as u32 & 7) << 6);
        wire[position..position + 4].copy_from_slice(&bits.to_le_bytes());
        wire[position + 4..position + 8].copy_from_slice(&(address as u32).to_le_bytes());
        position += 8;
    }
    for &(address, size, mode) in send.iter().chain(receive) {
        for word in [
            size as u32,
            address as u32,
            mode | (((address >> 32) as u32 & 15) << 28) | (((address >> 36) as u32 & 7) << 2),
        ] {
            wire[position..position + 4].copy_from_slice(&word.to_le_bytes());
            position += 4;
        }
    }
    let cmif = position.next_multiple_of(16);
    wire[cmif..cmif + 4].copy_from_slice(b"SFCI");
    wire[cmif + 8..cmif + 12].copy_from_slice(&command.to_le_bytes());
    wire[cmif + 16..cmif + 16 + data.len()].copy_from_slice(data);
    context
        .process
        .memory
        .write(context.tls_address, &wire)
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
        .read(context.tls_address, &mut wire)
        .unwrap();
    assert_eq!(&raw(&wire)[..4], b"SFCO");
    Ok(wire)
}
fn close(thread: &mut HostedThread, handle: u32) -> Result<(), HostedRunError> {
    let context = thread.ipc_context().clone();
    let mut wire = [0; 0x100];
    wire[..4].copy_from_slice(&2u32.to_le_bytes());
    context
        .process
        .memory
        .write(context.tls_address, &wire)
        .unwrap();
    assert_eq!(
        thread
            .call(SvcCall::SendSyncRequest {
                handle: handle as i32
            })?
            .result,
        u64::from(KernelError::PortRemoteClosed.result_code())
    );
    assert_eq!(
        thread
            .call(SvcCall::CloseHandle {
                handle: handle as i32
            })?
            .result,
        0
    );
    Ok(())
}
fn clone_session(thread: &mut HostedThread, handle: u32) -> Result<u32, HostedRunError> {
    let context = thread.ipc_context().clone();
    let mut wire = [0; 0x100];
    wire[..4].copy_from_slice(&5u32.to_le_bytes());
    wire[4..8].copy_from_slice(&8u32.to_le_bytes());
    wire[16..20].copy_from_slice(b"SFCI");
    wire[24..28].copy_from_slice(&2u32.to_le_bytes());
    context
        .process
        .memory
        .write(context.tls_address, &wire)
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
        .read(context.tls_address, &mut wire)
        .unwrap();
    assert_eq!(result(&wire), 0);
    Ok(Message::decode(&wire)
        .unwrap()
        .move_handles()
        .next()
        .unwrap())
}
fn fixture_bytes(record: &Value, field: &str) -> Vec<u8> {
    let text = record[field].as_str().unwrap();
    (0..text.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&text[i..i + 2], 16).unwrap())
        .collect()
}
fn fixture() -> impl Iterator<Item = Value> {
    include_str!("../../../tests/fixtures/audio-opus.jsonl")
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
}
fn expected_work_size(parameters: &DecoderParameters, dsp: bool) -> i32 {
    fixture()
        .find(|record| {
            record["kind"] == "size"
                && record["rate"] == parameters.sample_rate
                && record["channels"] == parameters.channels
                && record["flags"] == i32::from(parameters.large_frame)
                && record["dsp"] == dsp
                && match &parameters.streams {
                    Some(layout) => {
                        record["streams"] == layout.streams && record["coupled"] == layout.coupled
                    }
                    None => record["streams"].is_null(),
                }
        })
        .unwrap()["size"]
        .as_i64()
        .unwrap() as i32
}

#[test]
fn hwopus_reuses_request_staging_and_preserves_output_tail() {
    let runtime = GuestRuntime::new();
    let owner = start_hwopus(&runtime.processes, jinnxd_content::GuestTarget::Nx1).unwrap();
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, move |thread, sm| {
        let heap = thread.call(SvcCall::SetHeapSize { size: 0x200000 })?;
        assert_eq!(heap.result, 0);
        let heap = heap.outputs[0];
        let memory = thread.ipc_context().process.memory.clone();
        let manager = sm.get_service(thread, ServiceName(*b"hwopus\0\0"))?;
        let work = thread
            .call(SvcCall::CreateTransferMemory {
                address: heap,
                size: 0x1000,
                permission: 0,
            })?
            .outputs[0] as u32;
        let mut parameters = Vec::new();
        parameters.extend(48000i32.to_le_bytes());
        parameters.extend(2i32.to_le_bytes());
        parameters.extend(0u32.to_le_bytes());
        let reply = request(thread, manager, 0, &parameters, &[work], &[], &[], &[])?;
        assert_eq!(result(&reply), 0);
        let decoder = Message::decode(&reply)
            .unwrap()
            .move_handles()
            .next()
            .unwrap();
        let records: Vec<_> = fixture()
            .filter(|record| {
                record["kind"] == "decode"
                    && record["rate"] == 48000
                    && record["channels"] == 2
                    && record["codec_mode"] == "celt"
            })
            .take(2)
            .collect();
        assert_eq!(records.len(), 2);
        let mut cold_allocations = 0;
        for (index, record) in records.iter().cycle().take(4).enumerate() {
            // A large declaration must use scoped overflow storage without
            // discarding the decoder's warmed buffers.
            let input_size = if index == 2 {
                OVERFLOW_INPUT_SIZE
            } else {
                INPUT_SIZE
            };
            let mut packet = fixture_bytes(record, "input");
            packet.resize(input_size, 0x35);
            let mut initial = vec![0x5a; OUTPUT_SIZE];
            memory.write(heap + 0x10000, &initial).unwrap();
            memory.write(heap + 0x2000, &packet).unwrap();
            initial[OUTPUT_SIZE / 4096 * 4096..].fill(0);
            STAGING_ALLOCATIONS.store(0, Ordering::Relaxed);
            COUNT_STAGING.store(true, Ordering::Relaxed);
            let reply = request(
                thread,
                decoder,
                8,
                &[1],
                &[],
                &[],
                &[(heap + 0x2000, input_size as u64, 1)],
                &[(heap + 0x10000, OUTPUT_SIZE as u64, 1)],
            );
            COUNT_STAGING.store(false, Ordering::Relaxed);
            let allocations = STAGING_ALLOCATIONS.load(Ordering::Relaxed);
            let reply = reply?;
            assert_eq!(result(&reply), 0);
            let mut expected: Vec<_> = initial
                .chunks_exact(2)
                .map(|pair| i16::from_le_bytes(pair.try_into().unwrap()))
                .collect();
            let outcome = Decoder::new(&DecoderParameters {
                sample_rate: 48000,
                channels: 2,
                streams: None,
                large_frame: false,
            })
            .unwrap()
            .decode(&packet, &mut expected, true)
            .unwrap();
            assert_eq!(&raw(&reply)[16..20], &outcome.consumed.to_le_bytes());
            assert_eq!(&raw(&reply)[20..24], &outcome.samples.to_le_bytes());
            let mut expected: Vec<_> = expected
                .iter()
                .flat_map(|sample| sample.to_le_bytes())
                .collect();
            expected.push(0);
            let mut actual = vec![0; OUTPUT_SIZE];
            memory.read(heap + 0x10000, &mut actual).unwrap();
            assert_eq!(actual, expected);
            eprintln!("Opus SDK request {index}: {allocations} staging allocations");
            if index == 0 {
                cold_allocations = allocations;
            } else if index != 2 {
                assert_eq!(
                    allocations + 3,
                    cold_allocations,
                    "warmed SDK request must eliminate three Opus storage allocations"
                );
            }
        }
        close(thread, decoder)?;
        close(thread, manager)?;
        assert_eq!(
            thread
                .call(SvcCall::CloseHandle {
                    handle: work as i32
                })?
                .result,
            0
        );
        Ok(())
    });
    owner.shutdown().unwrap();
}

#[test]
fn hwopus_receiving_aliases_and_faults_preserve_output_bytes() {
    use jinnxd_ipc::DispatchOutcome;
    use jinnxd_services::audio::opus::OpusManager;
    let mut receiver = receiver::Receiver::new();
    let heap = receiver.heap;
    let work = {
        let _callback = receiver.thread.enter_callback();
        receiver.thread.call(SvcCall::CreateTransferMemory {
            address: heap,
            size: 0x1000,
            permission: 0,
        })
    }
    .unwrap()
    .outputs[0] as u32;
    let mut manager = receiver::session(Arc::new(OpusManager::new(
        receiver.server.clone(),
        jinnxd_content::GuestTarget::Nx1,
    )));
    let mut parameters = Vec::new();
    parameters.extend(48000i32.to_le_bytes());
    parameters.extend(2i32.to_le_bytes());
    parameters.extend(0u32.to_le_bytes());
    assert_eq!(
        receiver
            .call(&mut manager, 0, &parameters, &[work], &[], &[])
            .result,
        0
    );
    let mut decoder = receiver.children.remove(0);
    let packet = fixture()
        .find(|record| {
            record["kind"] == "decode"
                && record["rate"] == 48000
                && record["channels"] == 2
                && record["codec_mode"] == "celt"
        })
        .map(|record| fixture_bytes(&record, "input"))
        .unwrap();
    let address = heap + 0x2000;
    let mut reference = Decoder::new(&DecoderParameters {
        sample_rate: 48000,
        channels: 2,
        streams: None,
        large_frame: false,
    })
    .unwrap();
    // The client mapping layer rejects same-VA send/receive overlap. At the
    // receiving CMIF boundary both spans may overlap the same retained backing.
    for _ in 0..2 {
        let mut initial = vec![0x5a; 4103];
        initial[..packet.len()].copy_from_slice(&packet);
        receiver.memory.write(address, &initial).unwrap();
        let mut expected: Vec<_> = initial
            .chunks_exact(2)
            .map(|pair| i16::from_le_bytes(pair.try_into().unwrap()))
            .collect();
        let outcome = reference.decode(&packet, &mut expected, false).unwrap();
        let reply = receiver.call(
            &mut decoder,
            0,
            &[],
            &[],
            &[(address, packet.len() as u64)],
            &[(address, initial.len() as u64)],
        );
        assert_eq!(reply.result, outcome.result);
        assert_eq!(&reply.data[..4], &outcome.consumed.to_le_bytes());
        assert_eq!(&reply.data[4..8], &outcome.samples.to_le_bytes());
        let mut expected: Vec<_> = expected
            .iter()
            .flat_map(|sample| sample.to_le_bytes())
            .collect();
        expected.push(0x5a);
        receiver.memory.read(address, &mut initial).unwrap();
        assert_eq!(initial, expected);
    }
    // A single-stream zero-duration packet faults the host.
    // The previous request's decoded scratch must not leak into this output.
    let packet = [0, 0, 0, 2, 0, 0, 0, 0, 0x07, 0xc0];
    let mut initial = vec![0x35; 4103];
    initial[..packet.len()].copy_from_slice(&packet);
    receiver.memory.write(address, &initial).unwrap();
    assert!(matches!(
        receiver.dispatch(
            &mut decoder,
            0,
            &[],
            &[],
            &[(address, packet.len() as u64)],
            &[(address, initial.len() as u64)]
        ),
        DispatchOutcome::Fault(_)
    ));
    let mut actual = vec![0; initial.len()];
    receiver.memory.read(address, &mut actual).unwrap();
    assert_eq!(actual, initial);
}

#[test]
fn hwopus_guest_commands_decode_and_retain_work_handles() {
    let runtime = GuestRuntime::new();
    let owner = start_hwopus(&runtime.processes, jinnxd_content::GuestTarget::Nx1).unwrap();
    let (client, thread) = runtime.client();
    assert_ne!(owner.server().process_id(), client.identity().id);
    runtime.execute(&client, thread, move |thread, sm| {
        let heap = thread.call(SvcCall::SetHeapSize { size: 0x200000 })?;
        assert_eq!(heap.result, 0);
        let heap = heap.outputs[0];
        let memory = thread.ipc_context().process.memory.clone();
        let manager = sm.get_service(thread, ServiceName(*b"hwopus\0\0"))?;
        let normal = DecoderParameters {
            sample_rate: 48000,
            channels: 2,
            streams: None,
            large_frame: false,
        };
        let mut parameters = Vec::new();
        parameters.extend(48000i32.to_le_bytes());
        parameters.extend(2i32.to_le_bytes());
        for id in [1, 5, 8] {
            let mut data = parameters.clone();
            if id >= 4 {
                data.extend([0; 8]);
            }
            let reply = request(thread, manager, id, &data, &[], &[], &[], &[])?;
            assert_eq!(result(&reply), 0);
            assert_eq!(
                i32::from_le_bytes(raw(&reply)[16..20].try_into().unwrap()),
                expected_work_size(&normal, id >= 8)
            );
        }
        // The manager's old and extended opens check invalid fields in different orders.
        for (id, expected) in [(0, INVALID_SAMPLE_RATE), (4, INVALID_CHANNEL_COUNT)] {
            let work = thread
                .call(SvcCall::CreateTransferMemory {
                    address: heap,
                    size: 0x1000,
                    permission: 0,
                })?
                .outputs[0] as u32;
            let data = vec![0; if id == 0 { 12 } else { 20 }];
            let reply = request(thread, manager, id, &data, &[work], &[], &[], &[])?;
            assert_eq!(result(&reply), expected);
            assert_eq!(Message::decode(&reply).unwrap().move_handles().count(), 0);
            assert_eq!(
                thread
                    .call(SvcCall::CloseHandle {
                        handle: work as i32
                    })?
                    .result,
                0
            );
            assert_eq!(memory.query_memory(heap).unwrap().attribute, 0);
        }
        let recorded_cases: Vec<Value> = fixture()
            .filter(|record| {
                record["kind"] == "decode"
                    && record["rate"] == 48000
                    && record["channels"] == 2
                    && record["codec_mode"] == "celt"
            })
            .take(2)
            .collect();
        assert_eq!(recorded_cases.len(), 2);
        for open in [0, 4] {
            let work = thread
                .call(SvcCall::CreateTransferMemory {
                    address: heap,
                    size: 0x1000,
                    permission: 0,
                })?
                .outputs[0] as u32;
            let mut data = parameters.clone();
            if open == 4 {
                data.extend([0; 8]);
            }
            // The decoder retains this handle but accepts zero declared work size.
            data.extend(0u32.to_le_bytes());
            let reply = request(thread, manager, open, &data, &[work], &[], &[], &[])?;
            assert_eq!(result(&reply), 0);
            let decoder_handle = Message::decode(&reply)
                .unwrap()
                .move_handles()
                .next()
                .unwrap();
            assert_eq!(
                thread
                    .call(SvcCall::CloseHandle {
                        handle: work as i32
                    })?
                    .result,
                0
            );
            assert_eq!(memory.query_memory(heap).unwrap().attribute, 1);
            let mut reference = Decoder::new(&normal).unwrap();
            for command in [0, 2, 4, 5, 6, 7, 8, 9] {
                let record = &recorded_cases[command as usize % 2];
                let packet = fixture_bytes(record, "input");
                memory.write(heap + 0x2000, &packet).unwrap();
                let output_size = 4103;
                memory
                    .write(heap + 0x4000, &vec![0x5a; output_size])
                    .unwrap();
                let reset = command >= 6;
                let mut expected = vec![i16::from_le_bytes([0x5a; 2]); output_size / 2];
                // Receive aliases map complete pages directly and zero partial edge pages.
                expected[2048..].fill(0);
                reference.decode(&packet, &mut expected, reset).unwrap();
                let reply = request(
                    thread,
                    decoder_handle,
                    command,
                    if reset { &[1] } else { &[] },
                    &[],
                    &[],
                    &[(heap + 0x2000, packet.len() as u64, u32::from(command >= 8))],
                    &[(heap + 0x4000, output_size as u64, u32::from(command >= 4))],
                )?;
                assert_eq!(result(&reply), record["result"].as_u64().unwrap() as u32);
                let raw = raw(&reply);
                assert_eq!(
                    &raw[16..20],
                    &(record["consumed"].as_i64().unwrap() as i32).to_le_bytes()
                );
                assert_eq!(
                    &raw[20..24],
                    &(record["samples"].as_i64().unwrap() as i32).to_le_bytes()
                );
                if command >= 4 {
                    assert_eq!(&raw[24..32], &[0; 8]);
                }
                let mut actual = vec![0; output_size];
                memory.read(heap + 0x4000, &mut actual).unwrap();
                let mut expected_bytes: Vec<u8> = expected
                    .iter()
                    .flat_map(|sample| sample.to_le_bytes())
                    .collect();
                expected_bytes.push(0);
                assert!(
                    actual == expected_bytes,
                    "open {open}, decode {command}, first different byte {:?}",
                    actual.iter().zip(&expected_bytes).position(|(a, b)| a != b)
                );
                assert_eq!(&actual[3840..4096], &[0x5a; 256]);
                assert_eq!(&actual[4096..], &[0; 7]);
            }
            for command in [1, 3] {
                assert_eq!(
                    result(&request(
                        thread,
                        decoder_handle,
                        command,
                        &[],
                        &[],
                        &[],
                        &[],
                        &[]
                    )?),
                    0
                );
            }
            // A too-small output fails before reset and returns an error-only CMIF reply.
            let packet = fixture_bytes(&recorded_cases[0], "input");
            memory.write(heap + 0x2000, &packet).unwrap();
            memory.write(heap + 0x4000, &[0x5a; 7]).unwrap();
            let reply = request(
                thread,
                decoder_handle,
                8,
                &[1],
                &[],
                &[],
                &[(heap + 0x2000, packet.len() as u64, 1)],
                &[(heap + 0x4000, 7, 1)],
            )?;
            assert_eq!(result(&reply), INVALID_LENGTH);
            let mut actual = [0; 7];
            memory.read(heap + 0x4000, &mut actual).unwrap();
            assert_eq!(actual, [0; 7]);
            let mut continued = vec![0i16; 1920];
            reference.decode(&packet, &mut continued, false).unwrap();
            let mut fresh = vec![0i16; 1920];
            Decoder::new(&normal)
                .unwrap()
                .decode(&packet, &mut fresh, false)
                .unwrap();
            assert_ne!(
                continued, fresh,
                "packet history must make this reset observable"
            );
            let reply = request(
                thread,
                decoder_handle,
                0,
                &[],
                &[],
                &[],
                &[(heap + 0x2000, packet.len() as u64, 0)],
                &[(heap + 0x4000, 3840, 0)],
            )?;
            assert_eq!(result(&reply), 0);
            let mut actual = vec![0; 3840];
            memory.read(heap + 0x4000, &mut actual).unwrap();
            assert_eq!(
                actual,
                continued
                    .iter()
                    .flat_map(|sample| sample.to_le_bytes())
                    .collect::<Vec<_>>()
            );
            let clone = clone_session(thread, decoder_handle)?;
            close(thread, decoder_handle)?;
            // Closing any session disposes the shared object and releases the work
            // buffer. The codec keeps its state, so the clone continues decoding.
            assert_eq!(memory.query_memory(heap).unwrap().attribute, 0);
            assert_eq!(
                result(&request(thread, clone, 1, &[], &[], &[], &[], &[])?),
                0
            );
            let record = &recorded_cases[1];
            let packet = fixture_bytes(record, "input");
            memory.write(heap + 0x2000, &packet).unwrap();
            memory.write(heap + 0x4000, &[0x5a; 3840]).unwrap();
            let mut continued = vec![0i16; 1920];
            reference.decode(&packet, &mut continued, false).unwrap();
            let reply = request(
                thread,
                clone,
                0,
                &[],
                &[],
                &[],
                &[(heap + 0x2000, packet.len() as u64, 0)],
                &[(heap + 0x4000, 3840, 0)],
            )?;
            assert_eq!(result(&reply), record["result"].as_u64().unwrap() as u32);
            assert_eq!(
                &raw(&reply)[16..24],
                [
                    (record["consumed"].as_i64().unwrap() as i32).to_le_bytes(),
                    (record["samples"].as_i64().unwrap() as i32).to_le_bytes()
                ]
                .concat()
            );
            let mut actual = vec![0; 3840];
            memory.read(heap + 0x4000, &mut actual).unwrap();
            assert_eq!(
                actual,
                continued
                    .iter()
                    .flat_map(|sample| sample.to_le_bytes())
                    .collect::<Vec<_>>()
            );
            close(thread, clone)?;
        }
        let record = fixture()
            .find(|record| record["kind"] == "decode" && record["channels"] == 6)
            .unwrap();
        let mapping = fixture_bytes(&record, "mapping");
        let multi = DecoderParameters {
            sample_rate: 48000,
            channels: 6,
            large_frame: false,
            streams: Some(StreamLayout {
                streams: record["streams"].as_i64().unwrap() as i32,
                coupled: record["coupled"].as_i64().unwrap() as i32,
                mapping: mapping.clone().try_into().unwrap(),
            }),
        };
        for id in [3, 7, 9, 2, 6] {
            let mut parameter = Vec::new();
            parameter.extend(48000i32.to_le_bytes());
            parameter.extend(6i32.to_le_bytes());
            let layout = multi.streams.as_ref().unwrap();
            parameter.extend(layout.streams.to_le_bytes());
            parameter.extend(layout.coupled.to_le_bytes());
            if id >= 4 {
                parameter.extend([0; 8]);
            }
            parameter.extend(&mapping);
            memory.write(heap + 0x1000, &parameter).unwrap();
            let open = matches!(id, 2 | 6);
            let work = if open {
                thread
                    .call(SvcCall::CreateTransferMemory {
                        address: heap,
                        size: 0x1000,
                        permission: 0,
                    })?
                    .outputs[0] as u32
            } else {
                0
            };
            let copied_work = [work];
            let reply = request(
                thread,
                manager,
                id,
                if open { &[0; 4] } else { &[] },
                if open { &copied_work } else { &[] },
                &[(heap + 0x1000, parameter.len() as u16)],
                &[],
                &[],
            )?;
            assert_eq!(result(&reply), 0);
            if !open {
                assert_eq!(
                    i32::from_le_bytes(raw(&reply)[16..20].try_into().unwrap()),
                    expected_work_size(&multi, id >= 8)
                );
                continue;
            }
            let decoder_handle = Message::decode(&reply)
                .unwrap()
                .move_handles()
                .next()
                .unwrap();
            assert_eq!(
                thread
                    .call(SvcCall::CloseHandle {
                        handle: work as i32
                    })?
                    .result,
                0
            );
            assert_eq!(memory.query_memory(heap).unwrap().attribute, 1);
            // The multistream context stub declares no buffer, so an empty request succeeds.
            assert_eq!(
                result(&request(
                    thread,
                    decoder_handle,
                    3,
                    &[],
                    &[],
                    &[],
                    &[],
                    &[]
                )?),
                0
            );
            let packet = fixture_bytes(&record, "input");
            let output_size = fixture_bytes(&record, "output").len();
            let mut expected = vec![i16::from_le_bytes([0x5a; 2]); output_size / 2];
            expected[(output_size / 4096 * 4096) / 2..].fill(0);
            let outcome = Decoder::new(&multi)
                .unwrap()
                .decode(&packet, &mut expected, false)
                .unwrap();
            memory.write(heap + 0x2000, &packet).unwrap();
            memory
                .write(heap + 0x4000, &vec![0x5a; output_size])
                .unwrap();
            let reply = request(
                thread,
                decoder_handle,
                9,
                &[0],
                &[],
                &[],
                &[(heap + 0x2000, packet.len() as u64, 1)],
                &[(heap + 0x4000, output_size as u64, 1)],
            )?;
            assert_eq!(result(&reply), outcome.result);
            assert_eq!(&raw(&reply)[16..20], &outcome.consumed.to_le_bytes());
            assert_eq!(&raw(&reply)[20..24], &outcome.samples.to_le_bytes());
            let mut actual = vec![0; output_size];
            memory.read(heap + 0x4000, &mut actual).unwrap();
            let mut expected_bytes: Vec<u8> = expected
                .iter()
                .flat_map(|sample| sample.to_le_bytes())
                .collect();
            if !output_size.is_multiple_of(2) {
                expected_bytes.push(0);
            }
            assert_eq!(actual, expected_bytes);
            if id == 6 {
                // A context sent as a buffer fails the descriptor-count
                // check, and the server closes the session.
                let context = thread.ipc_context().clone();
                let mut wire = vec![0; 0x100];
                wire[..4].copy_from_slice(&(4u32 | 1 << 20).to_le_bytes());
                wire[4..8].copy_from_slice(&8u32.to_le_bytes());
                let address = heap + 0x1000;
                wire[8..12].copy_from_slice(&0x10u32.to_le_bytes());
                wire[12..16].copy_from_slice(&(address as u32).to_le_bytes());
                wire[16..20].copy_from_slice(
                    &((((address >> 32) as u32 & 15) << 28) | (((address >> 36) as u32 & 7) << 2))
                        .to_le_bytes(),
                );
                wire[32..36].copy_from_slice(b"SFCI");
                wire[40..44].copy_from_slice(&3u32.to_le_bytes());
                context
                    .process
                    .memory
                    .write(context.tls_address, &wire)
                    .unwrap();
                assert_eq!(
                    thread
                        .call(SvcCall::SendSyncRequest {
                            handle: decoder_handle as i32
                        })?
                        .result,
                    u64::from(KernelError::PortRemoteClosed.result_code())
                );
                assert_eq!(
                    thread
                        .call(SvcCall::CloseHandle {
                            handle: decoder_handle as i32
                        })?
                        .result,
                    0
                );
            } else {
                close(thread, decoder_handle)?;
            }
            assert_eq!(memory.query_memory(heap).unwrap().attribute, 0);
        }
        close(thread, manager)?;
        Ok(())
    });
    owner.shutdown().unwrap();
}
