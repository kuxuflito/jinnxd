#[path = "../../jinnxd-kernel/tests/support/registry.rs"]
mod registry;
mod support;
use jinnxd_audio::{
    device::{DirectOutput, PcmPlaybackQueue},
    renderer::{DeviceChannels, RendererConfiguration},
};
use jinnxd_content::GuestTarget;
use jinnxd_ipc::{CmifAlignment, Message, sm::ServiceName};
use jinnxd_kernel::{HostedThread, SvcCall, service_host::HostedRunError};
use jinnxd_memory::GuestMemory;
use jinnxd_services::sdk::{AudioSettings, SdkServerOwner, start_audio};
use std::sync::{Arc, Mutex};
use support::GuestRuntime;

type Devices = Arc<Mutex<Vec<Arc<PcmPlaybackQueue>>>>;
fn startup(guest: &GuestRuntime) -> (Arc<SdkServerOwner>, Devices) {
    startup_for(guest, GuestTarget::Nx1)
}
fn startup_for(guest: &GuestRuntime, target: GuestTarget) -> (Arc<SdkServerOwner>, Devices) {
    let devices = Arc::new(Mutex::new(Vec::new()));
    let opened = devices.clone();
    let owner = start_audio(
        &guest.processes,
        AudioSettings {
            firmware_major: 20,
            target,
            renderer_control: Arc::default(),
            renderer_ticks: jinnxd_services::audio::renderer::monotonic_renderer_ticks(
                jinnxd_content::GuestTarget::Nx1,
            ),
            layout: DeviceChannels::Stereo,
            renderer_output: Arc::new(move |channels| {
                let (queue, _consumer) = PcmPlaybackQueue::new(channels, 512)?;
                opened.lock().unwrap().push(queue.clone());
                Ok(queue)
            }),
            direct_output: Arc::new(|channels| {
                let (queue, _consumer) = PcmPlaybackQueue::new(channels, 512)?;
                Ok(queue as Arc<dyn DirectOutput>)
            }),
        },
    )
    .unwrap();
    (owner, devices)
}
fn configuration() -> [u8; 52] {
    let mut bytes = [0; 52];
    for (offset, value) in [(0, 48_000u32), (4, 240), (8, 2), (16, 1), (20, 1)] {
        bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }
    bytes[48..].copy_from_slice(b"REV5");
    bytes
}
fn required(config: &[u8; 52]) -> u64 {
    RendererConfiguration::parse(config)
        .unwrap()
        .work_buffer_size()
}
fn arguments(config: &[u8; 52], address: u64, size: u64) -> [u8; 80] {
    let mut bytes = [0; 80];
    bytes[..52].copy_from_slice(config);
    bytes[56..64].copy_from_slice(&address.to_le_bytes());
    bytes[64..72].copy_from_slice(&size.to_le_bytes());
    bytes[72..80].copy_from_slice(&42u64.to_le_bytes());
    bytes
}
fn open(thread: &mut HostedThread, root: u32, config: &[u8; 52]) -> Result<u32, HostedRunError> {
    let args = arguments(config, 0, required(config));
    let reply = call(
        thread,
        root,
        Call {
            id: 3,
            data: &args,
            copies: &[jinnxd_kernel::SELF_PROCESS_HANDLE],
            pid: true,
            ..Call::default()
        },
    )?;
    assert_eq!(result(&reply), 0);
    Ok(moved(&reply))
}

#[test]
fn renderer_errors_restore_slots_and_children_retain_transfers() {
    let guest = GuestRuntime::new();
    let (owner, devices) = startup(&guest);
    let observed = devices.clone();
    let (client, thread) = guest.client();
    guest.execute(&client, thread, move |thread, sm| {
        let heap = thread
            .call(SvcCall::SetHeapSize { size: 0x200000 })?
            .outputs[0];
        let root = sm.get_service(thread, ServiceName(*b"audren:u"))?;
        let config = configuration();
        assert_eq!(
            data(&simple(thread, root, 1, &config)?, 8),
            required(&config).to_le_bytes()
        );
        let address = heap + 0x10000;
        let transfer = thread.call(SvcCall::CreateTransferMemory {
            address,
            size: required(&config),
            permission: 0,
        })?;
        assert_eq!(transfer.result, 0);
        let transfer = transfer.outputs[0] as u32;
        let mut invalid = config;
        invalid[48..].copy_from_slice(&0x4056_4552u32.to_le_bytes());
        let mut normal = [0; 72];
        normal[..52].copy_from_slice(&invalid);
        for (candidate, size, expected) in
            [(&invalid, 0, 1177), (&config, required(&config) - 1, 2201)]
        {
            normal[..52].copy_from_slice(candidate);
            normal[56..64].copy_from_slice(&size.to_le_bytes());
            let reply = call(
                thread,
                root,
                Call {
                    id: 0,
                    data: &normal,
                    copies: &[transfer, jinnxd_kernel::SELF_PROCESS_HANDLE],
                    pid: true,
                    ..Call::default()
                },
            )?;
            assert_eq!(result(&reply), expected);
            assert!(
                Message::decode(&reply)
                    .unwrap()
                    .move_handles()
                    .next()
                    .is_none()
            );
        }
        assert!(observed.lock().unwrap().is_empty());
        normal[..52].copy_from_slice(&config);
        normal[56..64].copy_from_slice(&required(&config).to_le_bytes());
        let reply = call(
            thread,
            root,
            Call {
                id: 0,
                data: &normal,
                copies: &[transfer, jinnxd_kernel::SELF_PROCESS_HANDLE],
                pid: true,
                ..Call::default()
            },
        )?;
        assert_eq!(result(&reply), 0);
        let child = moved(&reply);
        raw_close(thread, transfer)?;
        // The receiving copy keeps the transfer borrow after the sender closes.
        assert_eq!(attribute(thread, address)?, 1);
        close(thread, root)?;
        assert_eq!(
            data(&simple(thread, child, 0, &[])?, 4),
            48_000u32.to_le_bytes()
        );
        close(thread, child)?;
        assert_eq!(attribute(thread, address)?, 0);
        assert!(
            observed
                .lock()
                .unwrap()
                .iter()
                .all(|device| device.status().is_err())
        );
        Ok(())
    });
    owner.shutdown().unwrap();
}

#[test]
fn switch2_user_client_opens_renderers_with_either_marker() {
    let guest = GuestRuntime::new();
    let (owner, _devices) = startup_for(&guest, GuestTarget::Nx2);
    let (client, thread) = guest.client();
    guest.execute(&client, thread, move |thread, sm| {
        let user_client = sm.get_service(thread, ServiceName(*b"aud:u\0\0\0"))?;
        let reply = simple(thread, user_client, 2, &[])?;
        assert_eq!(result(&reply), 0);
        let manager = moved(&reply);
        let mut config = configuration();
        for (marker, expected) in [(b"REV5", 0), (b"REv5", 0), (b"REX5", 1177), (b"REv0", 1177)] {
            config[48..].copy_from_slice(marker);
            let reply = simple(thread, manager, 1, &config)?;
            assert_eq!(result(&reply), expected, "marker {marker:?}");
        }
        config[48..].copy_from_slice(b"REv5");
        let renderer = open(thread, manager, &config)?;
        close(thread, renderer)?;
        close(thread, manager)?;
        Ok(())
    });
    owner.shutdown().unwrap();
}

#[test]
fn renderer_manual_controls_preserve_stubs_and_scalar_casts() {
    let guest = GuestRuntime::new();
    let (owner, _) = startup(&guest);
    let (client, thread) = guest.client();
    guest.execute(&client, thread, |thread, sm| {
        let root = sm.get_service(thread, ServiceName(*b"audren:u"))?;
        let heap = thread
            .call(SvcCall::SetHeapSize { size: 0x200000 })?
            .outputs[0];
        let legacy = moved(&simple(thread, root, 2, &42u64.to_le_bytes())?);
        let mut factory = [0; 16];
        factory[..4].copy_from_slice(b"REV5");
        factory[8..].copy_from_slice(&42u64.to_le_bytes());
        let current = moved(&simple(thread, root, 4, &factory)?);
        for (device, count) in [(legacy, 4u32), (current, 5)] {
            let reply = call(
                thread,
                device,
                Call {
                    id: 0,
                    outputs: &[(heap, 5 * 256)],
                    ..Call::default()
                },
            )?;
            assert_eq!(data(&reply, 4), count.to_le_bytes());
            assert_eq!(
                data(&simple(thread, device, 5, &[])?, 4),
                2u32.to_le_bytes()
            );
            close(thread, device)?;
        }
        let mut config = configuration();
        config[34] = 1;
        config[35] = 1;
        let child = open(thread, root, &config)?;
        for (id, value) in [(0, 48_000u32), (1, 240), (2, 2), (3, 1), (9, 100)] {
            assert_eq!(
                data(&simple(thread, child, id, &[])?, 4),
                value.to_le_bytes()
            );
        }
        let event = simple(thread, child, 7, &[])?;
        assert_eq!(result(&event), 262809);
        assert!(
            Message::decode(&event)
                .unwrap()
                .copy_handles()
                .next()
                .is_none()
        );
        assert_eq!(result(&simple(thread, child, 11, &[])?), 263321);
        simple(thread, child, 8, &u32::MAX.to_le_bytes())?;
        assert_eq!(
            data(&simple(thread, child, 9, &[])?, 4),
            u32::MAX.to_le_bytes()
        );
        simple(thread, child, 12, &5f32.to_le_bytes())?;
        assert_eq!(
            data(&simple(thread, child, 13, &[])?, 4),
            4f32.to_le_bytes()
        );
        simple(thread, child, 12, &f32::NAN.to_le_bytes())?;
        assert!(
            f32::from_le_bytes(
                data(&simple(thread, child, 13, &[])?, 4)
                    .try_into()
                    .unwrap()
            )
            .is_nan()
        );
        close(thread, child)?;
        let event = thread.call(SvcCall::CreateEvent {})?;
        assert_eq!(event.result, 0);
        let writable = event.outputs[0] as u32;
        let readable = event.outputs[1] as u32;
        let config = configuration();
        let mut normal = [0; 72];
        normal[..52].copy_from_slice(&config);
        normal[56..64].copy_from_slice(&required(&config).to_le_bytes());
        // A work handle of another object type opens: the work buffer address is unused.
        let reply = call(
            thread,
            root,
            Call {
                id: 0,
                data: &normal,
                copies: &[readable, jinnxd_kernel::SELF_PROCESS_HANDLE],
                pid: true,
                ..Call::default()
            },
        )?;
        assert_eq!(result(&reply), 0);
        close(thread, moved(&reply))?;
        assert_eq!(wait(thread, readable, 0)?, timed_out());
        raw_close(thread, writable)?;
        raw_close(thread, readable)?;
        close(thread, root)?;
        Ok(())
    });
    owner.shutdown().unwrap();
}

#[test]
fn renderer_two_slots_reuse_eager_events_in_actual_close_order() {
    let guest = GuestRuntime::new();
    let (owner, devices) = startup(&guest);
    let (client, thread) = guest.client();
    guest.execute(&client, thread, move |thread, sm| {
        let root = sm.get_service(thread, ServiceName(*b"audren:u"))?;
        let config = configuration();
        let first = open(thread, root, &config)?;
        let second = open(thread, root, &config)?;
        let event0 = copied(&simple(thread, first, 7, &[])?);
        let event1 = copied(&simple(thread, second, 7, &[])?);
        assert_eq!(devices.lock().unwrap().len(), 2);
        assert_eq!(wait(thread, event0, 0)?, timed_out());
        simple(thread, first, 5, &[])?;
        assert_eq!(wait(thread, event0, 2_000_000_000)?, 0);
        simple(thread, first, 6, &[])?;
        close(thread, second)?;
        close(thread, first)?;
        assert!(
            devices
                .lock()
                .unwrap()
                .iter()
                .all(|device| device.status().is_err())
        );
        let next = open(thread, root, &config)?;
        assert_eq!(devices.lock().unwrap().len(), 4);
        assert_eq!(wait(thread, event0, 0)?, 0);
        assert_eq!(wait(thread, event1, 0)?, timed_out());
        assert_eq!(
            thread
                .call(SvcCall::ResetSignal {
                    handle: event0 as i32
                })?
                .result,
            0
        );
        simple(thread, next, 5, &[])?;
        assert_eq!(wait(thread, event0, 2_000_000_000)?, 0);
        simple(thread, next, 6, &[])?;
        close(thread, root)?;
        assert_eq!(
            data(&simple(thread, next, 0, &[])?, 4),
            48_000u32.to_le_bytes()
        );
        close(thread, next)?;
        raw_close(thread, event0)?;
        raw_close(thread, event1)?;
        Ok(())
    });
    owner.shutdown().unwrap();
}

#[test]
fn renderer_update_matches_recorded_partial_output() {
    let guest = GuestRuntime::new();
    let (owner, _) = startup(&guest);
    let (client, thread) = guest.client();
    guest.execute(&client, thread, |thread, sm| {
        let context = thread.ipc_context().clone();
        let heap = thread
            .call(SvcCall::SetHeapSize { size: 0x200000 })?
            .outputs[0];
        let root = sm.get_service(thread, ServiceName(*b"audren:u"))?;
        let child = open(thread, root, &configuration())?;
        let input_address = heap + 0x1000;
        let output_address = heap + 0x4000;
        let performance_address = heap + 0x6000;
        let mut cases = 0;
        let mut empty = Vec::new();
        for record in include_str!("../../../tests/fixtures/audio-renderer.jsonl")
            .lines()
            .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
            .filter(|record| record["kind"] == "update" && record["revision"] == 5)
        {
            let decode = |field: &str| {
                record[field]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap() as u8)
                    .collect::<Vec<_>>()
            };
            let input = decode("input");
            let expected = decode("output");
            context.process.memory.write(input_address, &input).unwrap();
            context
                .process
                .memory
                .write(output_address, &vec![0x5a; expected.len()])
                .unwrap();
            context
                .process
                .memory
                .write(performance_address, &[0xa5; 4096])
                .unwrap();
            let outputs = [
                (output_address, expected.len() as u64),
                (performance_address, 4096),
            ];
            let reply = call(
                thread,
                child,
                Call {
                    id: 4,
                    input: Some((input_address, input.len() as u64)),
                    outputs: &outputs,
                    ..Call::default()
                },
            )?;
            assert_eq!(
                result(&reply),
                record["result"].as_u64().unwrap() as u32,
                "{}",
                record["test"]
            );
            let mut actual = vec![0; expected.len()];
            context
                .process
                .memory
                .read(output_address, &mut actual)
                .unwrap();
            assert_eq!(actual, expected, "{}", record["test"]);
            let mut performance = [0; 4096];
            context
                .process
                .memory
                .read(performance_address, &mut performance)
                .unwrap();
            assert_eq!(performance, [0xa5; 4096]);
            if record["test"] == "empty" {
                empty = input.clone();
                let reply = call(
                    thread,
                    child,
                    Call {
                        id: 10,
                        input: Some((input_address, input.len() as u64)),
                        outputs: &outputs,
                        auto: true,
                        ..Call::default()
                    },
                )?;
                assert_eq!(result(&reply), 0);
                context
                    .process
                    .memory
                    .read(output_address, &mut actual)
                    .unwrap();
                assert_eq!(actual, expected);
            }
            cases += 1;
        }
        assert_eq!(cases, 8);
        let event = copied(&simple(thread, child, 7, &[])?);
        simple(thread, child, 5, &[])?;
        assert_eq!(wait(thread, event, 2_000_000_000)?, 0);
        simple(thread, child, 6, &[])?;
        let outputs = [(output_address, 4096), (performance_address, 4096)];
        let reply = call(
            thread,
            child,
            Call {
                id: 4,
                input: Some((input_address, 3376)),
                outputs: &outputs,
                ..Call::default()
            },
        )?;
        assert_eq!(result(&reply), 21145);
        assert_eq!(wait(thread, event, 0)?, 0);
        context.process.memory.write(input_address, &empty).unwrap();
        let reply = call(
            thread,
            child,
            Call {
                id: 4,
                input: Some((input_address, empty.len() as u64)),
                outputs: &outputs,
                ..Call::default()
            },
        )?;
        assert_eq!(result(&reply), 0);
        assert_eq!(wait(thread, event, 0)?, timed_out());
        raw_close(thread, event)?;
        close(thread, child)?;
        close(thread, root)?;
        Ok(())
    });
    owner.shutdown().unwrap();
}

#[test]
fn aliased_performance_pages_preserve_renderer_output() {
    let guest = GuestRuntime::new();
    let (owner, _) = startup(&guest);
    let (client, thread) = guest.client();
    guest.execute(&client, thread, |thread, sm| {
        let context = thread.ipc_context().clone();
        let heap = thread
            .call(SvcCall::SetHeapSize { size: 0x200000 })?
            .outputs[0];
        let root = sm.get_service(thread, ServiceName(*b"audren:u"))?;
        let renderer = open(thread, root, &configuration())?;
        let input = include_str!("../../../tests/fixtures/audio-renderer.jsonl")
            .lines()
            .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
            .find(|record| {
                record["kind"] == "update" && record["revision"] == 5 && record["test"] == "empty"
            })
            .unwrap();
        let input = decode(&input["input"]);
        let output = heap + 0x4000;
        let performance = heap + 0x8000;
        for (fragmented, name) in [
            (false, "direct-performance-alias"),
            (true, "fragmented-performance-alias"),
        ] {
            if fragmented {
                remap_page(&context.process.memory, output + 4096, heap + 0xd000);
            }
            remap_page(&context.process.memory, performance, output);
            remap_page(&context.process.memory, performance + 4096, output + 4096);
            context.process.memory.write(heap + 0x1000, &input).unwrap();
            context.process.memory.write(output, &[0xa5; 8192]).unwrap();
            let reply = call(
                thread,
                renderer,
                Call {
                    id: 4,
                    input: Some((heap + 0x1000, input.len() as u64)),
                    outputs: &[(output, 8192), (performance, 8192)],
                    ..Call::default()
                },
            )?;
            let reference = buffer_reference(name);
            assert_eq!(result(&reply), reference["result"].as_u64().unwrap() as u32);
            let mut actual = vec![0; 8192];
            context.process.memory.read(output, &mut actual).unwrap();
            let expected = decode(&reference["output"]);
            assert!(
                actual == expected,
                "{name}: first differing byte {:?}",
                actual.iter().zip(&expected).position(|(a, b)| a != b)
            );
            let mut aliased = vec![0; 8192];
            context
                .process
                .memory
                .read(performance, &mut aliased)
                .unwrap();
            assert_eq!(actual, aliased);
        }
        close(thread, renderer)?;
        close(thread, root)?;
        Ok(())
    });
    owner.shutdown().unwrap();
}
fn remap_page(memory: &jinnxd_kernel::RetainedProcessMemory, target: u64, source: u64) {
    let original = memory.resolve_pages(target, 4096).unwrap();
    let shared = memory.resolve_pages(source, 4096).unwrap();
    memory
        .unmap_pages(target, &original, jinnxd_kernel::PageState::Heap)
        .unwrap();
    memory
        .map_pages(
            target,
            &shared,
            jinnxd_kernel::PageState::Heap,
            jinnxd_kernel::Permission::ReadWrite,
        )
        .unwrap();
}
fn decode(value: &serde_json::Value) -> Vec<u8> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|byte| byte.as_u64().unwrap() as u8)
        .collect()
}
fn buffer_reference(name: &str) -> serde_json::Value {
    include_str!("../../../tests/fixtures/audio-renderer-buffers.jsonl")
        .lines()
        .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
        .find(|record| record["test"] == name)
        .unwrap()
}

#[derive(Default)]
struct Call<'a> {
    id: u32,
    data: &'a [u8],
    copies: &'a [u32],
    pid: bool,
    input: Option<(u64, u64)>,
    outputs: &'a [(u64, u64)],
    auto: bool,
}
fn simple(
    thread: &mut HostedThread,
    handle: u32,
    id: u32,
    data: &[u8],
) -> Result<Vec<u8>, HostedRunError> {
    support::request(thread, handle, id, data, false)
}
fn call(thread: &mut HostedThread, handle: u32, call: Call<'_>) -> Result<Vec<u8>, HostedRunError> {
    let context = thread.ipc_context().clone();
    let mut bytes = vec![0; 0x100];
    let pointer = call.auto && call.input.is_some();
    bytes[..4].copy_from_slice(
        &(4 | ((pointer as u32) << 16)
            | ((call.input.is_some() as u32) << 20)
            | ((call.outputs.len() as u32) << 24))
            .to_le_bytes(),
    );
    let handles = call.pid || !call.copies.is_empty();
    bytes[4..8].copy_from_slice(
        &(((32 + call.data.len() + if call.auto { call.outputs.len() * 2 } else { 0 }).div_ceil(4)
            as u32)
            | ((handles as u32) << 31))
            .to_le_bytes(),
    );
    let mut position = 8;
    if handles {
        bytes[position..position + 4].copy_from_slice(
            &((call.pid as u32) | ((call.copies.len() as u32) << 1)).to_le_bytes(),
        );
        position += 4;
        if call.pid {
            position += 8;
        }
        for handle in call.copies {
            bytes[position..position + 4].copy_from_slice(&handle.to_le_bytes());
            position += 4;
        }
    }
    if pointer {
        position += 8;
    }
    for (address, size) in call.input.into_iter().chain(call.outputs.iter().copied()) {
        for word in [
            size as u32,
            address as u32,
            (((address >> 32) as u32 & 15) << 28) | (((address >> 36) as u32 & 7) << 2),
        ] {
            bytes[position..position + 4].copy_from_slice(&word.to_le_bytes());
            position += 4;
        }
    }
    let cmif = position.next_multiple_of(16);
    bytes[cmif..cmif + 4].copy_from_slice(b"SFCI");
    bytes[cmif + 8..cmif + 12].copy_from_slice(&call.id.to_le_bytes());
    bytes[cmif + 16..cmif + 16 + call.data.len()].copy_from_slice(call.data);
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
    Ok(bytes)
}
fn result(bytes: &[u8]) -> u32 {
    u32::from_le_bytes(
        Message::decode(bytes)
            .unwrap()
            .cmif_data(CmifAlignment::MessageStart)
            .unwrap()[8..12]
            .try_into()
            .unwrap(),
    )
}
fn data(bytes: &[u8], size: usize) -> Vec<u8> {
    Message::decode(bytes)
        .unwrap()
        .cmif_data(CmifAlignment::MessageStart)
        .unwrap()[16..16 + size]
        .to_vec()
}
fn copied(bytes: &[u8]) -> u32 {
    Message::decode(bytes)
        .unwrap()
        .copy_handles()
        .next()
        .unwrap()
}
fn moved(bytes: &[u8]) -> u32 {
    Message::decode(bytes)
        .unwrap()
        .move_handles()
        .next()
        .unwrap()
}
fn raw_close(thread: &mut HostedThread, handle: u32) -> Result<(), HostedRunError> {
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
fn close(thread: &mut HostedThread, handle: u32) -> Result<(), HostedRunError> {
    let context = thread.ipc_context().clone();
    let mut bytes = [0; 0x100];
    bytes[..4].copy_from_slice(&2u32.to_le_bytes());
    context
        .process
        .memory
        .write(context.tls_address, &bytes)
        .unwrap();
    // CMIF Close waits for server disposal; raw CloseHandle alone does not.
    assert_eq!(
        thread
            .call(SvcCall::SendSyncRequest {
                handle: handle as i32
            })?
            .result,
        u64::from(jinnxd_kernel::KernelError::PortRemoteClosed.result_code())
    );
    raw_close(thread, handle)
}
fn timed_out() -> u64 {
    u64::from(jinnxd_kernel::KernelError::TimedOut.result_code())
}
fn wait(thread: &mut HostedThread, handle: u32, timeout: i64) -> Result<u64, HostedRunError> {
    let context = thread.ipc_context().clone();
    let scratch = context.tls_address + 0x180;
    context
        .process
        .memory
        .write(scratch, &handle.to_le_bytes())
        .unwrap();
    Ok(thread
        .call(SvcCall::WaitSynchronization {
            handles_ptr: scratch,
            handles_count: 1,
            timeout,
        })?
        .result)
}

fn attribute(thread: &mut HostedThread, address: u64) -> Result<u32, HostedRunError> {
    let context = thread.ipc_context().clone();
    let info = context.tls_address + 0x200;
    assert_eq!(
        thread
            .call(SvcCall::QueryMemory {
                info_ptr: info,
                address
            })?
            .result,
        0
    );
    let mut value = [0; 4];
    context.process.memory.read(info + 20, &mut value).unwrap();
    Ok(u32::from_le_bytes(value))
}
