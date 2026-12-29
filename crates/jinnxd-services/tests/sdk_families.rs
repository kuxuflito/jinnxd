#[path = "../../jinnxd-kernel/tests/support/registry.rs"]
mod registry;
mod support;

use jinnxd_ipc::{CmifAlignment, Message, sm::ServiceName};
use jinnxd_kernel::{
    HostedThread, KernelError, SvcCall,
    service_host::{HostedRunError, SmClient},
};
use jinnxd_memory::GuestMemory;
use jinnxd_services::{
    application::{AccountStore, UserId, arp::ArpRegistry},
    sdk::{
        SdkServerOwner, start_arp, start_friends, start_hshl, start_ins, start_log_manager,
        start_ovln, start_prepo, start_psc, start_srepo, start_temperature, start_usb,
    },
};
use std::{
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};
use support::{GuestRuntime, request, send_request};

const ARP_R: ServiceName = ServiceName(*b"arp:r\0\0\0");
const ARP_W: ServiceName = ServiceName(*b"arp:w\0\0\0");
const FRIENDS: [ServiceName; 5] = [
    ServiceName(*b"friend:a"),
    ServiceName(*b"friend:u"),
    ServiceName(*b"friend:v"),
    ServiceName(*b"friend:m"),
    ServiceName(*b"friend:s"),
];

#[test]
fn arp_sdk_ports_share_registry_and_own_startup_event() {
    let runtime = GuestRuntime::new();
    let registry = Arc::new(ArpRegistry::new());
    let owner = start_arp(&runtime.processes, registry.clone()).unwrap();
    let server = owner.server();
    let (client, thread) = runtime.client();
    assert_ne!(server.process_id(), client.identity().id);
    runtime.execute(&client, thread, move |thread, sm| {
        let reader = sm.get_service(thread, ARP_R)?;
        let writer = sm.get_service(thread, ARP_W)?;
        assert_eq!(pointer_size(thread, reader)?, 0x1000);
        let registrar = handle(&request(thread, writer, 0, &[], false)?, false);
        let launch = [0x62; 16];
        assert_eq!(result(&request(thread, registrar, 1, &launch, false)?), 0);
        let response = request(thread, reader, 0, &0u64.to_le_bytes(), false)?;
        assert_eq!(&raw(&response)[16..32], &launch);
        assert_eq!(registry.launch_property(0).unwrap(), launch);
        let notifier = handle(&request(thread, reader, 4, &[], false)?, false);
        let event = handle(&request(thread, notifier, 0, &[], false)?, true);
        assert_eq!(
            wait(thread, event)?,
            u64::from(KernelError::TimedOut.result_code())
        );
        assert_eq!(
            result(&request(thread, writer, 1, &0u64.to_le_bytes(), false)?),
            0
        );
        assert_eq!(wait(thread, event)?, 0);
        // The copied client endpoint remains live after ARP releases the two
        // receiving-process handles that came from CreateEvent during startup.
        registry.shutdown();
        assert_eq!(wait(thread, event)?, 0);
        for handle in [event, notifier, registrar, reader, writer] {
            close(thread, handle)?;
        }
        Ok(())
    });
    owner.shutdown().unwrap();
    assert_unregistered(&runtime, &[ARP_R, ARP_W]);
}

#[test]
fn friends_sdk_ports_share_persistent_accounts() {
    let runtime = GuestRuntime::new();
    let root = std::env::temp_dir().join(format!("jinnxd-sdk-friends-{}", std::process::id()));
    let accounts = Arc::new(AccountStore::open(&root, None).unwrap());
    let owner = start_friends(
        &runtime.processes,
        accounts.clone(),
        jinnxd_content::GuestTarget::Nx1,
    )
    .unwrap();
    let server = owner.server();
    let (client, thread) = runtime.client();
    assert_ne!(server.process_id(), client.identity().id);
    runtime.execute(&client, thread, move |thread, sm| {
        for (index, name) in FRIENDS.into_iter().enumerate() {
            let creator = sm.get_service(thread, name)?;
            assert_eq!(pointer_size(thread, creator)?, 0xa00);
            let service = handle(&request(thread, creator, 0, &[], false)?, false);
            let event = handle(&request(thread, service, 0, &[], false)?, true);
            assert_eq!(wait(thread, event)?, 0);
            let enabled = index % 2 == 0;
            assert_eq!(
                result(&request(
                    thread,
                    service,
                    if enabled { 10600 } else { 10601 },
                    &UserId::DEFAULT.to_bytes(),
                    false
                )?),
                0
            );
            assert_eq!(
                accounts
                    .profile(UserId::DEFAULT)
                    .unwrap()
                    .lock()
                    .unwrap()
                    .online,
                enabled
            );
            for handle in [event, service, creator] {
                close(thread, handle)?;
            }
        }
        Ok(())
    });
    owner.shutdown().unwrap();
    assert_unregistered(&runtime, &FRIENDS);
    std::fs::remove_dir_all(root).unwrap();
}

/// A hosted process shares the guest memory, so a server that outlives its
/// owner keeps all of it.
#[test]
fn failed_friends_server_is_freed_with_its_ports_registered() {
    let mut runtime = GuestRuntime::new();
    let root = std::env::temp_dir().join(format!("jinnxd-sdk-failed-{}", std::process::id()));
    let accounts = Arc::new(AccountStore::open(&root, None).unwrap());
    let target = jinnxd_content::GuestTarget::Nx1;
    let owner = start_friends(&runtime.processes, accounts, target).unwrap();
    // A file in place of the account directory fails the save, which ends the
    // service thread before it closes its sessions and ports.
    std::fs::remove_dir_all(&root).unwrap();
    std::fs::write(&root, []).unwrap();
    let (client, mut thread) = runtime.client();
    jinnxd_kernel::spawn_hosted_callback(
        &runtime.processes,
        client.identity().id,
        "Friends client".into(),
        move || {
            let _caller = thread.enter_callback();
            let mut sm = SmClient::new();
            sm.initialize(&mut thread)?;
            let creator = sm.get_service(&mut thread, FRIENDS[0])?;
            let service = handle(&request(&mut thread, creator, 0, &[], false)?, false);
            // Nothing answers this request; the client ends with the runtime.
            let _ = send_request(
                &mut thread,
                service,
                10600,
                &UserId::DEFAULT.to_bytes(),
                false,
            );
            thread.finish()?;
            Ok(())
        },
    )
    .unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    while jinnxd_kernel::check_hosted_callbacks(&runtime.processes).is_ok() {
        assert!(
            Instant::now() < deadline,
            "the friends service did not fail"
        );
        std::thread::yield_now();
    }
    let server = owner.server().downgrade();
    runtime.expect_consumed_callback_failure(owner.server().process_id());
    drop(owner);
    assert!(server.upgrade().is_none());
    std::fs::remove_file(root).unwrap();
}

/// A Switch 2 application's GameChat session exists, and its event never
/// signals because no chat becomes active.
#[test]
fn switch2_chat_session_event_never_signals() {
    let runtime = GuestRuntime::new();
    let root = std::env::temp_dir().join(format!("jinnxd-sdk-chat-{}", std::process::id()));
    let accounts = Arc::new(AccountStore::open(&root, None).unwrap());
    let target = jinnxd_content::GuestTarget::Nx2;
    let owner = start_friends(&runtime.processes, accounts, target).unwrap();
    let chat = ServiceName(*b"chat:u\0\0");
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, move |thread, sm| {
        let service = sm.get_service(thread, chat)?;
        let session = handle(&request(thread, service, 0, &[], false)?, false);
        let event = handle(
            &request(thread, session, 1, &2u32.to_le_bytes(), false)?,
            true,
        );
        assert_eq!(
            wait(thread, event)?,
            u64::from(KernelError::TimedOut.result_code())
        );
        let camera = handle(
            &request(thread, service, 3, &1u64.to_le_bytes(), true)?,
            false,
        );
        for id in 0..=5 {
            assert_eq!(result(&request(thread, camera, id, &[], false)?), 0);
        }
        // Switch 2 GetRoomInfo (11) and GetRoomInfoForTest (12) write 240 zero bytes.
        for id in [11u32, 12] {
            let reply = request_with_pointer_out(thread, service, id, 240)?;
            assert_eq!(result(&reply.0), 0);
            assert!(reply.1.iter().all(|&b| b == 0));
        }
        for handle in [camera, event, session, service] {
            close(thread, handle)?;
        }
        Ok(())
    });
    owner.shutdown().unwrap();
    assert_unregistered(&runtime, &[chat]);
    std::fs::remove_dir_all(root).unwrap();
}

fn request_with_pointer_out(
    thread: &mut HostedThread,
    handle: u32,
    command: u32,
    out_size: u16,
) -> Result<(Vec<u8>, Vec<u8>), HostedRunError> {
    let context = thread.ipc_context().clone();
    let out_address = context.tls_address + 0x100;
    let dirty = vec![0xaa; usize::from(out_size)];
    context.process.memory.write(out_address, &dirty).unwrap();
    let raw_words = 8u32; // 32 bytes: 8 pad + 16 SFCI header + 8 tail pad
    let mut bytes = vec![0; 0x100];
    bytes[..4].copy_from_slice(&4u32.to_le_bytes());
    bytes[4..8].copy_from_slice(&(raw_words | (3u32 << 10)).to_le_bytes());
    bytes[16..20].copy_from_slice(b"SFCI");
    bytes[24..28].copy_from_slice(&command.to_le_bytes());
    let recv_offset = 8 + (raw_words as usize) * 4;
    bytes[recv_offset..recv_offset + 8]
        .copy_from_slice(&(out_address | (u64::from(out_size) << 48)).to_le_bytes());
    context
        .process
        .memory
        .write(context.tls_address, &bytes)
        .unwrap();
    let response = thread.call(SvcCall::SendSyncRequest {
        handle: handle as i32,
    })?;
    assert_eq!(response.result, 0);
    context
        .process
        .memory
        .read(context.tls_address, &mut bytes)
        .unwrap();
    let mut out = vec![0u8; usize::from(out_size)];
    context.process.memory.read(out_address, &mut out).unwrap();
    Ok((bytes, out))
}

/// A Switch 2 application's StreamPlay user session reports disconnected state
/// and hands out readable events that never signal.
#[test]
fn switch2_streamplay_user_session_lifecycle_and_events() {
    let runtime = GuestRuntime::new();
    let root = std::env::temp_dir().join(format!("jinnxd-sdk-stpl-{}", std::process::id()));
    let accounts = Arc::new(AccountStore::open(&root, None).unwrap());
    let target = jinnxd_content::GuestTarget::Nx2;
    let owner = start_friends(&runtime.processes, accounts, target).unwrap();
    let stpl = ServiceName(*b"stpl:u\0\0");
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, move |thread, sm| {
        let service = sm.get_service(thread, stpl)?;
        let session = handle(
            &request(thread, service, 0, &3u32.to_le_bytes(), false)?,
            false,
        );
        let mem_three = request(thread, session, 1, &[1, 0, 0, 0, 3, 0, 0, 0], false)?;
        assert_eq!(result(&mem_three), 0);
        assert_eq!(&raw(&mem_three)[16..20], &0x3000u32.to_le_bytes());
        let mem_zero = request(thread, session, 1, &[1, 0, 0, 0, 0, 0, 0, 0], false)?;
        assert_eq!(result(&mem_zero), 0);
        assert_eq!(&raw(&mem_zero)[16..20], &0x1000u32.to_le_bytes());
        assert_eq!(result(&request(thread, session, 2, &[0; 16], true)?), 0);
        let sys_reply = request(thread, session, 300, &[], false)?;
        assert_eq!(result(&sys_reply), 0);
        assert_eq!(&raw(&sys_reply)[16..32], &[0u8; 16]);
        let sys_event = handle(&sys_reply, true);
        let conn_event = handle(&request(thread, session, 7, &[], false)?, true);
        assert_eq!(
            wait(thread, sys_event)?,
            u64::from(KernelError::TimedOut.result_code())
        );
        assert_eq!(
            wait(thread, conn_event)?,
            u64::from(KernelError::TimedOut.result_code())
        );
        let state = request(thread, session, 8, &[], false)?;
        assert_eq!(result(&state), 0);
        assert_eq!(&raw(&state)[16..24], &0u64.to_le_bytes());
        assert_eq!(result(&request(thread, session, 510, &[0; 16], false)?), 0);
        assert_eq!(result(&request(thread, session, 3, &[], false)?), 0);
        for h in [conn_event, sys_event, session, service] {
            close(thread, h)?;
        }
        Ok(())
    });
    owner.shutdown().unwrap();
    assert_unregistered(&runtime, &[stpl]);
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn prepo_sdk_sessions_share_arp_report_metadata() {
    let runtime = GuestRuntime::new();
    let registry = Arc::new(ArpRegistry::new());
    let arp = start_arp(&runtime.processes, registry.clone()).unwrap();
    let reports = Arc::new(Mutex::new(Vec::new()));
    let sink = reports.clone();
    let owner = start_prepo(
        &runtime.processes,
        registry.clone(),
        Arc::new(move |report| sink.lock().unwrap().push(report)),
    )
    .unwrap();
    let names = [
        "prepo:a", "prepo:a2", "prepo:m", "prepo:u", "prepo:s", "prepo:d",
    ]
    .map(|name| ServiceName::decode(name.as_bytes()).unwrap());
    let (client, thread) = runtime.client();
    let pid = client.identity().id;
    assert_ne!(owner.server().process_id(), pid);
    let instance = registry.acquire().unwrap();
    registry.set_process(instance, pid, [0; 16]).unwrap();
    let mut launch = [0; 16];
    launch[8..12].copy_from_slice(&263u32.to_le_bytes());
    registry.set_launch(instance, launch).unwrap();
    runtime.execute(&client, thread, move |thread, sm| {
        for (index, name) in names.into_iter().enumerate() {
            let first = sm.get_service(thread, name)?;
            let second = sm.get_service(thread, name)?;
            assert_eq!(pointer_size(thread, first)?, 0x80);
            assert_eq!(result(&request(thread, first, 10200, &[], false)?), 0);
            assert_eq!(
                &raw(&request(thread, first, 10300, &[], false)?)[16..20],
                &1i32.to_le_bytes()
            );
            assert_eq!(
                &raw(&request(thread, second, 10300, &[], false)?)[16..20],
                &0i32.to_le_bytes()
            );
            let agreement = request(thread, first, 40100, &[], false)?;
            assert_eq!(
                result(&agreement),
                if matches!(index, 3 | 4) {
                    0
                } else {
                    (90 << 9) | 129
                }
            );
            assert_eq!(raw(&agreement)[16], u8::from(matches!(index, 3 | 4)));
            if index == 3 {
                assert_eq!(result(&prepo_report(thread, first)?), 0);
            }
            close(thread, first)?;
            close(thread, second)?;
        }
        Ok(())
    });
    let reports = reports.lock().unwrap();
    assert_eq!(reports.len(), 1);
    assert_eq!(reports[0].pid, Some(pid));
    assert_eq!(reports[0].version, 263);
    assert_eq!(
        reports[0].value,
        rmpv::Value::Map(vec![(rmpv::Value::from("x"), rmpv::Value::from(7))])
    );
    drop(reports);
    owner.shutdown().unwrap();
    assert_unregistered(&runtime, &names);
    // PREPO does not own ARP's startup event. Its shared registry remains usable
    // after the PREPO manager and SM client have shut down.
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, move |thread, sm| {
        let reader = sm.get_service(thread, ARP_R)?;
        let writer = sm.get_service(thread, ARP_W)?;
        let notifier = handle(&request(thread, reader, 4, &[], false)?, false);
        let event = handle(&request(thread, notifier, 0, &[], false)?, true);
        assert_eq!(
            wait(thread, event)?,
            u64::from(KernelError::TimedOut.result_code())
        );
        assert_eq!(
            result(&request(thread, writer, 1, &instance.to_le_bytes(), false)?),
            0
        );
        assert_eq!(wait(thread, event)?, 0);
        for handle in [event, notifier, reader, writer] {
            close(thread, handle)?;
        }
        Ok(())
    });
    arp.shutdown().unwrap();
}

/// `SendReportWithUser` (10500) takes its report from a copied transfer
/// memory, returns a finished context and releases the memory.
#[test]
fn prepo_send_report_completes_and_releases_its_memory() {
    let runtime = GuestRuntime::new();
    let registry = Arc::new(ArpRegistry::new());
    let reports = Arc::new(Mutex::new(Vec::new()));
    let sink = reports.clone();
    let owner = start_prepo(
        &runtime.processes,
        registry.clone(),
        Arc::new(move |report| sink.lock().unwrap().push(report)),
    )
    .unwrap();
    let (client, thread) = runtime.client();
    let pid = client.identity().id;
    let instance = registry.acquire().unwrap();
    registry.set_process(instance, pid, [0; 16]).unwrap();
    registry.set_launch(instance, [0; 16]).unwrap();
    runtime.execute(&client, thread, move |thread, sm| {
        let service = sm.get_service(thread, ServiceName(*b"prepo:u\0"))?;
        let heap = thread.call(SvcCall::SetHeapSize { size: 0x200000 })?;
        assert_eq!(heap.result, 0);
        let room = heap.outputs[0];
        let report = room + 0x1000;
        let context = thread.ipc_context().clone();
        context.process.memory.write(room, b"room\0").unwrap();
        context
            .process
            .memory
            .write(report, &[0x81, 0xa1, b'x', 7])
            .unwrap();
        let memory = thread
            .call(SvcCall::CreateTransferMemory {
                address: report,
                size: 0x1000,
                permission: 0,
            })?
            .outputs[0] as u32;
        let reply = prepo_send(thread, service, room, 5, memory, 4)?;
        let child = handle(&reply, false);
        close(thread, memory)?;
        assert_eq!(
            memory_attribute(thread, report)?,
            0,
            "the service closes its copy of the report memory"
        );
        let event = handle(&request(thread, child, 0, &[], false)?, true);
        assert_eq!(wait(thread, event)?, 0);
        assert_eq!(result(&request(thread, child, 2, &[], false)?), 0);
        for handle in [event, child, service] {
            close(thread, handle)?;
        }
        Ok(())
    });
    let reports = reports.lock().unwrap();
    assert_eq!(reports.len(), 1);
    assert_eq!(reports[0].pid, Some(pid));
    assert_eq!(
        reports[0].value,
        rmpv::Value::Map(vec![(rmpv::Value::from("x"), rmpv::Value::from(7))])
    );
    drop(reports);
    owner.shutdown().unwrap();
}

#[test]
fn temperature_sdk_root_and_child_expose_stub_queries() {
    let runtime = GuestRuntime::new();
    let owner = start_temperature(&runtime.processes).unwrap();
    let name = ServiceName(*b"ts\0\0\0\0\0\0");
    let (client, thread) = runtime.client();
    assert_ne!(owner.server().process_id(), client.identity().id);
    runtime.execute(&client, thread, move |thread, sm| {
        let root = sm.get_service(thread, name)?;
        assert_eq!(pointer_size(thread, root)?, 0);
        let range = request(thread, root, 0, &123u32.to_le_bytes(), false)?;
        assert_eq!(result(&range), 0);
        assert_eq!(
            &raw(&range)[16..24],
            &[0i32.to_le_bytes(), 100i32.to_le_bytes()].concat()
        );
        assert_eq!(
            &raw(&request(thread, root, 3, &123u32.to_le_bytes(), false)?)[16..20],
            &42000i32.to_le_bytes()
        );
        let child = handle(
            &request(thread, root, 4, &0xdeadbeefu32.to_le_bytes(), false)?,
            false,
        );
        assert_eq!(
            &raw(&request(thread, child, 4, &[], false)?)[16..20],
            &42i32.to_le_bytes()
        );
        assert_eq!(result(&request(thread, child, 2, &[1], false)?), 0);
        for handle in [child, root] {
            close(thread, handle)?;
        }
        Ok(())
    });
    owner.shutdown().unwrap();
    assert_unregistered(&runtime, &[name]);
}

fn prepo_report(thread: &mut HostedThread, handle: u32) -> Result<Vec<u8>, HostedRunError> {
    let heap = thread.call(SvcCall::SetHeapSize { size: 0x200000 })?;
    assert_eq!(heap.result, 0);
    let room = heap.outputs[0];
    let report = room + 0x1000;
    let context = thread.ipc_context().clone();
    context.process.memory.write(room, b"room").unwrap();
    context
        .process
        .memory
        .write(report, &[0x81, 0xa1, b'x', 7])
        .unwrap();
    let mut bytes = vec![0; 0x100];
    bytes[..4].copy_from_slice(&(4u32 | 1 << 16 | 1 << 20).to_le_bytes());
    bytes[4..8].copy_from_slice(&(8u32 | 1 << 31).to_le_bytes());
    bytes[8..12].copy_from_slice(&1u32.to_le_bytes());
    let pointer =
        (4u32 << 16) | (((room >> 32) as u32 & 15) << 12) | (((room >> 36) as u32 & 7) << 6);
    bytes[20..24].copy_from_slice(&pointer.to_le_bytes());
    bytes[24..28].copy_from_slice(&(room as u32).to_le_bytes());
    bytes[28..32].copy_from_slice(&4u32.to_le_bytes());
    bytes[32..36].copy_from_slice(&(report as u32).to_le_bytes());
    let high = (((report >> 32) as u32 & 15) << 28) | (((report >> 36) as u32 & 7) << 2);
    bytes[36..40].copy_from_slice(&high.to_le_bytes());
    bytes[48..52].copy_from_slice(b"SFCI");
    bytes[56..60].copy_from_slice(&10100u32.to_le_bytes());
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

/// Sends `SendReportWithUser` for the default user with the event name in a
/// pointer buffer and the report in transfer memory `memory`.
fn prepo_send(
    thread: &mut HostedThread,
    handle: u32,
    room: u64,
    room_size: u16,
    memory: u32,
    report_size: u32,
) -> Result<Vec<u8>, HostedRunError> {
    let context = thread.ipc_context().clone();
    let mut bytes = vec![0; 0x100];
    bytes[..4].copy_from_slice(&(4u32 | 1 << 16).to_le_bytes());
    // The raw data: the CMIF header, 0x28 bytes of input and 16 bytes of
    // alignment padding.
    bytes[4..8].copy_from_slice(&(18u32 | 1 << 31).to_le_bytes());
    // The special header: a PID and one copied handle.
    bytes[8..12].copy_from_slice(&3u32.to_le_bytes());
    bytes[20..24].copy_from_slice(&memory.to_le_bytes());
    let pointer = (u32::from(room_size) << 16)
        | (((room >> 32) as u32 & 15) << 12)
        | (((room >> 36) as u32 & 7) << 6);
    bytes[24..28].copy_from_slice(&pointer.to_le_bytes());
    bytes[28..32].copy_from_slice(&(room as u32).to_le_bytes());
    bytes[32..36].copy_from_slice(b"SFCI");
    bytes[40..44].copy_from_slice(&10500u32.to_le_bytes());
    bytes[52..56].copy_from_slice(&0x1000u32.to_le_bytes());
    bytes[56..60].copy_from_slice(&report_size.to_le_bytes());
    bytes[64..80].copy_from_slice(&UserId::DEFAULT.to_bytes());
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
/// The memory attribute of the page at `address`; 1 while a transfer memory
/// borrows it.
fn memory_attribute(thread: &mut HostedThread, address: u64) -> Result<u32, HostedRunError> {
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
fn handle(bytes: &[u8], copy: bool) -> u32 {
    assert_eq!(result(bytes), 0);
    let message = Message::decode(bytes).unwrap();
    if copy {
        message.copy_handles().next().unwrap()
    } else {
        message.move_handles().next().unwrap()
    }
}
fn close(thread: &mut HostedThread, handle: u32) -> Result<(), HostedRunError> {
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
fn wait(thread: &mut HostedThread, handle: u32) -> Result<u64, HostedRunError> {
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
            timeout: 0,
        })?
        .result)
}
fn pointer_size(thread: &mut HostedThread, handle: u32) -> Result<u16, HostedRunError> {
    let context = thread.ipc_context().clone();
    let mut bytes = [0; 0x100];
    bytes[..4].copy_from_slice(&5u32.to_le_bytes());
    bytes[4..8].copy_from_slice(&8u32.to_le_bytes());
    bytes[16..20].copy_from_slice(b"SFCI");
    bytes[24..28].copy_from_slice(&3u32.to_le_bytes());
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
    assert_eq!(result(&bytes), 0);
    Ok(u16::from_le_bytes(raw(&bytes)[16..18].try_into().unwrap()))
}
fn assert_unregistered(runtime: &GuestRuntime, names: &[ServiceName]) {
    let names = names.to_vec();
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, move |thread, sm| {
        for name in names {
            let port = sm.register_service(thread, name, 1, false)?;
            sm.unregister_service(thread, name)?;
            close(thread, port)?;
        }
        Ok(())
    });
}

fn log_packet(
    thread: &mut HostedThread,
    logger: u32,
    address: u64,
    flags: u8,
    text: &str,
    full_page: bool,
) -> Result<(), HostedRunError> {
    let mut packet = vec![0; 24];
    packet[16] = flags;
    packet[20..24].copy_from_slice(&((text.len() + 2) as u32).to_le_bytes());
    packet.extend([2, text.len() as u8]);
    packet.extend(text.as_bytes());
    if full_page {
        let start = packet.len();
        let skipped = 0x1000 - start - 3;
        packet.resize(0x1000, 0);
        packet[start] = 0;
        packet[start + 1] = (skipped as u8 & 0x7f) | 0x80;
        packet[start + 2] = (skipped >> 7) as u8;
        packet[20..24].copy_from_slice(&0xfe8u32.to_le_bytes());
    }
    let context = thread.ipc_context().clone();
    context.process.memory.write(address, &packet).unwrap();
    let mut wire = [0; 0x100];
    wire[..4].copy_from_slice(&(4u32 | 1 << 16 | 1 << 20).to_le_bytes());
    wire[4..8].copy_from_slice(&9u32.to_le_bytes());
    wire[16..20].copy_from_slice(&(packet.len() as u32).to_le_bytes());
    wire[20..24].copy_from_slice(&(address as u32).to_le_bytes());
    wire[24..28].copy_from_slice(
        &((((address >> 32) as u32 & 15) << 28) | (((address >> 36) as u32 & 7) << 2))
            .to_le_bytes(),
    );
    wire[32..36].copy_from_slice(b"SFCI");
    context
        .process
        .memory
        .write(context.tls_address, &wire)
        .unwrap();
    assert_eq!(
        thread
            .call(SvcCall::SendSyncRequest {
                handle: logger as i32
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
    let mut pid = [0; 8];
    context.process.memory.read(address, &mut pid).unwrap();
    // Send descriptors share complete pages, but their isolated edges are not copied back.
    assert_eq!(
        u64::from_le_bytes(pid),
        if full_page {
            context.process.process_id
        } else {
            0
        }
    );
    Ok(())
}
#[test]
fn log_manager_children_outlive_root_and_unregister_on_stop() {
    let runtime = GuestRuntime::new();
    let reports = Arc::new(Mutex::new(vec![]));
    let sink = reports.clone();
    let owner = start_log_manager(
        &runtime.processes,
        Arc::new(move |packet| sink.lock().unwrap().push(packet)),
    )
    .unwrap();
    let (client, thread) = runtime.client();
    assert_ne!(owner.server().process_id(), client.identity().id);
    runtime.execute(&client, thread, move |thread, sm| {
        let heap = thread.call(SvcCall::SetHeapSize { size: 0x200000 })?;
        assert_eq!(heap.result, 0);
        let address = heap.outputs[0];
        let root = sm.get_service(thread, ServiceName(*b"lm\0\0\0\0\0\0"))?;
        assert_eq!(pointer_size(thread, root)?, 0x400);
        let first = handle(&request(thread, root, 0, &[], true)?, false);
        let second = handle(&request(thread, root, 0, &[], true)?, false);
        close(thread, root)?;
        log_packet(thread, first, address, 1, "prefix", false)?;
        log_packet(thread, second, address, 3, "other", true)?;
        assert_eq!(
            result(&request(
                thread,
                second,
                1,
                &0x80000004u32.to_le_bytes(),
                false
            )?),
            0
        );
        log_packet(thread, first, address, 2, "suffix", true)?;
        for handle in [first, second] {
            close(thread, handle)?;
        }
        Ok(())
    });
    assert_eq!(
        reports
            .lock()
            .unwrap()
            .iter()
            .map(|p| p.message.clone())
            .collect::<Vec<_>>(),
        ["other", "prefixsuffix"]
    );
    owner.shutdown().unwrap();
    assert_unregistered(&runtime, &[ServiceName(*b"lm\0\0\0\0\0\0")]);
}
type SystemStart =
    fn(
        &Arc<Mutex<jinnxd_kernel::ProcessRegistry>>,
    ) -> Result<Arc<SdkServerOwner>, jinnxd_kernel::service_host::HostedShutdownError>;
#[test]
fn empty_system_sdk_groups_unregister_ports_on_stop() {
    for (start, names, pointer) in [
        (start_hshl as SystemStart, vec!["hshl:set", "hshl:sys"], 0),
        (start_ins as SystemStart, vec!["ins:r", "ins:s"], 0x200),
        (start_ovln as SystemStart, vec!["ovln:rcv", "ovln:snd"], 0),
        (start_psc as SystemStart, vec!["psc:c", "psc:m", "psc:l"], 0),
        (start_srepo as SystemStart, vec!["srepo:a", "srepo:u"], 0x80),
        (
            start_usb as SystemStart,
            vec![
                "usb:ds", "usb:hs", "usb:hs:a", "usb:obsv", "usb:pd", "usb:pd:c", "usb:pd:m",
                "usb:pm", "usb:qdb",
            ],
            0,
        ),
    ] {
        let runtime = GuestRuntime::new();
        let owner = start(&runtime.processes).unwrap();
        let names = names
            .into_iter()
            .map(|s| ServiceName::decode(s.as_bytes()).unwrap())
            .collect::<Vec<_>>();
        let connected = names.clone();
        let (client, thread) = runtime.client();
        assert_ne!(owner.server().process_id(), client.identity().id);
        runtime.execute(&client, thread, move |thread, sm| {
            for name in connected {
                let root = sm.get_service(thread, name)?;
                assert_eq!(pointer_size(thread, root)?, pointer);
                close(thread, root)?;
            }
            Ok(())
        });
        owner.shutdown().unwrap();
        assert_unregistered(&runtime, &names);
    }
}
