#[path = "support/installed_dictionary.rs"]
mod installed_dictionary;
#[path = "../../jinnxd-kernel/tests/support/registry.rs"]
mod registry;
mod support;

use installed_dictionary::InstalledDictionary;
use jinnxd_ipc::{CmifAlignment, Message, sm::ServiceName};
use jinnxd_kernel::SvcCall;
use jinnxd_services::sdk::start_ngc;
use std::sync::Arc;
use support::{GuestRuntime, request};

const NGC: ServiceName = ServiceName(*b"ngc:u\0\0\0");

#[test]
fn ngc_sdk_sessions_share_dictionary_source_changes() {
    let runtime = GuestRuntime::new();
    let installed = Arc::new(InstalledDictionary::new(263));
    let owner = start_ngc(&runtime.processes, installed.content.clone()).unwrap();
    let receiving = owner.server();
    let (client, thread) = runtime.client();
    assert_ne!(receiving.process_id(), client.identity().id);
    runtime.execute(&client, thread, move |thread, sm| {
        let mut sessions = Vec::new();
        for _ in 0..4 {
            let handle = sm.get_service(thread, NGC)?;
            assert_eq!(version(thread, handle)?, 263);
            sessions.push(handle);
        }
        installed.replace(264);
        // An already-open dictionary retains its original file owner. Reload
        // through one session must publish the replacement to every session.
        assert_eq!(version(thread, sessions[1])?, 263);
        request(thread, sessions[0], 3, &[], false)?;
        assert_eq!(version(thread, sessions[1])?, 264);
        installed.remove();
        request(thread, sessions[0], 3, &[], false)?;
        assert_eq!(version(thread, sessions[1])?, 1);
        installed.replace(265);
        request(thread, sessions[0], 3, &[], false)?;
        assert_eq!(version(thread, sessions[1])?, 265);
        for handle in sessions {
            assert_eq!(
                thread
                    .call(SvcCall::CloseHandle {
                        handle: handle as i32
                    })?
                    .result,
                0
            );
        }
        Ok(())
    });
    owner.shutdown().unwrap();
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, |thread, sm| {
        // A fresh registration succeeds only after SDK disposal unregistered
        // the previous managed port through its own real SM client.
        let port = sm.register_service(thread, NGC, 4, false)?;
        sm.unregister_service(thread, NGC)?;
        assert_eq!(
            thread
                .call(SvcCall::CloseHandle {
                    handle: port as i32
                })?
                .result,
            0
        );
        Ok(())
    });
}
#[test]
fn duplicate_ngc_registration_preserves_original_port() {
    let runtime = GuestRuntime::new();
    let original_dictionary = InstalledDictionary::new(263);
    let duplicate_dictionary = InstalledDictionary::new(264);
    let original = start_ngc(&runtime.processes, original_dictionary.content.clone()).unwrap();
    let duplicate = start_ngc(&runtime.processes, duplicate_dictionary.content.clone()).unwrap();
    assert_ne!(
        original.server().process_id(),
        duplicate.server().process_id()
    );
    duplicate.shutdown().unwrap();
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, |thread, sm| {
        let handle = sm.get_service(thread, NGC)?;
        assert_eq!(version(thread, handle)?, 263);
        assert_eq!(
            thread
                .call(SvcCall::CloseHandle {
                    handle: handle as i32
                })?
                .result,
            0
        );
        Ok(())
    });
    original.shutdown().unwrap();
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, |thread, sm| {
        let port = sm.register_service(thread, NGC, 4, false)?;
        sm.unregister_service(thread, NGC)?;
        assert_eq!(
            thread
                .call(SvcCall::CloseHandle {
                    handle: port as i32
                })?
                .result,
            0
        );
        Ok(())
    });
}
fn version(
    thread: &mut jinnxd_kernel::HostedThread,
    handle: u32,
) -> Result<u32, jinnxd_kernel::service_host::HostedRunError> {
    let bytes = request(thread, handle, 0, &[], false)?;
    let message = Message::decode(&bytes).unwrap();
    let raw = message.cmif_data(CmifAlignment::MessageStart).unwrap();
    assert_eq!(u32::from_le_bytes(raw[8..12].try_into().unwrap()), 0);
    Ok(u32::from_le_bytes(raw[16..20].try_into().unwrap()))
}
