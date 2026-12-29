#[path = "../../jinnxd-kernel/tests/support/registry.rs"]
mod registry;
mod support;

use jinnxd_ipc::{CmifAlignment, Message, sm::ServiceName};
use jinnxd_kernel::{SvcCall, service_host::HostedService};
use jinnxd_services::system::settings::{SettingsService, SettingsState};
use std::sync::{Arc, RwLock};
use support::{GuestRuntime, request};

#[test]
fn settings_factory_shares_configuration_through_sm() {
    let runtime = GuestRuntime::new();
    let state = Arc::new(RwLock::new(SettingsState {
        language_code: 0x53552d6e65,
        ..SettingsState::default()
    }));
    let factory_state = state.clone();
    runtime
        .services
        .register_factory(
            ServiceName(*b"set\0\0\0\0\0"),
            Arc::new(move |context| {
                let receiver = jinnxd_services::receiving_host(context.host)
                    .map_err(|_| jinnxd_ipc::sm::SmHostFault::MissingHost)?;
                assert_ne!(receiver.process_id(), 0);
                Ok(HostedService {
                    object: Arc::new(SettingsService {
                        state: factory_state.clone(),
                        system: false,
                    }),
                    server: None,
                })
            }),
        )
        .unwrap();
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, move |thread, sm| {
        let handle = sm.get_service(thread, ServiceName(*b"set\0\0\0\0\0"))?;
        for (send_pid, expected) in [(false, 0x53552d6e65i64), (true, 0x52462d7266)] {
            state.write().unwrap().language_code = expected;
            let bytes = request(thread, handle, 0, &[], send_pid)?;
            let message = Message::decode(&bytes).unwrap();
            let raw = message.cmif_data(CmifAlignment::MessageStart).unwrap();
            assert_eq!(u32::from_le_bytes(raw[8..12].try_into().unwrap()), 0);
            assert_eq!(
                i64::from_le_bytes(raw[16..24].try_into().unwrap()),
                expected
            );
        }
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
}

#[test]
fn guest_callback_panic_keeps_registry_and_drop_usable() {
    let runtime = GuestRuntime::new();
    let processes = runtime.processes.clone();
    let failure = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        let (client, thread) = runtime.client();
        runtime.execute(&client, thread, |_, _| panic!("fixture guest failure"));
    }));
    let payload = failure.expect_err("callback panic must reach the test caller");
    assert_eq!(
        payload.downcast_ref::<&str>(),
        Some(&"fixture guest failure")
    );
    assert!(!processes.is_poisoned());
}
