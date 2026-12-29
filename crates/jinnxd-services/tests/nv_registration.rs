#[path = "../../jinnxd-kernel/tests/support/registry.rs"]
mod registry;
mod support;
use jinnxd_gpu::GpuRuntime;
use jinnxd_ipc::{CmifAlignment, Message, sm::ServiceName};
use jinnxd_kernel::SvcCall;
use jinnxd_services::nv::NvDriver;
use support::{GuestRuntime, request};
#[test]
fn nv_factories_publish_guest_sm_sessions_and_empty_roots() {
    let runtime = GuestRuntime::new();
    let owner = jinnxd_kernel::service_host::start_hle(
        &runtime.processes,
        b"NvDrv",
        jinnxd_kernel::service_host::HostedOptions {
            storage: jinnxd_kernel::service_host::ServiceStorage::Hle { sm_server: false },
            domain_entries: 0,
            max_domains: 0,
            ignore_missing: false,
        },
        None,
    )
    .unwrap();
    let driver = NvDriver::new(GpuRuntime::new().0, &owner.server().unwrap());
    for (name, factory) in driver.factories() {
        runtime.services.register_factory(name, factory).unwrap();
    }
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, move |thread, sm| {
        for name in [
            "nvdrv", "nvdrv:a", "nvdrv:s", "nvdrv:t", "nvdrvdbg", "nvgem:c", "nvgem:cd",
        ] {
            let handle = sm.get_service(thread, ServiceName::decode(name.as_bytes()).unwrap())?;
            if name.starts_with("nvdrv") && name != "nvdrvdbg" {
                let bytes = request(thread, handle, 6, &[], false)?;
                let message = Message::decode(&bytes).unwrap();
                let raw = message.cmif_data(CmifAlignment::MessageStart).unwrap();
                assert_eq!(u32::from_le_bytes(raw[16..20].try_into().unwrap()), 3);
            }
            let context = thread.ipc_context().clone();
            let mut close = [0; 0x100];
            close[..4].copy_from_slice(&2u32.to_le_bytes());
            close[4..8].copy_from_slice(&8u32.to_le_bytes());
            jinnxd_memory::GuestMemory::write(&context.process.memory, context.tls_address, &close)
                .unwrap();
            assert_eq!(
                thread
                    .call(SvcCall::SendSyncRequest {
                        handle: handle as i32
                    })?
                    .result,
                jinnxd_kernel::KernelError::PortRemoteClosed.result_code() as u64
            );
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
    let server = owner.server().unwrap();
    runtime.await_session_retirement(&server);
    assert!(server.session_handles().is_empty());
}
