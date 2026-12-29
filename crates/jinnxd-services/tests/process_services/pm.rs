use super::*;
#[test]
fn pm_queries_use_kernel_records_and_receiving_process() {
    let mut f = Fixture::new();
    let mut info = f.session("pm:info");
    let pid = f.pid;
    let reply = f.call(&mut info, 0, &[pid], &[]);
    assert_eq!(reply.result, 0);
    assert_eq!(reply.data, 0x0100000000009876u64.to_le_bytes());
    assert_eq!(f.call(&mut info, 0, &[9999], &[]).result, 527);
    let mut dmnt = f.session("pm:dmnt");
    assert_eq!(f.call(&mut dmnt, 4, &[], &[]).data, pid.to_le_bytes());
    let reply = f.call(&mut dmnt, 65000, &[pid], &[]);
    assert_eq!(reply.result, 0);
    assert_eq!(reply.copy_handles.len(), 1);
    assert_eq!(
        f.host
            .0
            .process_from_handle(reply.copy_handles[0])
            .unwrap()
            .id,
        pid
    );
    f.host.0.close_handle(reply.copy_handles[0]).unwrap();
    let mut shell = f.session("pm:shell");
    assert_eq!(f.call(&mut shell, 6, &[], &[]).data, pid.to_le_bytes());
}
#[test]
fn loader_and_boot_mode_keep_unsupported_commands() {
    let mut f = Fixture::new();
    for name in ["pm:bm", "ldr:dmnt", "ldr:pm", "ldr:shel"] {
        let mut session = f.session(name);
        assert!(matches!(
            f.dispatch(&mut session, 0, &[], &[]),
            DispatchOutcome::Unsupported { command_id: 0, .. }
        ));
    }
}
#[test]
fn pm_rejects_missing_application_and_missing_process() {
    let mut f = Fixture::new();
    let registry = crate::registry::create(0x1000000).unwrap();
    let services = ProcessServices::new(registry.kernel.clone(), GuestTarget::Nx1);
    let mut dmnt = ServiceSession::new(
        services.service("pm:dmnt").unwrap(),
        ServiceProfile::Hle,
        BufferRange {
            address: 0,
            size: 0,
        },
        DomainPool::new(16, 4),
    );
    assert_eq!(f.call(&mut dmnt, 4, &[], &[]).result, 527);
    assert!(matches!(
        f.dispatch(&mut dmnt, 65000, &[0x123456], &[]),
        DispatchOutcome::Fault(ServiceFault::Native(_))
    ));
}
