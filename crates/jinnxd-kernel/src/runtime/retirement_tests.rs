use super::*;
use crate::{CountedObject, HostedThread, svc::SvcCall};

#[test]
fn endpoint_release_completes_on_svc_caller_before_return() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let owner = crate::test_support::process(
        super::super::tests::prepared_instructions(7, 0x1000, 44, 2, &[], &[0xd503201f]),
        super::super::tests::config(),
    )
    .unwrap();
    owner.start_hosted().unwrap();
    let process = owner.backing();
    let mut host = HostedThread::attach(process.clone(), owner.main_thread_id()).unwrap();
    let (peer, client) = crate::ipc::session_pair(process.scheduler.wake(), None);
    let handle = process
        .handles
        .lock()
        .unwrap()
        .insert(client.clone())
        .unwrap();
    (crate::KernelReference::initial(client.clone()))
        .release(&crate::RetirementContext::native())
        .unwrap();
    assert!(!peer.readiness().is_signaled());
    std::thread::spawn(move || {
        let _caller = host.enter_callback();
        let reply = host
            .call(SvcCall::CloseHandle {
                handle: handle as i32,
            })
            .unwrap();
        assert_eq!(reply.result, 0);
        assert_eq!(client.references().count(), 0);
        assert!(peer.readiness().is_signaled());
        let reply = host
            .call(SvcCall::CloseHandle {
                handle: handle as i32,
            })
            .unwrap();
        assert_eq!(
            reply.result,
            u64::from(KernelError::InvalidHandle.result_code())
        );
        host.finish().unwrap();
        (crate::KernelReference::initial(peer))
            .release(&crate::RetirementContext::native())
            .unwrap();
    })
    .join()
    .unwrap();
    owner.shutdown().unwrap();
}
