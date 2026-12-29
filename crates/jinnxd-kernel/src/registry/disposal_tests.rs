use super::*;

#[test]
fn failed_hosted_teardown_removes_lookup_and_keeps_backing() {
    use crate::service_host::HostedRunError;
    use jinnxd_ipc::ServiceFault;
    let registry = Arc::new(Mutex::new(
        crate::test_support::registry(0x1000000).unwrap(),
    ));
    let input = crate::ProcessMemoryInput::hosted_service(
        b"failed-disposal",
        crate::PreparationOptions::default(),
    )
    .unwrap();
    let process = registry.lock().unwrap().create_hosted(input).unwrap();
    process.start_hosted().unwrap();
    let pid = process.identity.id;
    let slot = process.running.lock().unwrap().slots[&process.main_thread_id()].clone();
    let host = crate::HostedThread::attach(process.clone(), process.main_thread_id()).unwrap();
    let identity = process.identity.clone();
    let weak_identity = Arc::downgrade(&identity);
    let weak_thread = Arc::downgrade(&slot);
    let weak_memory = Arc::downgrade(&identity.resources.memory.0);
    let kernel = registry.lock().unwrap().kernel.clone();
    let limit = kernel.resource_limit.clone();
    let pools = kernel.memory_pools.clone();
    spawn_hosted_callback(&registry, pid, "failed-disposal".into(), move || {
        let _callback = host.enter_callback();
        let _host = host;
        Err(HostedRunError::Service(ServiceFault::Host(91)))
    })
    .unwrap();
    join_hosted_callback(&registry, pid).unwrap();
    let result = registry
        .lock()
        .unwrap()
        .take_hosted_callback_result(pid)
        .unwrap();
    assert!(matches!(
        result,
        Ok(Err(HostedRunError::Service(ServiceFault::Host(91))))
    ));
    drop(result);

    let detached = registry.lock().unwrap().detach_all();
    assert!(registry.lock().unwrap().hosted_process(pid).is_none());
    assert!(kernel.process_ids().is_empty());
    assert!(
        matches!(detached.shutdown(), Err(ProcessError::HostedCallbackFailed { process_id }) if process_id == pid)
    );
    assert!(process.halt().is_none());
    assert_eq!(process.status(), ProcessStatus::Started);
    assert!(!slot.identity.exited().is_signaled());
    drop((identity, slot, process, detached));

    assert_eq!(kernel.stopped_teardowns.lock().unwrap().len(), 1);
    assert!(weak_identity.upgrade().is_some());
    assert!(weak_thread.upgrade().is_some());
    assert!(weak_memory.upgrade().is_some());
    let memory_charge = limit.values(Resource::Memory).current;
    let thread_charge = limit.values(Resource::Thread).current;
    let free_pages = pools.region_info(2).unwrap().free_pages;
    assert_eq!(memory_charge, 0x2000);
    assert_eq!(thread_charge, 1);
    drop((registry, kernel));

    assert!(weak_identity.upgrade().is_none());
    assert!(weak_thread.upgrade().is_none());
    assert!(weak_memory.upgrade().is_none());
    // Native disposal abandons the failed kernel tail and its charges.
    assert_eq!(limit.values(Resource::Memory).current, memory_charge);
    assert_eq!(limit.values(Resource::Thread).current, thread_charge);
    assert_eq!(pools.region_info(2).unwrap().free_pages, free_pages);
}
