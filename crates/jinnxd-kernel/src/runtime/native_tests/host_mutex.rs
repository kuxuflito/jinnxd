use super::guest::*;
use crate::{
    HostWait, KernelError, ReadableEvent, ThreadId, ThreadStatus, event_pair,
    wait_in_host_function, with_user_mutex_in_host_function,
};
use jinnxd_cpu::guest::{HostCall, HostCallFailed, HostFunction};
use std::{
    sync::{Arc, Mutex, mpsc},
    time::{Duration, Instant},
};

const MUTEX: u64 = OUTPUT + 0x100;
/// Host function registrations occupy one aligned instruction address each.
const HOST_ENTRY_BYTES: u64 = 4;

struct Calls {
    release: ReadableEvent,
    owner_waiting: Mutex<mpsc::Sender<()>>,
}

fn hold_owner(call: &mut HostCall<'_>) -> Result<(), HostCallFailed> {
    let calls = call.owner::<Calls>().unwrap();
    calls.owner_waiting.lock().unwrap().send(()).unwrap();
    assert_eq!(
        wait_in_host_function(&calls.release, -1).unwrap(),
        HostWait::Signaled
    );
    Ok(())
}

fn contend(call: &mut HostCall<'_>) -> Result<(), HostCallFailed> {
    let tls = call.state(|state| state.registers.tpidrro_el0);
    let mut handle = [0; 4];
    call.memory().read(tls + 0x110, &mut handle).unwrap();
    let tag = u32::from_le_bytes(handle);
    let error =
        with_user_mutex_in_host_function(MUTEX, tag, || Err::<(), _>(KernelError::InvalidState))
            .unwrap();
    assert_eq!(error, Some(Err(KernelError::InvalidState)));
    let value = with_user_mutex_in_host_function(MUTEX, tag, || 1).unwrap();
    assert_eq!(value, Some(1));
    call.state(|state| state.registers.x[0] = value.unwrap());
    Ok(())
}

/// A guest ArbitrateUnlock hands its mutex to a paused host caller with priority inheritance;
/// a typed operation error releases ownership so the same guest thread can acquire it again.
#[test]
fn host_mutex_wait_shares_guest_handoff_and_releases_errors() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let owner_call = crate::layout::HOST_FUNCTIONS.start;
    let contender_call = owner_call + HOST_ENTRY_BYTES;
    let mut code = Vec::new();
    mov(&mut code, 20, OUTPUT);
    code.push(store(1, 20, 0x100));
    let child_address = code.len();
    mov(&mut code, 1, 0);
    mov(&mut code, 2, 0);
    mov(&mut code, 3, BSS + 0x1000);
    mov(&mut code, 4, 40);
    mov(&mut code, 5, 2);
    code.extend([
        svc(8),
        store(0, 20, 24),
        store(1, 20, 0x80),
        0xaa0103e0,
        svc(9),
        store(0, 20, 32),
    ]);
    mov(&mut code, 16, owner_call);
    code.push(0xd63f_0200);
    mov(&mut code, 0, MUTEX);
    code.push(svc(0x1b));
    mov(&mut code, 1, OUTPUT + 0x80);
    mov(&mut code, 2, 1);
    mov(&mut code, 3, u64::MAX);
    code.extend([svc(0x18), store(0, 20, 8), svc(7)]);
    let child_pc = BASE + 0x80 + code.len() as u64 * 4;
    let mut entry = Vec::new();
    mov(&mut entry, 1, child_pc);
    code[child_address..child_address + 4].copy_from_slice(&entry);
    mov(&mut code, 16, contender_call);
    code.push(0xd63f_0200);
    mov(&mut code, 20, OUTPUT);
    code.extend([store(0, 20, 16), svc(10)]);
    let mut configuration = config();
    configuration.thread_limit = 2;
    let process = crate::test_support::process(
        prepare_with_capabilities(false, &code, 7, 0x1001, true, true),
        configuration,
    )
    .unwrap();
    let (release, writable) = event_pair(&process.scheduler_wake());
    let (owner_waiting, entered) = mpsc::channel();
    let functions = process.host_functions();
    assert!(functions.set_owner(Arc::new(Calls {
        release,
        owner_waiting: Mutex::new(owner_waiting)
    })));
    assert_eq!(
        functions.register(HostFunction {
            name: "hold_owner",
            facility: None,
            call: hold_owner,
            data: 0
        }),
        Ok(owner_call)
    );
    assert_eq!(
        functions.register(HostFunction {
            name: "contend",
            facility: None,
            call: contend,
            data: 0
        }),
        Ok(contender_call)
    );
    crate::test_support::enable_debugger(&process);
    process.start().unwrap();
    entered.recv_timeout(Duration::from_secs(5)).unwrap();
    assert_eq!(words(&process, OUTPUT + 24, 2), [0, 0]);
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let waiting = process.debug_threads().iter().any(|thread| {
            let scheduler = process.scheduler.lock().unwrap();
            let thread = scheduler.thread(thread.id).unwrap();
            thread.status == ThreadStatus::Waiting && thread.mutex_owner == Some(ThreadId(0))
        });
        if waiting {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "mutex waiter did not enter arbitration"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(
        process
            .scheduler
            .lock()
            .unwrap()
            .thread(ThreadId(0))
            .unwrap()
            .dynamic_priority,
        40
    );
    process.debug_stop().unwrap();
    writable.signal();
    assert_eq!(words(&process, OUTPUT + 16, 1), [0]);
    process.debug_resume(None).unwrap();
    wait_native(&process);
    assert_eq!(words(&process, OUTPUT + 8, 2), [0, 1]);
    assert_eq!(words(&process, MUTEX, 1), [0]);
}
