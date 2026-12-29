use super::guest::*;
use crate::{HostWait, ReadableEvent, event_pair, wait_in_host_function};
use jinnxd_cpu::guest::{HostCall, HostCallFailed, HostFunction};
use std::{
    sync::{Arc, Mutex, mpsc},
    time::Duration,
};

struct Waiting {
    event: ReadableEvent,
    entered: Mutex<mpsc::Sender<()>>,
}

/// Waits on the owner's event and returns 1 in `x0` when it was signaled.
fn wait(call: &mut HostCall<'_>) -> Result<(), HostCallFailed> {
    let waiting = call.owner::<Waiting>().unwrap();
    waiting.entered.lock().unwrap().send(()).unwrap();
    let end = wait_in_host_function(&waiting.event, -1).unwrap();
    call.state(|state| state.registers.x[0] = u64::from(end == HostWait::Signaled));
    Ok(())
}

/// A host function's kernel wait holds the thread through a debugger stop with the PC at the
/// called address, and completes only after the thread resumes.
#[test]
fn host_function_wait_survives_a_debugger_stop() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    // The first function registered takes the first address of the range.
    let address = crate::layout::HOST_FUNCTIONS.start;
    let mut code = Vec::new();
    mov(&mut code, 16, address);
    code.push(0xd63f_0200); // blr x16
    mov(&mut code, 1, OUTPUT);
    code.push(store(0, 1, 0));
    code.push(svc(7));
    let process =
        crate::test_support::process(prepare(false, &code, 7, 0x1001, true), config()).unwrap();
    let (event, writable) = event_pair(&process.scheduler_wake());
    let (entered, entry) = mpsc::channel();
    let functions = process.host_functions();
    assert!(functions.set_owner(Arc::new(Waiting {
        event,
        entered: Mutex::new(entered),
    })));
    let registered = functions.register(HostFunction {
        name: "wait",
        facility: None,
        call: wait,
        data: 0,
    });
    assert_eq!(registered, Ok(address));
    crate::test_support::enable_debugger(&process);
    process.start().unwrap();

    entry.recv_timeout(Duration::from_secs(5)).unwrap();
    process.debug_stop().unwrap();
    let thread = process.debug_threads()[0].id;
    assert_eq!(process.debug_thread_state(thread).unwrap().pc, address);
    writable.signal();
    std::thread::sleep(Duration::from_millis(50));
    assert_eq!(words(&process, OUTPUT, 1), [0]);
    process.debug_resume(None).unwrap();
    wait_native(&process);
    assert_eq!(words(&process, OUTPUT, 1), [1]);
}

struct Restarting {
    event: ReadableEvent,
    entered: Mutex<mpsc::Sender<()>>,
}

/// Waits on the owner's event; an interrupted wait restarts the call, and a completed one returns
/// 1 in `x0` when the event was signaled.
fn wait_or_restart(call: &mut HostCall<'_>) -> Result<(), HostCallFailed> {
    let waiting = call.owner::<Restarting>().unwrap();
    waiting.entered.lock().unwrap().send(()).unwrap();
    match wait_in_host_function(&waiting.event, -1).unwrap() {
        HostWait::Interrupted => call.restart(),
        end => call.state(|state| state.registers.x[0] = u64::from(end == HostWait::Signaled)),
    }
    Ok(())
}

/// A host function whose wait the kernel interrupts runs again from the called address with its
/// arguments, and the restarted call completes when the event is signaled.
#[test]
fn interrupted_host_function_wait_restarts_the_call() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let address = crate::layout::HOST_FUNCTIONS.start;
    let mut code = Vec::new();
    mov(&mut code, 16, address);
    code.push(0xd63f_0200); // blr x16
    mov(&mut code, 1, OUTPUT);
    code.push(store(0, 1, 0));
    code.push(svc(7));
    let process =
        crate::test_support::process(prepare(false, &code, 7, 0x1001, true), config()).unwrap();
    let (event, writable) = event_pair(&process.scheduler_wake());
    let (entered, entry) = mpsc::channel();
    let functions = process.host_functions();
    assert!(functions.set_owner(Arc::new(Restarting {
        event,
        entered: Mutex::new(entered),
    })));
    let registered = functions.register(HostFunction {
        name: "wait_or_restart",
        facility: None,
        call: wait_or_restart,
        data: 0,
    });
    assert_eq!(registered, Ok(address));
    crate::test_support::enable_debugger(&process);
    process.start().unwrap();

    entry.recv_timeout(Duration::from_secs(5)).unwrap();
    let thread = process.debug_threads()[0].id;
    process.scheduler_wake().cancel_synchronization(thread);
    entry.recv_timeout(Duration::from_secs(5)).unwrap();
    assert_eq!(words(&process, OUTPUT, 1), [0]);
    writable.signal();
    wait_native(&process);
    assert_eq!(words(&process, OUTPUT, 1), [1]);
}
