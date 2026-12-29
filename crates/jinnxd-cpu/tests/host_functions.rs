use jinnxd_cpu::{
    dispatch::lifecycle::{
        CpuEngine, CpuOptions, ExecutionContext, ExecutionExit, ProcessArchitecture,
    },
    guest::{
        GuestEvent, HostCall, HostCallFailed, HostFunction, HostFunctionFacility, HostFunctions,
        NativeCallbackResult, NativeEventHandler, NativeKernelCallbacks, SemanticFault,
        SystemRegisters,
    },
    x86_64::compiler::OptimizingProvider,
};
use jinnxd_memory::{GuestAddressSpace, GuestBacking, PAGE_SIZE};
use std::{
    cell::UnsafeCell,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

const FAILURE_CODE: i32 = 28;
const HOST_FUNCTIONS: std::ops::Range<u64> = 0x100000..0x200000;

/// Stops the thread at its closing `svc`.
struct StopAtSupervisorCall;
impl NativeEventHandler for StopAtSupervisorCall {
    fn handle_guest_event(&self, event: GuestEvent) -> NativeCallbackResult {
        assert!(
            matches!(event, GuestEvent::SupervisorCall { .. }),
            "{event:?}"
        );
        NativeCallbackResult::Stop
    }
    fn synchronize(&self) -> NativeCallbackResult {
        NativeCallbackResult::Continue
    }
}

/// Runs `program` from address 0 on a fresh engine with `functions` until it stops.
fn run(program: &[u32], functions: Arc<HostFunctions>) -> (ExecutionExit, ExecutionContext) {
    let backing = GuestBacking::new(PAGE_SIZE as usize).unwrap();
    for (index, word) in program.iter().enumerate() {
        backing
            .write(index as u64 * 4, &word.to_le_bytes())
            .unwrap();
    }
    let mut memory = GuestAddressSpace::new(backing, 32).unwrap();
    memory.map(0, 0, PAGE_SIZE).unwrap();
    let memory = Arc::new(memory);
    let engine = CpuEngine::new(
        memory.clone(),
        Arc::new(OptimizingProvider::default()),
        ProcessArchitecture::Aarch64,
        CpuOptions {
            workers: 0,
            ..Default::default()
        },
    );
    engine.bind_host_functions(functions);
    let context = UnsafeCell::new(ExecutionContext::with_control(
        Default::default(),
        Default::default(),
    ));
    let handler = StopAtSupervisorCall;
    let callbacks = NativeKernelCallbacks::new(&handler);
    // SAFETY: the test keeps the context cell, memory and callbacks alive and exclusive to this
    // thread through the synchronous invocation; the handler touches no architecture.
    let exit = unsafe {
        engine.run_until_interrupt_raw_with_memory_and_system_source(
            context.get(),
            &*memory,
            &SystemRegisters::default(),
            &callbacks,
        )
    };
    engine.shutdown();
    assert!(!callbacks.panicked());
    (exit, context.into_inner())
}

/// x0 = x0 * x1 + data.
fn multiply_add(call: &mut HostCall<'_>) -> Result<(), HostCallFailed> {
    let data = call.data();
    call.state(|state| {
        let x = &mut state.registers.x;
        x[0] = x[0] * x[1] + data;
    });
    Ok(())
}

fn fail(_: &mut HostCall<'_>) -> Result<(), HostCallFailed> {
    Err(HostCallFailed)
}

fn panic(_: &mut HostCall<'_>) -> Result<(), HostCallFailed> {
    panic!("host function panic under test")
}
fn fail_with_cause(call: &mut HostCall<'_>) -> Result<(), HostCallFailed> {
    Err(call.fail(Box::new(std::io::Error::from_raw_os_error(FAILURE_CODE))))
}
fn panic_after_cause(call: &mut HostCall<'_>) -> Result<(), HostCallFailed> {
    let _ = call.fail(Box::new(std::io::Error::from_raw_os_error(FAILURE_CODE)));
    panic!("host function panic after retaining a cause")
}

/// A one-function table.
fn table(
    name: &'static str,
    facility: Option<HostFunctionFacility>,
    call: fn(&mut HostCall<'_>) -> Result<(), HostCallFailed>,
) -> Arc<HostFunctions> {
    let functions = Arc::new(HostFunctions::new(HOST_FUNCTIONS));
    functions
        .register(HostFunction {
            name,
            facility,
            call,
            data: 100,
        })
        .unwrap();
    functions
}

// MOVZ X16,#0x10,LSL #16; MOVZ X0,#5; MOVZ X1,#7; MOVZ X19,#3; BLR X16; ADD X0,X0,X19; SVC #0.
const CALL_AND_RETURN: [u32; 7] = [
    0xd2a00210, 0xd28000a0, 0xd28000e1, 0xd2800073, 0xd63f0200, 0x8b130000, 0xd4000001,
];

#[test]
fn translated_blr_calls_a_host_function_and_continues_at_x30() {
    let (exit, context) = run(&CALL_AND_RETURN, table("multiply_add", None, multiply_add));
    assert!(matches!(exit, ExecutionExit::Stopped), "{exit:?}");
    // The result written to x0's home is reloaded, and x19 survives the call.
    assert_eq!(context.state.registers.x[0], 5 * 7 + 100 + 3);
    assert_eq!(context.state.registers.x[30], 0x14);
}

#[test]
fn translated_bl_with_an_immediate_calls_a_host_function() {
    // MOVZ X0,#5; MOVZ X1,#7; MOVZ X19,#3; BL 0x100000; ADD X0,X0,X19; SVC #0.
    let program = [
        0xd28000a0, 0xd28000e1, 0xd2800073, 0x9403fffd, 0x8b130000, 0xd4000001,
    ];
    let (exit, context) = run(&program, table("multiply_add", None, multiply_add));
    assert!(matches!(exit, ExecutionExit::Stopped), "{exit:?}");
    assert_eq!(context.state.registers.x[0], 5 * 7 + 100 + 3);
    assert_eq!(context.state.registers.x[30], 0x10);
}

#[test]
fn failed_or_panicking_host_function_faults_at_its_address() {
    for (name, call) in [
        ("fail", fail as fn(&mut HostCall<'_>) -> _),
        ("panic", panic),
        ("panic_after_cause", panic_after_cause),
    ] {
        for facility in [None, Some(HostFunctionFacility::HostDriver)] {
            let (exit, context) = run(&CALL_AND_RETURN, table(name, facility, call));
            assert!(
                matches!(
                    exit,
                    ExecutionExit::Fault(SemanticFault::HostFunction {
                        address: 0x100000, name: faulted, facility: faulted_facility, cause: None,
                    }) if faulted == name && faulted_facility == facility
                ),
                "{exit:?}"
            );
            assert_eq!(context.state.pc, 0x100000);
        }
    }
}

/// A typed host failure survives the translated call boundary, including its error source.
#[test]
fn host_function_failure_retains_its_typed_cause() {
    let (exit, context) = run(
        &CALL_AND_RETURN,
        table(
            "fail_with_cause",
            Some(HostFunctionFacility::HostDriver),
            fail_with_cause,
        ),
    );
    let ExecutionExit::Fault(fault @ SemanticFault::HostFunction { .. }) = exit else {
        panic!("{exit:?}");
    };
    let cause = std::error::Error::source(&fault).unwrap();
    assert_eq!(
        cause
            .downcast_ref::<std::io::Error>()
            .unwrap()
            .raw_os_error(),
        Some(FAILURE_CODE)
    );
    assert_eq!(context.state.pc, 0x100000);
}

/// A sum that rounds up to nearest and down toward zero.
const SMALL: f64 = f64::EPSILON * 0.75;

/// Adds in host code, which rounds to nearest whatever the guest's FPCR selects, and leaves the
/// same operands in d0 and d1 for the guest.
fn host_add(call: &mut HostCall<'_>) -> Result<(), HostCallFailed> {
    let sum = std::hint::black_box(1.0f64) + std::hint::black_box(SMALL);
    call.state(|state| {
        state.registers.x[0] = sum.to_bits();
        state.registers.v[0] = [1.0f64.to_bits(), 0];
        state.registers.v[1] = [SMALL.to_bits(), 0];
    });
    Ok(())
}

#[test]
fn host_function_runs_in_the_host_floating_point_mode() {
    // MOVZ X16,#0x10,LSL #16; MOVZ X2,#0xC0,LSL #16; MSR FPCR,X2 (toward zero); BLR X16;
    // FADD D2,D0,D1; FMOV X1,D2; SVC #0.
    let program = [
        0xd2a00210, 0xd2a01802, 0xd51b4402, 0xd63f0200, 0x1e612802, 0x9e660041, 0xd4000001,
    ];
    let (exit, context) = run(&program, table("host_add", None, host_add));
    assert!(matches!(exit, ExecutionExit::Stopped), "{exit:?}");
    assert_eq!(context.state.registers.x[0], (1.0 + f64::EPSILON).to_bits());
    assert_eq!(context.state.registers.x[1], 1.0f64.to_bits());
}

/// The caller's return address, kept between `start_callback` and `finish_callback`.
static CALLER_RETURN: AtomicU64 = AtomicU64::new(0);

/// Continues into the guest callback at 0x40 with x0 = 10, returning from it to the
/// continuation registered next to this function.
fn start_callback(call: &mut HostCall<'_>) -> Result<(), HostCallFailed> {
    let continuation = call.address() + 4;
    call.state(|state| {
        CALLER_RETURN.store(state.registers.x[30], Ordering::Relaxed);
        state.registers.x[0] = 10;
        state.registers.x[30] = continuation;
        state.pc = 0x40;
    });
    Ok(())
}

/// Doubles the callback's result and returns to the original caller.
fn finish_callback(call: &mut HostCall<'_>) -> Result<(), HostCallFailed> {
    call.state(|state| {
        state.registers.x[0] *= 2;
        state.pc = CALLER_RETURN.load(Ordering::Relaxed);
    });
    Ok(())
}

#[test]
fn host_function_continues_through_a_guest_callback() {
    let functions = Arc::new(HostFunctions::new(HOST_FUNCTIONS));
    for (name, call) in [
        (
            "start_callback",
            start_callback as fn(&mut HostCall<'_>) -> _,
        ),
        ("finish_callback", finish_callback),
    ] {
        functions
            .register(HostFunction {
                name,
                facility: None,
                call,
                data: 0,
            })
            .unwrap();
    }
    // The call sequence of CALL_AND_RETURN, then at 0x40 the callback: ADD X0,X0,#1; RET.
    let mut program = [0; 18];
    program[..7].copy_from_slice(&CALL_AND_RETURN);
    program[16] = 0x91000400;
    program[17] = 0xd65f03c0;
    let (exit, context) = run(&program, functions);
    assert!(matches!(exit, ExecutionExit::Stopped), "{exit:?}");
    assert_eq!(context.state.registers.x[0], (10 + 1) * 2 + 3);
}
