use super::{SvcCall, SvcReply, call::UnknownSvc, complete, decode};
use jinnxd_cpu::guest::{ExecutionMode, GuestState};

fn state(mode: ExecutionMode) -> GuestState {
    let mut state = GuestState {
        mode,
        pc: 0x1234,
        ..GuestState::default()
    };
    for (index, value) in state.registers.x.iter_mut().enumerate() {
        *value = 0xabcd_0000_0000_0000 | (index as u64 + 0x100);
    }
    state
}

#[test]
fn a32_outputs_reserve_positions_and_later_inputs_reuse_holes() {
    for mode in [ExecutionMode::Arm, ExecutionMode::Thumb] {
        let state = state(mode);
        assert_eq!(
            decode(8, &state).unwrap(),
            SvcCall::CreateThread {
                entrypoint: 0x101,
                args_ptr: 0x102,
                stack_top: 0x103,
                priority: 0x100,
                cpu_core: 0x104,
            }
        );
        assert_eq!(
            decode(0x29, &state).unwrap(),
            SvcCall::GetInfo {
                id: 0x101,
                handle: 0x102,
                sub_id: 0x103_0000_0100,
            }
        );
        assert_eq!(
            decode(0x5f, &state).unwrap(),
            SvcCall::FlushProcessDataCache {
                process_handle: 0x100,
                address: 0x103_0000_0102,
                size: 0x104_0000_0101,
            }
        );
        assert_eq!(
            decode(0x44, &state).unwrap(),
            SvcCall::ReplyAndReceiveWithUserBuffer {
                message_ptr: 0x101,
                message_size: 0x102,
                handles_ptr: 0x103,
                handles_count: 0x100,
                reply_target_handle: 0x104,
                timeout: 0x106_0000_0105,
            }
        );
    }
}

#[test]
fn a64_pointer_integer_enum_and_boolean_casts_match_the_svc_abi() {
    let mut state = state(ExecutionMode::A64);
    state.registers.x[0] = u64::MAX;
    state.registers.x[1] = 2;
    assert_eq!(
        decode(0x32, &state).unwrap(),
        SvcCall::SetThreadActivity {
            handle: -1,
            pause: false
        }
    );
    state.registers.x[1] = 3;
    assert_eq!(
        decode(0x32, &state).unwrap(),
        SvcCall::SetThreadActivity {
            handle: -1,
            pause: true
        }
    );
    state.registers.x[2] = 0x1ff;
    state.registers.x[3] = 0x108;
    assert_eq!(
        decode(3, &state).unwrap(),
        SvcCall::SetMemoryAttribute {
            address: u64::MAX,
            size: 3,
            attribute_mask: 0xff,
            attribute_value: 8,
        }
    );
    assert_eq!(
        decode(0x31, &state).unwrap(),
        SvcCall::GetResourceLimitCurrentValue {
            handle: 3,
            resource: 0xff
        }
    );
    assert_eq!(
        decode(0x27, &state).unwrap(),
        SvcCall::OutputDebugString {
            str_ptr: u64::MAX,
            size: 3
        }
    );
    assert_eq!(decode(0xff, &state), Err(UnknownSvc(0xff)));
    assert_eq!(decode(0x10001, &state), Err(UnknownSvc(0x10001)));
}

#[test]
fn a32_result_and_output_splitting_clear_only_volatile_range() {
    for mode in [ExecutionMode::Arm, ExecutionMode::Thumb] {
        let mut state = state(mode);
        let before = state.clone();
        let call = decode(0x24, &state).unwrap();
        complete(
            &mut state,
            call.signature(),
            SvcReply::success(&[0xfedc_ba98_7654_3210]),
        );
        assert_eq!(state.registers.x[..4], [0, 0x7654_3210, 0xfedc_ba98, 0]);
        assert_eq!(state.registers.x[4..], before.registers.x[4..]);
        assert_eq!(state.pc, before.pc);
        assert_eq!(state.mode, before.mode);
        let call = decode(0x0e, &state).unwrap();
        complete(
            &mut state,
            call.signature(),
            SvcReply::success(&[u64::MAX, 0x1234_5678_9abc_def0]),
        );
        assert_eq!(
            state.registers.x[..4],
            [0, u64::from(u32::MAX), 0x9abc_def0, 0x1234_5678]
        );
    }
}

#[test]
fn pointer_and_direct_tick_outputs_have_distinct_a32_widths() {
    let mut state = state(ExecutionMode::Arm);
    let call = decode(1, &state).unwrap();
    complete(
        &mut state,
        call.signature(),
        SvcReply::success(&[0x1234_5678_9abc_def0]),
    );
    assert_eq!(state.registers.x[..4], [0, 0x9abc_def0, 0, 0]);
    let call = decode(0x1e, &state).unwrap();
    complete(
        &mut state,
        call.signature(),
        SvcReply {
            result: 0xfedc_ba98_7654_3210,
            outputs: [0; 2],
        },
    );
    assert_eq!(state.registers.x[..4], [0x7654_3210, 0xfedc_ba98, 0, 0]);
}

#[test]
fn a64_signed_outputs_and_void_return_clear_volatile_registers() {
    let mut state = state(ExecutionMode::A64);
    let retained = state.registers.x[8..].to_vec();
    let call = decode(0x0e, &state).unwrap();
    complete(
        &mut state,
        call.signature(),
        SvcReply::success(&[u64::from(u32::MAX), 3]),
    );
    assert_eq!(state.registers.x[..8], [0, u64::MAX, 3, 0, 0, 0, 0, 0]);
    assert_eq!(state.registers.x[8..], retained);
    let call = decode(0x0b, &state).unwrap();
    complete(&mut state, call.signature(), SvcReply::default());
    assert_eq!(state.registers.x[..8], [0; 8]);
}

#[test]
fn kernel_errors_return_registers_and_faults_halt_the_process() {
    use super::{SvcFault, SvcOutcome, outcome::OperationError};
    use crate::{KernelError, PreparationError};
    let result: Result<SvcReply, OperationError> =
        Err(PreparationError::Kernel(KernelError::InvalidPermission).into());
    let SvcOutcome::Returned(reply) = SvcOutcome::from(result) else {
        panic!("kernel error must return");
    };
    let mut state = state(ExecutionMode::Thumb);
    let call = decode(2, &state).unwrap();
    complete(&mut state, call.signature(), reply);
    assert_eq!(
        state.registers.x[..4],
        [
            u64::from(KernelError::InvalidPermission.result_code()),
            0,
            0,
            0
        ]
    );
    let result: Result<SvcReply, OperationError> =
        Err(PreparationError::PermissionTransitionFault.into());
    assert!(matches!(
        SvcOutcome::from(result),
        SvcOutcome::Halt(SvcFault::Preparation(
            PreparationError::PermissionTransitionFault
        ))
    ));
    let result: Result<SvcReply, OperationError> =
        Err(PreparationError::MissingMemoryBlock { address: 0x8000 }.into());
    assert!(matches!(
        SvcOutcome::from(result),
        SvcOutcome::Halt(SvcFault::Preparation(
            PreparationError::MissingMemoryBlock { address: 0x8000 }
        ))
    ));
    let result: Result<SvcReply, OperationError> =
        Err(crate::ipc::IpcError::Fault(crate::ipc::IpcFault::ReferenceIncrementOverflow).into());
    assert!(matches!(
        SvcOutcome::from(result),
        SvcOutcome::Halt(SvcFault::Ipc(
            crate::ipc::IpcFault::ReferenceIncrementOverflow
        ))
    ));
}

fn mov(code: &mut Vec<u32>, register: u32, value: u64) {
    code.push(0xd2800000 | ((value as u32 & 0xffff) << 5) | register);
    for half in 1..4 {
        code.push(
            0xf2800000
                | (half << 21)
                | ((((value >> (half * 16)) as u32) & 0xffff) << 5)
                | register,
        );
    }
}

fn store(register: u32, offset: u32) -> u32 {
    0xf9000000 | ((offset / 8) << 10) | (20 << 5) | register
}

fn svc(id: u32) -> u32 {
    0xd4000001 | (id << 5)
}

fn loaded_process(code: &[u32], capabilities: &[u32]) -> crate::ProcessExecutionOwner {
    let memory = crate::runtime::tests::prepared_instructions(7, 0x2000, 44, 2, capabilities, code);
    start_memory(memory)
}

fn start_memory(memory: crate::ProcessMemoryInput) -> crate::ProcessExecutionOwner {
    let process = crate::test_support::process(
        memory,
        crate::ProcessConfig {
            process_id: 0x51,
            main_thread_id: 0,
            memory_limit: 0x400000,
            thread_limit: 1,
            tls_page_limit: 1,
            check_kernel_version: false,
            allow_code_memory_for_jit: false,
        },
    )
    .unwrap();
    process.set_execution_paused(true).unwrap();
    process.start().unwrap();
    process
}

fn resume_completed(process: &crate::Process) {
    process.set_execution_paused(false).unwrap();
    crate::runtime::tests::wait_native(process);
}
fn resume_waiting(process: &crate::Process) {
    process.set_execution_paused(false).unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while !process
        .scheduler
        .lock()
        .unwrap()
        .thread(process.main_thread_id())
        .is_ok_and(|thread| thread.status == crate::ThreadStatus::Waiting)
    {
        assert!(process.halt().is_none(), "{:?}", process.halt());
        assert!(
            std::time::Instant::now() < deadline,
            "native guest did not wait"
        );
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

#[test]
fn thread_handle_failure_retires_constructor_before_reply() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    use crate::{CountedObject, KernelError, Resource};
    let mut code = Vec::new();
    mov(&mut code, 20, 0x8502000);
    mov(&mut code, 1, 0x8500000);
    mov(&mut code, 2, 0);
    mov(&mut code, 3, 0);
    mov(&mut code, 4, 44);
    mov(&mut code, 5, 2);
    code.extend([svc(8), store(0, 0), store(1, 8)]);
    mov(&mut code, 9, 0xcafe);
    code.push(store(9, 16));
    mov(&mut code, 0, i64::MAX as u64);
    code.extend([svc(0x0b), svc(10)]);
    let caps = [7 | (63 << 4) | (3 << 24), 0x7fff | (1 << 26)];
    let memory = crate::runtime::tests::prepared_instructions(7, 0x2000, 44, 2, &caps, &code);
    let process = crate::test_support::process(
        memory,
        crate::ProcessConfig {
            process_id: 0x51,
            main_thread_id: 0,
            memory_limit: 0x400000,
            thread_limit: 2,
            tls_page_limit: 1,
            check_kernel_version: false,
            allow_code_memory_for_jit: false,
        },
    )
    .unwrap();
    process.set_execution_paused(true).unwrap();
    process.start().unwrap();
    assert_eq!(process.handles.lock().unwrap().len(), 1);
    let references = process.identity.references().count();
    resume_waiting(&process);
    assert_eq!(
        output(&process, 0),
        u64::from(KernelError::HandleTableFull.result_code())
    );
    assert_eq!(output(&process, 8), 0);
    assert_eq!(output(&process, 16), 0xcafe);
    assert_eq!(process.handles.lock().unwrap().len(), 1);
    assert_eq!(process.resources.thread_count(), 1);
    assert_eq!(process.identity.references().count(), references);
    let charge = process.resources.resource_limit.values(Resource::Thread);
    assert_eq!(charge.current, 1);
    // An initialized thread's Destroy releases current, but not admission.
    assert_eq!(charge.available_current, 2);
}

#[test]
fn applet_info_and_physical_mapping_use_declared_system_pages() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let mut code = Vec::new();
    mov(&mut code, 20, 0x8502000);
    for (offset, id) in [(0, 16), (16, 17), (32, 2)] {
        mov(&mut code, 1, id);
        mov(&mut code, 2, u64::from(crate::SELF_PROCESS_HANDLE));
        mov(&mut code, 3, 0);
        code.extend([svc(0x29), store(0, offset), store(1, offset + 8)]);
    }
    code.push(0xaa0103f5);
    for (offset, operation) in [(48, 0x2c), (56, 0x2d)] {
        code.push(0xaa1503e0);
        mov(&mut code, 1, 0x1000);
        code.extend([svc(operation), store(0, offset)]);
    }
    code.push(svc(10));
    let memory = crate::runtime::tests::prepared_applet_with_resources(
        7,
        0x2000,
        44,
        2,
        &[],
        &code,
        0x20000,
    );
    let process = start_memory(memory);
    assert_eq!(process.identity.personal_mm_heap_size, 0);
    let used = process.resources.memory.mm_used_pages() * 0x1000;
    assert_ne!(used, 0);
    resume_completed(&process);
    assert!(process.halt().is_none());
    assert_eq!((output(&process, 0), output(&process, 8)), (0, 0x20000));
    assert_eq!((output(&process, 16), output(&process, 24)), (0, used));
    assert_eq!(output(&process, 32), 0);
    assert_eq!(output(&process, 40), process.identity.layout.alias.start);
    assert_eq!((output(&process, 48), output(&process, 56)), (0, 0));
}

fn output(process: &crate::Process, offset: u64) -> u64 {
    use jinnxd_memory::GuestMemory;
    let mut bytes = [0; 8];
    process
        .memory()
        .unwrap()
        .read(0x8502000 + offset, &mut bytes)
        .unwrap();
    u64::from_le_bytes(bytes)
}

#[test]
fn reset_signal_checks_readable_event_before_self_process() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    use crate::{KernelError, SELF_PROCESS_HANDLE};
    let mut code = Vec::new();
    mov(&mut code, 20, 0x8502000);
    for (offset, handle) in [
        (0, u64::from(SELF_PROCESS_HANDLE)),
        (8, u64::from(SELF_PROCESS_HANDLE)),
        (16, 0u64),
    ] {
        mov(&mut code, 0, handle);
        code.extend([svc(0x17), store(0, offset)]);
    }
    code.push(svc(10));
    let process = loaded_process(&code, &[]);
    resume_completed(&process);
    assert!(process.halt().is_none());
    assert_eq!(output(&process, 0), 0);
    assert_eq!(
        output(&process, 8),
        u64::from(KernelError::InvalidState.result_code())
    );
    assert_eq!(
        output(&process, 16),
        u64::from(KernelError::InvalidHandle.result_code())
    );
}

#[test]
fn positive_sleep_overflow_pauses_without_registering_a_timer() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    use crate::{scheduler::ThreadStatus, thread::ThreadId};
    let mut code = Vec::new();
    mov(&mut code, 20, 0x8502000);
    mov(&mut code, 10, 0xfeed);
    code.push(store(10, 0));
    mov(&mut code, 0, i64::MAX as u64);
    code.extend([svc(0x0b), store(0, 0), svc(10)]);
    let process = loaded_process(&code, &[]);
    resume_waiting(&process);
    assert_eq!(output(&process, 0), 0xfeed);
    let scheduler = process.scheduler.lock().unwrap();
    assert_eq!(
        scheduler.thread(ThreadId(0)).unwrap().status,
        ThreadStatus::Waiting
    );
    assert_eq!(scheduler.next_deadline(), None);
}

#[test]
fn single_thread_self_termination_decrements_count_and_returns() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    use crate::{CountedObject, KernelError, ProcessStatus, Resource};
    let mut code = Vec::new();
    code.push(0xaa0103f3);
    mov(&mut code, 20, 0x8502000);
    mov(&mut code, 0, u64::from(crate::SELF_PROCESS_HANDLE));
    code.extend([svc(0x7b), store(0, 0)]);
    mov(&mut code, 9, 0x8502080);
    code.push(0xf9400120);
    code.extend([svc(0x7b), store(0, 8)]);
    mov(&mut code, 10, 0xfeed);
    code.extend([store(10, 16), 0xaa1303e0, svc(0x16), store(0, 24), svc(10)]);
    let process = loaded_process(&code, &[]);
    let slot = process
        .threads
        .lock()
        .unwrap()
        .get(&crate::ThreadId(0))
        .unwrap()
        .upgrade()
        .unwrap();
    let handle = process
        .handles
        .lock()
        .unwrap()
        .insert(process.identity.clone())
        .unwrap();
    use jinnxd_memory::GuestMemory;
    process
        .memory()
        .unwrap()
        .write(0x8502080, &u64::from(handle).to_le_bytes())
        .unwrap();
    resume_completed(&process);
    assert!(process.halt().is_none());
    assert_eq!(
        output(&process, 0),
        u64::from(KernelError::InvalidHandle.result_code())
    );
    assert_eq!((output(&process, 8), output(&process, 16)), (0, 0xfeed));
    assert_eq!(output(&process, 24), 0);
    assert_eq!(process.status(), ProcessStatus::Started);
    assert_eq!(process.resources.thread_count(), -1);
    assert_eq!(slot.references().count(), 0);
    assert_eq!(
        process
            .resources
            .resource_limit
            .values(Resource::Thread)
            .current,
        0
    );
    let mut full = crate::HandleTable::new(1).unwrap();
    full.insert(std::sync::Arc::new(7u64)).unwrap();
    assert_eq!(full.insert(slot.clone()), Err(KernelError::HandleTableFull));
    assert_eq!(slot.references().count(), 0);
    assert_eq!(process.resources.thread_count(), -1);
    for owner in full.drain() {
        owner.abandon();
    }
}

#[test]
fn self_termination_ends_when_retirement_crosses_zero() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    use crate::ProcessStatus;
    use std::sync::atomic::Ordering;
    let mut code = Vec::new();
    mov(&mut code, 20, 0x8502000);
    mov(&mut code, 9, 0x8502080);
    code.push(0xf9400120);
    code.extend([svc(0x7b), store(0, 0), svc(10)]);
    let process = loaded_process(&code, &[]);
    let handle = process
        .handles
        .lock()
        .unwrap()
        .insert(process.identity.clone())
        .unwrap();
    use jinnxd_memory::GuestMemory;
    process
        .memory()
        .unwrap()
        .write(0x8502080, &u64::from(handle).to_le_bytes())
        .unwrap();
    // One count for a thread that no longer runs: the first decrement leaves
    // 1, and the caller's own retirement during the loop takes it to 0 before
    // the loop's next decrement.
    process
        .resources
        .thread_count
        .fetch_add(1, Ordering::AcqRel);
    resume_completed(&process);
    assert!(process.halt().is_none());
    assert_eq!(process.status(), ProcessStatus::Exited);
}

#[test]
fn loaded_sync_pause_fault_keeps_borrow_and_withholds_request() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    use super::SvcFault;
    use crate::{ProcessHalt, SchedulerError, ipc::ServerSession};
    let mut code = Vec::new();
    mov(&mut code, 20, 0x8502000);
    mov(&mut code, 1, 0x200000);
    code.extend([svc(1), store(0, 0), store(1, 0x80), 0xaa0103f8]);
    mov(&mut code, 2, 0);
    code.extend([svc(0x40), store(0, 8), store(1, 0x88), 0xaa0203f6]);
    mov(&mut code, 0, u64::from(crate::SELF_THREAD_HANDLE));
    mov(&mut code, 1, 27);
    code.extend([svc(0x0d), store(0, 16), 0xd53bd069]);
    mov(&mut code, 10, 1);
    code.extend([0x7902012a, svc(0x10), store(0, 24)]);
    mov(&mut code, 0, u64::from(crate::SELF_THREAD_HANDLE));
    mov(&mut code, 1, 1);
    mov(&mut code, 2, 2);
    code.extend([svc(0x0f), store(0, 32)]);
    mov(&mut code, 10, 0);
    code.extend([0x7902012a, svc(0x36), store(0, 40)]);
    mov(&mut code, 10, 0xfeed);
    code.push(store(10, 48));
    code.push(0xaa1803e0);
    mov(&mut code, 1, 0x1000);
    code.extend([0xaa1603e2, svc(0x22), store(0, 48), svc(10)]);
    let process = loaded_process(&code, &[0x020073b7]);
    resume_completed(&process);
    let fault = process.halt();
    assert!(
        matches!(
            fault.as_deref(),
            Some(ProcessHalt::Svc(SvcFault::Scheduler(
                SchedulerError::QueueNode { core: 1, .. }
            )))
        ),
        "{fault:?}"
    );
    assert_eq!(
        (0..6)
            .map(|index| output(&process, index * 8))
            .collect::<Vec<_>>(),
        [0, 0, 0, 2, 0, 0]
    );
    assert_eq!(output(&process, 48), 0xfeed);
    let server = process
        .handles
        .lock()
        .unwrap()
        .get_typed::<ServerSession>(output(&process, 0x88) as u32)
        .unwrap();
    assert!(!server.readiness().is_signaled());
    assert_eq!(
        process
            .memory()
            .unwrap()
            .query_memory(output(&process, 0x80))
            .unwrap()
            .attribute
            & crate::permissions::attribute::BORROWED,
        1
    );
}

#[test]
fn ipc_client_termination_keeps_queued_and_active_requests() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    use crate::{ProcessConfig, ProcessStatus, ThreadId, attribute, ipc::ServerSession};
    for active in [false, true] {
        let mut code = Vec::new();
        mov(&mut code, 20, 0x8502000);
        mov(&mut code, 1, 0x200000);
        code.extend([svc(1), store(0, 0), store(1, 0x80), 0xaa0103f8]);
        mov(&mut code, 2, 0);
        code.extend([
            svc(0x40),
            store(0, 8),
            store(1, 0x88),
            0xaa0103f5,
            0xaa0203f6,
        ]);
        let child_address = code.len();
        if active {
            mov(&mut code, 1, 0);
            code.push(0xaa1503e2);
            mov(&mut code, 3, 0);
            mov(&mut code, 4, 44);
            mov(&mut code, 5, 2);
            code.extend([svc(8), store(0, 16), 0xaa0103e0, svc(9), store(0, 24)]);
        }
        mov(&mut code, 10, 1 << 20);
        code.push(0xf900030a);
        mov(&mut code, 10, 0x1000);
        // One send-buffer descriptor names the next heap page.
        code.extend([
            0xb9000b0a, 0x9140070b, 0xb9000f0b, 0xd360fd6c, 0xd364fd6d, 0xd3648d8c, 0xd37ef5ad,
            0xaa0d018c, 0xb900130c,
        ]);
        mov(&mut code, 10, 0xfeed);
        code.push(store(10, 32));
        code.push(0xaa1803e0);
        mov(&mut code, 1, 0x1000);
        code.extend([0xaa1603e2, svc(0x22), store(0, 32), svc(10)]);
        if active {
            let child_pc = 0x8500000 + code.len() as u64 * 4;
            let mut entry = Vec::new();
            mov(&mut entry, 1, child_pc);
            code[child_address..child_address + 4].copy_from_slice(&entry);
            mov(&mut code, 20, 0x8502100);
            code.push(store(0, 0x80));
            mov(&mut code, 1, 0x8502180);
            mov(&mut code, 2, 1);
            mov(&mut code, 3, 0);
            mov(&mut code, 4, u64::MAX);
            code.extend([svc(0x43), store(0, 0)]);
            mov(&mut code, 0, i64::MAX as u64);
            code.extend([svc(0x0b), svc(10)]);
        }
        let caps = [7 | (63 << 4) | (3 << 24)];
        let memory = crate::runtime::tests::prepared_instructions(7, 0x2000, 44, 2, &caps, &code);
        let process = crate::test_support::process(
            memory,
            ProcessConfig {
                process_id: 0x51,
                main_thread_id: 0,
                memory_limit: 0x400000,
                thread_limit: 2,
                tls_page_limit: 1,
                check_kernel_version: false,
                allow_code_memory_for_jit: false,
            },
        )
        .unwrap();
        process.set_execution_paused(true).unwrap();
        process.start().unwrap();
        resume_waiting(&process);
        let heap = output(&process, 0x80);
        let server = process
            .handles
            .lock()
            .unwrap()
            .get_typed::<ServerSession>(output(&process, 0x88) as u32)
            .unwrap();
        crate::runtime::tests::wait_until(|| {
            process
                .resources
                .memory
                .query_memory(heap + 0x1000)
                .unwrap()
                .ipc_ref_count
                == u32::from(active)
        });
        assert_eq!(
            server.readiness().is_signaled(),
            !active,
            "active={active}; outputs={:?}; ipc={:?}",
            (0..5).map(|i| output(&process, i * 8)).collect::<Vec<_>>(),
            process.waiting_threads()
        );
        assert_eq!(
            process
                .resources
                .memory
                .query_memory(heap + 0x1000)
                .unwrap()
                .ipc_ref_count,
            u32::from(active)
        );
        assert_ne!(
            process
                .resources
                .memory
                .query_memory(heap)
                .unwrap()
                .attribute
                & attribute::BORROWED,
            0
        );
        process
            .scheduler
            .lock()
            .unwrap()
            .cancel_synchronization(ThreadId(0))
            .unwrap();
        resume_waiting(&process);
        process
            .scheduler
            .lock()
            .unwrap()
            .request_termination_from(ThreadId(0), None)
            .unwrap();
        let main = process.threads.lock().unwrap()[&process.main_thread_id()]
            .upgrade()
            .unwrap();
        crate::runtime::tests::wait_until(|| crate::runtime::tests::native_thread_finished(&main));
        assert_eq!(process.status(), ProcessStatus::Started);
        assert_eq!(output(&process, 32), 0xfeed);
        assert_eq!(
            process
                .resources
                .memory
                .query_memory(heap)
                .unwrap()
                .attribute
                & attribute::BORROWED,
            0
        );
        assert_eq!(
            process
                .resources
                .memory
                .query_memory(heap + 0x1000)
                .unwrap()
                .ipc_ref_count,
            u32::from(active)
        );
        assert_eq!(
            server.readiness().is_signaled(),
            !active,
            "active={active}; outputs={:?}; ipc={:?}",
            (0..5).map(|i| output(&process, i * 8)).collect::<Vec<_>>(),
            process.waiting_threads()
        );
        let slot = process
            .threads
            .lock()
            .unwrap()
            .get(&ThreadId(0))
            .unwrap()
            .upgrade()
            .unwrap();
        assert_eq!(
            crate::runtime::tests::thread_context(&process, &slot.thread)
                .unwrap()
                .state
                .registers
                .x[0],
            u64::from(crate::KernelError::ThreadTerminating.result_code())
        );
    }
}

// CreateCodeMemory over unmapped memory returns InvalidMemoryState and
// leaves nothing borrowed, so the failed object's cleanup has nothing to undo.
#[test]
fn unmapped_code_memory_returns_invalid_state() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    use crate::{CountedObject, KernelError, PageState, attribute};
    let mut code = Vec::new();
    mov(&mut code, 20, 0x8502000);
    mov(&mut code, 1, 0x8000);
    mov(&mut code, 2, 0x1000);
    code.extend([svc(0x4b), store(0, 0), svc(10)]);
    let process = loaded_process(&code, &[]);
    let references = process.identity.references().count();
    let handles = process.handles.lock().unwrap().len();
    resume_completed(&process);
    let fault = process.halt();
    assert!(fault.is_none(), "{fault:?}");
    assert_eq!(
        output(&process, 0),
        u64::from(KernelError::InvalidMemoryState.result_code())
    );
    assert_eq!(process.handles.lock().unwrap().len(), handles);
    assert_eq!(process.identity.references().count(), references - 1);
    let page = process.resources.memory.query_memory(0x8000).unwrap();
    assert_eq!(page.state, PageState::Unmapped);
    assert_eq!(page.attribute & attribute::BORROWED, 0);
}

#[test]
fn nonzero_self_termination_retains_fault_before_handle_cleanup() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    use super::SvcFault;
    use crate::{CountedObject, ProcessHalt, ProcessStatus, Resource, SchedulerError};
    use std::sync::atomic::Ordering;
    let mut code = Vec::new();
    mov(&mut code, 20, 0x8502000);
    code.extend([svc(0x45), store(0, 0), 0xaa0103fb, 0xaa0203fa]);
    let child_address = code.len();
    mov(&mut code, 1, 0);
    code.push(0xaa1b03e2);
    mov(&mut code, 3, 0);
    mov(&mut code, 4, 44);
    mov(&mut code, 5, 2);
    code.extend([
        svc(8),
        store(0, 8),
        0xaa0103f9,
        0xaa1903e0,
        svc(9),
        store(0, 16),
        store(26, 0x180),
    ]);
    mov(&mut code, 1, 0x8502180);
    mov(&mut code, 2, 1);
    mov(&mut code, 3, u64::MAX);
    code.extend([svc(0x18), store(0, 24), 0xaa1903e0]);
    mov(&mut code, 1, 1);
    code.extend([svc(0x32), store(0, 32), 0xaa1903e0]);
    mov(&mut code, 1, u64::MAX);
    code.extend([svc(0x0d), store(0, 40)]);
    mov(&mut code, 10, 0xfeed);
    code.push(store(10, 48));
    mov(&mut code, 9, 0x8502200);
    code.extend([0xf9400120, svc(0x7b), store(0, 48), svc(10)]);
    let child_pc = 0x8500000 + code.len() as u64 * 4;
    let mut entry = Vec::new();
    mov(&mut entry, 1, child_pc);
    code[child_address..child_address + 4].copy_from_slice(&entry);
    mov(&mut code, 20, 0x8502100);
    code.extend([svc(0x11), store(0, 0)]);
    mov(&mut code, 0, i64::MAX as u64);
    code.extend([svc(0x0b), svc(10)]);
    let caps = [7 | (63 << 4) | (3 << 24)];
    let memory = crate::runtime::tests::prepared_instructions(7, 0x2000, 44, 2, &caps, &code);
    let process = crate::test_support::process(
        memory,
        crate::ProcessConfig {
            process_id: 0x51,
            main_thread_id: 0,
            memory_limit: 0x400000,
            thread_limit: 2,
            tls_page_limit: 1,
            check_kernel_version: false,
            allow_code_memory_for_jit: false,
        },
    )
    .unwrap();
    process.set_execution_paused(true).unwrap();
    process.start().unwrap();
    let handle = process
        .handles
        .lock()
        .unwrap()
        .insert(process.identity.clone())
        .unwrap();
    use jinnxd_memory::GuestMemory;
    process
        .resources
        .memory
        .write(0x8502200, &u64::from(handle).to_le_bytes())
        .unwrap();
    let references = process.identity.references().count();
    let handles = process.handles.lock().unwrap().len();
    resume_completed(&process);
    let fault = process.halt();
    assert!(
        matches!(
            fault.as_deref(),
            Some(
                ProcessHalt::Svc(SvcFault::Scheduler(SchedulerError::PriorityIndex(-1)))
                    | ProcessHalt::Scheduler(SchedulerError::PriorityIndex(-1))
            )
        ),
        "{fault:?}; outputs={:?}; ipc={:?}",
        (0..7).map(|i| output(&process, i * 8)).collect::<Vec<_>>(),
        process.waiting_threads()
    );
    for offset in [0, 8, 16, 24, 32, 40] {
        assert_eq!(output(&process, offset), 0);
    }
    assert_eq!(output(&process, 48), 0xfeed);
    assert_eq!(process.status(), ProcessStatus::Exiting);
    assert!(process.identity.context_disposed.load(Ordering::Acquire));
    assert_eq!(process.resources.thread_count(), 1);
    assert_eq!(process.identity.references().count(), references + 1);
    assert_eq!(process.handles.lock().unwrap().len(), handles + 3);
    assert_eq!(
        process
            .resources
            .resource_limit
            .values(Resource::Thread)
            .current,
        2
    );
}

#[test]
fn transfer_initializer_gap_fault_preserves_reserved_charge() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    use super::SvcFault;
    use crate::{CountedObject, PreparationError, ProcessHalt, Resource};
    let mut code = Vec::new();
    mov(&mut code, 20, 0x8502000);
    mov(&mut code, 1, 0x200000);
    code.extend([svc(1), store(0, 0)]);
    mov(&mut code, 2, 0x1000);
    code.extend([svc(0x4b), store(0, 8), store(1, 0x80), 0xaa0103e0]);
    mov(&mut code, 1, 0);
    mov(&mut code, 2, 0x8000001);
    mov(&mut code, 3, 1);
    mov(&mut code, 4, 3);
    code.extend([svc(0x4c), store(0, 16)]);
    mov(&mut code, 10, 0xfeed);
    code.push(store(10, 24));
    mov(&mut code, 1, 0x8000000);
    mov(&mut code, 2, 0x1000);
    mov(&mut code, 3, 0);
    code.extend([svc(0x15), store(0, 24), svc(10)]);
    let memory = crate::runtime::tests::prepared_instructions(7, 0x2000, 44, 2, &[], &code);
    let process = crate::test_support::process(
        memory,
        crate::ProcessConfig {
            process_id: 0x51,
            main_thread_id: 0,
            memory_limit: 0x400000,
            thread_limit: 1,
            tls_page_limit: 1,
            check_kernel_version: false,
            allow_code_memory_for_jit: true,
        },
    )
    .unwrap();
    process.set_execution_paused(true).unwrap();
    process.start().unwrap();
    let references = process.identity.references().count();
    let handles = process.handles.lock().unwrap().len();
    resume_completed(&process);
    let fault = process.halt();
    assert!(
        matches!(
            fault.as_deref(),
            Some(ProcessHalt::Svc(SvcFault::Preparation(
                PreparationError::MissingMemoryBlock { address: 0x8000000 }
            )))
        ),
        "{fault:?}"
    );
    assert_eq!(
        (
            output(&process, 0),
            output(&process, 8),
            output(&process, 16)
        ),
        (0, 0, 0)
    );
    assert_eq!(output(&process, 24), 0xfeed);
    assert_eq!(process.handles.lock().unwrap().len(), handles + 1);
    assert_eq!(process.identity.references().count(), references + 1);
    let values = process
        .resources
        .resource_limit
        .values(Resource::TransferMemory);
    assert_eq!((values.current, values.available_current), (1, 1));
}

// ReplyAndReceiveWithUserBuffer rejects a message buffer that is not
// page-aligned before borrowing it, so the heap stays one block.
#[test]
fn subpage_reply_buffer_returns_invalid_address() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    use crate::{KernelError, PageState, attribute};
    let mut code = Vec::new();
    mov(&mut code, 20, 0x8502000);
    mov(&mut code, 1, 0x200000);
    code.extend([svc(1), store(0, 0), store(1, 0x80), 0xaa0103f8, 0x91000701]);
    mov(&mut code, 2, 1);
    mov(&mut code, 3, 0x8502088);
    for register in 4..=6 {
        mov(&mut code, register, 0);
    }
    code.extend([svc(0x44), store(0, 8)]);
    mov(&mut code, 0, 0x8502100);
    code.extend([0xaa1803e2, svc(6), store(0, 24), svc(10)]);
    let process = loaded_process(&code, &[]);
    resume_completed(&process);
    let fault = process.halt();
    assert!(fault.is_none(), "{fault:?}");
    assert_eq!(output(&process, 0), 0);
    assert_eq!(
        output(&process, 8),
        u64::from(KernelError::InvalidAddress.result_code())
    );
    assert_eq!(output(&process, 24), 0);
    let heap = output(&process, 0x80);
    let block = process.resources.memory.query_memory(heap).unwrap();
    assert_eq!(block.range.start, heap);
    assert_eq!(block.state, PageState::Heap);
    assert_eq!(block.attribute & attribute::BORROWED, 0);
}

fn loaded_termination_pair(target_code: &[u32]) -> (crate::ProcessRegistry, u64, u64) {
    use jinnxd_memory::GuestMemory;
    let caps = [7 | (63 << 4) | (3 << 24)];
    let mut caller_code = Vec::new();
    mov(&mut caller_code, 20, 0x8502000);
    mov(&mut caller_code, 10, 0xfeed);
    caller_code.push(store(10, 0));
    mov(&mut caller_code, 9, 0x8502080);
    caller_code.extend([0xf9400120, svc(0x7b), store(0, 0)]);
    mov(&mut caller_code, 10, 0xcafe);
    caller_code.push(store(10, 8));
    mov(&mut caller_code, 0, i64::MAX as u64);
    caller_code.extend([svc(0x0b), svc(10)]);
    let mut registry = crate::test_support::registry(0x1000000).unwrap();
    let mut ids = Vec::new();
    for (core, code) in [(2, target_code), (3, caller_code.as_slice())] {
        let memory = crate::runtime::tests::prepared_instructions(7, 0x2000, 44, core, &caps, code);
        ids.push(
            registry
                .create_application(
                    memory,
                    crate::ProcessConfig {
                        process_id: 0x51,
                        main_thread_id: 0,
                        memory_limit: 0x400000,
                        thread_limit: 1,
                        tls_page_limit: 1,
                        check_kernel_version: false,
                        allow_code_memory_for_jit: false,
                    },
                )
                .unwrap(),
        );
    }
    let (target_id, caller_id) = (ids[0], ids[1]);
    let target = registry.process(target_id).unwrap();
    target.set_execution_paused(true).unwrap();
    target.start().unwrap();
    resume_waiting(&target);
    let target_identity = target.identity.clone();
    let caller = registry.process(caller_id).unwrap();
    caller.set_execution_paused(true).unwrap();
    caller.start().unwrap();
    let handle = caller
        .handles
        .lock()
        .unwrap()
        .insert(target_identity)
        .unwrap();
    caller
        .resources
        .memory
        .write(0x8502080, &u64::from(handle).to_le_bytes())
        .unwrap();
    (registry, target_id, caller_id)
}

fn sleeping_target() -> Vec<u32> {
    let mut code = Vec::new();
    mov(&mut code, 20, 0x8502000);
    code.extend([svc(0x45), store(0, 0), store(1, 16)]);
    mov(&mut code, 0, i64::MAX as u64);
    code.extend([svc(0x0b), svc(10)]);
    code
}

#[test]
fn foreign_termination_waits_for_cleanup_and_raw_decrement() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    use crate::{CountedObject, ProcessStatus, Resource};
    let (registry, target_id, caller_id) = loaded_termination_pair(&sleeping_target());
    let target = registry.process(target_id).unwrap();
    let identity = target.identity.clone();
    let limit = target.resources.resource_limit.clone();
    let references = identity.references().count();
    let caller = registry.process(caller_id).unwrap();
    resume_waiting(&caller);
    assert_eq!((output(&caller, 0), output(&caller, 8)), (0, 0xcafe));
    assert!(caller.halt().is_none());
    assert_eq!(target.status(), ProcessStatus::Exited);
    assert!(target.handles.lock().unwrap().is_empty());
    assert_eq!(limit.values(Resource::Thread).current, 0);
    assert_eq!(identity.references().count(), references - 2);
}

#[test]
fn receive_fault_keeps_request_after_sender_tls_is_freed() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    use super::SvcFault;
    use crate::{
        CountedObject, ProcessHalt, Resource,
        ipc::{IpcFault, ServerSession},
        synchronization::WritableEvent,
    };
    use jinnxd_memory::{GuestMemory, GuestMemoryError};
    let mut code = Vec::new();
    mov(&mut code, 20, 0x8502000);
    mov(&mut code, 2, 0);
    code.extend([
        svc(0x40),
        store(0, 0),
        store(1, 0x80),
        0xaa0103f5,
        0xaa0203f6,
        svc(0x45),
        store(0, 8),
        store(1, 0x90),
        0xaa0203fa,
    ]);
    let mut child_entries = Vec::new();
    for index in 0..7 {
        child_entries.push(code.len());
        mov(&mut code, 1, 0);
        code.push(0xaa1603e2);
        mov(&mut code, 3, 0);
        mov(&mut code, 4, 44);
        mov(&mut code, 5, 2);
        code.extend([svc(8), store(0, 32 + index * 8)]);
    }
    code.extend([store(1, 0x88), 0xaa0103f8, 0xaa1803e0, svc(9), store(0, 16)]);
    code.push(store(26, 0x180));
    mov(&mut code, 1, 0x8502180);
    mov(&mut code, 2, 1);
    mov(&mut code, 3, u64::MAX);
    code.extend([
        svc(0x18),
        store(0, 96),
        0xaa1803e0,
        svc(0x16),
        store(0, 104),
    ]);
    mov(&mut code, 10, 0xfeed);
    code.extend([store(10, 112), store(21, 0x188)]);
    mov(&mut code, 1, 0x8502188);
    mov(&mut code, 2, 1);
    mov(&mut code, 3, 0);
    mov(&mut code, 4, u64::MAX);
    code.extend([svc(0x43), store(0, 112), svc(10)]);
    let mut child_entry = Vec::new();
    mov(&mut child_entry, 1, 0x8500000 + code.len() as u64 * 4);
    for index in child_entries {
        code[index..index + 4].copy_from_slice(&child_entry);
    }
    mov(&mut code, 20, 0x8502200);
    mov(&mut code, 10, 0xfeed);
    code.extend([store(10, 0), svc(0x21), store(0, 0), svc(10)]);
    let caps = [7 | (63 << 4) | (3 << 24)];
    let memory = crate::runtime::tests::prepared_instructions(7, 0x2000, 44, 2, &caps, &code);
    let process = crate::test_support::process(
        memory,
        crate::ProcessConfig {
            process_id: 0x51,
            main_thread_id: 0,
            memory_limit: 0x400000,
            thread_limit: 8,
            tls_page_limit: 2,
            check_kernel_version: false,
            allow_code_memory_for_jit: false,
        },
    )
    .unwrap();
    process.set_execution_paused(true).unwrap();
    process.start().unwrap();
    resume_waiting(&process);
    for offset in [0, 8, 16, 32, 40, 48, 56, 64, 72, 80] {
        assert_eq!(output(&process, offset), 0);
    }
    let (child, server, event) = {
        let table = process.handles.lock().unwrap();
        (
            table
                .get_typed::<crate::ThreadSlot>(output(&process, 0x88) as u32)
                .unwrap(),
            table
                .get_typed::<ServerSession>(output(&process, 0x80) as u32)
                .unwrap(),
            table
                .get_typed::<WritableEvent>(output(&process, 0x90) as u32)
                .unwrap(),
        )
    };
    let child_id = child.identity.id;
    assert_ne!(child_id, process.main_thread_id());
    let tls = child.thread.tls_address;
    crate::runtime::tests::wait_until(|| process.waiting_threads().contains(&child_id));
    assert_eq!(tls & 0xfff, 0);
    assert!(process.waiting_threads().contains(&child_id));
    assert!(server.readiness().is_signaled());
    process
        .scheduler
        .lock()
        .unwrap()
        .request_termination_from(child_id, None)
        .unwrap();
    crate::runtime::tests::wait_until(|| crate::runtime::tests::native_thread_finished(&child));
    assert!(child.identity.exited().is_signaled());
    assert_eq!(child.references().count(), 1);
    let mut header = [0; 8];
    process.resources.memory.read(tls, &mut header).unwrap();
    assert_eq!(output(&process, 0x200), 0xfeed);
    event.signal();
    crate::runtime::tests::wait_native(&process);
    let halt = process.halt();
    assert!(
        matches!(halt.as_deref(),
        Some(ProcessHalt::Svc(SvcFault::Ipc(IpcFault::CommandBufferRead { address }))) if *address == tls),
        "{halt:?}"
    );
    assert_eq!((output(&process, 96), output(&process, 104)), (0, 0));
    assert_eq!(output(&process, 112), 0xfeed);
    assert_eq!(child.references().count(), 0);
    assert!(matches!(
        process.resources.memory.read(tls, &mut header),
        Err(GuestMemoryError::Unmapped { address }) if address == tls
    ));
    assert!(!server.readiness().is_signaled());
    assert_eq!(
        process
            .resources
            .resource_limit
            .values(Resource::Thread)
            .current,
        7
    );
    assert_eq!(
        process
            .resources
            .resource_limit
            .values(Resource::Thread)
            .available_current,
        7
    );
}

#[test]
fn foreign_close_waits_for_process_cleanup_before_thread_tail() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    use crate::{CountedObject, ProcessStatus, Resource, ThreadSlot, WritableEvent};
    use jinnxd_memory::GuestMemory;

    let mut target_code = Vec::new();
    mov(&mut target_code, 20, 0x8502000);
    mov(&mut target_code, 9, 0x8502080);
    target_code.extend([0xf9400120, svc(0x7b), store(0, 0)]);
    mov(&mut target_code, 1, 0x8500000);
    mov(&mut target_code, 2, 0);
    mov(&mut target_code, 3, 0x8503000);
    mov(&mut target_code, 4, 44);
    mov(&mut target_code, 5, 2);
    target_code.extend([svc(8), store(0, 8), store(1, 0x88), 0xaa0103f6]);
    target_code.extend([svc(0x45), store(0, 16), store(1, 0x90), store(2, 0x98)]);
    mov(&mut target_code, 1, 0x8502098);
    mov(&mut target_code, 2, 1);
    mov(&mut target_code, 3, u64::MAX);
    target_code.extend([svc(0x18), store(0, 24), 0xaa1603e0, svc(0x16), store(0, 32)]);
    mov(&mut target_code, 10, 0xfeed);
    target_code.push(store(10, 40));
    mov(&mut target_code, 0, i64::MAX as u64);
    target_code.push(svc(0x0b));
    mov(&mut target_code, 10, 0xcafe);
    target_code.extend([store(10, 40), svc(10)]);

    let mut caller_code = Vec::new();
    mov(&mut caller_code, 20, 0x8502000);
    mov(&mut caller_code, 10, 0xfeed);
    caller_code.push(store(10, 0));
    mov(&mut caller_code, 9, 0x8502080);
    caller_code.extend([0xf9400120, svc(0x16), store(0, 0)]);
    mov(&mut caller_code, 10, 0xcafe);
    caller_code.push(store(10, 8));
    mov(&mut caller_code, 0, i64::MAX as u64);
    caller_code.extend([svc(0x0b), svc(10)]);

    let caps = [7 | (63 << 4) | (3 << 24)];
    let mut registry = crate::test_support::registry(0x1000000).unwrap();
    let mut ids = Vec::new();
    for (core, code) in [(2, target_code.as_slice()), (3, caller_code.as_slice())] {
        let memory = crate::runtime::tests::prepared_instructions(7, 0x2000, 44, core, &caps, code);
        ids.push(
            registry
                .create_application(
                    memory,
                    crate::ProcessConfig {
                        process_id: 0x51,
                        main_thread_id: 0,
                        memory_limit: 0x400000,
                        thread_limit: 1,
                        tls_page_limit: 1,
                        check_kernel_version: false,
                        allow_code_memory_for_jit: false,
                    },
                )
                .unwrap(),
        );
    }
    let (target_id, caller_id) = (ids[0], ids[1]);
    let target = registry.process(target_id).unwrap();
    target.set_execution_paused(true).unwrap();
    target.start().unwrap();
    let self_handle = target
        .handles
        .lock()
        .unwrap()
        .insert(target.identity.clone())
        .unwrap();
    target
        .resources
        .memory
        .write(0x8502080, &u64::from(self_handle).to_le_bytes())
        .unwrap();
    resume_waiting(&target);
    for offset in [0, 8, 16] {
        assert_eq!(output(&target, offset), 0);
    }
    assert_eq!(target.resources.thread_count(), 1);
    let child_handle = output(&target, 0x88) as u32;
    let child = target
        .handles
        .lock()
        .unwrap()
        .get_typed::<ThreadSlot>(child_handle)
        .unwrap();
    let gate_handle = output(&target, 0x90) as u32;
    let gate = target
        .handles
        .lock()
        .unwrap()
        .get_typed::<WritableEvent>(gate_handle)
        .unwrap();
    let identity = target.identity.clone();
    let limit = target.resources.resource_limit.clone();
    assert_eq!(child.references().count(), 1);
    assert_eq!(limit.values(Resource::Thread).current, 2);

    // Copy the actual canonical handle, then let P close its own source copy.
    let caller = registry.process(caller_id).unwrap();
    caller.set_execution_paused(true).unwrap();
    caller.start().unwrap();
    let transferred = caller
        .handles
        .lock()
        .unwrap()
        .insert(child.clone())
        .unwrap();
    caller
        .resources
        .memory
        .write(0x8502080, &u64::from(transferred).to_le_bytes())
        .unwrap();
    assert_eq!(child.references().count(), 2);
    gate.signal();
    let target = registry.process(target_id).unwrap();
    crate::runtime::tests::wait_until(|| {
        output(&target, 40) == 0xfeed
            && target
                .scheduler
                .lock()
                .unwrap()
                .thread(target.main_thread_id())
                .is_ok_and(|thread| thread.status == crate::ThreadStatus::Waiting)
    });
    assert_eq!(
        (
            output(&target, 24),
            output(&target, 32),
            output(&target, 40)
        ),
        (0, 0, 0xfeed)
    );
    assert!(target.handles.lock().unwrap().get(child_handle).is_none());
    assert_eq!(child.references().count(), 1);
    assert_eq!(target.resources.thread_count(), 1);
    let creator_references = identity.references().count();

    let caller = registry.process(caller_id).unwrap();
    resume_waiting(&caller);
    crate::runtime::tests::wait_native(&target);
    assert!(caller.halt().is_none());
    assert_eq!(target.status(), ProcessStatus::Exited);
    assert!(target.handles.lock().unwrap().is_empty());
    assert_eq!(target.resources.thread_count(), -1);
    assert_eq!((output(&caller, 0), output(&caller, 8)), (0, 0xcafe));
    assert_eq!(limit.values(Resource::Thread).current, 0);
    assert_eq!(limit.values(Resource::Thread).available_current, 1);
    assert_eq!(identity.references().count(), creator_references - 3);
    assert_eq!(child.references().count(), 0);
}

#[test]
fn receive_retries_not_found_after_inline_handle_rollback() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    use crate::{
        CountedObject, KernelError, ProcessStatus, Resource, ThreadSlot, WritableEvent, attribute,
        ipc::ServerSession,
    };
    use jinnxd_memory::GuestMemory;

    let mut source_code = Vec::new();
    mov(&mut source_code, 20, 0x8502000);
    mov(&mut source_code, 9, 0x8502080);
    source_code.extend([0xf9400120, svc(0x7b), store(0, 0)]);
    mov(&mut source_code, 1, 0x8500000);
    mov(&mut source_code, 2, 0);
    mov(&mut source_code, 3, 0x8503000);
    mov(&mut source_code, 4, 44);
    mov(&mut source_code, 5, 2);
    source_code.extend([svc(8), store(0, 8), store(1, 0x88), 0xaa0103f6]);
    mov(&mut source_code, 2, 0);
    source_code.extend([svc(0x40), store(0, 16), store(1, 0x90), 0xaa0203f5]);
    source_code.extend([svc(0x45), store(1, 0xa0), store(2, 0xa8)]);
    source_code.extend([svc(0x45), store(1, 0xc0), store(2, 0xc8)]);
    let helper_entry = source_code.len();
    mov(&mut source_code, 1, 0);
    source_code.push(0xaa1603e2);
    mov(&mut source_code, 3, 0x8503000);
    mov(&mut source_code, 4, 44);
    mov(&mut source_code, 5, 1);
    source_code.extend([
        svc(8),
        store(0, 24),
        store(1, 0xb0),
        0xaa0103e0,
        svc(9),
        store(0, 32),
    ]);
    mov(&mut source_code, 1, 0x85020a8);
    mov(&mut source_code, 2, 1);
    mov(&mut source_code, 3, u64::MAX);
    source_code.push(svc(0x18));
    mov(&mut source_code, 10, 0xfeed);
    source_code.extend([store(10, 40), 0xaa1503e0, svc(0x21), store(0, 40), svc(10)]);
    let mut entry = Vec::new();
    mov(&mut entry, 1, 0x8500000 + source_code.len() as u64 * 4);
    source_code[helper_entry..helper_entry + 4].copy_from_slice(&entry);
    source_code.push(0xaa0003f3);
    mov(&mut source_code, 20, 0x8502200);
    mov(&mut source_code, 1, 0x85020c8);
    mov(&mut source_code, 2, 1);
    mov(&mut source_code, 3, u64::MAX);
    source_code.extend([svc(0x18), 0xaa1303e0, svc(0x16), store(0, 0)]);
    mov(&mut source_code, 9, 0x85020b0);
    // Close the process while the helper has a valid current core. The
    // last-thread ExitThread path would fault before closing the client port.
    source_code.extend([0xf9400120, svc(0x16), store(0, 8), svc(7)]);

    let mut server_code = Vec::new();
    mov(&mut server_code, 20, 0x8502000);
    mov(&mut server_code, 1, 0x200000);
    server_code.extend([svc(1), store(0, 0), store(1, 0x90), 0xaa0103f8]);
    mov(&mut server_code, 10, 0xfeed);
    server_code.push(store(10, 16));
    server_code.push(0xaa1803e1);
    mov(&mut server_code, 2, 0x1000);
    mov(&mut server_code, 3, 0x8502080);
    mov(&mut server_code, 4, 1);
    mov(&mut server_code, 5, 0);
    mov(&mut server_code, 6, u64::MAX);
    server_code.extend([svc(0x44), store(0, 16), store(1, 24)]);
    mov(&mut server_code, 10, 0xcafe);
    server_code.push(store(10, 32));
    mov(&mut server_code, 0, i64::MAX as u64);
    server_code.extend([svc(0x0b), svc(10)]);

    let caps = [7 | (63 << 4) | (3 << 24)];
    let mut registry = crate::test_support::registry(0x1000000).unwrap();
    let mut ids = Vec::new();
    for (core, code) in [(2, source_code.as_slice()), (3, server_code.as_slice())] {
        let memory = crate::runtime::tests::prepared_instructions(7, 0x2000, 44, core, &caps, code);
        ids.push(
            registry
                .create_application(
                    memory,
                    crate::ProcessConfig {
                        process_id: 0x51,
                        main_thread_id: 0,
                        memory_limit: 0x400000,
                        thread_limit: 1,
                        tls_page_limit: 1,
                        check_kernel_version: false,
                        allow_code_memory_for_jit: false,
                    },
                )
                .unwrap(),
        );
    }
    let (source_id, server_id) = (ids[0], ids[1]);
    let source = registry.process(source_id).unwrap();
    source.set_execution_paused(true).unwrap();
    source.start().unwrap();
    let self_handle = source
        .handles
        .lock()
        .unwrap()
        .insert(source.identity.clone())
        .unwrap();
    source
        .resources
        .memory
        .write(0x8502080, &u64::from(self_handle).to_le_bytes())
        .unwrap();
    resume_waiting(&source);
    for offset in [0, 8, 16, 24, 32] {
        assert_eq!(output(&source, offset), 0);
    }
    let child_handle = output(&source, 0x88) as u32;
    let child = source
        .handles
        .lock()
        .unwrap()
        .get_typed::<ThreadSlot>(child_handle)
        .unwrap();
    let session = source
        .handles
        .lock()
        .unwrap()
        .get_typed::<ServerSession>(output(&source, 0x90) as u32)
        .unwrap();
    let send_gate = source
        .handles
        .lock()
        .unwrap()
        .get_typed::<WritableEvent>(output(&source, 0xa0) as u32)
        .unwrap();
    let close_gate = source
        .handles
        .lock()
        .unwrap()
        .get_typed::<WritableEvent>(output(&source, 0xc0) as u32)
        .unwrap();
    let main = source.threads.lock().unwrap()[&source.main_thread_id()]
        .upgrade()
        .unwrap();
    let tls = main.thread.tls_address;
    let request: Vec<u8> = [4u32, 1 << 31, 2 << 1, child_handle, 0xdead]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    source.resources.memory.write(tls, &request).unwrap();
    let identity = source.identity.clone();
    let limit = source.resources.resource_limit.clone();
    assert_eq!(identity.resources.thread_count(), 2);

    let server = registry.process(server_id).unwrap();
    server.set_execution_paused(true).unwrap();
    server.start().unwrap();
    let handle = server
        .handles
        .lock()
        .unwrap()
        .insert(session.clone())
        .unwrap();
    server
        .resources
        .memory
        .write(0x8502080, &u64::from(handle).to_le_bytes())
        .unwrap();
    let await_state = |phase: &str, condition: &dyn Fn() -> bool| {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !condition() {
            assert!(
                std::time::Instant::now() < deadline,
                "{phase}: source halt={:?}, server halt={:?}, source waits={:?}, server waits={:?}, child refs={}, ready={}, source reply={}, server reply={}",
                source.halt(),
                server.halt(),
                source.waiting_threads(),
                server.waiting_threads(),
                child.references().count(),
                session.readiness().is_signaled(),
                output(&source, 40),
                output(&server, 16)
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    };
    send_gate.signal();
    let source = registry.process(source_id).unwrap();
    await_state("queued client", &|| {
        session.readiness().is_signaled() && source.waiting_threads().contains(&main.identity.id)
    });
    assert_eq!(output(&source, 40), 0xfeed);

    assert!(source.waiting_threads().contains(&main.identity.id));
    assert!(session.readiness().is_signaled());

    resume_waiting(&server);
    let buffer = output(&server, 0x90);
    let server_thread = server.main_thread_id();
    await_state("handle rollback and receiver retry", &|| {
        child.references().count() == 1
            && !session.readiness().is_signaled()
            && server.waiting_threads().contains(&server_thread)
    });
    assert_eq!(output(&server, 16), 0xfeed);
    assert_eq!(
        server
            .resources
            .memory
            .query_memory(buffer)
            .unwrap()
            .attribute
            & attribute::BORROWED,
        attribute::BORROWED
    );
    // The failed later handle rolls back its earlier copy on the receiving
    // native stack. Closing the remaining source copy then closes the peer.
    close_gate.signal();
    crate::runtime::tests::wait_native(&source);
    assert!(source.halt().is_none(), "{:?}", source.halt());
    await_state("closed peer reply", &|| output(&server, 32) == 0xcafe);
    assert_eq!((output(&source, 0x200), output(&source, 0x208)), (0, 0));
    assert_eq!(identity.status(), ProcessStatus::Exited);
    // Source retries NotFound and then observes the closed client on its next wait.
    assert_eq!(
        output(&server, 16),
        u64::from(KernelError::PortRemoteClosed.result_code())
    );
    assert_eq!((output(&server, 24), output(&server, 32)), (0, 0xcafe));
    assert_eq!(
        server
            .resources
            .memory
            .query_memory(buffer)
            .unwrap()
            .attribute
            & attribute::BORROWED,
        0
    );
    assert_eq!(child.references().count(), 0);
    assert_eq!(limit.values(Resource::Thread).current, 0);
}

fn store32(register: u32, offset: u32) -> u32 {
    0xb9000000 | ((offset / 4) << 10) | (20 << 5) | register
}

fn release_test_process(code: &[u32], capabilities: &[u32]) -> crate::ProcessExecutionOwner {
    let memory = crate::runtime::tests::prepared_instructions(7, 0x2000, 44, 2, capabilities, code);
    let process = crate::test_support::process(
        memory,
        crate::ProcessConfig {
            process_id: 0x51,
            main_thread_id: 0,
            memory_limit: 0x400000,
            thread_limit: 2,
            tls_page_limit: 1,
            check_kernel_version: false,
            allow_code_memory_for_jit: false,
        },
    )
    .unwrap();
    process.set_execution_paused(true).unwrap();
    process.start().unwrap();
    process
}

#[test]
fn nonzero_wait_releases_complete_before_guest_resume() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    use crate::CountedObject;
    let mut code = Vec::new();
    mov(&mut code, 20, 0x8502000);
    code.extend([svc(0x45), store32(2, 0x40), 0xaa0103e0, svc(0x11)]);
    mov(&mut code, 1, 0x8500000);
    mov(&mut code, 2, 0);
    mov(&mut code, 3, 0);
    mov(&mut code, 4, 44);
    mov(&mut code, 5, 2);
    code.extend([svc(8), store32(1, 0x44), 0x91010281]);
    mov(&mut code, 2, 2);
    mov(&mut code, 3, 0);
    code.extend([svc(0x18), store(0, 0), store(1, 8)]);
    mov(&mut code, 9, 0xcafe);
    code.push(store(9, 16));
    mov(&mut code, 0, i64::MAX as u64);
    code.extend([svc(0x0b), svc(10)]);
    let caps = [7 | (63 << 4) | (3 << 24)];
    let process = release_test_process(&code, &caps);
    resume_waiting(&process);
    assert_eq!((output(&process, 0), output(&process, 8)), (0, 0));
    assert_eq!(output(&process, 16), 0xcafe);
    let thread = (output(&process, 0x40) >> 32) as u32;
    let thread = process
        .handles
        .lock()
        .unwrap()
        .get_typed::<crate::ThreadSlot>(thread)
        .unwrap();
    assert_eq!(thread.references().count(), 1);
}

#[test]
fn session_creation_failure_destroys_in_order_before_resume() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    use crate::{CountedObject, KernelError, Resource};
    let mut code = Vec::new();
    mov(&mut code, 20, 0x8502000);
    mov(&mut code, 2, 0);
    mov(&mut code, 3, 0);
    code.extend([svc(0x40), store(0, 0), svc(0x10)]);
    mov(&mut code, 9, 0xcafe);
    code.push(store(9, 8));
    mov(&mut code, 0, i64::MAX as u64);
    code.extend([svc(0x0b), svc(10)]);
    // Main and server fill the table; client insertion fails. Ordered releases
    // destroy both endpoints before the failure reply reaches guest code.
    let process = release_test_process(&code, &[0x7fff | (2 << 26)]);
    let limit = process.resources.resource_limit.clone();
    let sessions = limit.values(Resource::Session).current;
    let creator = process.identity.references().count();
    resume_waiting(&process);
    assert_eq!(
        output(&process, 0),
        u64::from(KernelError::HandleTableFull.result_code())
    );
    assert_eq!(output(&process, 8), 0xcafe);
    assert_eq!(limit.values(Resource::Session).current, sessions);
    assert_eq!(process.identity.references().count(), creator);
    assert_eq!(process.handles.lock().unwrap().len(), 1);
}

#[test]
fn callbacks_observe_handoff_and_guest_svcs_keep_migration() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    use super::SvcOutcome;
    use jinnxd_cpu::guest::SystemRegisterSource;
    use std::sync::{Arc, Mutex, atomic::AtomicBool};
    type Observation = (i32, i32, u64, u64, Option<usize>, [u8; 2]);
    struct Migrate(Mutex<Option<Observation>>);
    #[expect(
        unsafe_code,
        reason = "the test certifies its counter source for generated-code calls"
    )]
    // SAFETY: test counters never change FP controls; a failed assertion
    // aborts at the native boundary instead of unwinding through it.
    unsafe impl jinnxd_cpu::guest::NativeSystemRegisterSource for Migrate {}
    impl SystemRegisterSource for Migrate {
        fn native_source(&self) -> Option<jinnxd_cpu::guest::NativeSystemRegisters<'_>> {
            Some(jinnxd_cpu::guest::NativeSystemRegisters::new(self))
        }
        fn counter(&self) -> u64 {
            let caller = crate::runtime::current::current().unwrap();
            let process = &caller.process;
            let thread = &caller.slot.thread;
            process
                .scheduler
                .lock()
                .unwrap()
                .set_affinity(thread.id, 1, 1 << 1)
                .unwrap();
            let (actual, active) = {
                let scheduler = process.scheduler.lock().unwrap();
                (
                    scheduler.calling_core(thread.id).unwrap(),
                    scheduler.thread(thread.id).unwrap().active_core,
                )
            };
            // Affinity's outer leave has already migrated this same native
            // caller. These probes do not complete an ABI reply.
            let SvcOutcome::Returned(processor) =
                process.dispatch_svc(thread, SvcCall::GetCurrentProcessorNumber {})
            else {
                panic!("processor probe did not return")
            };
            let SvcOutcome::Returned(idle) = process.dispatch_svc(
                thread,
                SvcCall::GetInfo {
                    id: 10,
                    handle: 0,
                    sub_id: i64::from(actual),
                },
            ) else {
                panic!("idle probe did not return")
            };
            thread.tls_frame.write(0x100, &[1, 0]).unwrap();
            process
                .pin_for_user_scheduling(thread, actual as usize)
                .unwrap();
            let pinned = {
                let scheduler = process.scheduler.lock().unwrap();
                (0..4).find(|core| {
                    scheduler.pinned_thread(process.identity.id, *core) == Some(thread.id)
                })
            };
            let mut flag = [0; 2];
            thread.tls_frame.read(0x102, &mut flag).unwrap();
            assert!(matches!(
                process.dispatch_svc(thread, SvcCall::SynchronizePreemptionState {}),
                SvcOutcome::Returned(_)
            ));
            *self.0.lock().unwrap() =
                Some((actual, active, processor.result, idle.result, pinned, flag));
            0
        }
        fn frequency(&self) -> u64 {
            19_200_000
        }
    }
    let mut code = vec![0xd53be049];
    mov(&mut code, 20, 0x8502000);
    code.extend([svc(0x10), store(0, 0)]);
    mov(&mut code, 1, 10);
    mov(&mut code, 2, 0);
    mov(&mut code, 3, 1);
    code.extend([svc(0x29), store(0, 8), svc(10)]);
    let memory = crate::runtime::tests::prepared_instructions(7, 0x2000, 44, 0, &[], &code);
    let process = crate::test_support::process(
        memory,
        crate::ProcessConfig {
            memory_limit: 0x400000,
            ..crate::runtime::tests::config()
        },
    )
    .unwrap();
    let probe = Arc::new(Migrate(Mutex::new(None)));
    process
        .configure_execution(
            crate::ProcessExecutionEnvironment {
                system: probe.clone(),
                stop: Arc::new(AtomicBool::new(false)),
                notify: None,
                gpu_ready: None,
            },
            false,
        )
        .unwrap();
    process.start().unwrap();
    crate::runtime::tests::wait_native(&process);
    assert!(process.halt().is_none(), "{:?}", process.halt());
    assert_eq!(
        *probe.0.lock().unwrap(),
        Some((1, 1, 1, 0, Some(1), [1, 0]))
    );
    assert_eq!((output(&process, 0), output(&process, 8)), (1, 0));
    process.shutdown().unwrap();
}
