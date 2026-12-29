use super::guest::*;
use crate::{KernelError, Process, ProcessHalt, Resource, SvcFault};
use jinnxd_memory::GuestMemory;

fn run(process: &Process) {
    wait_native(process);
    assert!(process.halt().is_none(), "{:?}", process.halt());
}

#[test]
fn guest_affinity_preserves_configured_core_identity() {
    use crate::{GuestPlatform, KernelMemoryConfiguration, ProcessError, ProcessRegistry};
    use jinnxd_content::GuestTarget;

    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let mut code = Vec::new();
    mov(&mut code, 20, OUTPUT);
    code.extend([svc(0x10), store(0, 20, 0)]);
    for (index, core) in [5, 4, 6].into_iter().enumerate() {
        let offset = 8 + index as u32 * 40;
        mov(&mut code, 0, u64::from(crate::handles::SELF_THREAD_HANDLE));
        mov(&mut code, 1, core);
        mov(&mut code, 2, 1 << core);
        code.extend([
            svc(0x0f),
            store(0, 20, offset),
            svc(0x10),
            store(0, 20, offset + 8),
        ]);
        mov(&mut code, 2, u64::from(crate::handles::SELF_THREAD_HANDLE));
        code.extend([
            svc(0x0e),
            store(0, 20, offset + 16),
            store(1, 20, offset + 24),
            store(2, 20, offset + 32),
        ]);
        mov(&mut code, 1, 25);
        mov(&mut code, 2, u64::from(crate::handles::SELF_THREAD_HANDLE));
        mov(&mut code, 3, core);
        code.extend([svc(0x29), store(0, 20, 136 + index as u32 * 8)]);
    }
    mov(&mut code, 1, BASE);
    mov(&mut code, 2, 0);
    mov(&mut code, 3, 0);
    mov(&mut code, 4, 44);
    mov(&mut code, 5, 5);
    code.extend([svc(8), store(0, 20, 128), svc(10)]);
    let svc_capability = 15 | ((1 << 8 | 1 << 10 | 1 << 14 | 1 << 15 | 1 << 16) << 5);
    let timing_svc_capability = 15 | (1 << 29) | (1 << (5 + 0x29 - 24));
    for target in [GuestTarget::Nx1, GuestTarget::Nx2] {
        let mut registry = ProcessRegistry::configured(
            KernelMemoryConfiguration::default(),
            GuestPlatform::for_target(target),
        )
        .unwrap();
        let (initial_core, highest_core, expected_cores) = match target {
            GuestTarget::Nx1 => (2, 3, [2, 2, 2]),
            GuestTarget::Nx2 => (4, 5, [5, 4, 4]),
        };
        if target == GuestTarget::Nx1 {
            let input = super::super::tests::prepared_instructions(
                7,
                0x1000,
                44,
                2,
                &[7 | (63 << 4) | (5 << 24)],
                &code,
            );
            assert!(matches!(
                registry.create_application(input, config()),
                Err(ProcessError::Kernel(KernelError::InvalidCpuCore))
            ));
        }
        let input = super::super::tests::prepared_instructions(
            7,
            0x1000,
            44,
            initial_core,
            &[
                7 | (63 << 4) | (highest_core << 24),
                svc_capability,
                timing_svc_capability,
            ],
            &code,
        );
        let id = registry.create_application(input, config()).unwrap();
        let process = registry.process(id).unwrap();
        process.start().unwrap();
        run(&process);
        let result = words(&process, OUTPUT, 20);
        assert_eq!(result[0], u64::from(initial_core));
        let invalid_core = u64::from(KernelError::InvalidCpuCore.result_code());
        for (index, expected_core) in expected_cores.into_iter().enumerate() {
            let error = if target == GuestTarget::Nx2 && index < 2 {
                0
            } else {
                invalid_core
            };
            assert_eq!(
                &result[1 + index * 5..6 + index * 5],
                &[error, expected_core, 0, expected_core, 1 << expected_core]
            );
            assert_eq!(
                result[17 + index],
                if target == GuestTarget::Nx2 && index < 2 {
                    0
                } else {
                    u64::from(KernelError::InvalidCombination.result_code())
                }
            );
        }
        assert_eq!(
            result[16],
            if target == GuestTarget::Nx2 {
                0
            } else {
                invalid_core
            }
        );
        registry.detach_all().shutdown().unwrap();
        assert_eq!(
            process
                .identity()
                .resources
                .resource_limit
                .values(Resource::Thread)
                .current,
            0
        );
    }
}

#[test]
fn threads_wait_on_event_and_retain_distinct_tls_until_close() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let mut code = Vec::new();
    mov(&mut code, 20, OUTPUT);
    mov(&mut code, 3, 0xfeed);
    code.extend([
        svc(0x45),
        store(0, 20, 0),
        store(3, 20, 8),
        0xaa0103f5,
        0xaa0203f6,
    ]);
    let child_address = code.len();
    mov(&mut code, 1, 0);
    code.extend([0xaa1503e2]);
    mov(&mut code, 3, 0);
    mov(&mut code, 4, 44);
    mov(&mut code, 5, 2);
    code.extend([
        svc(8),
        store(0, 20, 16),
        0xaa0103f7,
        0xaa1703e0,
        svc(9),
        store(0, 20, 24),
    ]);
    code.push(store(22, 20, 0x80));
    mov(&mut code, 1, OUTPUT + 0x80);
    mov(&mut code, 2, 1);
    mov(&mut code, 3, u64::MAX);
    code.extend([
        svc(0x18),
        store(0, 20, 32),
        store(1, 20, 40),
        store(23, 20, 0x80),
    ]);
    mov(&mut code, 1, OUTPUT + 0x80);
    mov(&mut code, 2, 1);
    mov(&mut code, 3, u64::MAX);
    code.extend([
        svc(0x18),
        store(0, 20, 48),
        store(1, 20, 56),
        0xaa1703e0,
        svc(0x16),
        store(0, 20, 64),
    ]);
    code.extend([0xd53bd069, store(9, 20, 72), svc(10)]);
    let child_pc = BASE + 0x80 + code.len() as u64 * 4;
    let mut entry = Vec::new();
    mov(&mut entry, 1, child_pc);
    code[child_address..child_address + 4].copy_from_slice(&entry);
    mov(&mut code, 20, OUTPUT + 0x100);
    code.extend([
        0xd53bd069,
        store(9, 20, 0),
        svc(0x11),
        store(0, 20, 8),
        svc(10),
    ]);
    let mut settings = config();
    settings.thread_limit = 2;
    let process = crate::test_support::process(
        prepare_with_capabilities(false, &code, 7, 0x1001, true, true),
        settings,
    )
    .unwrap();
    process.start().unwrap();
    run(&process);
    assert_eq!(words(&process, OUTPUT, 9)[..9 - 1], [0; 8]);
    let parent_tls = words(&process, OUTPUT + 72, 1)[0];
    let child = words(&process, OUTPUT + 0x100, 2);
    assert_ne!(parent_tls, child[0]);
    assert_eq!(child[1], 0);
    assert_eq!(
        process
            .identity()
            .resources
            .resource_limit
            .values(Resource::Thread)
            .current,
        1
    );
    assert_eq!(process.identity().resources.thread_count(), 1);
}

fn arm_mov(code: &mut Vec<u32>, register: u32, value: u32) {
    for (base, half) in [(0xe3000000, value & 0xffff), (0xe3400000, value >> 16)] {
        code.push(base | ((half & 0xf000) << 4) | (register << 12) | (half & 0xfff));
    }
}
fn arm_store(register: u32, base: u32, offset: u32) -> u32 {
    0xe5800000 | (base << 16) | (register << 12) | offset
}

#[test]
fn arm_threads_wait_on_event_and_release_closed_child_charge() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let mut code = Vec::new();
    arm_mov(&mut code, 8, ARM_OUTPUT as u32);
    code.extend([0xef000045, arm_store(0, 8, 0), 0xe1a05001, 0xe1a06002]);
    let child_address = code.len();
    arm_mov(&mut code, 1, 0);
    code.push(0xe1a02005);
    arm_mov(&mut code, 3, 0);
    arm_mov(&mut code, 0, 44);
    arm_mov(&mut code, 4, 2);
    code.extend([
        0xef000008,
        arm_store(0, 8, 4),
        0xe1a07001,
        0xe1a00007,
        0xef000009,
        arm_store(0, 8, 8),
    ]);
    for (offset, handle) in [(12, 6), (20, 7)] {
        code.push(arm_store(handle, 8, 0x80));
        arm_mov(&mut code, 1, (ARM_OUTPUT + 0x80) as u32);
        arm_mov(&mut code, 2, 1);
        arm_mov(&mut code, 0, u32::MAX);
        arm_mov(&mut code, 3, u32::MAX);
        code.extend([
            0xef000018,
            arm_store(0, 8, offset),
            arm_store(1, 8, offset + 4),
        ]);
    }
    code.extend([
        0xe1a00007,
        0xef000016,
        arm_store(0, 8, 28),
        0xee1d9f70,
        arm_store(9, 8, 32),
        0xef00000a,
    ]);
    let child_pc = ARM_BASE + 0x80 + code.len() as u64 * 4;
    let mut entry = Vec::new();
    arm_mov(&mut entry, 1, child_pc as u32);
    code[child_address..child_address + 2].copy_from_slice(&entry);
    code.push(0xe1a05000);
    arm_mov(&mut code, 8, (ARM_OUTPUT + 0x100) as u32);
    code.extend([
        0xee1d9f70,
        arm_store(9, 8, 0),
        0xe1a00005,
        0xef000011,
        arm_store(0, 8, 4),
        0xef00000a,
    ]);
    let mut settings = config();
    settings.thread_limit = 2;
    let process = crate::test_support::process(
        prepare_with_capabilities(false, &code, 0, 0x1001, true, true),
        settings,
    )
    .unwrap();
    process.start().unwrap();
    run(&process);
    let mut observations = [0; 0x108];
    process
        .memory()
        .unwrap()
        .read(ARM_OUTPUT, &mut observations)
        .unwrap();
    let word = |offset| u32::from_le_bytes(observations[offset..offset + 4].try_into().unwrap());
    assert_eq!(&observations[..32], &[0; 32]);
    assert_ne!(word(32), word(0x100));
    assert_ne!(word(32), 0);
    assert_eq!(word(0x104), 0);
    assert_eq!(process.identity().resources.thread_count(), 1);
    assert_eq!(
        process
            .identity()
            .resources
            .resource_limit
            .values(Resource::Thread)
            .current,
        1
    );
}

#[test]
fn arm_svc_splits_pid_and_clears_volatile_registers() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    for thumb in [false, true] {
        let mut code = Vec::new();
        arm_mov(&mut code, 4, ARM_OUTPUT as u32);
        arm_mov(&mut code, 1, 0xffff8001);
        arm_mov(&mut code, 3, 0xfeed);
        if thumb {
            let pc = ARM_BASE + 0x80 + (code.len() as u64 + 3) * 4;
            arm_mov(&mut code, 12, pc as u32 | 1);
            code.extend([0xe12fff1c, 0x6020df24, 0x60a26061, 0x612460e3, 0xbf00df0a]);
        } else {
            code.extend([
                0xef000024,
                arm_store(0, 4, 0),
                arm_store(1, 4, 4),
                arm_store(2, 4, 8),
                arm_store(3, 4, 12),
                arm_store(4, 4, 16),
                0xef00000a,
            ]);
        }
        let mut settings = config();
        settings.process_id = 0x123456789;
        let process = crate::test_support::process(
            prepare_with_capabilities(false, &code, 0, 0x1001, true, true),
            settings,
        )
        .unwrap();
        process.start().unwrap();
        run(&process);
        let mut bytes = [0; 20];
        process
            .memory()
            .unwrap()
            .read(ARM_OUTPUT, &mut bytes)
            .unwrap();
        let registers: Vec<_> = bytes
            .chunks_exact(4)
            .map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap()))
            .collect();
        assert_eq!(
            registers,
            [0, 0x23456789, 1, 0, ARM_OUTPUT as u32],
            "thumb={thumb}"
        );
    }
}

#[test]
fn unknown_arm_svc_keeps_full_immediate_without_heap_alias() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let code = [0xef010001];
    let process =
        crate::test_support::process(prepare(false, &code, 0, 0x1001, true), config()).unwrap();
    process.start().unwrap();
    wait_native(&process);
    assert!(matches!(
        process.halt().as_deref(),
        Some(ProcessHalt::UnsupportedSvc {
            immediate: 0x10001,
            ..
        })
    ));
    assert!(native_execution_complete(&process));
}

#[test]
fn loaded_set_memory_permission_rejects_rx() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    const RX_PERMISSION: u64 = 5;
    let mut code = Vec::new();
    mov(&mut code, 20, OUTPUT);
    mov(&mut code, 0, 0);
    mov(&mut code, 1, 0x1000);
    mov(&mut code, 2, RX_PERMISSION);
    code.extend([svc(2), store(0, 20, 0), svc(10)]);
    let process = started(false, &code);
    run(&process);
    assert_eq!(
        words(&process, OUTPUT, 1),
        [u64::from(KernelError::InvalidPermission.result_code())]
    );
}

#[test]
fn svc_memory_errors_return_and_debug_copy_faults_retain() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let mut code = Vec::new();
    mov(&mut code, 20, OUTPUT);
    mov(&mut code, 1, 1);
    code.extend([svc(1), store(0, 20, 0), store(1, 20, 8)]);
    mov(&mut code, 0, u64::MAX);
    mov(&mut code, 1, 1);
    code.push(svc(0x27));
    let process = started(false, &code);
    wait_native(&process);
    assert!(matches!(
        process.halt().as_deref(),
        Some(ProcessHalt::Svc(SvcFault::Memory(_)))
    ));
    assert_eq!(
        words(&process, OUTPUT, 2),
        [u64::from(KernelError::InvalidSize.result_code()), 0]
    );
    assert!(native_execution_complete(&process));
}

#[test]
fn custom_ipc_resumes_after_reply_and_unborrows_buffer() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let mut code = Vec::new();
    mov(&mut code, 20, OUTPUT);
    mov(&mut code, 1, 0x200000);
    code.extend([svc(1), store(0, 20, 0), 0xaa0103f8]);
    mov(&mut code, 2, 0);
    code.extend([svc(0x40), store(0, 20, 8), 0xaa0103f5, 0xaa0203f6]);
    let child_address = code.len();
    mov(&mut code, 1, 0);
    code.push(0xaa1503e2);
    mov(&mut code, 3, 0);
    mov(&mut code, 4, 44);
    mov(&mut code, 5, 2);
    code.extend([
        svc(8),
        store(0, 20, 16),
        0xaa0103f7,
        0xaa1703e0,
        svc(9),
        store(0, 20, 24),
    ]);
    code.push(0xaa1803e0);
    mov(&mut code, 1, 0x1000);
    code.push(0xaa1603e2);
    code.extend([svc(0x22), store(0, 20, 32)]);
    mov(&mut code, 0, OUTPUT + 0x180);
    code.push(0xaa1803e2);
    code.extend([svc(6), store(0, 20, 40), store(23, 20, 0x80)]);
    mov(&mut code, 1, OUTPUT + 0x80);
    mov(&mut code, 2, 1);
    mov(&mut code, 3, u64::MAX);
    code.extend([
        svc(0x18),
        store(0, 20, 48),
        0xaa1703e0,
        svc(0x16),
        0xaa1503e0,
        svc(0x16),
        0xaa1603e0,
        svc(0x16),
        svc(10),
    ]);
    let child_pc = BASE + 0x80 + code.len() as u64 * 4;
    let mut entry = Vec::new();
    mov(&mut entry, 1, child_pc);
    code[child_address..child_address + 4].copy_from_slice(&entry);
    mov(&mut code, 20, OUTPUT + 0x100);
    code.extend([0xaa0003f5, store(0, 20, 0x80)]);
    mov(&mut code, 1, OUTPUT + 0x180);
    mov(&mut code, 2, 1);
    mov(&mut code, 3, 0);
    mov(&mut code, 4, u64::MAX);
    code.extend([svc(0x43), store(0, 20, 0), store(1, 20, 8)]);
    mov(&mut code, 1, OUTPUT + 0x180);
    mov(&mut code, 2, 0);
    code.push(0xaa1503e3);
    mov(&mut code, 4, 0);
    code.extend([svc(0x43), store(0, 20, 16), svc(10)]);
    let mut settings = config();
    settings.thread_limit = 2;
    settings.memory_limit = 0x400000;
    let process = crate::test_support::process(
        prepare_with_capabilities(false, &code, 7, 0x1001, true, true),
        settings,
    )
    .unwrap();
    process.start().unwrap();
    run(&process);
    assert_eq!(words(&process, OUTPUT, 7), [0; 7]);
    assert_eq!(
        words(&process, OUTPUT + 0x100, 3),
        [0, 0, u64::from(KernelError::TimedOut.result_code())]
    );
    let mut attribute = [0; 4];
    process
        .memory()
        .unwrap()
        .read(OUTPUT + 0x180 + 20, &mut attribute)
        .unwrap();
    assert_eq!(
        u32::from_le_bytes(attribute) & crate::attribute::BORROWED as u32,
        0
    );
    assert_eq!(
        process
            .identity()
            .resources
            .resource_limit
            .values(Resource::Session)
            .current,
        0
    );
}

// Code memory needs heap-like memory: a range outside the address space faults
// the caller, and the process's own code returns InvalidMemoryState.
#[test]
fn code_memory_rejects_outside_and_code_ranges() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    use jinnxd_cpu::{dispatch::lifecycle::ExecutionExit, guest::GuestEvent};
    for address in [1u64 << 39, BASE] {
        let mut code = Vec::new();
        mov(&mut code, 1, address);
        mov(&mut code, 2, 0x1000);
        code.push(svc(0x4b));
        let process = started(false, &code);
        wait_native(&process);
        let halt = process.halt();
        let reason = halt.as_deref();
        match (address, reason) {
            (value, Some(ProcessHalt::Svc(SvcFault::CodeMemoryUninitializedOwner)))
                if value == 1 << 39 => {}
            (
                BASE,
                Some(ProcessHalt::Cpu(ExecutionExit::Event(GuestEvent::Undefined {
                    address: pc,
                    ..
                }))),
            ) => {
                assert_eq!(*pc, BASE + 0x80 + code.len() as u64 * 4);
                let page = process.memory().unwrap().query_memory(BASE).unwrap();
                assert_eq!(page.permission, crate::Permission::ReadExecute);
                assert_eq!(page.attribute & crate::attribute::BORROWED, 0);
            }
            (_, outcome) => panic!("{outcome:?}"),
        }
    }
}

#[test]
fn raw_code_mapping_floors_pages_and_query_keeps_block_fault() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    use crate::PreparationError;
    let mut code = Vec::new();
    mov(&mut code, 20, OUTPUT);
    mov(&mut code, 1, 0x200000);
    code.extend([svc(1), store(0, 20, 0), 0xaa0103f5, 0xaa1503e1]);
    mov(&mut code, 2, 0x1000);
    code.extend([svc(0x4b), store(0, 20, 8), 0xaa0103e0]);
    mov(&mut code, 1, 0);
    mov(&mut code, 2, 0x8000001);
    mov(&mut code, 3, 0x1000);
    mov(&mut code, 4, 3);
    code.extend([svc(0x4c), store(0, 20, 16)]);
    mov(&mut code, 9, 0x8000000);
    code.extend([load(10, 9, 0), store(10, 20, 24)]);
    mov(&mut code, 10, 0xfeed);
    code.push(store(10, 20, 32));
    mov(&mut code, 0, OUTPUT + 0x180);
    mov(&mut code, 2, 0x8000000);
    code.extend([svc(6), store(0, 20, 32), svc(10)]);
    let mut settings = config();
    settings.memory_limit = 0x400000;
    settings.allow_code_memory_for_jit = true;
    let process =
        crate::test_support::process(prepare(true, &code, 7, 0x1001, true), settings).unwrap();
    process.start().unwrap();
    wait_native(&process);
    assert!(matches!(
        process.halt().as_deref(),
        Some(ProcessHalt::Svc(SvcFault::Preparation(
            PreparationError::MissingMemoryBlock { address: 0x8000000 }
        )))
    ));
    assert_eq!(words(&process, OUTPUT, 5), [0, 0, 0, u64::MAX, 0xfeed]);
    let page = process.memory().unwrap().query_memory(0x8000001).unwrap();
    assert_eq!(page.range.start, 0x8000001);
    assert_eq!(page.permission, crate::Permission::ReadWrite);
}

#[test]
fn event_handle_failure_keeps_partial_output_after_rollback() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let mut code = Vec::new();
    mov(&mut code, 20, OUTPUT);
    mov(&mut code, 21, 511);
    code.extend([
        svc(0x45),
        0xf10006b5,
        0x54ffffc1,
        svc(0x45),
        store(0, 20, 0),
        store(1, 20, 8),
        store(2, 20, 16),
        0xaa0103e0,
        svc(0x16),
        store(0, 20, 24),
        svc(10),
    ]);
    let process = started(false, &code);
    run(&process);
    let result = words(&process, OUTPUT, 4);
    assert_eq!(
        result[0],
        u64::from(KernelError::HandleTableFull.result_code())
    );
    assert_ne!(result[1], 0);
    assert_eq!(result[2], 0);
    assert_eq!(
        result[3],
        u64::from(KernelError::InvalidHandle.result_code())
    );
}

#[test]
fn custom_reply_and_send_reject_empty_buffer() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let mut code = Vec::new();
    mov(&mut code, 20, OUTPUT);
    mov(&mut code, 1, OUTPUT);
    mov(&mut code, 2, 0);
    mov(&mut code, 3, OUTPUT);
    mov(&mut code, 4, 0);
    mov(&mut code, 5, 0);
    mov(&mut code, 6, 0);
    code.extend([svc(0x44), store(0, 20, 0), store(1, 20, 8)]);
    mov(&mut code, 0, OUTPUT);
    mov(&mut code, 1, 0);
    mov(&mut code, 2, 0);
    code.extend([svc(0x22), store(0, 20, 16), svc(10)]);
    let process = started(false, &code);
    run(&process);
    assert_eq!(
        words(&process, OUTPUT, 3),
        [
            u64::from(KernelError::InvalidSize.result_code()),
            0,
            u64::from(KernelError::InvalidSize.result_code())
        ]
    );
}
