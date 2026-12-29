//! Kernel memory operations that change the code under a mapping drop the
//! process's translations, so the next fetch sees the new mapping.
use super::guest::*;
use crate::{PageState, Permission, Process, ProcessExecutionOwner, RetainedProcessMemory};
use jinnxd_cpu::dispatch::lifecycle::CpuOptions;
use jinnxd_memory::GuestMemory;

/// Below the 39-bit code region and outside the alias and heap regions.
const CODE: u64 = 0x8000000;

fn map_code(memory: &RetainedProcessMemory, source: u64) {
    assert_eq!(
        memory.query_memory(CODE).unwrap().state,
        PageState::Unmapped
    );
    memory
        .map_process_code_memory(CODE, source, 0x1000)
        .unwrap();
    memory
        .set_process_memory_permission(CODE, 0x1000, Permission::ReadExecute)
        .unwrap();
}

/// Starts a guest that calls CODE in a loop and stores X0 to OUTPUT after
/// each call. CODE runs ADD X0,X0,#1 from the first heap page; the second
/// heap page holds ADD X0,X0,#2. A guest flag admits one call at a time.
fn calling_guest(configured: bool) -> (ProcessExecutionOwner, RetainedProcessMemory, u64) {
    let mut program = Vec::new();
    mov(&mut program, 16, CODE);
    mov(&mut program, 17, OUTPUT);
    mov(&mut program, 18, OUTPUT + 8);
    let entry = program.len();
    program.push(load(19, 18, 0));
    program.push(0xb4fffff3); // CBZ X19, -4
    mov(&mut program, 19, 0);
    program.extend([store(19, 18, 0), 0xd63f0200, store(0, 17, 0)]);
    let back = entry as i32 - program.len() as i32;
    program.push(0x14000000 | (back as u32 & 0x03ffffff));
    let process =
        crate::test_support::process(prepare(false, &program, 7, 0x1001, true), config()).unwrap();
    if configured {
        process
            .configure_cpu(CpuOptions {
                workers: 0,
                ..Default::default()
            })
            .unwrap();
    }
    process.set_execution_paused(true).unwrap();
    process.start().unwrap();
    let memory = process.memory().unwrap().retained_owner();
    memory.set_heap_capacity(0x2000);
    let heap = memory.set_heap_size(0x2000).unwrap();
    // ADD X0,X0,#1; RET and ADD X0,X0,#2; RET.
    for (page, add) in [(heap, 0x91000400u32), (heap + 0x1000, 0x91000800)] {
        memory.write(page, &add.to_le_bytes()).unwrap();
        memory
            .write(page + 4, &0xd65f03c0u32.to_le_bytes())
            .unwrap();
    }
    map_code(&memory, heap);
    memory.write(OUTPUT + 8, &1u64.to_le_bytes()).unwrap();
    process.set_execution_paused(false).unwrap();
    wait_output(&process, 1);
    process.set_execution_paused(true).unwrap();
    process.wait_execution_quiescent().unwrap();
    (process, memory, heap)
}

fn wait_output(process: &Process, expected: u64) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while words(process, OUTPUT, 1) != [expected] {
        assert!(process.halt().is_none(), "{:?}", process.halt());
        assert!(
            std::time::Instant::now() < deadline,
            "guest did not publish call result {expected}"
        );
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

#[test]
fn remapped_code_executes_new_bytes_at_translated_address() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    for configured in [false, true] {
        let (process, memory, heap) = calling_guest(configured);
        memory
            .unmap_process_code_memory(CODE, heap, 0x1000)
            .unwrap();
        map_code(&memory, heap + 0x1000);
        memory.write(OUTPUT + 8, &1u64.to_le_bytes()).unwrap();
        process.set_execution_paused(false).unwrap();
        wait_output(&process, 3);
        process.set_execution_paused(true).unwrap();
        process.wait_execution_quiescent().unwrap();
        assert_eq!(words(&process, OUTPUT, 1), [3], "configured={configured}");
    }
}
