//! Loaded guest observations compared with values recorded from a reference implementation.
use super::guest::*;
use crate::ProcessStatus;
use jinnxd_memory::GuestMemory;
use serde_json::Value;
fn rows() -> impl Iterator<Item = Value> {
    include_str!("../../../../../tests/fixtures/kernel-runtime.jsonl")
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
}

#[test]
fn guest_svc_outputs_match_recorded_marshalling_and_handles() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let mut count = 0;
    for row in rows().filter(|row| row["operation"] == "svc" && row["name"] != "unknown-svc") {
        count += 1;
        let mut code = Vec::new();
        if row["closedBefore"].as_bool().unwrap() {
            mov(&mut code, 0, 0x8000);
            code.push(svc(0x16));
        }
        initialize_vectors(&mut code);
        let input: Vec<_> = row["input"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap())
            .collect();
        for (register, value) in input[..31].iter().enumerate() {
            mov(&mut code, register as u32, *value);
        }
        code.push(svc(row["id"].as_u64().unwrap() as u32));
        capture(&mut code);
        code.push(svc(7));
        let memory = prepare(false, &code, 7, 0x1001, false);
        let process = crate::test_support::process(memory, config()).unwrap();
        assert_eq!(process.identity.capabilities.svc_mask, [0; 24]);
        process
            .memory()
            .unwrap()
            .write(OUTPUT + 0x600, &vector_bytes())
            .unwrap();
        process.start().unwrap();
        wait_native(&process);
        assert!(
            process.halt().is_none(),
            "{}: {:?}",
            row["name"],
            process.halt()
        );
        assert_eq!(process.status(), ProcessStatus::Exited);
        let expected: Vec<_> = row["output"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap())
            .collect();
        assert_eq!(words(&process, OUTPUT, 32), expected, "{}", row["name"]);
        let mut vectors = vec![0; 512];
        process
            .memory()
            .unwrap()
            .read(OUTPUT + 0x100, &mut vectors)
            .unwrap();
        assert_eq!(vectors, vector_bytes(), "{}", row["name"]);
        assert_eq!(
            words(&process, OUTPUT + 0x300, 2),
            [0x400000, 0x0800009f],
            "{}",
            row["name"]
        );
    }
    assert_eq!(count, 29);
}

#[test]
fn guest_launch_values_match_the_recorded_profiles() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    for row in rows().filter(|row| row["operation"] == "start" && row["input"]["failure"] == "") {
        let mut code = Vec::new();
        mov(&mut code, 16, OUTPUT);
        code.extend([
            store(0, 16, 0),
            store(1, 16, 8),
            store(18, 16, 16),
            0x910003e9,
            store(9, 16, 24),
            0xd53bd069,
            store(9, 16, 32),
            svc(7),
        ]);
        let memory = prepare(
            true,
            &code,
            row["input"]["flags"].as_u64().unwrap() as u8 & !0x40,
            row["input"]["stack"].as_u64().unwrap() as u32,
            false,
        );
        let process = crate::test_support::process(memory, config()).unwrap();
        process.start().unwrap();
        wait_native(&process);
        assert!(process.halt().is_none());
        assert_eq!(process.status(), ProcessStatus::Exited);
        let registers = &row["registers"];
        assert_eq!(
            words(&process, OUTPUT, 5),
            [
                registers[0].as_u64().unwrap(),
                registers[1].as_u64().unwrap(),
                registers[18].as_u64().unwrap(),
                registers[31].as_u64().unwrap(),
                row["tls"].as_u64().unwrap()
            ]
        );
    }
}
