use jinnxd_gpu::{MacroDevice, MacroEngine, MacroError};
#[derive(Default)]
struct Device {
    writes: Vec<(u32, u32)>,
}
impl MacroDevice for Device {
    type Error = MacroError;
    fn read(&mut self, offset: u32) -> Result<u32, Self::Error> {
        Ok(offset)
    }
    fn write(&mut self, offset: u32, value: u32) -> Result<(), Self::Error> {
        self.writes.push((offset, value));
        Ok(())
    }
}
fn imm(assignment: u32, dst: u32, src: u32, value: i32) -> u32 {
    1 | assignment << 4 | dst << 8 | src << 11 | (value as u32) << 14
}
fn upload(engine: &mut MacroEngine, code: &[u32]) {
    engine.write_upload(0x114, 0).unwrap();
    for &word in code {
        engine.write_upload(0x118, word).unwrap();
    }
    engine.write_upload(0x11c, 0).unwrap();
    engine.write_upload(0x120, 0).unwrap();
}
#[test]
fn sends_increment_the_method_and_each_start_runs_once() {
    let mut engine = MacroEngine::new(jinnxd_gpu::GpuArchitecture::Maxwell);
    upload(
        &mut engine,
        &[
            imm(2, 2, 0, 0x1060),
            imm(4, 3, 1, 0),
            imm(4, 3, 1, 1) | 0x80,
            imm(4, 3, 1, 2),
            0,
        ],
    );
    engine.start(0, 9).unwrap();
    let mut device = Device::default();
    engine.execute(0, &mut device).unwrap();
    assert_eq!(device.writes, vec![(0x180, 9), (0x184, 10), (0x188, 11)]);
    // Each start permits only one execution.
    engine.execute(0, &mut device).unwrap();
    assert_eq!(device.writes.len(), 3);
}
#[test]
fn arguments_missing_arguments_and_zero_register() {
    let mut engine = MacroEngine::new(jinnxd_gpu::GpuArchitecture::Maxwell);
    upload(
        &mut engine,
        &[
            imm(2, 0, 0, 0x1060),
            imm(0, 2, 0, 0),
            imm(4, 0, 2, 0),
            imm(3, 3, 0, 4) | 0x80,
            imm(4, 3, 3, 0),
            0,
        ],
    );
    engine.start(0, 1).unwrap();
    engine.argument(0, 0x1234, 77).unwrap();
    let mut device = Device::default();
    engine.execute(0, &mut device).unwrap();
    assert_eq!(device.writes, vec![(0x180, 77), (0x184, 4), (0x188, 0)]);
}
#[test]
fn full_instruction_ram_and_rebinding_discard_queued_arguments() {
    let mut engine = MacroEngine::new(jinnxd_gpu::GpuArchitecture::Maxwell);
    engine.write_upload(0x114, 65531).unwrap();
    for word in [
        imm(2, 2, 0, 0x60),
        imm(0, 2, 0, 0),
        imm(4, 0, 2, 0) | 0x80,
        imm(1, 0, 0, 0),
        0,
    ] {
        engine.write_upload(0x118, word).unwrap();
    }
    engine.write_upload(0x11c, 127).unwrap();
    engine.write_upload(0x120, 65531).unwrap();
    engine.start(127, 5).unwrap();
    engine.argument(127, 0, 71).unwrap();
    engine.write_upload(0x11c, 127).unwrap();
    engine.write_upload(0x120, 65531).unwrap();
    engine.start(127, 5).unwrap();
    let mut device = Device::default();
    engine.execute(127, &mut device).unwrap();
    assert_eq!(device.writes, vec![(0x180, 0)]);
    assert_eq!(
        engine.write_upload(0x118, 0),
        Err(MacroError::InvalidCodeAddress)
    );
}
#[test]
fn taken_branch_executes_delay_slot_and_ignores_its_exit() {
    let mut engine = MacroEngine::new(jinnxd_gpu::GpuArchitecture::Maxwell);
    upload(
        &mut engine,
        &[
            imm(2, 0, 0, 0x1060),
            7 | 0x10 | 1 << 11 | 3 << 14,
            imm(4, 0, 0, 17) | 0x80,
            imm(4, 0, 0, 99),
            imm(4, 0, 0, 23) | 0x80,
            imm(4, 0, 0, 29),
            0,
        ],
    );
    engine.start(0, 1).unwrap();
    let mut device = Device::default();
    engine.execute(0, &mut device).unwrap();
    assert_eq!(device.writes, vec![(0x180, 17), (0x184, 23), (0x188, 29)]);
}

#[test]
fn macro_policy_controls_carry_until_rebinding() {
    for jit in [true, false] {
        for (alu, a, b, carries) in [
            (0, 0x80000000, 0, [0, 1]),
            (0, 0x80000000, 0x80000000, [1, 1]),
            (2, 0x80000000, 0, [1, 0]),
            (2, 0, 0x80000000, [0, 1]),
        ] {
            let mut engine = MacroEngine::new(jinnxd_gpu::GpuArchitecture::Maxwell);
            engine.set_jit_enabled(jit);
            let arithmetic = alu << 17 | 3 << 14 | 1 << 11 | 4 << 8 | 1 << 4;
            let send_carry = 1 << 17 | 5 << 8 | 4 << 4 | 0x80;
            upload(
                &mut engine,
                &[
                    imm(2, 2, 0, 0x1060),
                    imm(0, 3, 0, 0),
                    arithmetic,
                    send_carry,
                    imm(1, 0, 0, 0),
                    0,
                ],
            );
            engine.start(0, a).unwrap();
            engine.argument(0, 0x1000, b).unwrap();
            let mut device = Device::default();
            engine.execute(0, &mut device).unwrap();
            assert_eq!(
                device.writes,
                vec![(0x180, carries[usize::from(!jit)])],
                "jit {jit}, alu {alu} operands {a:x}, {b:x}"
            );
        }
    }
    for jit in [true, false] {
        let mut engine = MacroEngine::new(jinnxd_gpu::GpuArchitecture::Maxwell);
        engine.set_jit_enabled(jit);
        engine.set_hle_enabled(false, false);
        upload(
            &mut engine,
            &[imm(2, 2, 0, 0x1060), imm(4, 3, 1, 1) | 0x80, 0, 0],
        );
        let mut device = Device::default();
        engine.start(0, 10).unwrap();
        engine.execute(0, &mut device).unwrap();
        engine.write_upload(0x114, 1).unwrap();
        engine.write_upload(0x118, imm(4, 3, 1, 2) | 0x80).unwrap();
        // Executor selection lasts until the entry is rebound.
        engine.set_jit_enabled(!jit);
        engine.start(0, 10).unwrap();
        engine.execute(0, &mut device).unwrap();
        assert_eq!(
            device.writes,
            [(0x180, 11), (0x180, if jit { 11 } else { 12 })]
        );
    }
}

#[test]
fn macro_start_selects_policy_and_execute_captures_code() {
    for jit in [true, false] {
        let mut engine = MacroEngine::new(jinnxd_gpu::GpuArchitecture::Maxwell);
        engine.set_hle_enabled(false, false);
        engine.set_jit_enabled(jit);
        upload(
            &mut engine,
            &[imm(2, 0, 0, 0x1060), imm(4, 0, 1, 1) | 0x80, 0, 0],
        );
        engine.start(0, 10).unwrap();
        // Start selects the execution policy; the first JIT execution compiles
        // the uploaded code.
        engine.set_jit_enabled(!jit);
        engine.write_upload(0x114, 1).unwrap();
        engine.write_upload(0x118, imm(4, 0, 1, 2) | 0x80).unwrap();
        let mut device = Device::default();
        engine.execute(0, &mut device).unwrap();
        engine.write_upload(0x114, 1).unwrap();
        engine.write_upload(0x118, imm(4, 0, 1, 3) | 0x80).unwrap();
        engine.start(0, 20).unwrap();
        engine.execute(0, &mut device).unwrap();
        assert_eq!(
            device.writes,
            [(0x180, 12), (0x180, if jit { 22 } else { 23 })],
            "strategy selected with jit={jit}"
        );
        // Rebinding selects a fresh executor using the current policy/code.
        engine.write_upload(0x11c, 0).unwrap();
        engine.write_upload(0x120, 0).unwrap();
        engine.start(0, 30).unwrap();
        engine.execute(0, &mut device).unwrap();
        assert_eq!(device.writes.last(), Some(&(0x180, 33)));
    }
}

#[test]
fn reused_interpreter_resets_registers_for_each_call() {
    let mut engine = MacroEngine::new(jinnxd_gpu::GpuArchitecture::Maxwell);
    engine.set_hle_enabled(false, false);
    engine.set_jit_enabled(false);
    upload(
        &mut engine,
        &[
            imm(2, 0, 0, 0x1060),
            imm(4, 0, 2, 0),
            imm(1, 2, 1, 0),
            imm(4, 0, 2, 0) | 0x80,
            imm(1, 0, 0, 0),
            0,
        ],
    );
    let mut device = Device::default();
    for argument in [7, 11] {
        engine.start(0, argument).unwrap();
        engine.execute(0, &mut device).unwrap();
    }
    assert_eq!(
        device.writes,
        [(0x180, 0), (0x184, 7), (0x180, 0), (0x184, 11)]
    );
}
