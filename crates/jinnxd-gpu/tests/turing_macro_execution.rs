//! Turing macro programs, encoded with NVIDIA's MME64 field layout, run
//! through the macro engine against a recording device.
#[path = "turing_macro_execution/hle.rs"]
mod hle;
#[path = "common/turing.rs"]
mod turing;
use jinnxd_gpu::{GpuArchitecture, MacroDevice, MacroEngine, MacroError};
use std::collections::HashMap;
use turing::*;

/// Records method writes, answers a register read with a value derived
/// from its offset, and holds guest words by GPU address.
#[derive(Default)]
struct Device {
    writes: Vec<(u32, u32)>,
    memory: HashMap<u64, u32>,
}
fn state(offset: u32) -> u32 {
    offset ^ 0x5a00_0000
}
impl MacroDevice for Device {
    type Error = MacroError;
    fn read(&mut self, offset: u32) -> Result<u32, MacroError> {
        Ok(state(offset))
    }
    fn write(&mut self, offset: u32, value: u32) -> Result<(), MacroError> {
        self.writes.push((offset, value));
        Ok(())
    }
    fn dma_read(&mut self, address: u64, words: &mut [u32]) -> Result<(), MacroError> {
        for (index, word) in words.iter_mut().enumerate() {
            *word = self.memory[&(address + 4 * index as u64)];
        }
        Ok(())
    }
    fn dma_write(&mut self, address: u64, words: &[u32]) -> Result<(), MacroError> {
        for (index, &word) in words.iter().enumerate() {
            self.memory.insert(address + 4 * index as u64, word);
        }
        Ok(())
    }
}

/// An Ampere macro engine with `groups` uploaded as macro 0.
fn engine(groups: &[Group]) -> MacroEngine {
    let mut engine = MacroEngine::new(GpuArchitecture::Ampere);
    engine.write_upload(0x114, 0).unwrap();
    for word in program(groups) {
        engine.write_upload(0x118, word).unwrap();
    }
    engine.write_upload(0x11c, 0).unwrap();
    engine.write_upload(0x120, 0).unwrap();
    engine
}
/// Calls macro 0 with `parameters`, the first as the CALL_MME_MACRO value.
fn call(
    engine: &mut MacroEngine,
    parameters: &[u32],
    device: &mut Device,
) -> Result<(), MacroError> {
    call_macro(engine, 0, parameters, device)
}
/// Calls macro `index` with `parameters`, the first as the CALL_MME_MACRO
/// value.
fn call_macro(
    engine: &mut MacroEngine,
    index: u8,
    parameters: &[u32],
    device: &mut impl MacroDevice<Error = MacroError>,
) -> Result<(), MacroError> {
    engine
        .start(index, parameters.first().copied().unwrap_or(0))
        .unwrap();
    for &parameter in parameters.iter().skip(1) {
        engine.argument(index, 0, parameter).unwrap();
    }
    engine.execute(index, device)
}
fn run(groups: &[Group], parameters: &[u32]) -> Result<Vec<(u32, u32)>, MacroError> {
    let mut device = Device::default();
    call(&mut engine(groups), parameters, &mut device).map(|()| device.writes)
}
/// Loads the next two parameters into `first` and `second`.
fn load2(first: u32, second: u32) -> Group {
    Group {
        alu: [alu(ADD, first, LOAD0, ZERO), alu(ADD, second, LOAD1, ZERO)],
        ..GROUP
    }
}
fn pair(first: Alu, second: Alu) -> Group {
    Group {
        alu: [first, second],
        ..GROUP
    }
}

#[test]
fn carry_pairs_chain_64_bit_arithmetic() {
    let x: u64 = 0x0000_0596_8000_8650;
    let y: u64 = 0x0000_0836_8000_a8f6;
    let mut groups = vec![load2(0, 1), load2(2, 3)];
    for (first, second) in [(ADD, ADDC), (SUB, SUBB), (MUL, MULH), (MULU, MULH)] {
        let high = if second == MULH {
            alu(MULH, 5, ZERO, ZERO)
        } else {
            alu(second, 5, 1, 3)
        };
        groups.extend([
            pair(alu(first, 4, 0, 2), high),
            emit(0x100, 4),
            emit(0x100, 5),
        ]);
    }
    let words = |value: u64| [value as u32, (value >> 32) as u32];
    let (low_x, low_y) = (x as u32, y as u32);
    let expected: Vec<u32> = [
        words(x.wrapping_add(y)),
        words(x.wrapping_sub(y)),
        words((i64::from(low_x as i32) * i64::from(low_y as i32)) as u64),
        words(u64::from(low_x) * u64::from(low_y)),
    ]
    .concat();
    let parameters = [x as u32, (x >> 32) as u32, y as u32, (y >> 32) as u32];
    let writes = run(&groups, &parameters).unwrap();
    assert_eq!(
        writes.iter().map(|&(_, value)| value).collect::<Vec<_>>(),
        expected
    );
}

/// The operations whose result depends on a convention: the shift count's
/// width, signedness, the `MERGE` fields and the all-ones truth value.
#[test]
fn shifts_compares_and_merge_follow_the_simulator() {
    let x = 0x8c40_6fe0u32;
    let y = 0x00ff_f0c0u32;
    let shift = 51;
    let merge = 12 << 10 | 8 << 5 | 20;
    let cases = [
        (SRA, 2, 0, ((x as i32) >> (shift & 31)) as u32),
        (
            MERGE,
            1,
            merge,
            (x & !(0xff << 12)) | ((y >> 20) & 0xff) << 12,
        ),
        (SLT, 1, 0, u32::MAX),
        (SLTU, 1, 0, 0),
        (SLE, 0, 0, u32::MAX),
    ];
    let mut groups = vec![load2(0, 1), pair(alu(ADD, 2, LOAD0, ZERO), NOP)];
    for (op, second, immediate, _) in cases {
        groups.push(Group {
            alu: [alu(op, ZERO, 0, second), NOP],
            imm: [immediate, 0x40],
            out: [(OUT_IMMED1, OUT_ALU0), (0, 0)],
            ..GROUP
        });
    }
    let writes = run(&groups, &[x, y, shift]).unwrap();
    let expected: Vec<_> = cases.iter().map(|&(.., value)| (0x100, value)).collect();
    assert_eq!(writes, expected);
}

/// Both ALUs read their operands before either writes: ALU 1 reads R0 as
/// it was before ALU 0 overwrote it.
#[test]
fn alus_read_their_operands_before_either_writes() {
    let groups = [
        pair(alu(ADD, 0, LOAD0, ZERO), NOP),
        Group {
            imm: [2, 0],
            ..pair(alu(ADD, 0, 0, IMMED), alu(ADD, 1, 0, ZERO))
        },
        emit(0x100, 1),
        emit(0x104, 0),
    ];
    assert_eq!(run(&groups, &[5]), Ok(vec![(0x100, 5), (0x104, 7)]));
}

#[test]
fn state_reads_the_class_registers_at_the_operand_sum() {
    let groups = [
        pair(alu(ADD, 0, LOAD0, ZERO), NOP),
        Group {
            alu: [alu(STATE, ZERO, 0, IMMED), NOP],
            imm: [0x123, 0x40],
            out: [(OUT_IMMED1, OUT_ALU0), (0, 0)],
            ..GROUP
        },
    ];
    assert_eq!(run(&groups, &[1]), Ok(vec![(0x100, state(0x124 * 4))]));
    let both = [pair(alu(STATE, 0, ZERO, ZERO), alu(STATE, 1, ZERO, ZERO))];
    assert!(matches!(
        run(&both, &[]),
        Err(MacroError::InvalidInstruction(_))
    ));
}

#[test]
fn data_ram_keeps_words_across_calls_and_bounds_them() {
    let mut device = Device::default();
    let mut writer = engine(&[Group {
        alu: [alu(DWRITE, ZERO, IMMED, LOAD0), NOP],
        imm: [0xbff, 0],
        ..GROUP
    }]);
    call(&mut writer, &[0x1234_5678], &mut device).unwrap();
    // A later program in the same engine reads the word back.
    writer.write_upload(0x114, 0).unwrap();
    for word in program(&[
        Group {
            imm: [0xbff, 0],
            ..pair(alu(DREAD, 0, IMMED, ZERO), NOP)
        },
        emit(0x100, 0),
    ]) {
        writer.write_upload(0x118, word).unwrap();
    }
    call(&mut writer, &[], &mut device).unwrap();
    assert_eq!(device.writes, [(0x100, 0x1234_5678)]);
    let past = [Group {
        alu: [alu(DWRITE, ZERO, IMMED, ZERO), NOP],
        imm: [0xc00, 0],
        ..GROUP
    }];
    assert_eq!(
        run(&past, &[]),
        Err(MacroError::DataRamRange {
            word: 0xc00,
            count: 1
        })
    );
}

#[test]
fn predicate_modes_enable_alus_and_outputs() {
    let modes = [
        "UUUU", "TTTT", "FFFF", "TTUU", "FFUU", "TFUU", "TUUU", "FUUU", "UUTT", "UUTF", "UUTU",
        "UUFT", "UUFF", "UUFU", "UUUT", "UUUF",
    ];
    for (mode, letters) in modes.iter().enumerate() {
        for predicate in [0, 7] {
            let conditional = |group: Group| Group {
                mode: mode as u32,
                predicate: 0,
                ..group
            };
            let groups = [
                Group {
                    imm: [0, 100],
                    ..pair(alu(ADD, 0, LOAD0, ZERO), alu(ADD, 1, IMMED, ZERO))
                },
                Group {
                    imm: [200, 0],
                    ..pair(alu(ADD, 2, IMMED, ZERO), NOP)
                },
                conditional(Group {
                    imm: [1, 2],
                    ..pair(alu(ADD, 1, IMMED, ZERO), alu(ADD, 2, IMMED, ZERO))
                }),
                conditional(Group {
                    imm: [0x40, 0x41],
                    out: [(OUT_IMMED0, OUT_IMMED1), (OUT_IMMED1, OUT_IMMED0)],
                    ..GROUP
                }),
                emit(0x200, 1),
                emit(0x204, 2),
            ];
            let runs = |slot: usize| match letters.as_bytes()[slot] {
                b'U' => true,
                b'T' => predicate == 0,
                _ => predicate != 0,
            };
            let mut expected = Vec::new();
            if runs(2) {
                expected.push((0x100, 0x41));
            }
            if runs(3) {
                expected.push((0x104, 0x40));
            }
            expected.push((0x200, if runs(0) { 1 } else { 100 }));
            expected.push((0x204, if runs(1) { 2 } else { 200 }));
            assert_eq!(
                run(&groups, &[predicate]),
                Ok(expected),
                "{letters} {predicate}"
            );
        }
    }
}

#[test]
fn loops_jumps_and_branches_choose_the_next_group() {
    let jump = |op: u32, register: u32, expected: bool, offset: i16, compared: u16| Group {
        alu: [alu(op, ZERO, register, IMMEDPAIR), NOP],
        imm: [
            (offset as u16 & 0x1fff) | if expected { 0x8000 } else { 0 },
            compared,
        ],
        ..GROUP
    };
    let groups = [
        pair(alu(ADD, 0, LOAD0, ZERO), alu(ADD, 1, ZERO, ZERO)),
        Group {
            imm: [0x8000 | 2, 0],
            ..pair(alu(JAL, ZERO, ZERO, ZERO), NOP)
        },
        Group {
            imm: [99, 0],
            ..pair(alu(ADD, 1, IMMED, ZERO), NOP)
        },
        jump(BEQ, 0, true, 2, 5),
        Group {
            imm: [1000, 0],
            ..pair(alu(ADD, 1, 1, IMMED), NOP)
        },
        jump(BLT, 0, true, 2, 3),
        jump(BLTU, 0, true, 2, 3),
        jump(BLE, 0, false, 2, 5),
        Group {
            imm: [1, 0],
            ..pair(alu(ADD, 1, 1, IMMED), NOP)
        },
        // Counts R1 up to 4 with a backward branch.
        jump(BLEU, 1, true, -1, 3),
        emit(0x100, 1),
        jump(BEQ, 0, true, 0x1000, 5),
        emit(0x104, 0),
    ];
    assert_eq!(run(&groups, &[5]), Ok(vec![(0x100, 4)]));
    let looped = [
        pair(alu(ADD, 1, ZERO, ZERO), NOP),
        Group {
            imm: [3, 0],
            ..pair(alu(LOOP, ZERO, LOAD0, ZERO), NOP)
        },
        Group {
            imm: [1, 0],
            ..pair(alu(ADD, 1, 1, IMMED), NOP)
        },
        Group {
            imm: [10, 0],
            ..pair(alu(ADD, 1, 1, IMMED), NOP)
        },
        emit(0x100, 1),
    ];
    // A zero count skips the body; a count of three runs it three times.
    assert_eq!(run(&looped, &[0]), Ok(vec![(0x100, 0)]));
    assert_eq!(run(&looped, &[3]), Ok(vec![(0x100, 33)]));
    // A taken back edge with bit 14 cancels its group's end flag, so the
    // count reaches three before the end flag takes effect.
    let back_edge = [
        pair(alu(ADD, 1, ZERO, ZERO), NOP),
        Group {
            imm: [1, 0],
            ..pair(alu(ADD, 1, 1, IMMED), NOP)
        },
        Group {
            end_next: true,
            imm: [0x8000 | 0x4000 | (-1i16 as u16 & 0x1fff), 3],
            ..pair(alu(BLTU, ZERO, 1, IMMEDPAIR), NOP)
        },
        emit(0x100, 1),
    ];
    assert_eq!(run(&back_edge, &[]), Ok(vec![(0x100, 3)]));
}

#[test]
fn outputs_select_methods_increments_and_immediates() {
    let groups = [
        Group {
            imm: [1 << 12 | 0x60, 0xa5],
            out: [(OUT_IMMED0, OUT_IMMED1), (0, OUT_IMMED0)],
            ..GROUP
        },
        Group {
            imm: [0x1234, 0xf123],
            out: [(0, OUT_IMMEDHIGH1), (0, OUT_IMMED32)],
            ..GROUP
        },
        Group {
            out: [(0, OUT_LOAD0), (0, OUT_LOAD1)],
            ..GROUP
        },
        Group {
            imm: [2 << 12 | 0x80, 0x33],
            out: [(OUT_ALU0, OUT_ALU1), (0, OUT_IMMEDHIGH0)],
            ..pair(alu(ADD, ZERO, IMMED, ZERO), alu(ADD, ZERO, IMMED32, ZERO))
        },
    ];
    assert_eq!(
        run(&groups, &[7, 8]),
        Ok(vec![
            (0x180, 0xa5),
            (0x184, 1 << 12 | 0x60),
            (0x188, 0xf),
            (0x18c, 0x1234_f123),
            (0x190, 7),
            (0x194, 8),
            (0x200, 0x2080_0033),
            (0x208, 2),
        ])
    );
    let unselected = Group {
        imm: [1, 0],
        out: [(0, OUT_IMMED0), (0, 0)],
        ..GROUP
    };
    assert_eq!(
        run(&[unselected], &[]),
        Err(MacroError::NoMethod(unselected.encode()[0]))
    );
}

/// A FIFOed read needs no `SET_MME_DATA_FIFO_CONFIG` first: Mario Kart
/// World reads into the FIFO without one.
#[test]
fn load_barrier_delivers_fifoed_reads_before_parameters() {
    let mut device = Device::default();
    device
        .memory
        .extend([(0x1_0000_2000, 11), (0x1_0000_2004, 12)]);
    let mut engine = engine(&[
        send(0x550, 1),
        send(0x554, 0x2000),
        send(0x560, 2),
        Group {
            imm: [0x1000, 1],
            ..pair(alu(EXTENDED, ZERO, IMMED, IMMEDPAIR), NOP)
        },
        Group {
            imm: [0x40, 0x41],
            out: [(OUT_IMMED0, OUT_LOAD0), (OUT_IMMED1, OUT_LOAD1)],
            ..GROUP
        },
        Group {
            imm: [0x42, 0],
            out: [(OUT_IMMED0, OUT_LOAD0), (0, 0)],
            ..GROUP
        },
    ]);
    call(&mut engine, &[3], &mut device).unwrap();
    assert_eq!(
        device.writes,
        [
            (0x550, 1),
            (0x554, 0x2000),
            (0x560, 2),
            (0x100, 11),
            (0x104, 12),
            (0x108, 3),
        ]
    );
}

/// Mario Kart World's program binding macro ends after two of its five
/// parameters when the bank already holds the program; the next call loads
/// its own parameters, not the three left over.
#[test]
fn a_call_drops_the_parameters_its_macro_left_unread() {
    let mut device = Device::default();
    let mut parameters = engine(&[emit(0x100, LOAD0), emit(0x104, LOAD0)]);
    call(&mut parameters, &[1, 2, 3], &mut device).unwrap();
    call(&mut parameters, &[4, 5], &mut device).unwrap();
    assert_eq!(
        device.writes,
        [(0x100, 1), (0x104, 2), (0x100, 4), (0x104, 5)]
    );
    // A loadable FIFOed word left unread goes with its call; a word that
    // has not reached a barrier waits for the next call's.
    let mut device = Device::default();
    device.memory.extend([
        (0x1_0000_2000, 11),
        (0x1_0000_2004, 12),
        (0x1_0000_2008, 13),
    ]);
    let barrier = Group {
        imm: [0x1000, 1],
        ..pair(alu(EXTENDED, ZERO, IMMED, IMMEDPAIR), NOP)
    };
    let mut fifoed = engine(&[
        send(0x550, 1),
        send(0x554, 0x2000),
        send(0x560, 2),
        barrier,
        emit(0x100, LOAD0),
        send(0x554, 0x2008),
        send(0x560, 1),
    ]);
    call(&mut fifoed, &[], &mut device).unwrap();
    fifoed.write_upload(0x114, 0).unwrap();
    for word in program(&[barrier, emit(0x104, LOAD0), emit(0x108, LOAD0)]) {
        fifoed.write_upload(0x118, word).unwrap();
    }
    call(&mut fifoed, &[7], &mut device).unwrap();
    assert_eq!(
        device.writes[device.writes.len() - 2..],
        [(0x104, 13), (0x108, 7)]
    );
}

#[test]
fn dma_methods_copy_between_guest_memory_and_data_ram() {
    let mut device = Device::default();
    device.memory.extend([(0x3000, 21), (0x3004, 22)]);
    let mut engine = engine(&[
        send(0x554, 0x3000),
        send(0x558, 0x10),
        send(0x55c, 2),
        send(0x558, 0x20),
        send(0x570, 0x77),
        send(0x558, 0x10),
        send(0x554, 0x4000),
        send(0x564, 2),
        Group {
            imm: [0x20, 0],
            ..pair(alu(DREAD, 0, IMMED, ZERO), NOP)
        },
        emit(0x100, 0),
    ]);
    call(&mut engine, &[], &mut device).unwrap();
    assert_eq!(device.writes.last(), Some(&(0x100, 0x77)));
    assert_eq!(
        (device.memory.get(&0x4000), device.memory.get(&0x4004)),
        (Some(&21), Some(&22))
    );
}

#[test]
fn macro_memory_failures_are_typed() {
    for (groups, error) in [
        (vec![send(0x574, 5)], MacroError::LoadFifoSize(5)),
        (
            vec![send(0x574, 0), send(0x560, 1)],
            MacroError::LoadFifoOverflow {
                queued: 0,
                requested: 1,
                capacity: 0,
            },
        ),
        (
            vec![send(0x568, 0)],
            MacroError::UnsupportedMethod {
                offset: 0x568,
                value: 0,
            },
        ),
        (
            vec![send(0x558, 0xbff), send(0x55c, 2)],
            MacroError::DataRamRange {
                word: 0xbff,
                count: 2,
            },
        ),
        (
            vec![send(0x554, 2), send(0x55c, 1)],
            MacroError::DmaAlignment(2),
        ),
    ] {
        assert_eq!(run(&groups, &[]), Err(error));
    }
}

#[test]
fn malformed_programs_fail_with_typed_errors() {
    let invalid = |group: Group| {
        (
            vec![group],
            MacroError::InvalidInstruction(group.encode()[0]),
        )
    };
    for (groups, error) in [
        (vec![load2(0, 1)], MacroError::MissingArgument),
        (vec![emit(0x100, 3)], MacroError::UnwrittenRegister(3)),
        (
            vec![send(0x118, 1)],
            MacroError::UnsupportedMethod {
                offset: 0x118,
                value: 1,
            },
        ),
        (
            vec![pair(alu(CLZ, ZERO, ZERO, ZERO), NOP)],
            MacroError::LeadingZerosOfZero(pair(alu(CLZ, ZERO, ZERO, ZERO), NOP).encode()[0]),
        ),
        (
            vec![Group {
                imm: [0x9fff, 0],
                ..pair(alu(BEQ, ZERO, ZERO, ZERO), NOP)
            }],
            MacroError::InvalidCodeAddress,
        ),
        invalid(pair(alu(ADDC, 0, ZERO, ZERO), NOP)),
        invalid(pair(alu(SUB, 0, ZERO, ZERO), alu(ADDC, 1, ZERO, ZERO))),
        invalid(pair(NOP, alu(MULH, 1, ZERO, ZERO))),
        invalid(Group {
            imm: [2, 0],
            ..pair(alu(JAL, ZERO, ZERO, ZERO), NOP)
        }),
        invalid(Group {
            imm: [0, 0x8002],
            ..pair(NOP, alu(JAL, ZERO, ZERO, ZERO))
        }),
        invalid(Group {
            imm: [1, 0],
            ..pair(alu(LOOP, ZERO, ZERO, ZERO), NOP)
        }),
        invalid(Group {
            imm: [33 << 10, 0],
            ..pair(alu(MERGE, 0, ZERO, ZERO), NOP)
        }),
        invalid(Group {
            out: [(0, OUT_LOAD1), (0, 0)],
            ..GROUP
        }),
        invalid(Group {
            imm: [1, 0],
            ..pair(alu(EXTENDED, ZERO, IMMED, ZERO), NOP)
        }),
        invalid(Group {
            mode: 1,
            predicate: IMMED,
            ..GROUP
        }),
        invalid(pair(alu(ADD, IMMED, ZERO, ZERO), NOP)),
    ] {
        assert_eq!(run(&groups, &[0]), Err(error));
    }
}

#[test]
fn uploads_and_bindings_refresh_compiled_instructions() {
    for jit in [false, true] {
        let mut engine = engine(&[send(0x100, 1)]);
        engine.set_jit_enabled(jit);
        let mut device = Device::default();
        call(&mut engine, &[], &mut device).unwrap();
        engine.write_upload(0x114, 0).unwrap();
        for word in program(&[send(0x100, 2)]) {
            engine.write_upload(0x118, word).unwrap();
        }
        call(&mut engine, &[], &mut device).unwrap();
        engine.write_upload(0x114, 4).unwrap();
        for word in program(&[send(0x100, 3)]) {
            engine.write_upload(0x118, word).unwrap();
        }
        engine.write_upload(0x11c, 0).unwrap();
        engine.write_upload(0x120, 4).unwrap();
        call(&mut engine, &[], &mut device).unwrap();
        assert_eq!(device.writes, [(0x100, 1), (0x100, 2), (0x100, 3)]);
    }
}

#[test]
fn callback_errors_and_panics_return_through_native_frames() {
    #[derive(Default)]
    struct FailingDevice(u32);
    impl MacroDevice for FailingDevice {
        type Error = MacroError;
        fn read(&mut self, _: u32) -> Result<u32, MacroError> {
            unreachable!("the program only writes");
        }
        fn write(&mut self, _: u32, _: u32) -> Result<(), MacroError> {
            self.0 += 1;
            let _ = std::backtrace::Backtrace::force_capture();
            match self.0 {
                1 => Err(MacroError::DmaUnavailable),
                2 => panic!("device callback failed"),
                _ => Ok(()),
            }
        }
    }
    let mut engine = engine(&[send(0x100, 7)]);
    let mut device = FailingDevice::default();
    engine.start(0, 0).unwrap();
    assert_eq!(
        engine.execute(0, &mut device),
        Err(MacroError::DmaUnavailable)
    );
    engine.start(0, 0).unwrap();
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            engine.execute(0, &mut device)
        }))
        .is_err()
    );
    engine.start(0, 0).unwrap();
    engine.execute(0, &mut device).unwrap();
    assert_eq!(device.0, 3);
}

#[test]
fn entry_points_share_instruction_ram() {
    for jit in [false, true] {
        let mut engine = engine(&[send(0x100, 9)]);
        engine.set_jit_enabled(jit);
        engine.write_upload(0x114, 2).unwrap();
        let branch = Group {
            imm: [0x8000 | (-2i16 as u16 & 0x1fff), 0],
            ..pair(alu(BEQ, ZERO, ZERO, ZERO), NOP)
        };
        for word in branch.encode() {
            engine.write_upload(0x118, word).unwrap();
        }
        engine.write_upload(0x11c, 0).unwrap();
        engine.write_upload(0x120, 2).unwrap();
        let mut device = Device::default();
        call(&mut engine, &[], &mut device).unwrap();
        assert_eq!(device.writes, [(0x100, 9)]);
    }
}

#[test]
fn invalid_bound_entries_fault_only_when_called() {
    let mut engine = engine(&[send(0x100, 9)]);
    let invalid = pair(alu(ADD, IMMED, ZERO, ZERO), NOP);
    engine.write_upload(0x114, 4).unwrap();
    for word in program(&[invalid]) {
        engine.write_upload(0x118, word).unwrap();
    }
    engine.write_upload(0x11c, 1).unwrap();
    engine.write_upload(0x120, 4).unwrap();
    let mut device = Device::default();
    call(&mut engine, &[], &mut device).unwrap();
    assert_eq!(device.writes, [(0x100, 9)]);
    engine.start(1, 0).unwrap();
    assert_eq!(
        engine.execute(1, &mut device),
        Err(MacroError::InvalidInstruction(invalid.encode()[0]))
    );
}

/// Random programs give the native compiler's group linking, end flags,
/// loop back edges, native loads, data RAM accesses and macro memory
/// methods the interpreter's writes and errors. Jumps go forward except
/// branches back, which a counter that only the prologue writes bounds, so
/// every run ends.
#[test]
fn native_programs_match_the_interpreter() {
    let mut random = Random(0x9e37_79b9_7f4a_7c15);
    let mut errors = Vec::new();
    for case in 0..2000 {
        let mut groups = random.prologue();
        let length = PROLOGUE + 2 + random.below(10) as usize;
        // Macro 1 starts mid-program, with no register written and no
        // method selected; its first group writes two registers.
        let second = PROLOGUE + random.below((length - PROLOGUE) as u32) as usize;
        let mut loop_ends = Vec::new();
        while groups.len() < length {
            let pc = groups.len();
            if pc == second {
                groups.push(Group {
                    imm: [random.below(4) as u16, random.below(4) as u16],
                    ..pair(alu(ADD, 0, IMMED, ZERO), alu(ADD, 1, IMMED, ZERO))
                });
                continue;
            }
            let group = random.group(pc, loop_ends.contains(&pc));
            if group.alu[0].op == LOOP {
                loop_ends.push(pc + usize::from(group.imm[0]) - 1);
            }
            groups.push(group);
        }
        // Exits that no forward jump passes keep the compiled groups out of
        // the empty instruction RAM after the program.
        let exit = Group {
            imm: [0x8000 | 0x1000, 0],
            ..pair(alu(BEQ, ZERO, ZERO, ZERO), NOP)
        };
        groups.extend([exit; 4]);
        let parameters: Vec<u32> = (0..3 + random.below(6)).map(|_| random.below(5)).collect();
        let [interpreted, native] = [false, true].map(|jit| {
            let mut engine = engine(&groups);
            engine.write_upload(0x11c, 1).unwrap();
            engine.write_upload(0x120, second as u32).unwrap();
            engine.set_jit_enabled(jit);
            let mut guest = Guest::default();
            let results =
                [0, 1, 0].map(|index| call_macro(&mut engine, index, &parameters, &mut guest));
            (results, guest.0)
        });
        assert_eq!(interpreted, native, "case {case}");
        errors.extend(native.0.into_iter().filter_map(Result::err));
    }
    // Some call ends in each fault the programs aim at.
    for expected in [
        MacroError::UnwrittenRegister(0),
        MacroError::NoMethod(0),
        MacroError::MissingArgument,
        MacroError::InvalidCodeAddress,
        MacroError::InvalidInstruction(0),
        MacroError::DataRamRange { word: 0, count: 0 },
        MacroError::DmaAlignment(0),
    ] {
        let kind = std::mem::discriminant(&expected);
        assert!(
            errors
                .iter()
                .any(|error| std::mem::discriminant(error) == kind),
            "no case fails with {expected:?}"
        );
    }
}

/// Records method writes and guest memory writes, answers a register read
/// with a value derived from its offset, and answers every guest address
/// with a word below 8, so that a FIFOed `LOOP` count stays small.
#[derive(Default)]
struct Guest(Vec<(u32, u32)>);
impl MacroDevice for Guest {
    type Error = MacroError;
    fn read(&mut self, offset: u32) -> Result<u32, MacroError> {
        Ok(state(offset))
    }
    fn write(&mut self, offset: u32, value: u32) -> Result<(), MacroError> {
        self.0.push((offset, value));
        Ok(())
    }
    fn dma_read(&mut self, address: u64, words: &mut [u32]) -> Result<(), MacroError> {
        for (index, word) in words.iter_mut().enumerate() {
            *word = (address as u32 >> 2).wrapping_add(index as u32) & 7;
        }
        Ok(())
    }
    fn dma_write(&mut self, address: u64, words: &[u32]) -> Result<(), MacroError> {
        self.0
            .extend(words.iter().map(|&word| (address as u32, word)));
        Ok(())
    }
}

/// The groups of `Random::prologue`.
const PROLOGUE: usize = 4;
/// The branch-back counter, which only the prologue writes.
const COUNTER: u32 = 3;
/// The registers holding the load barrier's `EXTENDED` operands, 0x1000
/// and 1; only the prologue writes them.
const BARRIER: [u32; 2] = [4, 5];

/// A xorshift generator of test programs.
struct Random(u64);
impl Random {
    fn below(&mut self, bound: u32) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % u64::from(bound)) as u32
    }
    fn pick(&mut self, values: &[u32]) -> u32 {
        values[self.below(values.len() as u32) as usize]
    }
    /// Writes registers 0 to 2 and the counter with values below 4, the
    /// barrier operands, and most often selects a method.
    fn prologue(&mut self) -> Vec<Group> {
        let [low, high] = BARRIER;
        vec![
            Group {
                imm: [self.below(4) as u16, self.below(4) as u16],
                ..pair(alu(ADD, 0, IMMED, ZERO), alu(ADD, 1, IMMED, ZERO))
            },
            Group {
                imm: [self.below(4) as u16, self.below(4) as u16],
                ..pair(alu(ADD, 2, IMMED, ZERO), alu(ADD, COUNTER, IMMED, ZERO))
            },
            Group {
                imm: [0x1000, 1],
                ..pair(alu(ADD, low, IMMED, ZERO), alu(ADD, high, IMMED, ZERO))
            },
            Group {
                imm: [0, 0x40],
                out: [(if self.below(8) == 0 { 0 } else { OUT_IMMED1 }, 0), (0, 0)],
                ..GROUP
            },
        ]
    }
    fn source(&mut self) -> u32 {
        self.pick(&[0, 1, 2, 6, ZERO, IMMED, IMMEDPAIR, LOAD0, LOAD1])
    }
    fn arithmetic(&mut self) -> Alu {
        let op = self.pick(&[
            ADD, SUB, MUL, MULU, SRA, MERGE, SLT, SLTU, SLE, STATE, DREAD, DWRITE,
        ]);
        let destination = self.pick(&[0, 1, 2, 6, ZERO]);
        let mut alu = alu(op, destination, self.source(), self.source());
        match op {
            DREAD => alu.src[1] = ZERO,
            DWRITE => alu.dst = ZERO,
            _ => {}
        }
        alu
    }
    /// A method: one of the 3D class's low methods, a macro upload method,
    /// which fails, or a macro memory method; with an increment.
    fn method(&mut self) -> u16 {
        let method = match self.below(16) {
            0 => 0x45,
            1..4 => self.pick(&[0x155, 0x156, 0x157, 0x158, 0x159, 0x15c]),
            _ => 0x40 + self.below(5),
        };
        (method | self.below(4) << 12) as u16
    }
    /// A group at `pc` that follows the documented operand rules. Jumps
    /// and `JAL` go forward by up to three groups; a branch back goes to
    /// a group after the prologue and is taken while the counter, which
    /// it decrements, is positive, or goes before the program. A `LOOP`
    /// repeats the next one to three groups by its parameter. The last
    /// group of a `LOOP` body, a `loop_end`, is a branch and often has an
    /// end flag, so that the loop's back edge meets taken branches and
    /// cancelled end flags.
    fn group(&mut self, pc: usize, loop_end: bool) -> Group {
        const EMITS: [u32; 7] = [
            0,
            OUT_ALU0,
            OUT_ALU1,
            OUT_LOAD0,
            OUT_LOAD1,
            OUT_IMMED0,
            OUT_IMMED32,
        ];
        let mut group = Group {
            end_next: self.below(if loop_end { 2 } else { 8 }) == 0,
            mode: if self.below(3) == 0 {
                self.below(16)
            } else {
                0
            },
            predicate: self.below(3),
            alu: [self.arithmetic(), self.arithmetic()],
            imm: [self.below(0x8000) as u16, self.method()],
            out: [(0, 0); 2],
        };
        for index in 0..2 {
            group.out[index] = (self.pick(&[0, OUT_IMMED1]), self.pick(&EMITS));
        }
        let cancels = (self.below(2) as u16) << 14;
        let arm = if loop_end {
            self.pick(&[0, 4])
        } else {
            self.below(12)
        };
        match arm {
            0 => {
                let offset = if self.below(5) == 0 {
                    0x1000
                } else {
                    1 + self.below(3) as u16
                };
                let op = self.pick(&[BLT, BLTU, BLE, BLEU, BEQ]);
                group.alu[0] = alu(op, ZERO, self.source(), self.source());
                group.imm[0] = offset | (self.below(2) as u16) << 15 | cancels;
            }
            1 => {
                group.alu[0] = alu(LOOP, ZERO, LOAD0, ZERO);
                group.imm[0] = 2 + self.below(3) as u16;
            }
            2 => {
                group.alu[0] = alu(JAL, ZERO, ZERO, ZERO);
                group.imm[0] = 0x8000 | (1 + self.below(3) as u16);
            }
            3 => {
                let (first, second) = [(ADD, ADDC), (SUB, SUBB)][self.below(2) as usize];
                group.alu[0].op = first;
                let destination = self.pick(&[0, 1, ZERO]);
                group.alu[1] = alu(second, destination, self.source(), self.source());
            }
            4 => {
                // Both ALUs run, so each time the branch is taken the
                // counter falls.
                let back = if self.below(8) == 0 {
                    pc + 1 + self.below(3) as usize
                } else {
                    self.below((pc + 1 - PROLOGUE).min(4) as u32) as usize
                };
                group.mode = 0;
                group.alu = [
                    alu(BLT, ZERO, ZERO, COUNTER),
                    alu(SUB, COUNTER, COUNTER, BARRIER[1]),
                ];
                group.imm[0] = 0x8000 | (back as u16).wrapping_neg() & 0x1fff | cancels;
            }
            5 => {
                // A data RAM access at the end of the data RAM.
                let index = self.below(2) as usize;
                let address = 0xbfe + self.below(4) as u16;
                group.alu[index] = if self.below(2) == 0 {
                    alu(DREAD, self.pick(&[0, 1, 2, 6]), IMMED, ZERO)
                } else {
                    alu(DWRITE, ZERO, IMMED, self.source())
                };
                group.imm[index] = address;
            }
            6 | 7 => {
                // The load barrier, or rarely another `EXTENDED`, which
                // fails.
                let index = self.below(2) as usize;
                group.alu[index] = if self.below(8) == 0 {
                    alu(EXTENDED, ZERO, self.source(), self.source())
                } else {
                    alu(EXTENDED, ZERO, BARRIER[0], BARRIER[1])
                };
            }
            8 => {
                // FIFOed reads of one to three words.
                group.imm = [1 + self.below(3) as u16, 0x158];
                group.out[0] = (OUT_IMMED1, OUT_IMMED0);
            }
            _ => {}
        }
        if group.alu[0].op == STATE && group.alu[1].op == STATE {
            group.alu[1].op = ADD;
        }
        let uses = |group: &Group, source: u32, output: u32| {
            group.alu.iter().any(|alu| alu.src.contains(&source))
                || group.out.iter().any(|&(_, emit)| emit == output)
        };
        // LOAD1 pops a parameter only after LOAD0 does.
        if !uses(&group, LOAD0, OUT_LOAD0) {
            for source in group.alu.iter_mut().flat_map(|alu| &mut alu.src) {
                if *source == LOAD1 {
                    *source = LOAD0;
                }
            }
            for (_, emit) in &mut group.out {
                if *emit == OUT_LOAD1 {
                    *emit = OUT_LOAD0;
                }
            }
        }
        group
    }
}
