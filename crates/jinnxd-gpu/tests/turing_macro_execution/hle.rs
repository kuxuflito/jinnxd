//! Recognized Turing programs retain method ordering and persistent data RAM
//! through the channel macro engine's public boundary.
use super::turing::*;
use jinnxd_gpu::{GpuArchitecture, MacroDevice, MacroEngine, MacroError};

#[derive(Default)]
struct Device {
    writes: Vec<(u32, u32)>,
    inline_batches: Vec<usize>,
}
impl MacroDevice for Device {
    type Error = MacroError;
    fn read(&mut self, _: u32) -> Result<u32, MacroError> {
        unreachable!("these programs do not read class registers")
    }
    fn write(&mut self, offset: u32, value: u32) -> Result<(), MacroError> {
        self.writes.push((offset, value));
        Ok(())
    }
    fn write_inline_data(&mut self, words: &[u32]) -> Result<(), MacroError> {
        self.inline_batches.push(words.len());
        for &word in words {
            self.write(0x1b4, word)?;
        }
        Ok(())
    }
}

fn upload(engine: &mut MacroEngine, index: u32, start: u32, groups: &[Group]) {
    engine.write_upload(0x114, start).unwrap();
    for word in groups.iter().copied().flat_map(Group::encode) {
        engine.write_upload(0x118, word).unwrap();
    }
    engine.write_upload(0x11c, index).unwrap();
    engine.write_upload(0x120, start).unwrap();
}

fn call(
    engine: &mut MacroEngine,
    index: u8,
    parameters: &[u32],
    device: &mut Device,
) -> Result<(), MacroError> {
    engine.start(index, parameters[0]).unwrap();
    for &value in &parameters[1..] {
        engine.argument(index, 0, value).unwrap();
    }
    engine.execute(index, device)
}

fn data_ram_program(fill: bool) -> [Group; 7] {
    const SHIFT_RIGHT: u32 = 10;
    const AND: u32 = 12;
    [
        Group {
            alu: [
                alu(SHIFT_RIGHT, 1, LOAD0, IMMED),
                alu(AND, 2, LOAD0, IMMEDPAIR),
            ],
            imm: [1, 0],
            ..GROUP
        },
        Group {
            alu: [alu(ADD, 0, LOAD0, IMMED), alu(ADD, 4, LOAD0, IMMED)],
            imm: [0, 1],
            ..GROUP
        },
        Group {
            alu: [
                alu(LOOP, ZERO, 1, ZERO),
                if fill { alu(ADD, 3, LOAD0, IMMED) } else { NOP },
            ],
            imm: [3, 0],
            ..GROUP
        },
        Group {
            alu: [
                alu(DWRITE, ZERO, 0, if fill { 3 } else { LOAD0 }),
                alu(ADD, 0, 0, IMMED),
            ],
            imm: [0, 2],
            ..GROUP
        },
        Group {
            alu: [
                alu(DWRITE, ZERO, 4, if fill { 3 } else { LOAD0 }),
                alu(ADD, 4, 4, IMMED),
            ],
            imm: [0, 2],
            ..GROUP
        },
        if fill {
            Group {
                end_next: true,
                mode: 2,
                predicate: 2,
                alu: [alu(DWRITE, ZERO, 0, 3), NOP],
                ..GROUP
            }
        } else {
            Group {
                end_next: true,
                alu: [alu(BEQ, ZERO, 2, ZERO), NOP],
                imm: [0x9000, 0],
                ..GROUP
            }
        },
        if fill {
            GROUP
        } else {
            Group {
                alu: [alu(DWRITE, ZERO, 0, LOAD0), NOP],
                ..GROUP
            }
        },
    ]
}

fn zero_fill_program() -> [Group; 8] {
    const SHIFT_RIGHT: u32 = 10;
    let zeros = Group {
        out: [(0, OUT_IMMED0); 2],
        ..GROUP
    };
    [
        Group {
            alu: [alu(ADD, 0, LOAD0, ZERO), NOP],
            imm: [0x1060, 1],
            out: [(OUT_IMMED0, OUT_LOAD0), (0, OUT_IMMED1)],
            ..GROUP
        },
        Group {
            alu: [alu(SUB, 0, 0, IMMED), NOP],
            imm: [16, 0],
            out: [(0, OUT_LOAD0), (0, OUT_LOAD1)],
            ..GROUP
        },
        Group {
            alu: [alu(SHIFT_RIGHT, 0, 0, IMMED), NOP],
            imm: [3, 0x106c],
            out: [(OUT_IMMED1, 0), (0, 0)],
            ..GROUP
        },
        Group {
            imm: [0x1011, 0x6d],
            out: [(0, OUT_IMMED0), (OUT_IMMED1, 0)],
            ..GROUP
        },
        Group {
            alu: [alu(LOOP, ZERO, 0, ZERO), NOP],
            imm: [2, 0],
            ..GROUP
        },
        zeros,
        Group {
            end_next: true,
            ..zeros
        },
        zeros,
    ]
}

#[test]
fn data_ram_hle_preserves_prefixes_and_missing_loads() {
    let mut engine = MacroEngine::new(GpuArchitecture::Ampere);
    upload(&mut engine, 0, 0, &data_ram_program(false));
    upload(&mut engine, 1, 16, &data_ram_program(true));
    let mut readout = Vec::new();
    for word in [0x20, 0x21, 0x22, 0xbfe, 0xbff] {
        readout.push(Group {
            alu: [alu(DREAD, 0, IMMED, ZERO), NOP],
            imm: [word, 0],
            ..GROUP
        });
        readout.push(emit(0x100, 0));
    }
    readout.last_mut().unwrap().end_next = true;
    readout.push(GROUP);
    upload(&mut engine, 2, 32, &readout);
    let mut device = Device::default();
    assert_eq!(
        call(&mut engine, 0, &[3, 0x20, 11, 12], &mut device),
        Err(MacroError::MissingArgument)
    );
    assert_eq!(
        call(&mut engine, 1, &[0, u32::MAX], &mut device),
        Err(MacroError::MissingArgument)
    );
    assert_eq!(
        call(&mut engine, 1, &[4, 0xbfe, 7], &mut device),
        Err(MacroError::DataRamRange {
            word: 0xc00,
            count: 1
        })
    );
    call(&mut engine, 2, &[0], &mut device).unwrap();
    assert_eq!(
        device.writes,
        [(0x100, 11), (0x100, 12), (0x100, 0), (0x100, 7), (0x100, 7)]
    );
}

#[test]
fn zero_fill_hle_batches_data_after_launch_and_rechecks_uploads() {
    let mut engine = MacroEngine::new(GpuArchitecture::Ampere);
    let mut groups = zero_fill_program();
    upload(&mut engine, 0, 0, &groups);
    let mut device = Device::default();
    call(&mut engine, 0, &[1040, 2, 0x1000], &mut device).unwrap();
    assert_eq!(
        &device.writes[..5],
        &[
            (0x180, 1040),
            (0x184, 1),
            (0x188, 2),
            (0x18c, 0x1000),
            (0x1b0, 0x1011)
        ]
    );
    assert_eq!(&device.writes[5..], vec![(0x1b4, 0); 260]);
    assert_eq!(device.inline_batches.iter().sum::<usize>(), 260);

    engine.set_hle_enabled(false, false);
    let mut ordinary = Device::default();
    call(&mut engine, 0, &[1040, 2, 0x1000], &mut ordinary).unwrap();
    assert_eq!(ordinary.writes, device.writes);
    assert!(ordinary.inline_batches.is_empty());

    engine.set_hle_enabled(true, false);
    groups[7].imm[0] = 9;
    upload(&mut engine, 0, 0, &groups);
    let mut changed = Device::default();
    call(&mut engine, 0, &[16, 2, 0x1000], &mut changed).unwrap();
    assert_eq!(
        &changed.writes[5..],
        &[(0x1b4, 0), (0x1b4, 0), (0x1b4, 9), (0x1b4, 9)]
    );
    assert!(changed.inline_batches.is_empty());
}
