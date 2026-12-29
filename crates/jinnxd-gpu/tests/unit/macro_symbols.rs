//! Turing macros run on command words the front did not read: the values
//! they write match a run on the words read, and only uses that need a value
//! read it.
use crate::{GpuArchitecture, MacroDevice, MacroEngine, MacroError, MacroSymbol};
use std::collections::HashMap;
#[expect(
    dead_code,
    reason = "these tests encode only part of the Turing macro operations"
)]
#[path = "../common/turing.rs"]
mod turing;
use turing::*;

/// The command words of the calls, from this address on.
const WORDS: u64 = 0x10_0000;

/// Keeps symbolic values for the compute class methods the front keeps
/// them for and gives each the value the GPU copies: its command word, or
/// its data RAM home as of the store. Records the command words it reads
/// and the methods that kept a symbol.
#[derive(Default)]
struct Device {
    words: HashMap<u64, u32>,
    homes: HashMap<u16, u32>,
    writes: Vec<(u32, u32)>,
    kept: Vec<u32>,
    reads: usize,
}
impl Device {
    fn value(&self, symbol: MacroSymbol) -> u32 {
        match symbol {
            MacroSymbol::Command(address) => self.words[&address],
            MacroSymbol::DataRam(word) => self.homes[&word],
        }
    }
}
impl MacroDevice for Device {
    type Error = MacroError;
    fn read(&mut self, offset: u32) -> Result<u32, MacroError> {
        Ok(offset ^ 0x5a00_0000)
    }
    fn write(&mut self, offset: u32, value: u32) -> Result<(), MacroError> {
        self.writes.push((offset, value));
        Ok(())
    }
    fn dma_read(&mut self, address: u64, words: &mut [u32]) -> Result<(), MacroError> {
        for (index, word) in words.iter_mut().enumerate() {
            *word = self.words[&(address + 4 * index as u64)];
        }
        self.reads += words.len();
        Ok(())
    }
    fn keeps_symbol(&self, offset: u32) -> bool {
        crate::macro_values::register_slot(offset).is_some()
    }
    fn write_symbol(&mut self, offset: u32, symbol: MacroSymbol) -> Result<(), MacroError> {
        let value = self.value(symbol);
        self.writes.push((offset, value));
        self.kept.push(offset);
        Ok(())
    }
    fn store_symbol(&mut self, word: u16, symbol: MacroSymbol) -> Result<(), MacroError> {
        let value = self.value(symbol);
        self.homes.insert(word, value);
        Ok(())
    }
    fn read_data_ram(&mut self, word: u16) -> Result<u32, MacroError> {
        Ok(self.homes[&word])
    }
}

/// Runs `programs`, uploaded as macros 0 on, through `calls` of macro
/// indices and their words, reading the words or leaving them unread.
fn run(programs: &[&[Group]], calls: &[(u8, &[u32])], unread: bool) -> Device {
    let mut engine = MacroEngine::new(GpuArchitecture::Ampere);
    let mut device = Device::default();
    let programs: Vec<_> = programs.iter().map(|groups| program(groups)).collect();
    engine.write_upload(0x114, 0).unwrap();
    for word in programs.iter().flatten() {
        engine.write_upload(0x118, *word).unwrap();
    }
    engine.write_upload(0x11c, 0).unwrap();
    let mut start = 0;
    for words in &programs {
        engine.write_upload(0x120, start).unwrap();
        start += words.len() as u32 / 3;
    }
    let mut address = WORDS;
    for &(index, words) in calls {
        for (position, &word) in words.iter().enumerate() {
            device.words.insert(address, word);
            match (position, unread) {
                (0, false) => engine.start(index, word),
                (0, true) => engine.start_unread(index, address),
                (_, false) => engine.argument(index, address, word),
                (_, true) => engine.argument_unread(index, address),
            }
            .unwrap();
            address += 4;
        }
        engine.execute(index, &mut device).unwrap();
    }
    device
}

/// Macro 0 keeps its three words in data RAM words 0x20 to 0x22; macro 1
/// loads them into QMD words 12 to 14.
const KEEP: [Group; 2] = [
    Group {
        alu: [
            alu(DWRITE, ZERO, IMMED, LOAD0),
            alu(DWRITE, ZERO, IMMED, LOAD1),
        ],
        imm: [0x20, 0x21],
        ..GROUP
    },
    Group {
        alu: [alu(DWRITE, ZERO, IMMED, LOAD0), NOP],
        imm: [0x22, 0],
        ..GROUP
    },
];
fn load() -> [Group; 5] {
    [
        Group {
            alu: [alu(DREAD, 1, IMMED, ZERO), alu(DREAD, 2, IMMED, ZERO)],
            imm: [0x20, 0x21],
            ..GROUP
        },
        Group {
            alu: [alu(DREAD, 3, IMMED, ZERO), NOP],
            imm: [0x22, 0],
            ..GROUP
        },
        emit(0x350, 1),
        emit(0x354, 2),
        emit(0x358, 3),
    ]
}

#[test]
fn dispatch_counts_reach_the_qmd_unread() {
    let load = load();
    let calls: [(u8, &[u32]); 2] = [(0, &[7, 8, 9]), (1, &[0])];
    let read = run(&[&KEEP, &load], &calls, false);
    let unread = run(&[&KEEP, &load], &calls, true);
    assert_eq!(read.writes, [(0x350, 7), (0x354, 8), (0x358, 9)]);
    assert_eq!(unread.writes, read.writes);
    assert_eq!(unread.kept, [0x350, 0x354, 0x358]);
    assert_eq!(unread.reads, 0);
}

#[test]
fn qmd_words_but_group_counts_take_values() {
    // The width word, then word 24, the first release's address: the CPU
    // reads the release from the QMD, where a kept symbol would leave zero.
    let program = [emit(0x350, LOAD0), emit(0x380, LOAD0)];
    let calls: [(u8, &[u32]); 1] = [(0, &[5, 6])];
    let read = run(&[&program], &calls, false);
    let unread = run(&[&program], &calls, true);
    assert_eq!(read.writes, [(0x350, 5), (0x380, 6)]);
    assert_eq!(unread.writes, read.writes);
    assert_eq!(unread.kept, [0x350]);
}

#[test]
fn uses_that_need_unread_values_read_them() {
    let programs: [&[Group]; 4] = [
        // Arithmetic and a method that keeps no symbol.
        &[
            Group {
                alu: [alu(ADD, 1, LOAD0, IMMED), alu(MUL, 2, LOAD1, LOAD1)],
                imm: [1, 0],
                ..GROUP
            },
            emit(0x350, 1),
            emit(0x100, 2),
        ],
        // A kept data RAM word read back for arithmetic, then stored again.
        &[
            Group {
                alu: [alu(DREAD, 1, IMMED, ZERO), NOP],
                imm: [0x20, 0],
                ..GROUP
            },
            Group {
                alu: [alu(SUB, 1, 1, LOAD0), NOP],
                ..GROUP
            },
            Group {
                alu: [alu(DWRITE, ZERO, IMMED, 1), NOP],
                imm: [0x21, 0],
                ..GROUP
            },
            emit(0x104, 1),
        ],
        &KEEP,
        // A store over a kept word that a register still names: the
        // register keeps the value the store replaces.
        &[
            Group {
                alu: [alu(DREAD, 1, IMMED, ZERO), NOP],
                imm: [0x20, 0],
                ..GROUP
            },
            Group {
                alu: [alu(DWRITE, ZERO, IMMED, LOAD0), NOP],
                imm: [0x20, 0],
                ..GROUP
            },
            emit(0x108, 1),
        ],
    ];
    let calls: [(u8, &[u32]); 4] = [(0, &[5, 6]), (2, &[7, 8, 9]), (3, &[11]), (1, &[3])];
    let read = run(&programs, &calls, false);
    let unread = run(&programs, &calls, true);
    assert_eq!(
        read.writes,
        [(0x350, 6), (0x100, 36), (0x108, 7), (0x104, 8)]
    );
    assert_eq!(unread.writes, read.writes);
    assert!(unread.reads > 0);
}
