use crate::{PreparationLimits, Process, ProcessConfig, ProcessMemoryInput};
use jinnxd_content::{npdm::parse_npdm, parse_nro, parse_nso};
use jinnxd_memory::GuestMemory;

pub(super) const BASE: u64 = 0x8500000;
pub(super) const OUTPUT: u64 = BASE + 0x2000;
pub(super) const ARM_BASE: u64 = 0x700000;
pub(super) const ARM_OUTPUT: u64 = ARM_BASE + 0x2000;
pub(super) const BSS: u64 = BASE + 0x3000;
pub(super) fn mov(program: &mut Vec<u32>, register: u32, value: u64) {
    program.push(0xd2800000 | ((value as u32 & 0xffff) << 5) | register);
    for half in 1..4 {
        program.push(
            0xf2800000
                | (half << 21)
                | ((((value >> (half * 16)) as u32) & 0xffff) << 5)
                | register,
        );
    }
}
pub(super) fn store(register: u32, base: u32, offset: u32) -> u32 {
    assert!(offset.is_multiple_of(8) && offset / 8 < 4096);
    0xf9000000 | ((offset / 8) << 10) | (base << 5) | register
}
pub(super) fn load(register: u32, base: u32, offset: u32) -> u32 {
    store(register, base, offset) | 0x00400000
}
pub(super) fn svc(id: u32) -> u32 {
    0xd4000001 | (id << 5)
}

pub(super) fn prepare(
    nro: bool,
    program: &[u32],
    flags: u8,
    stack: u32,
    bss: bool,
) -> ProcessMemoryInput {
    prepare_with_capabilities(nro, program, flags, stack, bss, false)
}
pub(super) fn prepare_with_capabilities(
    nro: bool,
    program: &[u32],
    flags: u8,
    stack: u32,
    bss: bool,
    keep_capabilities: bool,
) -> ProcessMemoryInput {
    let mut bytes = vec![0; if nro { 0x3000 } else { 0x3100 }];
    fn word(bytes: &mut [u8], at: usize, value: u32) {
        bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }
    let text = if nro {
        bytes[0x10..0x14].copy_from_slice(b"NRO0");
        word(&mut bytes, 0x18, 0x3000);
        for (header, start) in [(0x20, 0), (0x28, 0x1000), (0x30, 0x2000)] {
            word(&mut bytes, header, start);
            word(&mut bytes, header + 4, 0x1000);
        }
        word(&mut bytes, 0x38, if bss { 0x1000 } else { 0 });
        0
    } else {
        bytes[..4].copy_from_slice(b"NSO0");
        for (header, file, memory) in [
            (0x10, 0x100, 0),
            (0x20, 0x1100, 0x1000),
            (0x30, 0x2100, 0x2000),
        ] {
            word(&mut bytes, header, file);
            word(&mut bytes, header + 4, memory);
            word(&mut bytes, header + 8, 0x1000);
        }
        word(&mut bytes, 0x3c, if bss { 0x1000 } else { 0 });
        0x100
    };
    word(
        &mut bytes,
        text,
        if flags & 1 != 0 {
            0x14000020
        } else {
            0xea00001e
        },
    ); // Branch past the executable header.
    assert!(program.len() * 4 < 0xf80);
    for (index, instruction) in program.iter().enumerate() {
        word(&mut bytes, text + 0x80 + index * 4, *instruction);
    }
    if flags & 1 == 0 {
        // Undefined in ARM, B . in Thumb: decoding past a 32-bit program's
        // final supervisor call ends here instead of at the image end.
        word(&mut bytes, text + 0x80 + program.len() * 4, 0xe7fee7fe);
    }
    let image = if nro {
        parse_nro(&bytes, 0x4000).unwrap()
    } else {
        parse_nso(&bytes, 0x4000).unwrap()
    };
    let mut meta = include_bytes!("../../../../jinnxd-content/src/npdm/homebrew.npdm").to_vec();
    meta[0xc] = flags;
    meta[0xe] = 44;
    meta[0xf] = 2;
    word(&mut meta, 0x1c, stack);
    let aci = u32::from_le_bytes(meta[0x70..0x74].try_into().unwrap()) as usize;
    let offset =
        aci + u32::from_le_bytes(meta[aci + 0x30..aci + 0x34].try_into().unwrap()) as usize;
    let size = u32::from_le_bytes(meta[aci + 0x34..aci + 0x38].try_into().unwrap()) as usize;
    if !keep_capabilities {
        meta[offset..offset + size].fill(0xff);
    } // No SVC/core/priority capability bits.
    crate::ProcessMemoryInput::application(
        &[image],
        &parse_npdm(&meta).unwrap(),
        b"runtime",
        0,
        PreparationLimits {
            max_modules: 1,
            max_code_bytes: 0x4000,
            max_metadata_bytes: 0x8000,
        },
        crate::PreparationOptions::default(),
    )
    .unwrap()
}
pub(super) fn config() -> ProcessConfig {
    ProcessConfig {
        process_id: 0x51,
        main_thread_id: 0,
        memory_limit: 0x100000,
        thread_limit: 1,
        tls_page_limit: 1,
        check_kernel_version: false,
        allow_code_memory_for_jit: false,
    }
}
pub(super) fn started(nro: bool, program: &[u32]) -> crate::ProcessExecutionOwner {
    let process =
        crate::test_support::process(prepare(nro, program, 7, 0x1001, true), config()).unwrap();
    process.start().unwrap();
    process
}
pub(super) use super::super::tests::{native_execution_complete, wait_native};
pub(super) fn words(process: &Process, address: u64, count: usize) -> Vec<u64> {
    let mut bytes = vec![0; count * 8];
    process.memory().unwrap().read(address, &mut bytes).unwrap();
    bytes
        .chunks_exact(8)
        .map(|word| u64::from_le_bytes(word.try_into().unwrap()))
        .collect()
}

// Preserve the two scratch registers before writing the complete integer/SP
// observation. The guest uses its own stack, so a corrupted SP also fails here.
pub(super) fn capture(program: &mut Vec<u32>) {
    program.extend([0xd10043ff, store(16, 31, 0), store(17, 31, 8)]);
    mov(program, 16, OUTPUT);
    for register in 0..31 {
        if register != 16 && register != 17 {
            program.push(store(register, 16, register * 8));
        }
    }
    program.extend([
        load(17, 31, 0),
        store(17, 16, 16 * 8),
        load(17, 31, 8),
        store(17, 16, 17 * 8),
        0x910043ff,
        0x910003f1,
        store(17, 16, 31 * 8),
    ]);
    for register in 0..32 {
        program.push(0x3d800000 | (((0x100 + register * 16) / 16) << 10) | (16 << 5) | register);
    }
    program.extend([
        0xd53b4411,
        store(17, 16, 0x300),
        0xd53b4431,
        store(17, 16, 0x308),
    ]);
}
pub(super) fn initialize_vectors(program: &mut Vec<u32>) {
    mov(program, 16, OUTPUT + 0x600);
    for register in 0..32 {
        program.push(0x3dc00000 | (register << 10) | (16 << 5) | register);
    }
    mov(program, 17, 0x400000);
    program.push(0xd51b4411);
    mov(program, 17, 0x0800009f);
    program.push(0xd51b4431);
}
pub(super) fn vector_bytes() -> Vec<u8> {
    (0..512)
        .map(|index| ((index * 73 + 29) & 255) as u8)
        .collect()
}
