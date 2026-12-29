//! The parts of a constructed NVN driver module that the host driver reads at bind: the name
//! pool, its offset table and the procedure table the lookup loads after it, a table of stubs
//! loaded before it, miss-path string compares, an `nvnDeviceGetInteger` that
//! dispatches on the item through a jump table, an `nvnMemoryPoolGetFlags` that masks the
//! stored word with `POOL_FLAGS_MASK`, `SetDefaults` entries that store zeros over
//! `SET_DEFAULTS_BYTES`, `Initialize` entries that clear their extent by a call and a
//! procedure of its own that returns for every other name, in the shapes the games' own drivers
//! use.
//! Shared by the crate's unit tests and its driver test.

/// How the constructed `nvnDeviceGetInteger` answers one item.
#[derive(Clone, Copy)]
pub enum Item {
    Constant(u16),
    /// Loaded from the device object.
    Computed,
    /// Reached through a floating-point instruction, which the reader does not run.
    Unreadable,
}

/// Where the parts go, as offsets from the module's base, and what they hold. The caller leaves
/// room after each: for code, 0x100 bytes, 16 per name, 32 per miss-path name and 8 per item;
/// for read-only data, the names, 4 bytes per name and per item and the miss-path names; for
/// data, 40 bytes per name and 32.
pub struct Driver<'a> {
    pub code: usize,
    pub read_only: usize,
    pub data: usize,
    /// The procedure names, sorted, without the `nvn` prefix; they must include
    /// `DeviceGetInteger` and `DeviceGetProcAddress`.
    pub names: &'a [&'a str],
    pub miss_names: &'a [&'a str],
    /// The answer for each item; later items answer zero.
    pub items: &'a [Item],
    pub texture_extent: u32,
}

/// The mask the constructed `nvnMemoryPoolGetFlags` applies, the 8.2.0 driver's.
pub const POOL_FLAGS_MASK: u32 = 0x0fff_ffff;

/// The bytes `SetDefaults` writes and `Initialize` clears for objects other than textures.
const SET_DEFAULTS_BYTES: u32 = 0x100;
pub const INITIALIZE_BYTES: u32 = 0x400;

const DT_RELA: u64 = 7;
const DT_RELASZ: u64 = 8;
const DT_RELRSZ: u64 = 35;
const DT_RELR: u64 = 36;
const R_AARCH64_RELATIVE: u64 = 1027;

fn put(bytes: &mut [u8], at: usize, value: &[u8]) {
    bytes[at..at + value.len()].copy_from_slice(value);
}
fn adrp(register: u32, at: usize, target: usize) -> u32 {
    let pages = ((target >> 12) as i64 - (at >> 12) as i64) as u32;
    0x9000_0000 | (pages & 3) << 29 | ((pages >> 2) & 0x7ffff) << 5 | register
}
fn add_immediate(destination: u32, source: u32, value: usize) -> u32 {
    0x9100_0000 | ((value & 0xfff) as u32) << 10 | source << 5 | destination
}
fn branch(at: usize, target: usize) -> u32 {
    0x1400_0000 | (((target as i64 - at as i64) / 4) as u32 & 0x3ff_ffff)
}
fn movz_w(register: u32, value: u16) -> u32 {
    0x5280_0000 | u32::from(value) << 5 | register
}
const RET: u32 = 0xd65f_03c0;
const NOP: u32 = 0xd503_201f;

/// Writes the driver's parts into `memory` and returns the dynamic-section entries of their
/// relocations.
pub fn write(memory: &mut [u8], driver: &Driver<'_>) -> Vec<(u64, u64)> {
    // The pool's first name follows a nonzero byte, as some releases lay it out.
    let pool = driver.read_only + 1;
    memory[driver.read_only] = 0xff;
    let mut offsets = Vec::new();
    let mut at = pool;
    for name in driver.names {
        offsets.push((at - pool) as u32);
        put(memory, at, name.as_bytes());
        at += name.len() + 1;
    }
    let offset_table = (at + 3) & !3;
    for (index, offset) in offsets.iter().enumerate() {
        put(memory, offset_table + 4 * index, &offset.to_le_bytes());
    }
    let mut at = offset_table + 4 * offsets.len();
    let mut miss_strings = Vec::new();
    for name in driver.miss_names {
        miss_strings.push(at);
        put(memory, at, name.as_bytes());
        at += name.len() + 1;
    }
    let jump_table = (at + 3) & !3;

    let count = driver.names.len();
    let stubs = driver.data;
    let procedures = driver.data + 8 * count;
    let relocations = driver.data + 16 * count;

    let mut code = Vec::new();
    let pc = |code: &Vec<u32>| driver.code + 4 * code.len();
    // The lookup: it loads the offset table, a table of stubs, then the procedures.
    code.push(adrp(8, pc(&code), offset_table));
    code.push(add_immediate(8, 8, offset_table));
    code.push(adrp(9, pc(&code), stubs));
    code.push(add_immediate(9, 9, stubs));
    code.push(adrp(10, pc(&code), procedures));
    code.push(add_immediate(10, 10, procedures));
    let mut answers = Vec::new();
    for string in miss_strings {
        code.push(adrp(1, pc(&code), string));
        code.push(add_immediate(1, 1, string));
        code.push(0x9400_0000); // bl strcmp (not executed by the fixture)
        answers.push(code.len());
        code.push(0); // cbz w0, answer
    }
    code.push(RET);
    let mut answer_addresses = Vec::new();
    for _ in &answers {
        answer_addresses.push(pc(&code));
        code.push(0); // adrp x0, other
        code.push(0); // add x0, x0, other
        code.push(RET);
    }
    let stub = pc(&code);
    code.push(0xd61f_0200); // br x16
    let other = pc(&code);
    code.push(RET);
    for (index, answer) in answers.into_iter().enumerate() {
        let at = driver.code + 4 * answer;
        let target = answer_addresses[index];
        code[answer] = 0x3400_0000 | (((target - at) / 4) as u32) << 5;
        let start = (target - driver.code) / 4;
        code[start] = adrp(0, target, other);
        code[start + 1] = add_immediate(0, 0, other);
    }
    // Every other name's procedure is its own: a return padded to 16 bytes.
    let own: Vec<usize> = (0..count)
        .map(|_| {
            let at = pc(&code);
            code.extend([RET, NOP, NOP, NOP]);
            at
        })
        .collect();
    let pool_flags = pc(&code);
    code.push(0xb940_1008); // ldr w8, [x0, #0x10]
    code.push(0x1200_6d00); // and w0, w8, #0x0fffffff
    code.push(RET);
    let set_defaults = pc(&code);
    for pair in 0..SET_DEFAULTS_BYTES / 16 {
        code.push(0xa900_7c1f | (2 * pair) << 15); // stp xzr, xzr, [x0, #16 * pair]
    }
    code.push(RET);
    let mut initialize = |extent| {
        let entry = pc(&code);
        code.push(0xd280_0002u32 | extent << 5); // movz x2, #extent
        code.push(0x9400_0000 | ((other as i64 - pc(&code) as i64) / 4) as u32 & 0x3ff_ffff); // bl
        code.push(RET);
        entry
    };
    let initialize_object = initialize(INITIALIZE_BYTES);
    let initialize_texture = initialize(driver.texture_extent);

    // nvnDeviceGetInteger(device, item, value).
    let get_integer = pc(&code);
    let item_count = driver.items.len() as u32;
    code.push(0xa9bf_7bfd); // stp x29, x30, [sp, #-16]!
    code.push(0x7100_003f | (item_count - 1) << 10); // cmp w1, #count - 1
    let bound = code.len();
    code.push(0); // b.hi beyond
    code.push(adrp(9, pc(&code), jump_table));
    code.push(add_immediate(9, 9, jump_table));
    code.push(0xb8a1_5928); // ldrsw x8, [x9, w1, uxtw #2]
    code.push(0x8b09_0108); // add x8, x8, x9
    code.push(0xd61f_0100); // br x8
    let mut cases = Vec::new();
    let mut ends = Vec::new();
    for item in driver.items {
        cases.push(pc(&code));
        match *item {
            Item::Constant(value) => code.push(movz_w(0, value)),
            Item::Computed => code.push(0xb940_7800), // ldr w0, [x0, #0x78]
            Item::Unreadable => code.push(0x1e2e_1000), // fmov s0, #1.0
        }
        ends.push(code.len());
        code.push(0);
    }
    let store = pc(&code);
    code.push(0xb900_0040); // str w0, [x2]
    code.push(0xa8c1_7bfd); // ldp x29, x30, [sp], #16
    code.push(RET);
    let beyond = pc(&code);
    code.push(0xb900_005f); // str wzr, [x2]
    code.push(0xa8c1_7bfd);
    code.push(RET);
    code[bound] = 0x5400_0008 | ((((beyond - (driver.code + 4 * bound)) / 4) as u32) << 5);
    for end in ends {
        code[end] = branch(driver.code + 4 * end, store);
    }
    for (index, word) in code.iter().enumerate() {
        put(memory, driver.code + 4 * index, &word.to_le_bytes());
    }
    for (item, case) in cases.iter().enumerate() {
        put(
            memory,
            jump_table + 4 * item,
            &((*case as i64 - jump_table as i64) as i32).to_le_bytes(),
        );
    }

    // The stubs are relocated through RELA, whose addends are in the entries; the procedures
    // through RELR, whose addends are the words relocated.
    let mut rela = Vec::new();
    for (index, (&name, own)) in driver.names.iter().zip(own).enumerate() {
        rela.extend_from_slice(&((stubs + 8 * index) as u64).to_le_bytes());
        rela.extend_from_slice(&R_AARCH64_RELATIVE.to_le_bytes());
        rela.extend_from_slice(&(stub as u64).to_le_bytes());
        let target = match name {
            "DeviceGetInteger" => get_integer,
            "MemoryPoolGetFlags" => pool_flags,
            "TextureInitialize" => initialize_texture,
            name if name.ends_with("SetDefaults") => set_defaults,
            name if name.ends_with("Initialize") => initialize_object,
            _ => own,
        };
        put(
            memory,
            procedures + 8 * index,
            &(target as u64).to_le_bytes(),
        );
    }
    put(memory, relocations, &rela);
    let relr = relocations + rela.len();
    put(memory, relr, &(procedures as u64).to_le_bytes());
    let mut bitmaps = Vec::new();
    for chunk in (1..count).collect::<Vec<_>>().chunks(63) {
        let bits = chunk
            .iter()
            .fold(0u64, |bits, index| bits | 1 << ((index - 1) % 63 + 1));
        bitmaps.push(bits | 1);
    }
    for (index, bitmap) in bitmaps.iter().enumerate() {
        put(memory, relr + 8 * (index + 1), &bitmap.to_le_bytes());
    }
    vec![
        (DT_RELA, relocations as u64),
        (DT_RELASZ, rela.len() as u64),
        (DT_RELR, relr as u64),
        (DT_RELRSZ, 8 * (bitmaps.len() as u64 + 1)),
    ]
}
