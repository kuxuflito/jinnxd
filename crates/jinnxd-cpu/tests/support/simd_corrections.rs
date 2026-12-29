//! Independent integer models for the families where jinnxd departs from the recording.
use super::{ExecutionMode, GuestState};

fn read(state: &GuestState, d: usize) -> [u8; 8] {
    state.registers.v[d / 2][d % 2].to_le_bytes()
}
fn write(state: &mut GuestState, d: usize, bytes: [u8; 8]) {
    state.registers.v[d / 2][d % 2] = u64::from_le_bytes(bytes);
}
fn integer(bytes: &[u8], signed: bool) -> i128 {
    let mut word = [0; 8];
    word[..bytes.len()].copy_from_slice(bytes);
    let value = u64::from_le_bytes(word);
    if signed {
        let shift = 64 - bytes.len() * 8;
        i128::from((value << shift) as i64 >> shift)
    } else {
        i128::from(value)
    }
}

/// Replaces the expected results of the measured families, which are always corrected; the recorded
/// rows stay unchanged. Returns whether the instruction belongs to a corrected family.
pub fn correct(word: u32, initial: &GuestState, expected: &mut GuestState) -> bool {
    if initial.mode == ExecutionMode::A64 {
        return false;
    }
    assert_eq!(
        initial.a32.it, 0,
        "capture model requires unpredicated inputs"
    );
    let word = if initial.mode == ExecutionMode::Thumb {
        let raw = word.rotate_left(16);
        (raw & 0x00ffffff)
            | if raw & (1 << 28) != 0 {
                0xf3000000
            } else {
                0xf2000000
            }
    } else {
        word
    };
    let d = (((word >> 18) & 16) | ((word >> 12) & 15)) as usize;
    let n = (((word >> 3) & 16) | ((word >> 16) & 15)) as usize;
    let m = (((word >> 1) & 16) | (word & 15)) as usize;
    let quad = word & 64 != 0;
    let arithmetic = word & 0xfe800f10;
    if (word >> 20) & 3 == 2 && matches!(arithmetic, 0xf2000000 | 0xf2000100 | 0xf2000700) {
        let signed = word & (1 << 24) == 0;
        for register in 0..if quad { 2 } else { 1 } {
            let a = read(initial, n + register);
            let b = read(initial, m + register);
            let mut result = [0; 8];
            for lane in 0..2 {
                let a = integer(&a[lane * 4..lane * 4 + 4], signed);
                let b = integer(&b[lane * 4..lane * 4 + 4], signed);
                let value = match arithmetic {
                    0xf2000000 => (a + b) >> 1,
                    0xf2000100 => (a + b + 1) >> 1,
                    _ => (a - b).abs(),
                };
                result[lane * 4..lane * 4 + 4].copy_from_slice(&(value as u32).to_le_bytes());
            }
            write(expected, d + register, result);
        }
        return true;
    }
    if word & 0xffb30f10 == 0xf3b00600 && !quad && d & 1 != 0 {
        let small = 1usize << ((word >> 18) & 3);
        let wide = small * 2;
        let source = read(initial, m);
        let old = read(initial, d);
        let mut result = [0; 8];
        for offset in (0..8).step_by(wide) {
            let value = integer(&old[offset..offset + wide], false)
                + integer(&source[offset..offset + small], word & 128 == 0)
                + integer(&source[offset + small..offset + wide], word & 128 == 0);
            result[offset..offset + wide].copy_from_slice(&(value as u64).to_le_bytes()[..wide]);
        }
        write(expected, d, result);
        expected.pc = initial.pc + 4;
        return true;
    }
    if word & 0xfe800fd1 == 0xf2800950 || word & 0xff800fd1 == 0xf3800850 {
        let imm = ((word >> 1) & 64) | ((word >> 16) & 63);
        if !(16..32).contains(&imm) {
            return false;
        }
        let count = 32 - imm;
        let signed_input = word & (1 << 24) == 0 || word & 0x100 == 0;
        let signed_output = word & (1 << 24) == 0;
        let mut source = Vec::from(read(initial, m));
        source.extend(read(initial, m + 1));
        let mut result = [0; 8];
        let mut saturated = false;
        for (lane, bytes) in source.chunks_exact(4).enumerate() {
            let value = (integer(bytes, signed_input) + (1i128 << (count - 1))) >> count;
            let clamped = if signed_output {
                value.clamp(-32768, 32767)
            } else {
                value.clamp(0, 65535)
            };
            saturated |= clamped != value;
            result[lane * 2..lane * 2 + 2].copy_from_slice(&(clamped as u16).to_le_bytes());
        }
        write(expected, d, result);
        expected.registers.fpsr = initial.registers.fpsr | (u32::from(saturated) << 27);
        return true;
    }
    if word & 0xffb00c10 == 0xf3b00800 {
        let length = (((word >> 8) & 3) + 1) as usize;
        let table: Vec<_> = (0..length)
            .flat_map(|slot| read(initial, n + slot))
            .collect();
        let indices = read(initial, m);
        let mut result = read(initial, d);
        for (lane, index) in indices.iter().enumerate() {
            if let Some(value) = table.get(usize::from(*index)) {
                result[lane] = *value;
            } else if word & 64 == 0 {
                result[lane] = 0;
            }
        }
        write(expected, d, result);
        return true;
    }
    // Snapshot distinct D registers even when their physical Q backing is shared.
    if word & 0xffb30f90 == 0xf3b20100 && !quad && d != m && d / 2 == m / 2 {
        let element = 1usize << ((word >> 18) & 3);
        let source: Vec<_> = read(initial, d)
            .into_iter()
            .chain(read(initial, m))
            .collect();
        for part in 0..2 {
            let mut result = [0; 8];
            for lane in 0..8 / element {
                let offset = (lane * 2 + part) * element;
                result[lane * element..(lane + 1) * element]
                    .copy_from_slice(&source[offset..offset + element]);
            }
            write(expected, if part == 0 { d } else { m }, result);
        }
        return true;
    }
    false
}
