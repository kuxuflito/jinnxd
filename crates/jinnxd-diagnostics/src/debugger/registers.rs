use jinnxd_cpu::{
    a64::Nzcv,
    guest::{ExecutionMode, GuestState},
};
use std::io;

pub(super) fn register_size(is_32_bit: bool, register: u32) -> Option<usize> {
    if is_32_bit {
        match register {
            0..=16 | 65 => Some(4),
            17..=32 => Some(16),
            33..=64 => Some(8),
            _ => None,
        }
    } else {
        match register {
            0..=32 => Some(8),
            33 | 66 | 67 => Some(4),
            34..=65 => Some(16),
            _ => None,
        }
    }
}
pub fn read_register(state: &GuestState, is_32_bit: bool, register: u32) -> io::Result<Vec<u8>> {
    let index = register as usize;
    let bytes = if is_32_bit {
        match register {
            0..=14 => (state.registers.x[index] as u32).to_le_bytes().to_vec(),
            15 => (state.pc as u32).to_le_bytes().to_vec(),
            16 => state.pstate().to_le_bytes().to_vec(),
            17..=32 => state.registers.v[index - 17]
                .iter()
                .flat_map(|n| n.to_le_bytes())
                .collect(),
            33..=64 => state.registers.v[(index - 33) / 2][(index - 33) % 2]
                .to_le_bytes()
                .to_vec(),
            65 => (state.registers.fpsr | state.registers.fpcr() | state.a32.fp_nzcv.bits())
                .to_le_bytes()
                .to_vec(),
            _ => return Err(invalid()),
        }
    } else {
        match register {
            0..=30 => state.registers.x[index].to_le_bytes().to_vec(),
            31 => state.registers.sp.to_le_bytes().to_vec(),
            32 => state.pc.to_le_bytes().to_vec(),
            33 => state.pstate().to_le_bytes().to_vec(),
            34..=65 => state.registers.v[index - 34]
                .iter()
                .flat_map(|n| n.to_le_bytes())
                .collect(),
            66 => state.registers.fpsr.to_le_bytes().to_vec(),
            67 => state.registers.fpcr().to_le_bytes().to_vec(),
            _ => return Err(invalid()),
        }
    };
    Ok(bytes)
}
pub fn write_register(
    state: &mut GuestState,
    is_32_bit: bool,
    register: u32,
    bytes: &[u8],
) -> io::Result<()> {
    if register_size(is_32_bit, register) != Some(bytes.len()) {
        return Err(invalid());
    }
    let index = register as usize;
    let u32_value = || u32::from_le_bytes(bytes.try_into().unwrap());
    let u64_value = || u64::from_le_bytes(bytes.try_into().unwrap());
    let vector = || {
        [
            u64::from_le_bytes(bytes[..8].try_into().unwrap()),
            u64::from_le_bytes(bytes[8..].try_into().unwrap()),
        ]
    };
    if is_32_bit {
        match register {
            // A 32-bit register write replaces the whole 64-bit backing register.
            0..=14 => state.registers.x[index] = u64::from(u32_value()),
            15 => state.pc = u64::from(u32_value()),
            16 => set_pstate(state, u32_value(), true),
            17..=32 => state.registers.v[index - 17] = vector(),
            33..=64 => state.registers.v[(index - 33) / 2][(index - 33) % 2] = u64_value(),
            65 => {
                let value = u32_value();
                state.registers.fpsr = value & 0xfc1f_ffff;
                state.registers.set_fpcr(value & !0xfc1f_ffff);
                state.a32.fp_nzcv = Nzcv::from_bits(value);
            }
            _ => return Err(invalid()),
        }
    } else {
        match register {
            0..=30 => state.registers.x[index] = u64_value(),
            31 => state.registers.sp = u64_value(),
            32 => state.pc = u64_value(),
            33 => set_pstate(state, u32_value(), false),
            34..=65 => state.registers.v[index - 34] = vector(),
            66 => state.registers.fpsr = u32_value(),
            67 => state.registers.set_fpcr(u32_value()),
            _ => return Err(invalid()),
        }
    }
    Ok(())
}
fn set_pstate(state: &mut GuestState, value: u32, a32: bool) {
    state.registers.set_nzcv(Nzcv::from_bits(value));
    if a32 {
        state.a32.q = value & (1 << 27) != 0;
        state.a32.ge = ((value >> 16) & 15) as u8;
        state.a32.big_endian = value & (1 << 9) != 0;
        state.mode = if value & (1 << 5) != 0 {
            ExecutionMode::Thumb
        } else {
            ExecutionMode::Arm
        };
    }
}
fn invalid() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidInput,
        "invalid GDB register or register length",
    )
}
