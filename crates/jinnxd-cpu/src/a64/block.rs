use super::{
    A64State, AddSubImmediate, FpInstruction, IntegerAlu, MoveWide, Nzcv, ScalarInteger,
    SimdInstruction, TlsRead, UnsupportedInstruction, Width,
};

#[derive(Clone, Copy, Debug)]
#[expect(
    private_interfaces,
    reason = "callers outside the crate match only the integer and branch forms"
)]
pub enum Instruction {
    AddSub(AddSubImmediate),
    Move(MoveWide),
    Integer(IntegerAlu),
    Scalar(ScalarInteger),
    Fp(FpInstruction),
    Tls(TlsRead),
    Simd(SimdInstruction),
    Branch(Branch),
}

impl Instruction {
    pub(crate) fn decode_raw(word: u32) -> Result<Self, UnsupportedInstruction> {
        if let Ok(value) = AddSubImmediate::decode(word) {
            Ok(Self::AddSub(value))
        } else if let Ok(value) = IntegerAlu::decode(word) {
            Ok(Self::Integer(value))
        } else if let Ok(value) = MoveWide::decode(word) {
            Ok(Self::Move(value))
        } else if let Ok(value) = ScalarInteger::decode(word) {
            Ok(Self::Scalar(value))
        } else if let Ok(value) = FpInstruction::decode(word) {
            Ok(Self::Fp(value))
        } else if let Ok(value) = TlsRead::decode(word) {
            Ok(Self::Tls(value))
        } else if let Ok(value) = SimdInstruction::decode(word) {
            Ok(Self::Simd(value))
        } else {
            Branch::decode(word).map(Self::Branch)
        }
    }

    /// Runs the instruction at `pc` on `state` and returns the next PC. The caller supplies every
    /// register and the flags the form reads; the instruction writes only its destination
    /// registers and flags. It touches no memory and runs no exception or system effect.
    /// Instructions obtained from the decoder have valid register and bit indices.
    ///
    /// # Panics
    /// A manually constructed branch with an invalid register or bit index may panic.
    pub fn execute(self, pc: u64, state: &mut A64State) -> u64 {
        match self {
            Self::AddSub(value) => value.execute(state),
            Self::Move(value) => value.execute(state),
            Self::Integer(value) => value.execute(state),
            Self::Scalar(value) => value.execute(pc, state),
            Self::Fp(value) => value.execute(state),
            Self::Tls(value) => value.execute(state),
            Self::Simd(value) => value.execute(state),
            Self::Branch(value) => return value.execute(pc, state),
        }
        pc.wrapping_add(4)
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Branch {
    Direct {
        offset: i64,
        link: bool,
    },
    Conditional {
        offset: i64,
        condition: u8,
    },
    Compare {
        offset: i64,
        register: u8,
        width: Width,
        nonzero: bool,
    },
    Test {
        offset: i64,
        register: u8,
        bit: u8,
        nonzero: bool,
    },
    Register {
        register: u8,
        link: bool,
    },
}

fn offset(word: u32, shift: u32, bits: u32) -> i64 {
    // Shift the selected field to the sign position, extend, then scale by four.
    i64::from(((word >> shift) << (32 - bits)) as i32 >> (32 - bits)) * 4
}

impl Branch {
    fn decode(word: u32) -> Result<Self, UnsupportedInstruction> {
        let register = (word & 31) as u8;
        if word & 0x7c00_0000 == 0x1400_0000 {
            Ok(Self::Direct {
                offset: offset(word, 0, 26),
                link: word >> 31 != 0,
            })
        } else if word & 0xff00_0010 == 0x5400_0000 {
            Ok(Self::Conditional {
                offset: offset(word, 5, 19),
                condition: (word & 15) as u8,
            })
        } else if word & 0x7e00_0000 == 0x3400_0000 {
            Ok(Self::Compare {
                offset: offset(word, 5, 19),
                register,
                width: if word >> 31 != 0 {
                    Width::X64
                } else {
                    Width::W32
                },
                nonzero: word & (1 << 24) != 0,
            })
        } else if word & 0x7e00_0000 == 0x3600_0000 {
            Ok(Self::Test {
                offset: offset(word, 5, 14),
                register,
                bit: (((word >> 19) & 31) | ((word >> 26) & 32)) as u8,
                nonzero: word & (1 << 24) != 0,
            })
        } else if matches!(word & 0xffff_fc1f, 0xd61f_0000 | 0xd63f_0000 | 0xd65f_0000) {
            Ok(Self::Register {
                register: ((word >> 5) & 31) as u8,
                link: word & 0xffff_fc1f == 0xd63f_0000,
            })
        } else if word & 0xffff_fbff == 0xd65f_0bff {
            // RETAA and RETAB: with the keys disabled, authenticating X30 leaves it unchanged.
            Ok(Self::Register {
                register: 30,
                link: false,
            })
        } else if word & 0xfedf_f800 == 0xd61f_0800 && (word & (1 << 24) != 0 || word & 31 == 31) {
            // BRAA, BRAB, BLRAA and BLRAB (Z = 1) take a modifier register; their zero-modifier
            // forms (Z = 0) require Rm = 31. Disabled keys leave the target unauthenticated.
            Ok(Self::Register {
                register: ((word >> 5) & 31) as u8,
                link: word & (1 << 21) != 0,
            })
        } else {
            Err(UnsupportedInstruction(word))
        }
    }

    fn execute(self, pc: u64, state: &mut A64State) -> u64 {
        let read = |register| {
            if register == 31 {
                0
            } else {
                state.x[usize::from(register)]
            }
        };
        let (target, taken, link) = match self {
            Self::Direct { offset, link } => (pc.wrapping_add_signed(offset), true, link),
            Self::Conditional { offset, condition } => (
                pc.wrapping_add_signed(offset),
                condition_holds(condition, state.nzcv()),
                false,
            ),
            Self::Compare {
                offset,
                register,
                width,
                nonzero,
            } => {
                let value = match width {
                    Width::X64 => read(register),
                    Width::W32 => u64::from(read(register) as u32),
                };
                (
                    pc.wrapping_add_signed(offset),
                    (value != 0) == nonzero,
                    false,
                )
            }
            Self::Test {
                offset,
                register,
                bit,
                nonzero,
            } => (
                pc.wrapping_add_signed(offset),
                (read(register) & (1_u64 << bit) != 0) == nonzero,
                false,
            ),
            Self::Register { register, link } => (read(register), true, link),
        };
        if link {
            state.x[30] = pc.wrapping_add(4);
        }
        if taken { target } else { pc.wrapping_add(4) }
    }
}

pub(crate) fn condition_holds(condition: u8, flags: Nzcv) -> bool {
    let base = match condition >> 1 {
        0 => flags.zero,
        1 => flags.carry,
        2 => flags.negative,
        3 => flags.overflow,
        4 => flags.carry && !flags.zero,
        5 => flags.negative == flags.overflow,
        6 => flags.negative == flags.overflow && !flags.zero,
        _ => true,
    };
    if condition < 14 && condition & 1 != 0 {
        !base
    } else {
        base
    }
}
