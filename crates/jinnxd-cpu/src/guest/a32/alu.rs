use super::super::{GuestState, decode::Entry};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Operation {
    Add,
    Adc,
    Sub,
    Sbc,
    Rsb,
    Rsc,
    And,
    Bic,
    Orr,
    Orn,
    Eor,
    Mov,
    Movt,
    Mvn,
    Cmp,
    Cmn,
    Tst,
    Teq,
    Mul,
    Clz,
    Rbit,
    Rev,
    Rev16,
    Revsh,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum Amount {
    Immediate(u8),
    Register(u8),
}
#[derive(Clone, Copy, Debug)]
pub(crate) enum Operand {
    Immediate {
        value: u32,
        rotated: bool,
    },
    Register(u8),
    Shift {
        register: u8,
        kind: u8,
        amount: Amount,
    },
}
#[derive(Clone, Copy, Debug)]
pub(crate) struct Alu {
    pub(crate) operation: Operation,
    pub(crate) destination: u8,
    pub(crate) source: u8,
    pub(crate) operand: Operand,
    pub(crate) flags: Option<bool>,
    pub(crate) aligned_pc: bool,
}
impl Alu {
    pub(super) fn decode(word: u32, entry: &Entry) -> Option<Self> {
        let operation = match entry.name {
            "Add" => Operation::Add,
            "Adc" => Operation::Adc,
            "Sub" => Operation::Sub,
            "Sbc" => Operation::Sbc,
            "Rsb" => Operation::Rsb,
            "Rsc" => Operation::Rsc,
            "And" => Operation::And,
            "Bic" => Operation::Bic,
            "Orr" => Operation::Orr,
            "Orn" => Operation::Orn,
            "Eor" => Operation::Eor,
            "Mov" => Operation::Mov,
            "Movt" => Operation::Movt,
            "Mvn" => Operation::Mvn,
            "Cmp" => Operation::Cmp,
            "Cmn" => Operation::Cmn,
            "Tst" => Operation::Tst,
            "Teq" => Operation::Teq,
            "Mul" => Operation::Mul,
            "Clz" => Operation::Clz,
            "Rbit" => Operation::Rbit,
            "Rev" => Operation::Rev,
            "Rev16" => Operation::Rev16,
            "Revsh" => Operation::Revsh,
            _ => return None,
        };
        let thumb32 = entry.factory.starts_with("OpCodeT32");
        let mut destination = ((word >> if thumb32 { 8 } else { 12 }) & 15) as u8;
        let mut source = ((word >> 16) & 15) as u8;
        let mut flags = Some(word & (1 << 20) != 0);
        let operand = match entry.factory {
            "OpCode32AluImm" => Operand::Immediate {
                value: (word & 255).rotate_right(((word >> 8) & 15) * 2),
                rotated: word & 0xf00 != 0,
            },
            "OpCode32AluImm16" => {
                flags = Some(false);
                Operand::Immediate {
                    value: ((word >> 4) & 0xf000) | (word & 0xfff),
                    rotated: false,
                }
            }
            "OpCode32AluReg" | "OpCodeT32AluReg" => Operand::Register((word & 15) as u8),
            "OpCode32AluRsImm" => Operand::Shift {
                register: (word & 15) as u8,
                kind: ((word >> 5) & 3) as u8,
                amount: Amount::Immediate(((word >> 7) & 31) as u8),
            },
            "OpCode32AluRsReg" => Operand::Shift {
                register: (word & 15) as u8,
                kind: ((word >> 5) & 3) as u8,
                amount: Amount::Register(((word >> 8) & 15) as u8),
            },
            "OpCodeT32AluImm" => {
                let immediate = (word & 255) | ((word >> 4) & 0x700) | ((word >> 15) & 0x800);
                let rotated = immediate >> 10 != 0;
                let value = if rotated {
                    (0x80 | (immediate & 127)).rotate_right(immediate >> 7)
                } else {
                    (word & 255).wrapping_mul(
                        [1, 0x00010001, 0x01000100, 0x01010101][((immediate >> 8) & 3) as usize],
                    )
                };
                Operand::Immediate { value, rotated }
            }
            "OpCodeT32AluImm12" => Operand::Immediate {
                value: (word & 255) | ((word >> 4) & 0x700) | ((word >> 15) & 0x800),
                rotated: false,
            },
            "OpCodeT32MovImm16" => {
                flags = Some(false);
                Operand::Immediate {
                    value: (word & 255)
                        | ((word >> 4) & 0x700)
                        | ((word >> 15) & 0x800)
                        | ((word >> 4) & 0xf000),
                    rotated: false,
                }
            }
            "OpCodeT32AluRsImm" => Operand::Shift {
                register: (word & 15) as u8,
                kind: ((word >> 4) & 3) as u8,
                amount: Amount::Immediate((((word >> 6) & 3) | ((word >> 10) & 28)) as u8),
            },
            "OpCodeT32ShiftReg" => Operand::Shift {
                register: source,
                kind: ((word >> 21) & 3) as u8,
                amount: Amount::Register((word & 15) as u8),
            },
            "OpCodeT16AluImm8" => {
                destination = ((word >> 8) & 7) as u8;
                source = destination;
                flags = None;
                Operand::Immediate {
                    value: word & 255,
                    rotated: false,
                }
            }
            "OpCodeT16AddSubImm3" => {
                destination = (word & 7) as u8;
                source = ((word >> 3) & 7) as u8;
                flags = None;
                Operand::Immediate {
                    value: (word >> 6) & 7,
                    rotated: false,
                }
            }
            "OpCodeT16AluImmZero" => {
                destination = (word & 7) as u8;
                source = ((word >> 3) & 7) as u8;
                flags = None;
                Operand::Immediate {
                    value: 0,
                    rotated: false,
                }
            }
            "OpCodeT16AddSubSp" => {
                destination = 13;
                source = 13;
                flags = Some(false);
                Operand::Immediate {
                    value: (word & 127) * 4,
                    rotated: false,
                }
            }
            "OpCodeT16SpRel" => {
                destination = ((word >> 8) & 7) as u8;
                source = 13;
                flags = Some(false);
                Operand::Immediate {
                    value: (word & 255) * 4,
                    rotated: false,
                }
            }
            "OpCodeT16AddSubReg" => {
                destination = (word & 7) as u8;
                source = ((word >> 3) & 7) as u8;
                flags = None;
                Operand::Register(((word >> 6) & 7) as u8)
            }
            "OpCodeT16AluRegLow" => {
                destination = (word & 7) as u8;
                source = destination;
                flags = None;
                Operand::Register(((word >> 3) & 7) as u8)
            }
            "OpCodeT16AluRegHigh" => {
                destination = ((word & 7) | ((word >> 4) & 8)) as u8;
                source = destination;
                flags = Some(false);
                Operand::Register(((word >> 3) & 15) as u8)
            }
            "OpCodeT16ShiftImm" => {
                destination = (word & 7) as u8;
                source = 0;
                flags = None;
                Operand::Shift {
                    register: ((word >> 3) & 7) as u8,
                    kind: ((word >> 11) & 3) as u8,
                    amount: Amount::Immediate(((word >> 6) & 31) as u8),
                }
            }
            "OpCodeT16ShiftReg" => {
                destination = (word & 7) as u8;
                source = ((word >> 3) & 7) as u8;
                flags = None;
                Operand::Shift {
                    register: destination,
                    kind: (((word >> 6) & 1) | ((word >> 7) & 2)) as u8,
                    amount: Amount::Register(source),
                }
            }
            _ => return None,
        };
        Some(Self {
            operation,
            destination,
            source,
            operand,
            flags,
            aligned_pc: entry.factory == "OpCodeT32AluImm12" && source == 15,
        })
    }
    pub(super) fn writes_pc(self) -> bool {
        self.destination == 15
            && !matches!(
                self.operation,
                Operation::Cmp | Operation::Cmn | Operation::Tst | Operation::Teq
            )
    }
    pub(super) fn execute(self, state: &mut GuestState) -> Option<u64> {
        let flags = self.flags.unwrap_or(state.a32.it == 0);
        let compares = matches!(
            self.operation,
            Operation::Cmp | Operation::Cmn | Operation::Tst | Operation::Teq
        );
        let set_flags = flags || compares;
        let carry_in = state.registers.nzcv().carry;
        let (m, shift_carry) = operand(self.operand, state);
        let mut n = state.read_r(self.source);
        if self.aligned_pc {
            n &= !3;
        }
        let (result, arithmetic_flags) = match self.operation {
            Operation::Add | Operation::Cmn => add(n, m, false),
            Operation::Adc => add(n, m, carry_in),
            Operation::Sub | Operation::Cmp => add(n, !m, true),
            Operation::Sbc => add(n, !m, carry_in),
            Operation::Rsb => add(m, !n, true),
            Operation::Rsc => add(m, !n, carry_in),
            Operation::And | Operation::Tst => (n & m, None),
            Operation::Bic => (n & !m, None),
            Operation::Orr => (n | m, None),
            Operation::Orn => (n | !m, None),
            Operation::Eor | Operation::Teq => (n ^ m, None),
            Operation::Mov => (m, None),
            Operation::Movt => ((state.read_r(self.destination) & 65535) | (m << 16), None),
            Operation::Mvn => (!m, None),
            Operation::Mul => (n.wrapping_mul(m), None),
            Operation::Clz => (m.leading_zeros(), None),
            Operation::Rbit => (m.reverse_bits(), None),
            Operation::Rev => (m.swap_bytes(), None),
            Operation::Rev16 => (((m & 0x00ff_00ff) << 8) | ((m & 0xff00_ff00) >> 8), None),
            Operation::Revsh => ((m as u16).swap_bytes() as i16 as i32 as u32, None),
        };
        if set_flags
            && !matches!(
                self.operation,
                Operation::Clz
                    | Operation::Rbit
                    | Operation::Rev
                    | Operation::Rev16
                    | Operation::Revsh
                    | Operation::Movt
            )
        {
            state
                .registers
                .update_nzcv(|flags| flags.negative = result >> 31 != 0);
            state
                .registers
                .update_nzcv(|flags| flags.zero = result == 0);
            if let Some((carry, overflow)) = arithmetic_flags {
                state.registers.update_nzcv(|flags| flags.carry = carry);
                state
                    .registers
                    .update_nzcv(|flags| flags.overflow = overflow);
            } else if let Some(carry) = shift_carry {
                state.registers.update_nzcv(|flags| flags.carry = carry);
            }
        }
        if !compares {
            state.write_r(self.destination, result);
        }
        self.writes_pc().then_some(state.pc)
    }
}

fn add(n: u32, m: u32, carry: bool) -> (u32, Option<(bool, bool)>) {
    let full = u64::from(n) + u64::from(m) + u64::from(carry);
    let result = full as u32;
    (
        result,
        Some((full >> 32 != 0, (!(n ^ m) & (n ^ result)) >> 31 != 0)),
    )
}

pub(super) fn operand(value: Operand, state: &GuestState) -> (u32, Option<bool>) {
    match value {
        Operand::Immediate { value, rotated } => (value, rotated.then_some(value >> 31 != 0)),
        Operand::Register(index) => (state.read_r(index), None),
        Operand::Shift {
            register,
            kind,
            amount,
        } => {
            let value = state.read_r(register);
            let immediate = matches!(amount, Amount::Immediate(_));
            let amount = match amount {
                Amount::Immediate(value) => u32::from(value),
                Amount::Register(index) => state.read_r(index) & 255,
            };
            shift(value, kind, amount, immediate, state.registers.nzcv().carry)
        }
    }
}
pub(super) fn shift(
    value: u32,
    kind: u8,
    mut amount: u32,
    immediate: bool,
    carry: bool,
) -> (u32, Option<bool>) {
    if immediate && amount == 0 {
        match kind {
            1 | 2 => amount = 32,
            3 => {
                return (
                    (u32::from(carry) << 31) | (value >> 1),
                    Some(value & 1 != 0),
                );
            }
            _ => {}
        }
    }
    if amount == 0 {
        return (value, None);
    }
    match kind {
        0 => (
            if amount < 32 { value << amount } else { 0 },
            Some(amount <= 32 && (value >> (32 - amount)) & 1 != 0),
        ),
        1 => (
            if amount < 32 { value >> amount } else { 0 },
            Some(amount <= 32 && (value >> (amount - 1)) & 1 != 0),
        ),
        2 => (
            ((value as i32) >> amount.min(31)) as u32,
            Some((value >> (amount.min(32) - 1)) & 1 != 0),
        ),
        _ => {
            let result = value.rotate_right(amount);
            (result, Some(result >> 31 != 0))
        }
    }
}
