use super::{GuestState, SemanticFault};
use crate::a64::{Address, Index, LoadStore, RegisterBank, Transfer};
use jinnxd_memory::GuestMemory;

pub(super) fn execute(
    instruction: LoadStore,
    state: &mut GuestState,
    memory: &dyn GuestMemory,
) -> Result<(), SemanticFault> {
    let registers = &mut state.registers;
    let read_base = |index: u8| {
        if index == 31 {
            registers.sp
        } else {
            registers.x[usize::from(index)]
        }
    };
    let (address, writeback) = match instruction.address() {
        Address::Literal(offset) => (state.pc.wrapping_add_signed(offset), None),
        Address::Immediate { base, offset, mode } => {
            let value = read_base(base);
            let adjusted = value.wrapping_add_signed(offset);
            (
                if mode == Index::Post { value } else { adjusted },
                if mode == Index::Offset {
                    None
                } else {
                    Some((base, adjusted))
                },
            )
        }
        Address::Register {
            base,
            index,
            extension,
            shift,
        } => {
            let value = if index == 31 {
                0
            } else {
                registers.x[usize::from(index)]
            };
            let value = match extension {
                0 => u64::from(value as u8),
                1 => u64::from(value as u16),
                2 => u64::from(value as u32),
                4 => (value as i8 as i64) as u64,
                5 => (value as i16 as i64) as u64,
                6 => (value as i32 as i64) as u64,
                _ => value,
            };
            (read_base(base).wrapping_add(value << shift), None)
        }
    };
    let bytes = instruction.bytes();
    let write = instruction.transfer() == Transfer::Store;
    // Stores capture all operands before the first transfer. Loads commit in
    // transfer order, and only a fully completed instruction writes the base.
    let values = instruction
        .registers()
        .map(|register| match instruction.bank() {
            RegisterBank::Integer => u128::from(if register == 31 {
                0
            } else {
                registers.x[usize::from(register)]
            }),
            RegisterBank::Vector => {
                u128::from(registers.v[usize::from(register)][0])
                    | (u128::from(registers.v[usize::from(register)][1]) << 64)
            }
        });
    for index in 0..instruction.count() {
        let access_address = address.wrapping_add(u64::from(index) * u64::from(bytes));
        let mut data = values[usize::from(index)].to_le_bytes();
        let result = if write {
            memory.write(access_address, &data[..usize::from(bytes)])
        } else {
            data.fill(0);
            memory.read(access_address, &mut data[..usize::from(bytes)])
        };
        result.map_err(|error| {
            SemanticFault::memory_access(memory, access_address, bytes, write, error)
        })?;
        if !write {
            let register = usize::from(instruction.registers()[usize::from(index)]);
            let value = u128::from_le_bytes(data);
            match instruction.bank() {
                RegisterBank::Vector => {
                    registers.v[register] = [value as u64, (value >> 64) as u64]
                }
                RegisterBank::Integer if register != 31 => {
                    let shift = 64 - u32::from(bytes) * 8;
                    registers.x[register] = match instruction.transfer() {
                        Transfer::LoadSigned32 => {
                            (((value as u64) << shift) as i64 >> shift) as u32 as u64
                        }
                        Transfer::LoadSigned64 => {
                            (((value as u64) << shift) as i64 >> shift) as u64
                        }
                        _ => value as u64,
                    };
                }
                _ => {}
            }
        }
    }
    if let Some((base, value)) = writeback {
        if base == 31 {
            registers.sp = value;
        } else {
            registers.x[usize::from(base)] = value;
        }
    }
    Ok(())
}
