//! Allocated A32 address, endian and writeback operations around guest accesses.
use super::{Binary, Builder, Node, Operation};
use crate::{
    a64::{Shift, Width},
    guest::{
        A32Status, DecodedInstruction, ExecutionMode, GuestState, a32::memory::MemoryInstruction,
    },
};
use regalloc2::{Operand, PRegSet, VReg};
use std::mem::offset_of;

impl Builder {
    pub(super) fn memory_endian_flag(&mut self) -> VReg {
        self.load(
            Operation::Load8(super::super::a32::relative(
                offset_of!(GuestState, a32) + offset_of!(A32Status, big_endian),
            )),
            false,
        )
    }
    pub(super) fn memory_endian(&mut self, value: VReg, bytes: u8) -> VReg {
        if bytes == 1 {
            return value;
        }
        let endian = self.memory_endian_flag();
        let swapped = self.ir.unary(
            Operation::ByteSwap(if bytes == 8 { Width::X64 } else { Width::W32 }),
            Some(value),
        );
        let swapped = if bytes == 2 {
            self.shift(swapped, Shift::Right, 16, Width::W32)
        } else {
            swapped
        };
        self.ir.select(endian, swapped, value)
    }
    fn memory_state_store(&mut self, operation: Operation, value: VReg) {
        let context = self.context();
        self.ir.nodes.push(Node {
            operation,
            operands: vec![Operand::reg_use(context), Operand::reg_use(value)],
            clobbers: PRegSet::empty(),
        });
    }
    fn memory_pc(
        &mut self,
        value: VReg,
        predicate: Option<VReg>,
        decoded: DecodedInstruction,
        pc: u64,
        exchange: bool,
    ) {
        let next = super::super::graph::decode::next(pc, decoded);
        let skipped = self.constant(next);
        let value = if exchange {
            let one = self.constant(1);
            let thumb = self.ir.binary(Binary::And, Width::W32, false, value, one);
            let arm_mode = self.constant(ExecutionMode::Arm as u64);
            let thumb_mode = self.constant(ExecutionMode::Thumb as u64);
            let mode = self.ir.select(thumb, thumb_mode, arm_mode);
            let mode = if let Some(predicate) = predicate {
                let old = self.constant(decoded.mode() as u64);
                self.ir.select(predicate, mode, old)
            } else {
                mode
            };
            self.memory_state_store(
                Operation::Store8(super::super::a32::relative(offset_of!(GuestState, mode))),
                mode,
            );
            let arm_mask = self.constant(u64::from(!3u32));
            let thumb_mask = self.constant(u64::from(!1u32));
            let mask = self.ir.select(thumb, thumb_mask, arm_mask);
            self.ir.binary(Binary::And, Width::W32, false, value, mask)
        } else {
            value
        };
        let value = predicate.map_or(value, |p| self.ir.select(p, value, skipped));
        self.memory_state_store(Operation::Store(super::super::a32::pc_offset()), value);
    }
    pub(super) fn memory_write_a32(
        &mut self,
        register: u8,
        value: VReg,
        predicate: Option<VReg>,
        decoded: DecodedInstruction,
        pc: u64,
    ) {
        if register == 15 {
            self.memory_pc(value, predicate, decoded, pc, true);
        } else {
            self.write_a32(register, value, predicate);
        }
    }
    #[expect(
        clippy::too_many_arguments,
        reason = "one checked A32 access combines transfer semantics with predicate and decoded instruction state"
    )]
    fn a32_transfer(
        &mut self,
        register: u8,
        address: VReg,
        bytes: u8,
        load: bool,
        signed: bool,
        predicate: Option<VReg>,
        decoded: DecodedInstruction,
        pc: u64,
    ) {
        let store = if load {
            None
        } else {
            let source = self.read_a32(register, pc, decoded.mode());
            Some(self.memory_endian(source, bytes))
        };
        let result = self.conditional_access(address, bytes, store, predicate);
        if load {
            let result = self.memory_endian(result, bytes);
            let result = if signed {
                self.ir.unary(
                    Operation::Extend {
                        width: Width::W32,
                        bits: bytes * 8,
                        signed: true,
                    },
                    Some(result),
                )
            } else {
                result
            };
            self.memory_write_a32(register, result, predicate, decoded, pc);
        }
    }
    pub(super) fn a32_memory(
        &mut self,
        instruction: MemoryInstruction,
        decoded: DecodedInstruction,
        pc: u64,
    ) -> bool {
        let predicate = self.predicate(decoded);
        match instruction {
            MemoryInstruction::Single {
                base,
                registers,
                operand,
                add,
                index,
                writeback,
                bytes,
                pair,
                load,
                signed,
            } => {
                let mut old = self.read_a32(base, pc, decoded.mode());
                if base == 15 {
                    let mask = self.constant(u64::from(!3u32));
                    old = self.ir.binary(Binary::And, Width::W32, false, old, mask);
                }
                let (offset, _) = self.a32_operand(operand, pc, decoded.mode());
                let adjusted = self.ir.binary(
                    if add { Binary::Add } else { Binary::Subtract },
                    Width::W32,
                    false,
                    old,
                    offset,
                );
                let deferred = base != 15
                    && registers[0] != base
                    && (!pair || (registers[1] != base && !registers.contains(&15)));
                if writeback && !deferred {
                    self.memory_write_a32(base, adjusted, predicate, decoded, pc);
                    if base == 15 {
                        return true;
                    }
                }
                let address = if index { adjusted } else { old };
                for element in 0..if pair { 2 } else { 1 } {
                    let offset = self.constant(u64::from(element * bytes));
                    let address = self
                        .ir
                        .binary(Binary::Add, Width::W32, false, address, offset);
                    self.a32_transfer(
                        registers[element as usize],
                        address,
                        bytes,
                        load,
                        signed,
                        predicate,
                        decoded,
                        pc,
                    );
                    if load && registers[element as usize] == 15 {
                        break;
                    }
                }
                if writeback && deferred {
                    self.memory_write_a32(base, adjusted, predicate, decoded, pc);
                }
            }
            MemoryInstruction::Multiple {
                base,
                mask,
                offset,
                post_offset,
                load,
                first_base_store_defined,
            } => {
                let old = self.read_a32(base, pc, decoded.mode());
                let offset = self.constant(offset as u64);
                let address = self.ir.binary(Binary::Add, Width::W32, false, old, offset);
                let post = self.constant(post_offset as u64);
                let adjusted = self.ir.binary(Binary::Add, Width::W32, false, old, post);
                let deferred = base != 15
                    && (mask & (1 << base) == 0
                        || (!load
                            && first_base_store_defined
                            && mask.trailing_zeros() == u32::from(base)));
                if !deferred && load && post_offset != 0 && (base != 15 || mask & (1 << 15) == 0) {
                    self.memory_write_a32(base, adjusted, predicate, decoded, pc);
                    if base == 15 {
                        return true;
                    }
                }
                let mut completed = 0u8;
                for register in 0..16 {
                    if mask & (1 << register) == 0 {
                        continue;
                    }
                    let offset = self.constant(u64::from(completed) * 4);
                    let address = self
                        .ir
                        .binary(Binary::Add, Width::W32, false, address, offset);
                    self.a32_transfer(register, address, 4, load, false, predicate, decoded, pc);
                    if !deferred && !load && completed == 0 && post_offset != 0 {
                        self.memory_write_a32(base, adjusted, predicate, decoded, pc);
                        if base == 15 {
                            return true;
                        }
                    }
                    completed += 1;
                }
                if deferred && post_offset != 0 {
                    self.memory_write_a32(base, adjusted, predicate, decoded, pc);
                }
            }
            MemoryInstruction::Table {
                base,
                index,
                halfword,
            } => {
                let base = self.read_a32(base, pc, decoded.mode());
                let index = self.read_a32(index, pc, decoded.mode());
                let offset = self.shift(index, Shift::Left, u8::from(halfword), Width::W32);
                let address = self.ir.binary(Binary::Add, Width::W32, false, base, offset);
                let value =
                    self.conditional_access(address, if halfword { 2 } else { 1 }, None, predicate);
                let value = self.memory_endian(value, if halfword { 2 } else { 1 });
                let value = self.shift(value, Shift::Left, 1, Width::W32);
                let pc_value = self.read_a32(15, pc, decoded.mode());
                let value = self
                    .ir
                    .binary(Binary::Add, Width::W32, false, pc_value, value);
                self.memory_pc(value, predicate, decoded, pc, false);
            }
        }
        true
    }
}
