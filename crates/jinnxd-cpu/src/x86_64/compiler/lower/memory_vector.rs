use super::{Binary, Builder};
use crate::{
    a64::Width,
    guest::{DecodedInstruction, ExecutionMode, vector_memory::VectorMemory},
};
use regalloc2::VReg;

impl Builder {
    #[expect(
        clippy::too_many_arguments,
        reason = "one checked lane access combines lane selection with predicate and decoded instruction state"
    )]
    fn vector_memory_lane(
        &mut self,
        register: u8,
        lane: u8,
        bytes: u8,
        address: VReg,
        load: bool,
        predicate: Option<VReg>,
        decoded: DecodedInstruction,
    ) {
        let old = self.read_vector(register);
        let store = if load {
            None
        } else {
            let value = self.vector_get(old, bytes, lane);
            Some(if decoded.mode() == ExecutionMode::A64 {
                value
            } else {
                self.memory_endian(value, bytes)
            })
        };
        let value = self.conditional_access(address, bytes, store, predicate);
        if load {
            let value = if decoded.mode() == ExecutionMode::A64 {
                value
            } else {
                self.memory_endian(value, bytes)
            };
            let value = if let Some(predicate) = predicate {
                let previous = self.vector_get(old, bytes, lane);
                self.ir.select(predicate, value, previous)
            } else {
                value
            };
            let result = self.vector_put(old, value, bytes, lane);
            self.write_vector(register, result);
        }
    }
    fn vector_memory_double(
        &mut self,
        register: u8,
        address: VReg,
        load: bool,
        predicate: Option<VReg>,
    ) {
        // A32 D accesses perform two word accesses, ordered by E, rather than a
        // single qword. Keeping that order preserves page-crossing stores.
        let old = self.read_vector(register / 2);
        let low = self.vector_get(old, 4, (register & 1) * 2);
        let high = self.vector_get(old, 4, (register & 1) * 2 + 1);
        let endian = self.memory_endian_flag();
        let mut values = [low, high];
        for (i, slot) in values.iter_mut().enumerate() {
            let offset = self.constant(i as u64 * 4);
            let address = self
                .ir
                .binary(Binary::Add, Width::W32, false, address, offset);
            let store = if load {
                None
            } else {
                let value = if i == 0 {
                    self.ir.select(endian, high, low)
                } else {
                    self.ir.select(endian, low, high)
                };
                Some(self.memory_endian(value, 4))
            };
            let value = self.conditional_access(address, 4, store, predicate);
            if load {
                *slot = self.memory_endian(value, 4);
            }
        }
        if load {
            let first = self.ir.select(endian, values[1], values[0]);
            let second = self.ir.select(endian, values[0], values[1]);
            let first = predicate.map_or(first, |p| self.ir.select(p, first, low));
            let second = predicate.map_or(second, |p| self.ir.select(p, second, high));
            let result = self.vector_put(old, first, 4, (register & 1) * 2);
            let result = self.vector_put(result, second, 4, (register & 1) * 2 + 1);
            self.write_vector(register / 2, result);
        }
    }
    pub(super) fn vector_memory(
        &mut self,
        instruction: VectorMemory,
        decoded: DecodedInstruction,
        pc: u64,
    ) -> bool {
        let predicate = self.predicate(decoded);
        match instruction {
            VectorMemory::A64Structure { .. } => {
                self.vector_memory_a64_structure(instruction, decoded)
            }
            VectorMemory::A32Immediate { .. } => {
                self.vector_memory_a32_immediate(instruction, decoded, pc, predicate)
            }
            VectorMemory::A32Multiple { .. } => {
                self.vector_memory_a32_multiple(instruction, decoded, pc, predicate)
            }
            VectorMemory::A32Structure { .. } => {
                self.vector_memory_a32_structure(instruction, decoded, pc, predicate)
            }
        }
    }

    fn vector_memory_a64_structure(
        &mut self,
        instruction: VectorMemory,
        decoded: DecodedInstruction,
    ) -> bool {
        let VectorMemory::A64Structure {
            rn,
            rm,
            rt,
            size,
            reps,
            count,
            elements,
            index,
            replicate,
            multiple,
            quad,
            writeback,
            load,
        } = instruction
        else {
            unreachable!()
        };
        let base = self.read(rn, true);
        let mut offset = 0;
        for rep in 0..reps {
            for elem in 0..if multiple { elements } else { 1 } {
                for part in 0..count {
                    let register = (rt + rep + part) & 31;
                    let displacement = self.constant(offset);
                    let address =
                        self.ir
                            .binary(Binary::Add, Width::X64, false, base, displacement);
                    if replicate {
                        for lane in 0..elements {
                            self.vector_memory_lane(
                                register,
                                lane,
                                1 << size,
                                address,
                                true,
                                None,
                                decoded,
                            );
                        }
                    } else {
                        self.vector_memory_lane(
                            register,
                            if multiple { elem } else { index },
                            1 << size,
                            address,
                            load,
                            None,
                            decoded,
                        );
                    }
                    if load && !quad && (replicate || multiple && elem + 1 == elements) {
                        let old = self.read_vector(register);
                        let result = self.vector_clear(old, 8);
                        self.write_vector(register, result);
                    }
                    offset += 1 << size;
                }
            }
        }
        if writeback {
            let offset = if rm == 31 {
                self.constant(offset)
            } else {
                self.read(rm, false)
            };
            let value = self.ir.binary(Binary::Add, Width::X64, false, base, offset);
            self.write(rn, true, value);
        }
        true
    }

    fn vector_memory_a32_immediate(
        &mut self,
        instruction: VectorMemory,
        decoded: DecodedInstruction,
        pc: u64,
        predicate: Option<VReg>,
    ) -> bool {
        let VectorMemory::A32Immediate {
            rn,
            vd,
            size,
            offset,
            load,
        } = instruction
        else {
            unreachable!()
        };
        let mut base = self.read_a32(rn, pc, decoded.mode());
        if load && rn == 15 {
            let mask = self.constant(u64::from(!3u32));
            base = self.ir.binary(Binary::And, Width::W32, false, base, mask);
        }
        let offset = self.constant(offset as u64);
        let address = self.ir.binary(Binary::Add, Width::W32, false, base, offset);
        if size == 3 {
            self.vector_memory_double(vd, address, load, predicate);
        } else {
            self.vector_memory_lane(
                vd / 4,
                (vd & 3) << (2 - size),
                1 << size,
                address,
                load,
                predicate,
                decoded,
            );
        }
        true
    }

    fn vector_memory_a32_multiple(
        &mut self,
        instruction: VectorMemory,
        decoded: DecodedInstruction,
        pc: u64,
        predicate: Option<VReg>,
    ) -> bool {
        let VectorMemory::A32Multiple {
            rn,
            first,
            double,
            count,
            offset,
            post,
            load,
        } = instruction
        else {
            unreachable!()
        };
        let base = self.read_a32(rn, pc, decoded.mode());
        let displacement = self.constant(offset as u64);
        let address = self
            .ir
            .binary(Binary::Add, Width::W32, false, base, displacement);
        let displacement = self.constant(post as u64);
        let adjusted = self
            .ir
            .binary(Binary::Add, Width::W32, false, base, displacement);
        if post != 0 && rn == 15 {
            self.memory_write_a32(rn, adjusted, predicate, decoded, pc);
            return true;
        }
        for item in (0..count).step_by(if double { 2 } else { 1 }) {
            let register = first + item;
            let displacement = self.constant(u64::from(item) * 4);
            let address = self
                .ir
                .binary(Binary::Add, Width::W32, false, address, displacement);
            if double {
                self.vector_memory_double(register / 2, address, load, predicate);
            } else {
                self.vector_memory_lane(
                    register / 4,
                    register & 3,
                    4,
                    address,
                    load,
                    predicate,
                    decoded,
                );
            }
        }
        if post != 0 {
            self.memory_write_a32(rn, adjusted, predicate, decoded, pc);
        }
        true
    }

    fn vector_memory_a32_structure(
        &mut self,
        instruction: VectorMemory,
        decoded: DecodedInstruction,
        pc: u64,
        predicate: Option<VReg>,
    ) -> bool {
        let VectorMemory::A32Structure {
            rn,
            rm,
            vd,
            size,
            increment,
            count,
            regs,
            elements,
            index,
            replicate,
            single,
            load,
        } = instruction
        else {
            unreachable!()
        };
        let base = self.read_a32(rn, pc, decoded.mode());
        let mut offset = 0u64;
        for reg in 0..regs {
            for elem in 0..elements {
                for part in 0..count {
                    let d = vd + reg + part * if count > 1 || single { increment } else { 1 };
                    let displacement = self.constant(offset);
                    let address =
                        self.ir
                            .binary(Binary::Add, Width::W32, false, base, displacement);
                    if size == 3 {
                        self.vector_memory_double(d, address, load, predicate);
                    } else if replicate {
                        let repeats = if count > 1 { 1 } else { increment };
                        for register in d..d + repeats {
                            for lane in 0..8 >> size {
                                self.vector_memory_lane(
                                    register / 2,
                                    ((register & 1) << (3 - size)) + lane,
                                    1 << size,
                                    address,
                                    true,
                                    predicate,
                                    decoded,
                                );
                            }
                        }
                    } else {
                        self.vector_memory_lane(
                            d / 2,
                            ((d & 1) << (3 - size)) + if single { index } else { elem },
                            1 << size,
                            address,
                            load,
                            predicate,
                            decoded,
                        );
                    }
                    offset += 1 << size;
                }
            }
        }
        if rm != 15 {
            let offset = if rm == 13 {
                self.constant(
                    u64::from(count)
                        * if single {
                            1 << size
                        } else {
                            8 * u64::from(regs)
                        },
                )
            } else {
                self.read_a32(rm, pc, decoded.mode())
            };
            let value = self.ir.binary(Binary::Add, Width::W32, false, base, offset);
            self.memory_write_a32(rn, value, predicate, decoded, pc);
        }
        true
    }
}
