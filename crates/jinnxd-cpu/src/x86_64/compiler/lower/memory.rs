use super::{Binary, Builder, Node, Operation};
use crate::{
    a64::{Address, Index, RegisterBank, Shift, Transfer, Width},
    guest::{DecodedInstruction, Semantics},
};
use regalloc2::{Operand, PRegSet, VReg};

impl Builder {
    pub(super) fn memory_instruction(&mut self, decoded: DecodedInstruction, pc: u64) -> bool {
        self.memory_pc = pc;
        if let Semantics::VectorMemory(value) = decoded.semantics() {
            return self.vector_memory(value, decoded, pc);
        }
        if let Semantics::A32(crate::guest::a32::A32Instruction::Memory(value)) =
            decoded.semantics()
        {
            return self.a32_memory(value, decoded, pc);
        }
        if let Semantics::Atomic(value) = decoded.semantics() {
            return self.atomic_memory(value, decoded, pc);
        }
        if let Semantics::AtomicRmw(value) = decoded.semantics() {
            return self.atomic_rmw_memory(value);
        }
        if let Semantics::System(crate::guest::system::SystemInstruction::Cache {
            id: 0x5ba1,
            register,
        }) = decoded.semantics()
        {
            let address = self.read(register, false);
            let zero = self.constant(0);
            for i in 0..crate::guest::system::DCZ_SIZE_IN_BYTES / 8 {
                let offset = self.constant(i * 8);
                let address = self
                    .ir
                    .binary(Binary::Add, Width::X64, false, address, offset);
                self.guest_access(address, 8, false, Some(zero));
            }
            return true;
        }
        let Semantics::Memory(instruction) = decoded.semantics() else {
            return false;
        };
        let vector = instruction.bank() == RegisterBank::Vector;
        // STZ2G's 16-byte zero-register elements take the native transfer.
        if !vector && instruction.bytes() == 16 {
            return false;
        }
        let mut writeback = None;
        let address = match instruction.address() {
            Address::Literal(offset) => self.constant(pc.wrapping_add_signed(offset)),
            Address::Immediate { base, offset, mode } => {
                let old = self.read(base, true);
                let offset = self.constant(offset as u64);
                let adjusted = self.ir.binary(Binary::Add, Width::X64, false, old, offset);
                if mode != Index::Offset {
                    writeback = Some((base, adjusted));
                }
                if mode == Index::Post { old } else { adjusted }
            }
            Address::Register {
                base,
                index,
                extension,
                shift,
            } => {
                let base = self.read(base, true);
                let index = self.read(index, false);
                let bits = 8 << (extension & 3);
                let index = if bits == 64 {
                    index
                } else {
                    self.ir.unary(
                        Operation::Extend {
                            width: Width::X64,
                            bits,
                            signed: extension & 4 != 0,
                        },
                        Some(index),
                    )
                };
                let index = self.shift(index, Shift::Left, shift, Width::X64);
                self.ir.binary(Binary::Add, Width::X64, false, base, index)
            }
        };
        let write = instruction.transfer() == Transfer::Store;
        // Store inputs precede all transfers, including base-register aliases.
        let values: Vec<_> = (0..instruction.count())
            .map(|i| {
                if !write {
                    None
                } else if vector {
                    Some(self.read_vector(instruction.registers()[i as usize]))
                } else {
                    Some(self.read(instruction.registers()[i as usize], false))
                }
            })
            .collect();
        for i in 0..instruction.count() {
            let offset = self.constant(u64::from(i) * u64::from(instruction.bytes()));
            let address = self
                .ir
                .binary(Binary::Add, Width::X64, false, address, offset);
            let value = self.guest_access(address, instruction.bytes(), vector, values[i as usize]);
            if !write {
                if vector {
                    self.write_vector(instruction.registers()[i as usize], value);
                } else {
                    let value = match instruction.transfer() {
                        Transfer::LoadSigned32 | Transfer::LoadSigned64 => self.ir.unary(
                            Operation::Extend {
                                width: if instruction.transfer() == Transfer::LoadSigned32 {
                                    Width::W32
                                } else {
                                    Width::X64
                                },
                                bits: instruction.bytes() * 8,
                                signed: true,
                            },
                            Some(value),
                        ),
                        _ => value,
                    };
                    self.write(instruction.registers()[i as usize], false, value);
                }
            }
        }
        if let Some((register, value)) = writeback {
            self.write(register, true, value);
        }
        true
    }
    fn guest_access(
        &mut self,
        address: VReg,
        bytes: u8,
        vector: bool,
        store: Option<VReg>,
    ) -> VReg {
        if vector && bytes < 4 {
            let store = store.map(|input| self.vector_get(input, bytes, 0));
            let value = self.guest_access(address, bytes, false, store);
            return if store.is_some() {
                value
            } else {
                self.ir.vector_from_integer(value, Width::W32)
            };
        }

        let pointer = self.guest_pointer(address);
        let value = store.unwrap_or_else(|| {
            if vector {
                self.ir.vector_value()
            } else {
                self.ir.value()
            }
        });
        self.ir.nodes.push(Node {
            operation: Operation::GuestAccess {
                pc: self.memory_pc,
                displacement: 0,
                scale: 0,
                bytes,
                write: store.is_some(),
                vector,
                predicated: false,
                noticed: false,
            },
            operands: vec![
                Operand::reg_use_at_end(address),
                Operand::reg_use_at_end(pointer),
                if store.is_some() {
                    Operand::reg_use_at_end(value)
                } else {
                    Operand::reg_def(value)
                },
            ],
            clobbers: PRegSet::empty(),
        });
        value
    }
    pub(super) fn conditional_access(
        &mut self,
        address: VReg,
        bytes: u8,
        store: Option<VReg>,
        predicate: Option<VReg>,
    ) -> VReg {
        let value = self.guest_access(address, bytes, false, store);
        if let Some(predicate) = predicate {
            let node = self.ir.nodes.last_mut().unwrap();
            let Operation::GuestAccess { predicated, .. } = &mut node.operation else {
                unreachable!()
            };
            *predicated = true;
            node.operands.push(Operand::reg_use_at_end(predicate));
        }
        value
    }
    pub(super) fn guest_pointer(&mut self, address: VReg) -> VReg {
        if !super::super::memory::uses_guest_segment(self.abi) {
            let base = if let Some(base) = self.memory_base {
                base
            } else {
                let base = self.ir.unary(Operation::MemoryBase, None);
                self.memory_base = Some(base);
                base
            };
            self.ir
                .binary(Binary::Add, Width::X64, false, address, base)
        } else {
            address
        }
    }
    pub(super) fn monitor_store(&mut self, field: u8, value: VReg) {
        let context = self.context();
        self.ir.nodes.push(Node {
            operation: Operation::MonitorStore(field),
            operands: vec![Operand::reg_use(context), Operand::reg_use(value)],
            clobbers: PRegSet::empty(),
        });
    }
    /// The recorded address after an exclusive load: the granule of
    /// `address` replaces the bits `ExclusiveMonitor::address_bits` selects.
    fn reservation_address(&mut self, address: VReg, a32: bool) -> VReg {
        use crate::guest::ExclusiveMonitor;
        let bits = ExclusiveMonitor::address_bits(a32);
        let mask = self.constant(ExclusiveMonitor::ADDRESS_MASK & bits);
        let granule = self
            .ir
            .binary(Binary::And, Width::X64, false, address, mask);
        if bits == u64::MAX {
            return granule;
        }
        let previous = self.load(
            Operation::Load(super::super::memory::monitor_offset(0)),
            false,
        );
        let kept = self.constant(!bits);
        let kept = self
            .ir
            .binary(Binary::And, Width::X64, false, previous, kept);
        self.ir.binary(Binary::Or, Width::X64, false, kept, granule)
    }
    /// Big-endian A32 pairs swap their two words; each word keeps its byte order.
    fn a32_pair_words(&mut self, first: VReg, second: VReg) -> (VReg, VReg) {
        let endian = self.memory_endian_flag();
        (
            self.ir.select(endian, second, first),
            self.ir.select(endian, first, second),
        )
    }
    pub(super) fn monitor_store_if(&mut self, field: u8, value: VReg, predicate: Option<VReg>) {
        let value = if let Some(predicate) = predicate {
            let previous = self.load(
                Operation::Load(super::super::memory::monitor_offset(field)),
                false,
            );
            self.ir.select(predicate, value, previous)
        } else {
            value
        };
        self.monitor_store(field, value);
    }
    fn atomic_read_register(
        &mut self,
        register: u8,
        decoded: DecodedInstruction,
        pc: u64,
        sp: bool,
    ) -> VReg {
        if decoded.mode() == crate::guest::ExecutionMode::A64 {
            self.read(register, sp)
        } else {
            self.read_a32(register, pc, decoded.mode())
        }
    }
    fn atomic_write_register(
        &mut self,
        register: u8,
        value: VReg,
        decoded: DecodedInstruction,
        pc: u64,
        predicate: Option<VReg>,
    ) {
        if decoded.mode() == crate::guest::ExecutionMode::A64 {
            self.write(register, false, value);
        } else {
            self.memory_write_a32(register, value, predicate, decoded, pc);
        }
    }
    pub(super) fn memory_fence(&mut self) {
        self.ir.nodes.push(Node {
            operation: Operation::MemoryFence,
            operands: vec![],
            clobbers: PRegSet::empty(),
        });
    }
    fn atomic_memory(
        &mut self,
        value: crate::guest::atomic::AtomicInstruction,
        decoded: DecodedInstruction,
        pc: u64,
    ) -> bool {
        use regalloc2::{PReg, RegClass};
        let a32 = decoded.mode() != crate::guest::ExecutionMode::A64;
        if a32 && value.load && value.pair && value.registers.contains(&15) {
            return false;
        }
        // 16-byte atomics, which are exclusive pairs, use the checked helper,
        // which faults a misaligned pair before the access; the host's 16-byte
        // compare-exchange would raise a general-protection fault instead.
        if value.bytes == 16 {
            return false;
        }
        let predicate = self.predicate(decoded);
        let address = self.atomic_read_register(value.base, decoded, pc, true);
        if a32 && !value.load && value.exclusive && value.status == 15 {
            let empty = self.constant(u64::MAX);
            self.monitor_store_if(0, empty, predicate);
            let one = self.constant(1);
            self.memory_write_a32(15, one, predicate, decoded, pc);
            return true;
        }
        if value.load {
            let low = self.conditional_access(address, value.bytes, None, predicate);
            if value.exclusive {
                let reserved = self.reservation_address(address, a32);
                let high = self.constant(0);
                self.monitor_store_if(0, reserved, predicate);
                self.monitor_store_if(1, low, predicate);
                self.monitor_store_if(2, high, predicate);
            }
            if value.pair && value.bytes == 8 {
                let high = self.shift(low, Shift::Right, 32, Width::X64);
                let low = self.narrow(low, Width::W32);
                let (low, high) = if a32 {
                    self.a32_pair_words(low, high)
                } else {
                    (low, high)
                };
                self.atomic_write_register(value.registers[0], low, decoded, pc, predicate);
                self.atomic_write_register(value.registers[1], high, decoded, pc, predicate);
            } else {
                self.atomic_write_register(value.registers[0], low, decoded, pc, predicate);
            }
        } else {
            let mut low = self.atomic_read_register(value.registers[0], decoded, pc, false);
            let mut high = if value.pair {
                self.atomic_read_register(value.registers[1], decoded, pc, false)
            } else {
                self.constant(0)
            };
            if a32 && value.pair {
                (low, high) = self.a32_pair_words(low, high);
            }
            if value.pair && value.bytes == 8 {
                // The second register's word is ORed over all 64 bits of the first.
                let shifted = self.shift(high, Shift::Left, 32, Width::X64);
                low = self.ir.binary(Binary::Or, Width::X64, false, low, shifted);
            }
            if value.exclusive {
                let context = self.context();
                let pointer = self.guest_pointer(address);
                let result = self.ir.value();
                let mut operands = vec![
                    Operand::reg_use_at_end(context),
                    Operand::reg_use_at_end(address),
                    Operand::reg_use_at_end(pointer),
                    Operand::reg_use_at_end(low),
                    Operand::reg_def(result),
                ];
                if let Some(predicate) = predicate {
                    operands.push(Operand::reg_use_at_end(predicate));
                }
                let clobbers: PRegSet = [PReg::new(0, RegClass::Int)].into_iter().collect();
                self.ir.nodes.push(Node {
                    operation: Operation::GuestExclusiveStore {
                        pc,
                        bytes: value.bytes,
                        predicated: predicate.is_some(),
                        a32,
                    },
                    operands,
                    clobbers,
                });
                self.atomic_write_register(value.status, result, decoded, pc, predicate);
            } else {
                self.conditional_access(address, value.bytes, Some(low), predicate);
            }
            if value.release {
                self.memory_fence();
            }
        }
        true
    }
}
