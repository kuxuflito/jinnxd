mod a32;
mod atomic_rmw;
mod crypto;
mod flags;
mod floating;
mod floating_a32;
mod floating_a32_integer;
mod floating_a32_round;
mod floating_a32_system;
mod floating_a32_width;
mod floating_integer;
mod floating_math;
mod floating_pair;
mod floating_select;
mod floating_system;
pub(super) mod locals;
mod memory;
mod memory_a32;
mod memory_vector;
mod scalar;
mod simd;
mod simd_a32;
mod simd_move;
mod simd_permutation;
mod simd_saturate;
mod simd_shift;
mod simd_sse2;
mod simd_widen;
mod state;
mod system;
mod vector;
use super::ir::{Binary, Ir, Node, Operation};
use crate::a64::{A64State, Instruction, MoveOperation, Operand, Shift, Width};
use crate::guest::{DecodedInstruction, ExecutionMode};
use regalloc2::{PRegSet, RegClass, VReg};
use std::collections::HashMap;
use std::mem::offset_of;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) enum Home {
    Context,
    Nzcv,
    Scalar(i32),
    Vector(i32),
}
impl Home {
    pub fn offset(self) -> i32 {
        match self {
            Self::Scalar(offset) | Self::Vector(offset) => offset,
            Self::Context => 0,
            Self::Nzcv => super::flags::OFFSET,
        }
    }
    pub fn class(self) -> RegClass {
        match self {
            Self::Scalar(_) | Self::Context | Self::Nzcv => RegClass::Int,
            Self::Vector(_) => RegClass::Float,
        }
    }
    /// How the home is stored; the context pointer has no context storage.
    pub(super) fn store(self) -> Option<HomeStore> {
        match self {
            Self::Context => None,
            Self::Vector(_) => Some(HomeStore::Vector),
            Self::Nzcv | Self::Scalar(_) => Some(HomeStore::of(self.offset())),
        }
    }
}
/// How a context field is stored. Publication, synchronization spans and
/// context stores share this one width table.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum HomeStore {
    /// A32 status bytes (IT, Q, GE, mode).
    Byte,
    Word,
    /// Unpacked NZCV, one flag per byte, stored as `value & 0x01010101`.
    Flags,
    Quad,
    Vector,
}
impl HomeStore {
    pub(super) fn of(offset: i32) -> Self {
        if super::a32::status_byte(offset) {
            Self::Byte
        } else if offset
            == crate::x86_64::compiler::layout::registers(std::mem::offset_of!(
                crate::a64::A64State,
                nzcv
            ))
        {
            Self::Flags
        } else if [
            crate::x86_64::compiler::layout::registers(std::mem::offset_of!(
                crate::a64::A64State,
                fpsr
            )),
            crate::x86_64::compiler::layout::registers(crate::a64::A64State::FPCR_OFFSET),
            super::flags::OFFSET,
            super::a32::fp_flags_offset(),
        ]
        .contains(&offset)
        {
            Self::Word
        } else {
            Self::Quad
        }
    }
    pub(super) fn bytes(self) -> i32 {
        match self {
            Self::Byte => 1,
            Self::Word | Self::Flags => 4,
            Self::Quad => 8,
            Self::Vector => 16,
        }
    }
}
/// The unpacked NZCV layout keeps one flag in the low bit of each byte.
pub(super) const FLAG_BYTES: i32 = 0x0101_0101;
pub(super) struct GuardedInstruction {
    pub predicate: VReg,
    pub body: Builder,
    pub homes: Vec<Home>,
    pub skipped: Vec<VReg>,
    pub written: Vec<VReg>,
}
#[derive(Clone)]
pub(super) struct Builder {
    pub precise_system_calls: bool,
    pub system_snapshots: HashMap<VReg, Vec<(Home, VReg)>>,
    unconditional_crypto: bool,
    pub simd_features: super::simd_features::Features,
    pub ir: Ir,
    pub local_events: Option<Vec<locals::LocalEvent>>,
    abi: super::super::Abi,
    homes: HashMap<i32, VReg>,
    dirty: HashMap<i32, VReg>,
    constants: HashMap<u64, VReg>,
    vectors: HashMap<i32, VReg>,
    dirty_vectors: HashMap<i32, VReg>,
    context: Option<VReg>,
    chain_context: bool,
    native_fp_mode: bool,
    pinned: bool,
    lazy_flags: Option<flags::Source>,
    pub native_memory: bool,
    memory_base: Option<VReg>,
    memory_pc: u64,
    unconditional_instruction: bool,
}
impl Builder {
    #[cfg(test)]
    pub fn new() -> Self {
        Self::new_for_abi(if cfg!(target_os = "windows") {
            super::super::Abi::Windows
        } else {
            super::super::Abi::SystemV
        })
    }
    pub fn new_for_abi(abi: super::super::Abi) -> Self {
        Self {
            precise_system_calls: true,
            system_snapshots: HashMap::new(),
            unconditional_crypto: false,
            simd_features: super::simd_features::Features::host(),
            abi,
            ir: Ir::default(),
            local_events: None,
            homes: HashMap::new(),
            dirty: HashMap::new(),
            constants: HashMap::new(),
            vectors: HashMap::new(),
            dirty_vectors: HashMap::new(),
            context: None,
            chain_context: false,
            native_fp_mode: false,
            pinned: false,
            lazy_flags: None,
            native_memory: false,
            memory_base: None,
            memory_pc: 0,
            unconditional_instruction: false,
        }
    }
    pub fn with_homes(values: usize, inputs: HashMap<Home, VReg>, abi: super::super::Abi) -> Self {
        let mut builder = Self::new_for_abi(abi);
        builder.ir.values = values;
        builder.native_fp_mode = true;
        for (home, value) in inputs {
            match home {
                Home::Context => builder.context = Some(value),
                Home::Nzcv => {
                    builder.homes.insert(super::flags::OFFSET, value);
                    builder.dirty.insert(super::flags::OFFSET, value);
                }
                Home::Scalar(offset) => {
                    builder.homes.insert(offset, value);
                    builder.dirty.insert(offset, value);
                }
                Home::Vector(offset) => {
                    builder.vectors.insert(offset, value);
                    builder.dirty_vectors.insert(offset, value);
                }
            }
        }
        builder
    }
    pub(super) fn configure_pinned(&mut self, enabled: bool) {
        self.pinned = enabled;
        if enabled {
            // Capture incoming ABI homes before helpers can reuse their host
            // registers; CFG edges carry these values as ordinary SSA inputs.
            for (offset, host) in super::call_convention::CONVENTION.pinned_homes() {
                if !self.homes.contains_key(&offset) {
                    let value = self.ir.value();
                    self.ir.nodes.push(Node {
                        operation: Operation::PinnedRead(host),
                        operands: vec![regalloc2::Operand::reg_def(value)],
                        clobbers: PRegSet::empty(),
                    });
                    self.homes.insert(offset, value);
                    self.dirty.insert(offset, value);
                }
            }
        }
    }
    /// Eliding call continuations get fresh dead flag locals instead of reading the deliberately
    /// stale architectural flag cell.
    pub(super) fn initialize_dead_call_flags(&mut self) {
        let zero = self.constant(0);
        self.write_packed(zero);
    }
    pub(super) fn flush_guest_call(&mut self) {
        let pinned: Vec<_> = if self.pinned {
            super::call_convention::CONVENTION
                .pinned_homes()
                .map(|(offset, host)| (offset, host, self.snapshots(&[offset])[0]))
                .collect()
        } else {
            Vec::new()
        };
        for (offset, _, _) in &pinned {
            self.dirty.remove(offset);
        }
        self.flush();
        for (_, host, value) in pinned {
            self.ir.nodes.push(Node {
                operation: Operation::PinnedWrite(host),
                operands: vec![regalloc2::Operand::reg_use(value)],
                clobbers: [regalloc2::PReg::new(usize::from(host), RegClass::Int)]
                    .into_iter()
                    .collect(),
            });
        }
    }
    fn scalar_home(offset: i32) -> Home {
        if offset == super::flags::OFFSET {
            Home::Nzcv
        } else {
            Home::Scalar(offset)
        }
    }
    fn guarded_body(&self) -> Self {
        let mut body = self.clone();
        body.ir.nodes.clear();
        if let Some(events) = &mut body.local_events {
            events.clear();
        }
        body
    }
    /// Linked bodies reload a lost context pointer from their frame's chain
    /// slot; only the entry receives it as the prologue's argument.
    pub(super) fn reload_context_from_chain(&mut self) {
        self.chain_context = true;
    }
    pub fn context(&mut self) -> VReg {
        if let Some(context) = self.context {
            return context;
        }
        let context = self.ir.value();
        if self.chain_context {
            self.ir.nodes.push(Node {
                operation: Operation::ContextLoad,
                operands: vec![regalloc2::Operand::reg_def(context)],
                clobbers: PRegSet::empty(),
            });
            self.context = Some(context);
            return context;
        }
        // The context argument is copied once at entry and the allocator
        // places it.
        self.ir.nodes.insert(
            0,
            Node {
                operation: Operation::ContextArgument,
                operands: vec![regalloc2::Operand::reg_fixed_def(
                    context,
                    regalloc2::PReg::new(
                        usize::from(super::encoding::first_argument(self.abi)),
                        RegClass::Int,
                    ),
                )],
                clobbers: PRegSet::empty(),
            },
        );
        self.context = Some(context);
        context
    }
    fn load(&mut self, operation: Operation, vector: bool) -> VReg {
        let context = self.context();
        let value = if vector {
            self.ir.vector_value()
        } else {
            self.ir.value()
        };
        self.ir.nodes.push(Node {
            operation,
            operands: vec![
                regalloc2::Operand::reg_use(context),
                regalloc2::Operand::reg_def(value),
            ],
            clobbers: PRegSet::empty(),
        });
        value
    }
    pub fn graph_snapshots(&mut self, homes: &[Home]) -> Vec<VReg> {
        if self.local_events.is_some() {
            assert_eq!(homes[0], Home::Context, "graph entry input");
            let context = self.context();
            // Lazy input loads precede the checkpoint that consumes this snapshot.
            self.local_event(locals::LocalOperation::Snapshot { context });
            vec![context]
        } else {
            self.snapshots_homes(homes)
        }
    }
    pub fn snapshots_homes(&mut self, homes: &[Home]) -> Vec<VReg> {
        homes
            .iter()
            .map(|home| match *home {
                Home::Context => self.context(),
                Home::Nzcv => self.packed_flags(),
                Home::Scalar(offset) => self.snapshots(&[offset])[0],
                Home::Vector(offset) => self.read_vector_offset(offset),
            })
            .collect()
    }
    pub fn read_vector(&mut self, register: u8) -> VReg {
        self.read_vector_offset(super::super::fp::vector_offset(register))
    }
    fn read_vector_offset(&mut self, offset: i32) -> VReg {
        if let Some(value) = self.vectors.get(&offset) {
            return *value;
        }
        self.flush_scalar_vector(offset);
        let value = self
            .local_read(Home::Vector(offset))
            .unwrap_or_else(|| self.load(Operation::LoadVector(offset), true));
        self.vectors.insert(offset, value);
        value
    }
    pub fn write_vector(&mut self, register: u8, value: VReg) {
        let offset = super::super::fp::vector_offset(register);
        for half in [offset, offset + 8] {
            self.homes.remove(&half);
            self.dirty.remove(&half);
        }
        self.vectors.insert(offset, value);
        self.dirty_vectors.insert(offset, value);
        self.local_write(Home::Vector(offset), value);
    }
    fn flush_scalar_vector(&mut self, offset: i32) {
        if self.local_events.is_some() {
            for half in [offset, offset + 8] {
                self.local_synchronize(Some(Home::Scalar(half)));
                self.dirty.remove(&half);
            }
            return;
        }
        for half in [offset, offset + 8] {
            if let Some(value) = self.dirty.remove(&half) {
                let context = self.context();
                self.ir.store(half, value, context);
            }
        }
    }
    fn flush_vector(&mut self, offset: i32) {
        if self.local_synchronize(Some(Home::Vector(offset))) {
            self.dirty_vectors.remove(&offset);
            return;
        }
        if let Some(value) = self.dirty_vectors.remove(&offset) {
            let context = self.context();
            self.ir.nodes.push(Node {
                operation: Operation::StoreVector(offset),
                operands: vec![
                    regalloc2::Operand::reg_use(context),
                    regalloc2::Operand::reg_use(value),
                ],
                clobbers: PRegSet::empty(),
            });
        }
    }
    fn scalar_vector_offset(offset: i32) -> Option<i32> {
        let start = crate::x86_64::compiler::layout::registers(offset_of!(A64State, v));
        (start..start + 512)
            .contains(&offset)
            .then(|| start + (offset - start) / 16 * 16)
    }
    pub fn snapshots(&mut self, offsets: &[i32]) -> Vec<VReg> {
        offsets
            .iter()
            .map(|offset| {
                if let Some(vector) = Self::scalar_vector_offset(*offset) {
                    self.flush_vector(vector);
                }
                if let Some(value) = self.homes.get(offset) {
                    *value
                } else {
                    let value = self
                        .local_read(Self::scalar_home(*offset))
                        .unwrap_or_else(|| {
                            self.load(
                                if *offset == Self::flags_offset()
                                    || *offset == super::flags::OFFSET
                                    || *offset
                                        == crate::x86_64::compiler::layout::registers(offset_of!(
                                            A64State, fpsr
                                        ))
                                    || *offset
                                        == crate::x86_64::compiler::layout::registers(
                                            A64State::FPCR_OFFSET,
                                        )
                                    || *offset == super::a32::fp_flags_offset()
                                {
                                    Operation::Load32(*offset)
                                } else if super::a32::status_byte(*offset) {
                                    Operation::Load8(*offset)
                                } else {
                                    Operation::Load(*offset)
                                },
                                false,
                            )
                        });
                    self.homes.insert(*offset, value);
                    value
                }
            })
            .collect()
    }
    pub fn flags_offset() -> i32 {
        crate::x86_64::compiler::layout::registers(offset_of!(A64State, nzcv))
    }
    pub fn flags(&mut self) -> VReg {
        self.snapshots(&[Self::flags_offset()])[0]
    }
    pub(super) fn write_home(&mut self, offset: i32, value: VReg) {
        if let Some(vector) = Self::scalar_vector_offset(offset) {
            self.flush_vector(vector);
            self.vectors.remove(&vector);
        }
        self.homes.insert(offset, value);
        self.dirty.insert(offset, value);
        self.local_write(Self::scalar_home(offset), value);
    }
    fn binary(
        &mut self,
        operation: Binary,
        width: Width,
        flags: bool,
        left: VReg,
        right: VReg,
    ) -> VReg {
        if flags && !super::flags::enabled() {
            let result = self.ir.binary(operation, width, false, left, right);
            let flags = self.ir.arithmetic_flags(operation, width, left, right);
            self.write_home(Self::flags_offset(), flags);
            return result;
        }
        if flags {
            let (result, flags) = self.ir.packed_alu(operation, width, left, right, None);
            self.write_packed(flags);
            let immediate = self.constants.iter().find_map(|(constant, value)| {
                (*value == right && *constant <= 0xfff000).then_some(*constant)
            });
            self.lazy_flags = Some(flags::Source::Arithmetic {
                operation,
                width,
                left,
                right,
                result,
                immediate,
            });
            result
        } else {
            self.ir.binary(operation, width, false, left, right)
        }
    }
    pub fn guest_instruction(&mut self, decoded: DecodedInstruction, pc: u64) -> bool {
        let result = self.system_instruction(decoded, pc)
            || (self.native_memory && self.memory_instruction(decoded, pc))
            || self.crypto_instruction(decoded)
            || self.simd_integer(decoded)
            || self.simd_permutation(decoded)
            || self.simd_a32_move(decoded, pc)
            || self.simd_a32_scalar_move(decoded)
            || self.floating_flags(decoded)
            || self.floating_a32(decoded, pc)
            || self.floating_system(decoded)
            || self.floating_instruction(decoded)
            || self.floating_integer(decoded)
            || self.a32_instruction(decoded, pc)
            || self.vector_instruction(decoded);
        if result {
            self.advance_it(decoded);
        }
        result
    }
    pub fn advance_it(&mut self, decoded: DecodedInstruction) {
        if decoded.mode() == ExecutionMode::Thumb
            && !matches!(
                decoded.semantics(),
                crate::guest::Semantics::A32(crate::guest::a32::A32Instruction::Flow(
                    crate::guest::a32::flow::Flow::It(_)
                ))
            )
        {
            let offset = super::a32::it_offset();
            let it = self.snapshots(&[offset])[0];
            let next = self.ir.unary(Operation::AdvanceIt, Some(it));
            self.write_home(offset, next);
        }
    }
    /// Build an entire conditional memory instruction behind one CFG guard.
    /// Only modified homes become merge parameters; unrelated homes dominate
    /// both paths and gain no artificial per-access liveness.
    pub fn guarded_memory(
        &mut self,
        decoded: DecodedInstruction,
        pc: u64,
    ) -> Option<GuardedInstruction> {
        if !self.native_memory || decoded.mode() == ExecutionMode::A64 {
            return None;
        }
        let predicate = self.predicate(decoded)?;
        let mut body = self.guarded_body();
        body.unconditional_instruction = true;
        if !body.memory_instruction(decoded, pc) {
            return None;
        }
        body.unconditional_instruction = false;
        self.finish_guarded(predicate, body)
    }
    fn finish_guarded(&mut self, predicate: VReg, mut body: Builder) -> Option<GuardedInstruction> {
        let homes: Vec<_> = body
            .dirty
            .iter()
            .filter(|(offset, value)| self.dirty.get(offset) != Some(value))
            .map(|(offset, _)| Home::Scalar(*offset))
            .chain(
                body.dirty_vectors
                    .iter()
                    .filter(|(offset, value)| self.dirty_vectors.get(offset) != Some(value))
                    .map(|(offset, _)| Home::Vector(*offset)),
            )
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect();
        let written = body.snapshots_homes(&homes);
        self.ir.values = body.ir.values;
        let skipped = self.snapshots_homes(&homes);
        body.ir.values = self.ir.values;
        Some(GuardedInstruction {
            predicate,
            body,
            homes,
            skipped,
            written,
        })
    }
    pub fn merge_guarded_home(&mut self, home: Home, value: VReg) {
        match home {
            Home::Scalar(offset) => self.write_home(offset, value),
            Home::Vector(offset) => {
                for half in [offset, offset + 8] {
                    self.homes.remove(&half);
                    self.dirty.remove(&half);
                }
                self.vectors.insert(offset, value);
                self.dirty_vectors.insert(offset, value);
            }
            _ => unreachable!(),
        }
    }
    pub fn skipped_memory_pc(&mut self, decoded: DecodedInstruction, pc: u64) {
        if decoded.native_boundary() != crate::guest::NativeBoundary::Continue {
            let value = self.constant(super::graph::decode::next(pc, decoded));
            let context = self.context();
            self.ir.store(super::a32::pc_offset(), value, context);
        }
    }
    pub(super) fn transfer_predicate(&mut self, decoded: DecodedInstruction) -> VReg {
        self.predicate(decoded).unwrap_or_else(|| self.constant(1))
    }
    fn predicate(&mut self, decoded: DecodedInstruction) -> Option<VReg> {
        if self.unconditional_instruction {
            return None;
        }
        if decoded.mode() == ExecutionMode::Thumb {
            let flags = self.flags();
            let it = self.snapshots(&[super::a32::it_offset()])[0];
            Some(self.ir.thumb_condition(decoded.condition(), flags, it))
        } else if decoded.mode() == ExecutionMode::Arm && decoded.condition() < 14 {
            let flags = self.flags();
            Some(
                self.ir
                    .unary(Operation::Condition(decoded.condition()), Some(flags)),
            )
        } else {
            None
        }
    }
    fn write_a32(&mut self, register: u8, result: VReg, predicate: Option<VReg>) {
        let offset = super::super::register_offset(register);
        let previous = self.snapshots(&[offset])[0];
        let mask = self.constant(u64::MAX << 32);
        let high = self
            .ir
            .binary(Binary::And, Width::X64, false, previous, mask);
        let result = self.narrow(result, Width::W32);
        let result = self.ir.binary(Binary::Or, Width::X64, false, high, result);
        let result = predicate.map_or(result, |predicate| {
            self.ir.select(predicate, result, previous)
        });
        self.write_home(offset, result);
    }
    fn read_a32(&mut self, register: u8, pc: u64, mode: ExecutionMode) -> VReg {
        if register == 15 {
            self.constant(u64::from(
                (pc as u32).wrapping_add(if mode == ExecutionMode::Thumb { 4 } else { 8 }),
            ))
        } else {
            let offset = super::super::register_offset(register);
            let value = self.snapshots(&[offset])[0];
            self.narrow(value, Width::W32)
        }
    }
    pub fn branch_input(&mut self, register: u8) -> VReg {
        self.read(register, false)
    }
    pub fn branch_link(&mut self, pc: u64) {
        let value = self.constant(pc.wrapping_add(4));
        self.write(30, false, value);
    }
    fn constant(&mut self, value: u64) -> VReg {
        if let Some(value) = self.constants.get(&value) {
            return *value;
        }
        let result = self.ir.unary(Operation::Constant(value), None);
        self.constants.insert(value, result);
        result
    }
    fn read(&mut self, register: u8, sp: bool) -> VReg {
        if register == 31 && !sp {
            return self.constant(0);
        }
        let offset = super::super::register_offset(register);
        if let Some(value) = self.homes.get(&offset) {
            return *value;
        }
        let value = self
            .local_read(Home::Scalar(offset))
            .unwrap_or_else(|| self.load(Operation::Load(offset), false));
        self.homes.insert(offset, value);
        value
    }
    fn write(&mut self, register: u8, sp: bool, value: VReg) {
        if register == 31 && !sp {
            return;
        }
        let offset = super::super::register_offset(register);
        self.homes.insert(offset, value);
        self.dirty.insert(offset, value);
        self.local_write(Home::Scalar(offset), value);
    }
    fn narrow(&mut self, value: VReg, width: Width) -> VReg {
        if width == Width::X64 {
            value
        } else {
            self.ir.unary(
                Operation::Extend {
                    width: Width::X64,
                    bits: 32,
                    signed: false,
                },
                Some(value),
            )
        }
    }
    fn shift(&mut self, value: VReg, shift: Shift, amount: u8, width: Width) -> VReg {
        if amount == 0 {
            self.narrow(value, width)
        } else {
            self.ir.unary(
                Operation::Shift {
                    shift,
                    amount,
                    width,
                },
                Some(value),
            )
        }
    }
    pub(super) fn instruction(&mut self, instruction: Instruction, pc: u64) {
        match instruction {
            Instruction::AddSub(value) => {
                let left = self.read(value.source(), true);
                let right = self.constant(value.immediate());
                let operation = if value.operation() == crate::a64::Operation::Add {
                    Binary::Add
                } else {
                    Binary::Subtract
                };
                let result = self.binary(operation, value.width(), value.sets_flags(), left, right);
                self.write(value.destination(), !value.sets_flags(), result);
            }
            Instruction::Move(value) => {
                let immediate = u64::from(value.immediate()) << value.shift();
                let result = match value.operation() {
                    MoveOperation::Zero => self.constant(immediate),
                    MoveOperation::Invert => self.constant(!immediate),
                    MoveOperation::Keep => {
                        let old = self.read(value.destination(), false);
                        let mask = self.constant(!(65535_u64 << value.shift()));
                        let kept = self.ir.binary(Binary::And, Width::X64, false, old, mask);
                        let immediate = self.constant(immediate);
                        self.ir
                            .binary(Binary::Or, Width::X64, false, kept, immediate)
                    }
                };
                let result = self.narrow(result, value.width());
                self.write(value.destination(), false, result);
            }
            Instruction::Integer(value) if matches!(value.operand(), Operand::Carry { .. }) => {
                let Operand::Carry { register } = value.operand() else {
                    unreachable!()
                };
                let left = self.read(value.source(), false);
                let right = self.read(register, false);
                let carry = self.packed_flags();
                let (result, flags) = if super::flags::enabled() {
                    self.ir.packed_alu(
                        value.operation().into(),
                        value.width(),
                        left,
                        right,
                        Some(carry),
                    )
                } else {
                    let subtract = value.operation() == crate::a64::AluOperation::Subtract;
                    let result = self
                        .ir
                        .carry(value.width(), subtract, false, left, right, carry);
                    let flags = if value.sets_flags() {
                        self.ir
                            .carry(value.width(), subtract, true, left, right, carry)
                    } else {
                        carry
                    };
                    (result, flags)
                };
                if value.sets_flags() {
                    self.write_packed(flags);
                }
                self.write(value.destination(), false, result);
            }
            Instruction::Integer(value) if !matches!(value.operand(), Operand::Carry { .. }) => {
                let left = self.read(value.source(), value.source_is_sp());
                let right = match value.operand() {
                    Operand::Immediate(value) => self.constant(value),
                    Operand::Shifted {
                        register,
                        shift,
                        amount,
                        invert,
                    } => {
                        let value = self.read(register, false);
                        let value = self.shift(value, shift, amount, value_width(instruction));
                        if invert {
                            let mask = self.constant(u64::MAX);
                            self.ir.binary(Binary::Xor, Width::X64, false, value, mask)
                        } else {
                            value
                        }
                    }
                    Operand::Extended {
                        register,
                        bits,
                        signed,
                        amount,
                    } => {
                        let value = self.read(register, false);
                        let value = self.ir.unary(
                            Operation::Extend {
                                width: Width::X64,
                                bits,
                                signed,
                            },
                            Some(value),
                        );
                        self.shift(value, Shift::Left, amount, Width::X64)
                    }
                    Operand::Carry { .. } => unreachable!(),
                };
                let result = self.binary(
                    value.operation().into(),
                    value.width(),
                    value.sets_flags(),
                    left,
                    right,
                );
                self.write(value.destination(), value.destination_is_sp(), result);
            }
            Instruction::Fp(crate::a64::FpInstruction::System {
                register,
                status,
                write,
                mask,
            }) => self.floating_system_register(register, status, write, mask),
            Instruction::Tls(value) => {
                if value.destination != 31 {
                    let tls = self.snapshots(&[crate::x86_64::compiler::layout::registers(
                        offset_of!(A64State, tpidrro_el0),
                    )])[0];
                    self.write(value.destination, false, tls);
                }
            }
            Instruction::Fp(value) if self.simd_fp_move(value) => {}
            Instruction::Simd(value) if self.simd_move(value) => {}
            Instruction::Scalar(value) if self.scalar_instruction(value, pc) => {}
            instruction => {
                self.flush();
                self.invalidate_inline(instruction);
                let clobbers = super::graph::ir::inline_clobbers(instruction);
                let context = self.context();
                self.ir.nodes.push(Node {
                    operation: Operation::Inline { instruction, pc },
                    operands: vec![regalloc2::Operand::reg_fixed_use(
                        context,
                        regalloc2::PReg::new(11, RegClass::Int),
                    )],
                    clobbers,
                });
            }
        }
    }
    pub fn flush(&mut self) {
        if self.local_synchronize(None) {
            self.dirty.clear();
            self.dirty_vectors.clear();
            return;
        }
        let mut vectors: Vec<_> = self.dirty_vectors.keys().copied().collect();
        vectors.sort_unstable();
        for offset in vectors {
            self.flush_vector(offset);
        }
        // Stable order makes publication reproducible without tying register
        // allocation to HashMap's per-process iteration seed.
        let mut dirty: Vec<_> = self.dirty.drain().collect();
        dirty.sort_unstable_by_key(|(offset, _)| *offset);
        for (offset, value) in dirty {
            let context = self.context();
            if super::a32::status_byte(offset) {
                self.ir.nodes.push(Node {
                    operation: Operation::Store8(offset),
                    operands: vec![
                        regalloc2::Operand::reg_use_at_end(context),
                        regalloc2::Operand::reg_use_at_end(value),
                    ],
                    clobbers: PRegSet::empty(),
                });
            } else if offset == super::flags::OFFSET {
                self.ir.nodes.push(Node {
                    operation: Operation::PackedFlags(super::flags::Packed::Store),
                    operands: vec![
                        regalloc2::Operand::reg_use(context),
                        regalloc2::Operand::reg_use(value),
                    ],
                    clobbers: PRegSet::empty(),
                });
            } else if offset == Self::flags_offset()
                || offset == crate::x86_64::compiler::layout::registers(offset_of!(A64State, fpsr))
                || offset == crate::x86_64::compiler::layout::registers(A64State::FPCR_OFFSET)
                || offset == super::a32::fp_flags_offset()
            {
                self.ir.nodes.push(Node {
                    operation: Operation::Store32(offset),
                    operands: vec![
                        regalloc2::Operand::reg_use_at_end(context),
                        regalloc2::Operand::reg_use_at_end(value),
                    ],
                    clobbers: if offset == Self::flags_offset() {
                        [regalloc2::PReg::new(10, RegClass::Int)]
                            .into_iter()
                            .collect()
                    } else {
                        PRegSet::empty()
                    },
                });
            } else {
                let context = self.context();
                self.ir.store(offset, value, context);
            }
        }
    }
}
fn value_width(instruction: Instruction) -> Width {
    match instruction {
        Instruction::Integer(value) => value.width(),
        _ => unreachable!(),
    }
}
