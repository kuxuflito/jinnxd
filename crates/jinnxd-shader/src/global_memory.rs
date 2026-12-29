mod phi_sources;

use super::ir::{Builder, MemoryLoadType, MemorySpace, MemoryWidth, Opcode, Operation, Value};
use super::local_table::LocalTable;
use super::ssa::SsaGraph;
use super::{
    AddressTranslation, BindingAllocator, HostCapabilities, ResourceError, ResourceRegistry,
};
use phi_sources::BranchOutcomes;
pub(super) use phi_sources::PlacedPhi;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

#[derive(Clone, Debug, PartialEq, Eq)]
struct StorageFunctionKey {
    access: super::ir::StorageAccess,
    alignment: u32,
    single_target: bool,
    targets: Vec<(u8, u32, u32)>,
    miss: StorageMiss,
}

/// What a helper with several targets does with an address none of its
/// buffers holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StorageMiss {
    /// Reads zero and drops writes, as a Switch 1 program's unresolved
    /// access does.
    Zero,
    /// Accesses the guest address, on an Ampere host with device addresses.
    Address,
}

fn storage_function(
    functions: &mut super::HelperFunctionManager,
    entries: &mut Vec<(StorageFunctionKey, u32)>,
    key: StorageFunctionKey,
) -> u32 {
    if let Some((_, id)) = entries.iter().find(|(entry, _)| *entry == key) {
        return *id;
    }
    let inputs = if key.single_target { 1 } else { 2 }
        + match key.access {
            super::ir::StorageAccess::Load(..) => 0,
            super::ir::StorageAccess::CompareExchange => 2,
            _ => 1,
        };
    let graph = helper_graph(&key, functions);
    let id = functions.add_function(super::IrFunction {
        graph,
        registers: super::context::FunctionRegisters {
            inputs: (0..inputs)
                .map(|index| super::ir::Register::Gpr(index as u8))
                .collect(),
            outputs: Vec::new(),
        },
        returns_value: !matches!(key.access, super::ir::StorageAccess::Store(..)),
    });
    entries.push((key, id));
    id
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GlobalMemoryError {
    Resource(ResourceError),
    Graph(super::cfg::GraphError),
    ValueLimit,
    UnresolvedAddress { block: usize, operation: usize },
    StorageBufferLimit,
}
impl std::fmt::Display for GlobalMemoryError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "global memory legalization failed: {self:?}")
    }
}
impl std::error::Error for GlobalMemoryError {}
impl From<ResourceError> for GlobalMemoryError {
    fn from(error: ResourceError) -> Self {
        Self::Resource(error)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct MemoryKey {
    space: MemorySpace,
    base: Option<u32>,
    constant: u32,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MemoryTarget {
    slot: u8,
    word: u32,
    offset: Option<(Value, u32)>,
}
type MemoryTargets = BTreeMap<MemoryKey, BTreeMap<u32, MemoryTarget>>;

pub(super) struct Definitions<'a> {
    operations: BTreeMap<u32, &'a Operation>,
    /// Every word of the compiler constant bank is a constant the guest
    /// compiler wrote, never a buffer address (see `compiler_constant`).
    compiler_bank_constants: bool,
    packed_buffer_words: std::ops::Range<u32>,
    phis: BTreeMap<u32, PlacedPhi<'a>>,
    outcomes: BranchOutcomes,
    copies: LocalTable<Value>,
    simplified: std::cell::RefCell<std::collections::HashMap<Value, Value>>,
}
impl<'a> Definitions<'a> {
    pub(super) fn contextual(
        operations: BTreeMap<u32, &'a Operation>,
        phis: BTreeMap<u32, PlacedPhi<'a>>,
        graph: &super::cfg::ControlFlowGraph,
        availability: &super::ssa::Availability,
    ) -> Self {
        let mut definitions = Self {
            operations,
            compiler_bank_constants: false,
            packed_buffer_words: 0..0,
            phis,
            outcomes: BranchOutcomes::new(graph, availability),
            copies: LocalTable::with_limit(0),
            simplified: Default::default(),
        };
        definitions.resolve_copies();
        definitions
    }

    fn resolve_copies(&mut self) {
        let mut copies = super::optimizer::Copies::with_table(LocalTable::for_size(
            self.operations.len() + self.phis.len(),
        ));
        for (&local, operation) in &self.operations {
            if matches!(operation.opcode, Opcode::Copy) {
                copies.insert(local, operation.sources[0]);
            }
        }
        self.copies = copies.resolve(self.operations.len());
    }

    fn copy_source(&self, value: Value) -> Value {
        if let Value::Local(local) = value {
            self.copies.get(local).unwrap_or(value)
        } else {
            value
        }
    }

    fn simplify(&self, mut value: Value) -> Value {
        if let Some(&simplified) = self.simplified.borrow().get(&value) {
            return simplified;
        }
        let original = value;
        for _ in 0..self.operations.len() {
            value = self.copy_source(value);
            let Value::Local(index) = value else { break };
            let Some(operation) = self.operations.get(&index) else {
                break;
            };
            let opcode = operation.opcode;
            value = match opcode {
                Opcode::Copy => operation.sources[0],
                Opcode::Add | Opcode::Multiply => {
                    let left = self.copy_source(operation.sources[0]);
                    let right = self.copy_source(operation.sources[1]);
                    if let (Opcode::Add, Value::Constant(left), Value::Constant(right)) =
                        (opcode, left, right)
                    {
                        Value::Constant(left.wrapping_add(right))
                    } else if let Some(operand) =
                        super::optimizer::simplify_binary(opcode, left, right)
                    {
                        operand
                    } else {
                        break;
                    }
                }
                _ => break,
            };
        }
        self.simplified.borrow_mut().insert(original, value);
        value
    }

    pub(crate) fn operation(&self, value: Value) -> Option<&Operation> {
        let Value::Local(index) = self.simplify(value) else {
            return None;
        };
        self.operations.get(&index).copied()
    }

    /// Whether `value` is a word of the compiler constant bank of an Ampere
    /// program, which can be an offset but never a base. The NVN2 driver
    /// binds the program's own constant data as that bank, data the guest
    /// compiler wrote before any buffer had an address, so none of its words
    /// is one, whether or not the capture holds it.
    fn compiler_constant(&self, value: Value) -> bool {
        self.compiler_bank_constants
            && matches!(value, Value::ConstantBuffer { slot, .. }
                if u32::from(slot) == crate::COMPILER_CONSTANT_BANK)
    }

    fn base(&self, value: Value) -> Option<(u8, u32)> {
        if let Value::ConstantBuffer { slot, word } = value
            && word & 1 == 0
            && !self.compiler_constant(value)
        {
            Some((slot, word))
        } else {
            None
        }
    }

    fn unique_base(
        &self,
        address: Value,
        block: usize,
        memory: &MemoryTargets,
    ) -> Option<(u8, u32, Value, u32)> {
        let address = self.simplify(self.value_in(self.simplify(address), block));
        if let Some((slot, word)) = self.base(address) {
            return Some((slot, word, Value::Constant(0), 0));
        }
        let mut operation = self.operation(address)?;
        if operation.opcode != Opcode::Add {
            return self.memory_base(operation, 0, memory);
        }
        let a = self.simplify(operation.sources[0]);
        let b = self.simplify(operation.sources[1]);
        let mut constant = 0;
        let pair = match (a, b) {
            (Value::Local(_), Value::Constant(offset)) => Some((a, offset)),
            (Value::Constant(offset), Value::Local(_)) => Some((b, offset)),
            _ => None,
        };
        if let Some((value, offset)) = pair {
            let value = self.simplify(self.value_in(value, block));
            if let Some((slot, word)) = self.base(value) {
                return Some((slot, word, Value::Constant(offset), 0));
            }
            constant = offset;
            operation = self.operation(value)?;
            if operation.opcode != Opcode::Add {
                return self.memory_base(operation, constant, memory);
            }
        }
        let a = self.simplify(operation.sources[0]);
        let b = self.simplify(operation.sources[1]);
        // A packed CB0 record starts with the buffer's address. When the compiler adds
        // a CB1 word to it, that word is the byte offset, regardless of operand order.
        if let (Some((0, word)), Value::ConstantBuffer { slot, .. }) = (self.base(a), b)
            && u32::from(slot) == crate::COMPILER_CONSTANT_BANK
            && word.is_multiple_of(4)
            && self.packed_buffer_words.contains(&word)
        {
            return Some((0, word, b, constant));
        }
        let (address, offset) = match b {
            Value::ConstantBuffer { .. } if !self.compiler_constant(b) => (b, a),
            _ => (a, b),
        };
        self.base(address)
            .map(|(slot, word)| (slot, word, offset, constant))
    }
    /// The one constant-buffer address among the terms of a sum, such as
    /// `R + (UR + c[0][0x10])`, where the uniform datapath adds the base to
    /// a uniform offset before a register offset is added. A second
    /// constant-buffer word among the terms makes the base ambiguous. Every
    /// other term must be an offset: each value it is computed from, through
    /// operations that compute only from their operands and the paths a loop
    /// merges, is a constant, a constant-bank word or an invocation input,
    /// never a value read from memory, which could hold another address.
    fn summed_base(&self, address: Value, block: usize) -> Option<(u8, u32)> {
        let mut terms = vec![(address, 0)];
        let mut offsets = Vec::new();
        let mut found = None;
        while let Some((value, depth)) = terms.pop() {
            let value = self.simplify(self.value_in(self.simplify(value), block));
            if matches!(value, Value::ConstantBuffer { .. }) && !self.compiler_constant(value) {
                if found.is_some() {
                    return None;
                }
                found = Some(self.base(value)?);
                continue;
            }
            match self.operation(value) {
                Some(add) if add.opcode == Opcode::Add && depth < SUMMED_BASE_DEPTH => {
                    terms.extend(add.sources.iter().map(|&source| (source, depth + 1)));
                }
                // A merged term is followed as an offset only: a base that
                // a loop advances is a term the search cannot place.
                None if matches!(value, Value::Local(local) if self.phis.contains_key(&local)) => {
                    return None;
                }
                _ => offsets.push(value),
            }
        }
        self.only_offsets(offsets).then_some(found?)
    }
    /// Whether every value `values` are computed from, through operations
    /// that compute only from their operands and phis, is a constant, a
    /// constant-bank word or an invocation input. The search gives up past
    /// [`OFFSET_VALUE_LIMIT`] values.
    fn only_offsets(&self, mut values: Vec<Value>) -> bool {
        let mut visited = BTreeSet::new();
        while let Some(value) = values.pop() {
            let local = match self.simplify(value) {
                Value::Constant(_) | Value::ConstantBuffer { .. } | Value::Undefined => continue,
                Value::Local(local) => local,
                Value::Argument(_) | Value::Register(_) => return false,
            };
            if !visited.insert(local) {
                continue;
            }
            if visited.len() > OFFSET_VALUE_LIMIT {
                return false;
            }
            if let Some(phi) = self.phis.get(&local) {
                values.extend(phi.incoming().iter().map(|&(_, source)| source));
            } else if let Some(operation) = self.operations.get(&local)
                && !reads_memory(operation.opcode)
            {
                values.extend(operation.sources.iter().copied());
            } else {
                return false;
            }
        }
        true
    }
    fn memory_key(&self, operation: &Operation) -> Option<MemoryKey> {
        let space = match operation.opcode {
            Opcode::LoadMemory { space }
            | Opcode::StoreMemory {
                space,
                width: MemoryWidth::Word,
            } => space,
            _ => return None,
        };
        let address = self.simplify(operation.sources[0]);
        match space {
            MemorySpace::Local(_) => {
                if let Value::Constant(constant) = address {
                    Some(MemoryKey {
                        space,
                        base: None,
                        constant,
                    })
                } else {
                    None
                }
            }
            MemorySpace::Shared => {
                let shift = self.operation(address)?;
                if shift.opcode != Opcode::ShiftRightU32
                    || self.simplify(shift.sources[1]) != Value::Constant(2)
                {
                    return None;
                }
                let mut byte_offset = self.simplify(shift.sources[0]);
                let mut constant = 0;
                if let Some(add) = self.operation(byte_offset)
                    && add.opcode == Opcode::Add
                {
                    let a = self.simplify(add.sources[0]);
                    let b = self.simplify(add.sources[1]);
                    match (a, b) {
                        (Value::Local(_), Value::Constant(offset)) => {
                            byte_offset = a;
                            constant = offset;
                        }
                        (Value::Constant(offset), Value::Local(_)) => {
                            byte_offset = b;
                            constant = offset;
                        }
                        _ => {}
                    }
                }
                if let Value::Local(base) = byte_offset {
                    Some(MemoryKey {
                        space,
                        base: Some(base),
                        constant,
                    })
                } else {
                    None
                }
            }
            // The stage buffer and the fragment exchange never hold a
            // global address.
            MemorySpace::TaskPayload
            | MemorySpace::MeshAttributes
            | MemorySpace::MeshMap
            | MemorySpace::MeshPrimitiveCount
            | MemorySpace::FragmentExchange => None,
        }
    }
    fn memory_base(
        &self,
        operation: &Operation,
        constant: u32,
        memory: &MemoryTargets,
    ) -> Option<(u8, u32, Value, u32)> {
        if !matches!(operation.opcode, Opcode::LoadMemory { .. }) {
            return None;
        }
        let targets = memory.get(&self.memory_key(operation)?)?;
        if targets.len() != 1 {
            return None;
        }
        let target = targets.values().next()?;
        let (offset, stored_constant) = target.offset?;
        Some((
            target.slot,
            target.word,
            offset,
            stored_constant.wrapping_add(constant),
        ))
    }
    fn target(&self, address: Value, block: usize, memory: &MemoryTargets) -> Option<MemoryTarget> {
        if let Some((slot, word, offset, constant)) = self.unique_base(address, block, memory) {
            return Some(MemoryTarget {
                slot,
                word,
                offset: Some((offset, constant)),
            });
        }
        let mut address = self.simplify(self.value_in(self.simplify(address), block));
        let mut constant = 0;
        if let Some(add) = self.operation(address)
            && add.opcode == Opcode::Add
        {
            match (self.simplify(add.sources[0]), self.simplify(add.sources[1])) {
                (Value::Local(local), Value::Constant(value))
                | (Value::Constant(value), Value::Local(local)) => {
                    address = Value::Local(local);
                    constant = value;
                }
                _ => {}
            }
        }
        let load = self.operation(address)?;
        if !matches!(load.opcode, Opcode::LoadMemory { .. }) {
            return None;
        }
        let targets = memory.get(&self.memory_key(load)?)?;
        if targets.len() != 1 {
            return None;
        }
        let mut target = *targets.values().next()?;
        target.offset = target
            .offset
            .map(|(offset, value)| (offset, value.wrapping_add(constant)));
        Some(target)
    }

    /// The constant-bank base `value` holds at the end of `block`: one
    /// [`Self::target`] finds or, for an Ampere program, one
    /// [`Self::summed_base`] finds among the terms of a sum.
    fn merged_base(
        &self,
        value: Value,
        block: usize,
        memory: &MemoryTargets,
        isa: super::ShaderIsa,
    ) -> Option<(u8, u32)> {
        self.target(value, block, memory)
            .map(|target| (target.slot, target.word))
            .or_else(|| {
                (isa == super::ShaderIsa::Ampere)
                    .then(|| self.summed_base(value, block))
                    .flatten()
            })
    }

    /// The constant-bank bases the paths into `address` carry; a path that
    /// adds an offset to a merged value, as a loop advances a pointer by a
    /// constant or a register stride, carries that value's bases. An Ampere
    /// address that a path carries from a value with no base, such as a
    /// pointer read from an indexed constant bank, may point outside every
    /// found buffer, so it has no targets and stays an address access.
    fn carried_targets(
        &self,
        address: Value,
        block: usize,
        memory: &MemoryTargets,
        isa: super::ShaderIsa,
    ) -> Vec<(u8, u32)> {
        let address = self.advanced_value(self.copy_source(address), memory, isa);
        let mut pending = VecDeque::new();
        let mut visited = BTreeSet::new();
        let mut targets = BTreeSet::new();
        if let Value::Local(local) = address
            && self.phis.contains_key(&local)
        {
            pending.push_back(local);
        } else if let Some((slot, word)) = self.merged_base(address, block, memory, isa) {
            targets.insert(pack_target(slot, word));
        }
        while let Some(local) = pending.pop_front() {
            if !visited.insert(local) {
                continue;
            }
            for &(incoming, source) in self.phis[&local].incoming() {
                let source = self.copy_source(source);
                if let Some((slot, word)) = self.merged_base(source, incoming, memory, isa) {
                    targets.insert(pack_target(slot, word));
                } else if let Value::Local(local) = self.advanced_value(source, memory, isa)
                    && self.phis.contains_key(&local)
                {
                    pending.push_back(local);
                } else if isa == super::ShaderIsa::Ampere && source != Value::Undefined {
                    return Vec::new();
                }
            }
        }
        targets
            .into_iter()
            .map(|packed| ((packed & 0xffff) as u8, packed >> 16))
            .collect()
    }

    /// The value `value` advances: the local it adds a constant to, or the
    /// merged value it adds an offset to, an offset being computed from
    /// nothing read from memory, which could hold another address. When
    /// both terms are such merged values, the one whose paths include a
    /// found base is advanced; if neither or both have one, the sum has no
    /// advanced value. Any other value is returned as it is.
    fn advanced_value(&self, value: Value, memory: &MemoryTargets, isa: super::ShaderIsa) -> Value {
        let Some(add) = self
            .operation(value)
            .filter(|add| add.opcode == Opcode::Add)
        else {
            return value;
        };
        let [a, b] = [add.sources[0], add.sources[1]].map(|source| self.copy_source(source));
        match (a, b) {
            (Value::Local(local), Value::Constant(_))
            | (Value::Constant(_), Value::Local(local)) => Value::Local(local),
            _ => {
                let advanced: Vec<_> = [(a, b), (b, a)]
                    .into_iter()
                    .filter(|&(merged, offset)| {
                        matches!(merged, Value::Local(local) if self.phis.contains_key(&local))
                            && self.only_offsets(vec![offset])
                    })
                    .map(|(merged, _)| merged)
                    .collect();
                match advanced[..] {
                    [merged] => merged,
                    [first, second] => {
                        match (
                            self.has_base(first, memory, isa),
                            self.has_base(second, memory, isa),
                        ) {
                            (true, false) => first,
                            (false, true) => second,
                            _ => value,
                        }
                    }
                    _ => value,
                }
            }
        }
    }

    /// Whether a path into the phi `merged` defines has a found base.
    fn has_base(&self, merged: Value, memory: &MemoryTargets, isa: super::ShaderIsa) -> bool {
        let Value::Local(local) = merged else {
            return false;
        };
        self.phis[&local]
            .incoming()
            .iter()
            .any(|&(incoming, source)| {
                self.merged_base(self.copy_source(source), incoming, memory, isa)
                    .is_some()
            })
    }

    fn record_memory_target(
        &self,
        operation: &Operation,
        block: usize,
        memory: &mut MemoryTargets,
    ) {
        let Some(key) = self.memory_key(operation) else {
            return;
        };
        if !matches!(operation.opcode, Opcode::StoreMemory { .. }) {
            return;
        }
        let Some(target) = self.target(operation.sources[1], block, memory) else {
            return;
        };
        let packed = pack_target(target.slot, target.word);
        let targets = memory.entry(key).or_default();
        targets
            .entry(packed)
            .and_modify(|existing| {
                if existing.offset != target.offset {
                    existing.offset = None;
                }
            })
            .or_insert(target);
    }
}

/// Nested additions [`Definitions::summed_base`] follows below an address.
const SUMMED_BASE_DEPTH: u32 = 4;

/// Values [`Definitions::only_offsets`] follows before it gives up.
const OFFSET_VALUE_LIMIT: usize = 256;

/// Whether an operation's result is read from memory or produced by a
/// call, rather than computed from its operands and invocation inputs.
/// Every opcode is listed, so a new one must be classified here.
#[expect(
    clippy::too_many_lines,
    reason = "the match lists every opcode, so that a new one must be classified"
)]
fn reads_memory(opcode: Opcode) -> bool {
    use Opcode::*;
    match opcode {
        Texture(_)
        | LoadVertexAttribute { .. }
        | LoadIndexedAttribute { .. }
        | LoadAttribute { .. }
        | LoadGlobal { .. }
        | AtomicGlobal { .. }
        | CompareExchangeGlobal
        | LoadAddress { .. }
        | AtomicAddress { .. }
        | CompareExchangeAddress
        | AtomicStorage { .. }
        | LoadStorage { .. }
        | CompareExchangeMemory { .. }
        | CompareExchangeStorage { .. }
        | AtomicMemory { .. }
        | LoadMemory { .. }
        | LoadConstantBuffer { .. }
        | LoadSupport
        | LoadProgramInfo
        | LoadPushed(_)
        | Call(_) => true,
        // Computed from operands or invocation inputs, or without a result.
        PackF64
        | UnpackF64Low
        | UnpackF64High
        | Comment
        | Copy
        | MatrixMultiplyAdd { .. }
        | StoreIndexedAttribute { .. }
        | StoreAttribute { .. }
        | StoreShadingRateIndex
        | StoreVertexAttribute { .. }
        | LoadInput { .. }
        | StoreGlobal { .. }
        | StoreAddress { .. }
        | StoreStorage { .. }
        | StoreMemory { .. }
        | StoreMeshOutput { .. }
        | InterlockBegin
        | InterlockEnd
        | Synchronize { .. }
        | EmitVertex
        | EndPrimitive
        | Ballot { .. }
        | VoteAll
        | VoteAny
        | WarpShuffle { .. }
        | WarpReduce(_)
        | VoteAllEqual
        | Shuffle
        | ShuffleXor { .. }
        | SwizzleAdd
        | ConditionalSelect
        | AddF32
        | DerivativeX
        | DerivativeY
        | DerivativeXCoarse
        | DerivativeYCoarse
        | MultiplyF32
        | FusedMultiplyAddF32
        | DotF16PairAddF32
        | DivideF32
        | ModuloF32
        | AbsoluteF32
        | NegateF32
        | MinimumF32
        | MaximumF32
        | ClampF32
        | CosineF32
        | SineF32
        | ExponentB2F32
        | LogarithmB2F32
        | ReciprocalSquareRootF32
        | SquareRootF32
        | CompareEqualF32
        | CompareNotEqualF32
        | CompareLessF32
        | CompareLessOrEqualF32
        | CompareGreaterF32
        | CompareGreaterOrEqualF32
        | IsNanF32
        | PackF16
        | ConvertF32ToS32
        | ConvertF32ToU32
        | ConvertF32ToF64
        | RoundF32
        | RoundF32ToHalf
        | FloorF32
        | CeilF32
        | TruncateF32
        | AddF64
        | MultiplyF64
        | FusedMultiplyAddF64
        | DivideF64
        | AbsoluteF64
        | NegateF64
        | MinimumF64
        | MaximumF64
        | ClampF64
        | ReciprocalSquareRootF64
        | CompareEqualF64
        | CompareNotEqualF64
        | CompareLessF64
        | CompareLessOrEqualF64
        | CompareGreaterF64
        | CompareGreaterOrEqualF64
        | IsNanF64
        | ConvertF64ToS32
        | ConvertF64ToU32
        | ConvertF64ToF32
        | RoundF64
        | FloorF64
        | CeilF64
        | TruncateF64
        | Add
        | Negate
        | AbsoluteS32
        | ClampS32
        | ClampU32
        | BitwiseAnd
        | BitwiseOr
        | BitwiseExclusiveOr
        | BitwiseNot
        | CompareEqual
        | CompareNotEqual
        | CompareLess
        | CompareLessU32
        | CompareLessOrEqual
        | CompareLessOrEqualU32
        | CompareGreater
        | CompareGreaterU32
        | CompareGreaterOrEqual
        | CompareGreaterOrEqualU32
        | MinimumU32
        | MinimumS32
        | MaximumU32
        | MaximumS32
        | ShiftLeft
        | ShiftRightS32
        | ShiftRightU32
        | Multiply
        | MultiplyHighS32
        | MultiplyHighU32
        | Subtract
        | BitfieldExtractS32
        | BitfieldExtractU32
        | BitfieldInsert
        | BitfieldReverse
        | FindLSB
        | FindMSBS32
        | FindMSBU32
        | BitCount
        | UnpackF16Low
        | UnpackF16High
        | ConvertS32ToF32
        | ConvertU32ToF32
        | ConvertS32ToF64
        | ConvertU32ToF64 => false,
    }
}

fn pack_target(slot: u8, word: u32) -> u32 {
    u32::from(slot) | ((word as u16 as u32) << 16)
}

/// Resolve global accesses after register SSA, preserving resource allocation order.
/// Local/shared temporary bases follow the IR scan order. Carried targets are checked
/// in packed constant-buffer order, selecting only the first matching 64-bit range.
/// In the segment form a load from buffers the program never stores to, updates or
/// compare-exchanges translates its own address ([`StorageLoads`]).
/// Resource allocation errors can leave registered descriptors in place. Discard
/// the failed compilation's registry and allocator rather than retrying with them.
#[expect(
    clippy::too_many_arguments,
    reason = "the pass reads the graph, the capture, the host, the address translation and the \
              ISA, and fills the registry, the allocator and the helper functions; none of them \
              belong together outside this call"
)]
pub(crate) fn legalize_global_memory(
    graph: &mut SsaGraph,
    registry: &mut ResourceRegistry,
    allocator: &mut BindingAllocator,
    capture: &dyn super::queries::ResourceQueries,
    host: &HostCapabilities,
    translation: AddressTranslation,
    functions: &mut super::HelperFunctionManager,
    isa: super::ShaderIsa,
) -> Result<Vec<String>, GlobalMemoryError> {
    // Reads whose results are unused are skipped: their addresses must not
    // allocate descriptors, produce warnings or require resolvable addresses.
    let observed = used_definitions(graph);
    let count = graph
        .graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter(|operation| {
            matches!(
                operation.opcode,
                Opcode::LoadGlobal { .. }
                    | Opcode::StoreGlobal { .. }
                    | Opcode::AtomicGlobal { .. }
                    | Opcode::CompareExchangeGlobal
            ) && retained_definition(operation, &observed)
        })
        .count();
    let count = u32::try_from(count).map_err(|_| GlobalMemoryError::ValueLimit)?;
    if count == 0 {
        // Without global accesses the rewrite only drops unobserved definitions;
        // removing them leaves the observed set unchanged.
        for block in &mut graph.graph.blocks {
            block
                .operations
                .retain(|operation| retained_definition(operation, &observed));
        }
        for phis in &mut graph.phis {
            phis.retain(|phi| observed.contains(&phi.destination));
        }
        return Ok(Vec::new());
    }
    let next_local = graph.next_local().ok_or(GlobalMemoryError::ValueLimit)?;
    let snapshot = &*graph;
    let availability = super::ssa::Availability::new(snapshot).map_err(GlobalMemoryError::Graph)?;
    let mut definitions = Definitions {
        operations: BTreeMap::new(),
        compiler_bank_constants: isa == super::ShaderIsa::Ampere,
        packed_buffer_words: registry.packed_buffer_words.clone(),
        phis: BTreeMap::new(),
        copies: LocalTable::with_limit(0),
        simplified: Default::default(),
        outcomes: BranchOutcomes::new(&snapshot.graph, &availability),
    };
    for (block_index, block) in snapshot.graph.blocks.iter().enumerate() {
        definitions.phis.extend(
            snapshot.phis[block_index]
                .iter()
                .filter(|phi| observed.contains(&phi.destination))
                .map(|phi| (phi.destination, PlacedPhi::new(block_index, phi))),
        );
        for operation in block
            .operations
            .iter()
            .filter(|operation| retained_definition(operation, &observed))
        {
            for &destination in &operation.destinations {
                if let Value::Local(index) = destination {
                    definitions.operations.insert(index, operation);
                }
            }
        }
    }
    definitions.resolve_copies();
    let loads = StorageLoads::new(&definitions, snapshot, &observed, host, translation, isa);
    let target_bound = u32::try_from(definitions.operations.len())
        .map_err(|_| GlobalMemoryError::ValueLimit)?
        .checked_add(
            u32::try_from(
                definitions
                    .phis
                    .values()
                    .map(|phi| phi.incoming().len())
                    .sum::<usize>(),
            )
            .map_err(|_| GlobalMemoryError::ValueLimit)?,
        )
        .and_then(|value| value.checked_add(1))
        .ok_or(GlobalMemoryError::ValueLimit)?;
    let expansion_bound = target_bound
        .checked_mul(32)
        .and_then(|value| value.checked_add(9))
        .and_then(|value| value.checked_mul(count))
        .ok_or(GlobalMemoryError::ValueLimit)?;
    next_local
        .checked_add(expansion_bound)
        .ok_or(GlobalMemoryError::ValueLimit)?;
    let mut builder = Builder::with_next_local(next_local);
    let mut helper_entries = Vec::new();
    let mut rewritten = Vec::with_capacity(graph.graph.blocks.len());
    let mut memory = MemoryTargets::new();
    for (block_index, block) in snapshot.graph.blocks.iter().enumerate() {
        for (index, operation) in block
            .operations
            .iter()
            .enumerate()
            .filter(|(_, operation)| retained_definition(operation, &observed))
            .map(|(index, operation)| (index, operation.clone()))
        {
            definitions.record_memory_target(&operation, block_index, &mut memory);
            let store = matches!(
                operation.opcode,
                Opcode::StoreGlobal { .. }
                    | Opcode::AtomicGlobal { .. }
                    | Opcode::CompareExchangeGlobal
            );
            if !store && !matches!(operation.opcode, Opcode::LoadGlobal { .. }) {
                builder.operations.push(operation);
                continue;
            }
            let unbound = Unbound {
                isa,
                host,
                observed: &observed,
                operation: &operation,
            };
            // An Ampere base found among the terms of a sum has no offset
            // value of its own; the offset is the address less the base.
            let summed = || {
                (isa == super::ShaderIsa::Ampere)
                    .then(|| definitions.summed_base(operation.sources[0], block_index))
                    .flatten()
                    .map(|(slot, word)| (slot, word, Value::Undefined, 0))
            };
            let Some((slot, word, mut offset, constant)) = definitions
                .unique_base(operation.sources[0], block_index, &memory)
                .or_else(summed)
            else {
                let targets =
                    definitions.carried_targets(operation.sources[0], block_index, &memory, isa);
                if !store && loads.translate(&definitions, &operation, &targets) {
                    for &(slot, word) in &targets {
                        registry.storage_address(slot, word);
                    }
                    address_access(&mut builder, functions, &operation);
                    continue;
                }
                if targets.is_empty() {
                    unbound.lower(
                        &mut builder,
                        functions,
                        registry,
                        GlobalMemoryError::UnresolvedAddress {
                            block: block_index,
                            operation: index,
                        },
                    )?;
                    continue;
                }
                let mut bindings = Vec::with_capacity(targets.len());
                for &(slot, word) in &targets {
                    match registry.storage_buffer(allocator, i32::from(slot), word as i32, store)? {
                        Some(binding) => {
                            bindings.push((slot, word, binding.binding));
                        }
                        None => break,
                    }
                }
                if bindings.len() < targets.len() {
                    unbound.lower(
                        &mut builder,
                        functions,
                        registry,
                        GlobalMemoryError::StorageBufferLimit,
                    )?;
                    continue;
                }
                use super::ir::StorageAccess;
                let (access, words) = match operation.opcode {
                    Opcode::LoadGlobal {
                        data_type,
                        volatility,
                        words,
                    } => (StorageAccess::Load(data_type, volatility), words),
                    Opcode::StoreGlobal {
                        width,
                        volatility,
                        words,
                    } => (StorageAccess::Store(width, volatility), words),
                    Opcode::AtomicGlobal { operation } => (StorageAccess::Atomic(operation), 1),
                    Opcode::CompareExchangeGlobal => (StorageAccess::CompareExchange, 1),
                    _ => unreachable!(),
                };
                // The helper reads each target's address and size words.
                for &(slot, word, _) in &bindings {
                    registry.read_constant(allocator, slot, Some(word.saturating_add(2)))?;
                }
                if unbound.miss() == StorageMiss::Address {
                    registry.unbound_address();
                }
                let helper = storage_function(
                    functions,
                    &mut helper_entries,
                    StorageFunctionKey {
                        access,
                        alignment: host.storage_buffer_offset_alignment,
                        single_target: false,
                        targets: bindings,
                        miss: unbound.miss(),
                    },
                );
                if words == 1 {
                    builder.operations.push(Operation {
                        opcode: Opcode::Call(helper),
                        destinations: operation.destinations,
                        sources: operation.sources,
                    });
                } else {
                    // Naturally aligned 8- or 16-byte accesses never wrap the low address word.
                    for word_index in 0..words {
                        let low = if word_index == 0 {
                            operation.sources[0]
                        } else {
                            builder.binary(
                                Opcode::Add,
                                operation.sources[0],
                                Value::Constant(u32::from(word_index) * 4),
                            )
                        };
                        let (destinations, sources): (Box<[Value]>, Box<[Value]>) =
                            if matches!(access, StorageAccess::Store(..)) {
                                (
                                    Box::new([]),
                                    Box::new([
                                        low,
                                        operation.sources[1],
                                        operation.sources[2 + usize::from(word_index)],
                                    ]),
                                )
                            } else {
                                (
                                    Box::new([operation.destinations[usize::from(word_index)]]),
                                    Box::new([low, operation.sources[1]]),
                                )
                            };
                        builder.operations.push(Operation {
                            opcode: Opcode::Call(helper),
                            destinations,
                            sources,
                        });
                    }
                }
                continue;
            };
            if !store && loads.translate(&definitions, &operation, &[(slot, word)]) {
                registry.storage_address(slot, word);
                address_access(&mut builder, functions, &operation);
                continue;
            }
            if capture.unaligned_storage_buffers() {
                let aligned = builder.binary(
                    Opcode::BitwiseAnd,
                    Value::ConstantBuffer { slot, word },
                    Value::Constant(host.storage_buffer_offset_alignment.wrapping_neg()),
                );
                offset = builder.binary(Opcode::Subtract, operation.sources[0], aligned);
            } else if offset == Value::Undefined
                || !availability.available(offset, block_index, index)
            {
                // A summed base has no offset value, and the base search can
                // follow a phi to the definition on a branch with the same
                // condition, which does not dominate this access. The
                // address holds the same value here, so the offset is taken
                // from it instead.
                offset = builder.binary(
                    Opcode::Subtract,
                    operation.sources[0],
                    Value::ConstantBuffer { slot, word },
                );
            } else if constant != 0 {
                offset = builder.binary(Opcode::Add, offset, Value::Constant(constant));
            }
            let Some(binding) =
                registry.storage_buffer(allocator, i32::from(slot), word as i32, store)?
            else {
                unbound.lower(
                    &mut builder,
                    functions,
                    registry,
                    GlobalMemoryError::StorageBufferLimit,
                )?;
                continue;
            };
            if matches!(
                operation.opcode,
                Opcode::LoadGlobal {
                    data_type: MemoryLoadType::Word,
                    ..
                } | Opcode::StoreGlobal {
                    width: MemoryWidth::Word,
                    ..
                } | Opcode::AtomicGlobal { .. }
                    | Opcode::CompareExchangeGlobal
            ) {
                storage_access_emit(&mut builder, &operation, binding.binding, offset);
                continue;
            }
            let access = match operation.opcode {
                Opcode::LoadGlobal {
                    data_type,
                    volatility,
                    ..
                } => super::ir::StorageAccess::Load(data_type, volatility),
                Opcode::StoreGlobal {
                    width, volatility, ..
                } => super::ir::StorageAccess::Store(width, volatility),
                Opcode::AtomicGlobal { operation } => super::ir::StorageAccess::Atomic(operation),
                Opcode::CompareExchangeGlobal => super::ir::StorageAccess::CompareExchange,
                _ => unreachable!(),
            };
            let helper = storage_function(
                functions,
                &mut helper_entries,
                StorageFunctionKey {
                    access,
                    alignment: host.storage_buffer_offset_alignment,
                    single_target: true,
                    targets: vec![(slot, word, binding.binding)],
                    miss: StorageMiss::Zero,
                },
            );
            let mut sources = vec![offset];
            sources.extend_from_slice(&operation.sources[2..]);
            builder.operations.push(Operation {
                opcode: Opcode::Call(helper),
                destinations: operation.destinations,
                sources: sources.into(),
            });
        }
        rewritten.push(std::mem::take(&mut builder.operations));
    }
    for (block, operations) in graph.graph.blocks.iter_mut().zip(rewritten) {
        block.operations = operations;
    }
    remove_unused_definitions(graph);
    Ok(builder.warnings)
}

/// The storage buffers whose loads translate their own addresses: in the segment form, every
/// buffer no store, atomic or compare-exchange of the program reaches. A buffer the program
/// also writes keeps its descriptor for all its accesses.
struct StorageLoads {
    /// The program translates in the segment form.
    segments: bool,
    /// The buffers a write reaches, packed by [`pack_target`].
    written: BTreeSet<u32>,
}

impl StorageLoads {
    fn new(
        definitions: &Definitions<'_>,
        graph: &SsaGraph,
        observed: &UsedLocals,
        host: &HostCapabilities,
        translation: AddressTranslation,
        isa: super::ShaderIsa,
    ) -> Self {
        let segments = translation == AddressTranslation::Segments && host.device_addresses;
        let mut written = BTreeSet::new();
        if segments {
            // The writes' targets are found as the rewrite finds them, in the same order, so
            // that bases kept in local and shared memory resolve alike.
            let mut memory = MemoryTargets::new();
            for (block_index, block) in graph.graph.blocks.iter().enumerate() {
                for operation in block
                    .operations
                    .iter()
                    .filter(|operation| retained_definition(operation, observed))
                {
                    definitions.record_memory_target(operation, block_index, &mut memory);
                    if !matches!(
                        operation.opcode,
                        Opcode::StoreGlobal { .. }
                            | Opcode::AtomicGlobal { .. }
                            | Opcode::CompareExchangeGlobal
                    ) {
                        continue;
                    }
                    let address = operation.sources[0];
                    let base = definitions
                        .unique_base(address, block_index, &memory)
                        .map(|(slot, word, ..)| (slot, word))
                        .or_else(|| {
                            (isa == super::ShaderIsa::Ampere)
                                .then(|| definitions.summed_base(address, block_index))
                                .flatten()
                        });
                    let targets = match base {
                        Some(base) => vec![base],
                        None => definitions.carried_targets(address, block_index, &memory, isa),
                    };
                    written.extend(
                        targets
                            .into_iter()
                            .map(|(slot, word)| pack_target(slot, word)),
                    );
                }
            }
        }
        Self { segments, written }
    }

    /// Whether the load `operation` from the buffers `targets` translates its own address. A
    /// load whose address has a constant zero high word, a 32-bit address of a Maxwell
    /// program, keeps its descriptor, which reaches the buffer at any address.
    fn translate(
        &self,
        definitions: &Definitions<'_>,
        operation: &Operation,
        targets: &[(u8, u32)],
    ) -> bool {
        self.segments
            && !targets.is_empty()
            && definitions.simplify(operation.sources[1]) != Value::Constant(0)
            && targets
                .iter()
                .all(|&(slot, word)| !self.written.contains(&pack_target(slot, word)))
    }
}

/// A global access legalization cannot bind to a storage buffer.
struct Unbound<'a> {
    isa: super::ShaderIsa,
    host: &'a HostCapabilities,
    observed: &'a UsedLocals,
    operation: &'a Operation,
}

impl Unbound<'_> {
    /// The miss path of a helper binding the access to several buffers.
    fn miss(&self) -> StorageMiss {
        if self.isa != super::ShaderIsa::Ampere || !self.host.device_addresses {
            return StorageMiss::Zero;
        }
        StorageMiss::Address
    }
    /// Lowers the access to an address access on an Ampere host with device
    /// addresses, which `registry` records as an unbound address, and fails
    /// an Ampere translation with `error` on others. A Maxwell translation
    /// drops the access with a warning and reads zero, as Switch 1 programs
    /// are translated: the Maxwell contract keeps such programs drawing.
    fn lower(
        &self,
        builder: &mut Builder,
        functions: &mut super::HelperFunctionManager,
        registry: &mut ResourceRegistry,
        error: GlobalMemoryError,
    ) -> Result<(), GlobalMemoryError> {
        if self.isa == super::ShaderIsa::Ampere {
            if !self.host.device_addresses {
                return Err(error);
            }
            registry.unbound_address();
            address_access(builder, functions, self.operation);
            return Ok(());
        }
        let name = match self.operation.opcode {
            Opcode::AtomicGlobal { operation } => match operation {
                super::ir::AtomicOperation::Add => "AtomicAdd",
                super::ir::AtomicOperation::MinS32 => "AtomicMinS32",
                super::ir::AtomicOperation::MinU32 => "AtomicMinU32",
                super::ir::AtomicOperation::MaxS32 => "AtomicMaxS32",
                super::ir::AtomicOperation::MaxU32 => "AtomicMaxU32",
                super::ir::AtomicOperation::And => "AtomicAnd",
                super::ir::AtomicOperation::Or => "AtomicOr",
                super::ir::AtomicOperation::Xor => "AtomicXor",
                super::ir::AtomicOperation::Exchange => "AtomicSwap",
            },
            Opcode::CompareExchangeGlobal => "AtomicCompareExchange",
            Opcode::StoreGlobal { .. } => "Store",
            _ => "Load",
        };
        let failure = match error {
            GlobalMemoryError::UnresolvedAddress { .. } => "find",
            _ => "reserve",
        };
        builder.warnings.push(format!(
            "Failed to {failure} storage buffer for global memory operation \"{name}\"."
        ));
        for &destination in &self.operation.destinations {
            let observed = match destination {
                Value::Local(local) => self.observed.contains(&local),
                _ => true,
            };
            if observed {
                builder.copy(destination, Value::Constant(0));
            }
        }
        Ok(())
    }
}

fn storage_access_emit(builder: &mut Builder, operation: &Operation, binding: u32, offset: Value) {
    match operation.opcode {
        Opcode::LoadGlobal {
            data_type: MemoryLoadType::Word,
            volatility,
            words,
        } if words > 1 => {
            let base = builder.binary(Opcode::ShiftRightU32, offset, Value::Constant(2));
            for word_index in 0..words {
                let address = if word_index == 0 {
                    base
                } else {
                    builder.binary(Opcode::Add, base, Value::Constant(u32::from(word_index)))
                };
                let value = builder.unary(
                    Opcode::LoadStorage {
                        binding,
                        volatility,
                    },
                    address,
                );
                builder.copy(operation.destinations[usize::from(word_index)], value);
            }
        }
        Opcode::StoreGlobal {
            width: MemoryWidth::Word,
            volatility,
            words,
        } if words > 1 => {
            let base = builder.binary(Opcode::ShiftRightU32, offset, Value::Constant(2));
            for word_index in 0..words {
                let address = if word_index == 0 {
                    base
                } else {
                    builder.binary(Opcode::Add, base, Value::Constant(u32::from(word_index)))
                };
                builder.effect(
                    Opcode::StoreStorage {
                        binding,
                        volatility,
                    },
                    [address, operation.sources[2 + usize::from(word_index)]],
                );
            }
        }
        _ => {
            if let Some(value) = storage_access(builder, operation, binding, offset) {
                builder.copy(operation.destinations[0], value);
            }
        }
    }
}

fn storage_access(
    builder: &mut Builder,
    operation: &Operation,
    binding: u32,
    offset: Value,
) -> Option<Value> {
    if operation.opcode == Opcode::CompareExchangeGlobal {
        let address = builder.binary(Opcode::ShiftRightU32, offset, Value::Constant(2));
        return Some(builder.emit(
            Opcode::CompareExchangeStorage {
                binding,
                scope: rspirv::spirv::Scope::Device,
                semantics: rspirv::spirv::MemorySemantics::empty(),
            },
            [address, operation.sources[2], operation.sources[3]],
        ));
    }
    if let Opcode::AtomicGlobal { operation: atomic } = operation.opcode {
        let address = builder.binary(Opcode::ShiftRightU32, offset, Value::Constant(2));
        let scope = rspirv::spirv::Scope::Device;
        let semantics = rspirv::spirv::MemorySemantics::empty();
        return Some(builder.emit(
            Opcode::AtomicStorage {
                binding,
                operation: atomic,
                scope,
                semantics,
            },
            [address, operation.sources[2]],
        ));
    }
    if let Opcode::StoreGlobal {
        width: MemoryWidth::Word,
        volatility,
        ..
    } = operation.opcode
    {
        let address = builder.binary(Opcode::ShiftRightU32, offset, Value::Constant(2));
        builder.effect(
            Opcode::StoreStorage {
                binding,
                volatility,
            },
            [address, operation.sources[2]],
        );
        return None;
    }
    let Opcode::LoadGlobal {
        data_type,
        volatility,
        ..
    } = operation.opcode
    else {
        unreachable!()
    };
    let address = builder.binary(Opcode::ShiftRightU32, offset, Value::Constant(2));
    let value = builder.unary(
        Opcode::LoadStorage {
            binding,
            volatility,
        },
        address,
    );
    Some(subword(builder, value, offset, data_type))
}

/// The value of type `data_type` at byte `address` of the word `value`
/// holds.
fn subword(
    builder: &mut Builder,
    value: Value,
    address: Value,
    data_type: MemoryLoadType,
) -> Value {
    if data_type == MemoryLoadType::Word {
        return value;
    }
    let bit = super::functions::bit_offset(builder, address);
    let signed = matches!(data_type, MemoryLoadType::S8 | MemoryLoadType::S16);
    let value = builder.binary(
        if signed {
            Opcode::ShiftRightS32
        } else {
            Opcode::ShiftRightU32
        },
        value,
        bit,
    );
    let size = if matches!(data_type, MemoryLoadType::U8 | MemoryLoadType::S8) {
        8
    } else {
        16
    };
    if signed {
        builder.emit(
            Opcode::BitfieldExtractS32,
            [value, Value::Constant(0), Value::Constant(size)],
        )
    } else {
        builder.binary(Opcode::BitwiseAnd, value, Value::Constant((1 << size) - 1))
    }
}

/// Replaces a global access with the address access at the same address.
/// A byte or halfword load reads the word that holds it; a byte or halfword
/// store calls the helper that replaces its bits with a compare-exchange
/// loop, so that stores to the word's other bytes are kept.
fn address_access(
    builder: &mut Builder,
    functions: &mut super::HelperFunctionManager,
    operation: &Operation,
) {
    let opcode = match operation.opcode {
        Opcode::LoadGlobal {
            data_type: MemoryLoadType::Word,
            volatility,
            words,
        } => Opcode::LoadAddress { volatility, words },
        Opcode::LoadGlobal {
            data_type,
            volatility,
            ..
        } => {
            let [low, high] = [operation.sources[0], operation.sources[1]];
            let aligned = builder.binary(Opcode::BitwiseAnd, low, Value::Constant(!3));
            let word = builder.emit(
                Opcode::LoadAddress {
                    volatility,
                    words: 1,
                },
                [aligned, high],
            );
            let value = subword(builder, word, low, data_type);
            builder.copy(operation.destinations[0], value);
            return;
        }
        Opcode::StoreGlobal {
            width: MemoryWidth::Word,
            volatility,
            words,
        } => Opcode::StoreAddress { volatility, words },
        Opcode::StoreGlobal { width, .. } => Opcode::Call(functions.address_store(width)),
        Opcode::AtomicGlobal { operation } => Opcode::AtomicAddress { operation },
        Opcode::CompareExchangeGlobal => Opcode::CompareExchangeAddress,
        _ => unreachable!("only global accesses are legalized"),
    };
    builder.operations.push(Operation {
        opcode,
        destinations: operation.destinations.clone(),
        sources: operation.sources.clone(),
    });
}

fn helper_graph(
    helper: &StorageFunctionKey,
    functions: &mut super::HelperFunctionManager,
) -> SsaGraph {
    use super::cfg::{Block, ControlFlowGraph, Terminator};
    use super::ir::StorageAccess;
    let mut builder = Builder::new();
    let mut blocks = Vec::new();
    for &(slot, word, binding) in &helper.targets {
        let check = if helper.single_target {
            None
        } else {
            let base = builder.emit(Opcode::LoadConstantBuffer { slot }, [Value::Constant(word)]);
            let high = builder.emit(
                Opcode::LoadConstantBuffer { slot },
                [Value::Constant(word + 1)],
            );
            let size = builder.emit(
                Opcode::LoadConstantBuffer { slot },
                [Value::Constant(word + 2)],
            );
            let offset = builder.binary(Opcode::Subtract, Value::Argument(0), base);
            let borrow = builder.binary(Opcode::CompareLessU32, Value::Argument(0), base);
            let address_high = builder.binary(Opcode::Add, Value::Argument(1), borrow);
            let low_valid = builder.binary(Opcode::CompareLessU32, offset, size);
            let high_valid = builder.binary(Opcode::CompareEqual, address_high, high);
            let valid = builder.binary(Opcode::BitwiseAnd, low_valid, high_valid);
            let index = blocks.len();
            blocks.push(Block {
                operations: std::mem::take(&mut builder.operations),
                terminator: Terminator::Branch {
                    condition: valid,
                    when_true: index + 1,
                    when_false: 0,
                },
            });
            Some((index, base))
        };
        let offset = if let Some((_, base)) = check {
            let base = builder.binary(
                Opcode::BitwiseAnd,
                base,
                Value::Constant(helper.alignment.wrapping_neg()),
            );
            builder.binary(Opcode::Subtract, Value::Argument(0), base)
        } else {
            Value::Argument(0)
        };
        let value_argument = if helper.single_target { 1 } else { 2 };
        let result =
            if let StorageAccess::Store(width @ (MemoryWidth::Byte | MemoryWidth::Half), _) =
                helper.access
            {
                super::functions::small_store_loop(
                    &mut builder,
                    &mut blocks,
                    super::functions::StoreTarget::Storage(binding),
                    offset,
                    Value::Argument(value_argument),
                    width,
                );
                None
            } else {
                let opcode = match helper.access {
                    StorageAccess::Load(data_type, volatility) => Opcode::LoadGlobal {
                        data_type,
                        volatility,
                        words: 1,
                    },
                    StorageAccess::Store(width, volatility) => Opcode::StoreGlobal {
                        width,
                        volatility,
                        words: 1,
                    },
                    StorageAccess::Atomic(operation) => Opcode::AtomicGlobal { operation },
                    StorageAccess::CompareExchange => Opcode::CompareExchangeGlobal,
                };
                let operation = Operation {
                    opcode,
                    destinations: Box::new([]),
                    sources: Box::new([
                        Value::Argument(0),
                        Value::Constant(0),
                        Value::Argument(value_argument),
                        Value::Argument(value_argument + 1),
                    ]),
                };
                storage_access(&mut builder, &operation, binding, offset)
            };
        blocks.push(Block {
            operations: std::mem::take(&mut builder.operations),
            terminator: result.map_or(Terminator::Return, Terminator::ReturnValue),
        });
        if let Some((index, _)) = check {
            let next = blocks.len();
            let Terminator::Branch { when_false, .. } = &mut blocks[index].terminator else {
                unreachable!()
            };
            *when_false = next;
        }
    }
    if !helper.single_target {
        let store = matches!(helper.access, StorageAccess::Store(..));
        let result = match helper.miss {
            StorageMiss::Zero => Value::Constant(0),
            StorageMiss::Address => miss_address_access(&mut builder, functions, helper),
        };
        blocks.push(Block {
            operations: std::mem::take(&mut builder.operations),
            terminator: if store {
                Terminator::Return
            } else {
                Terminator::ReturnValue(result)
            },
        });
    }
    SsaGraph {
        phis: vec![Vec::new(); blocks.len()],
        graph: ControlFlowGraph { blocks },
    }
}

/// Lowers a multi-target helper's access to the address in its first two
/// inputs, as an unbound access is lowered, and returns its result.
fn miss_address_access(
    builder: &mut Builder,
    functions: &mut super::HelperFunctionManager,
    helper: &StorageFunctionKey,
) -> Value {
    use super::ir::StorageAccess;
    let address = [Value::Argument(0), Value::Argument(1)];
    let value = Value::Argument(2);
    let (opcode, sources): (_, Box<[Value]>) = match helper.access {
        StorageAccess::Load(data_type, volatility) => (
            Opcode::LoadGlobal {
                data_type,
                volatility,
                words: 1,
            },
            address.into(),
        ),
        StorageAccess::Store(width, volatility) => (
            Opcode::StoreGlobal {
                width,
                volatility,
                words: 1,
            },
            [address[0], address[1], value].into(),
        ),
        StorageAccess::Atomic(operation) => (
            Opcode::AtomicGlobal { operation },
            [address[0], address[1], value].into(),
        ),
        StorageAccess::CompareExchange => (
            Opcode::CompareExchangeGlobal,
            [address[0], address[1], value, Value::Argument(3)].into(),
        ),
    };
    let result = builder.local();
    let destinations: Box<[Value]> = if matches!(helper.access, StorageAccess::Store(..)) {
        Box::new([])
    } else {
        Box::new([result])
    };
    address_access(
        builder,
        functions,
        &Operation {
            opcode,
            destinations,
            sources,
        },
    );
    result
}

/// Locals reached from effects.
pub(super) struct UsedLocals(LocalTable<()>);

impl UsedLocals {
    pub(super) fn contains(&self, local: &u32) -> bool {
        self.0.contains(*local)
    }
}

pub(super) fn used_definitions(graph: &SsaGraph) -> UsedLocals {
    #[derive(Clone, Copy)]
    enum Sources<'a> {
        Operation(&'a [Value]),
        Phi(&'a [(usize, Value)]),
    }
    let mut definitions = LocalTable::for_graph(graph);
    let mut pending = Vec::new();
    for (index, phis) in graph.phis.iter().enumerate() {
        for phi in phis {
            definitions.insert(phi.destination, Sources::Phi(&phi.incoming));
        }
        let block = &graph.graph.blocks[index];
        if let super::cfg::Terminator::Branch { condition, .. }
        | super::cfg::Terminator::ReturnValue(condition) = block.terminator
        {
            pending.push(condition);
        }
        for operation in &block.operations {
            let effect = matches!(
                operation.opcode,
                Opcode::Comment
                    | Opcode::StoreShadingRateIndex
                    | Opcode::StoreAttribute { .. }
                    | Opcode::StoreVertexAttribute { .. }
                    | Opcode::StoreIndexedAttribute { .. }
                    | Opcode::EmitVertex
                    | Opcode::EndPrimitive
                    | Opcode::StoreGlobal { .. }
                    | Opcode::StoreStorage { .. }
                    | Opcode::StoreMemory { .. }
                    | Opcode::StoreMeshOutput { .. }
                    | Opcode::AtomicMemory { .. }
                    | Opcode::AtomicGlobal { .. }
                    | Opcode::CompareExchangeGlobal
                    | Opcode::StoreAddress { .. }
                    | Opcode::AtomicAddress { .. }
                    | Opcode::CompareExchangeAddress
                    | Opcode::AtomicStorage { .. }
                    | Opcode::CompareExchangeStorage { .. }
                    | Opcode::CompareExchangeMemory { .. }
                    | Opcode::InterlockBegin
                    | Opcode::InterlockEnd
                    | Opcode::Synchronize { .. }
                    | Opcode::Call(_)
            );
            let local = operation
                .destinations
                .iter()
                .all(|destination| matches!(destination, Value::Local(_)));
            if effect || super::texture::effect(operation.opcode) || !local {
                pending.extend(operation.sources.iter().copied());
            }
            for &destination in &operation.destinations {
                if let Value::Local(index) = destination {
                    definitions.insert(index, Sources::Operation(&operation.sources));
                }
            }
        }
    }
    let mut used = LocalTable::for_graph(graph);
    while let Some(value) = pending.pop() {
        if let Value::Local(index) = value
            && used.insert(index, ()).is_none()
            && let Some(sources) = definitions.get(index)
        {
            match sources {
                Sources::Operation(values) => pending.extend(values.iter().copied()),
                Sources::Phi(incoming) => pending.extend(incoming.iter().map(|&(_, value)| value)),
            }
        }
    }
    UsedLocals(used)
}

// Remove unused reads before legalization and address definitions disconnected
// by legalization before constant-buffer resource registration.
pub(super) fn remove_unused_definitions(graph: &mut SsaGraph) {
    let used = used_definitions(graph);
    for block in &mut graph.graph.blocks {
        block
            .operations
            .retain(|operation| retained_definition(operation, &used));
    }
    for phis in &mut graph.phis {
        phis.retain(|phi| used.contains(&phi.destination));
    }
}

fn retained_definition(operation: &Operation, used: &UsedLocals) -> bool {
    matches!(
        operation.opcode,
        Opcode::Comment
            | Opcode::StoreShadingRateIndex
            | Opcode::StoreAttribute { .. }
            | Opcode::StoreVertexAttribute { .. }
            | Opcode::StoreIndexedAttribute { .. }
            | Opcode::EmitVertex
            | Opcode::EndPrimitive
            | Opcode::StoreGlobal { .. }
            | Opcode::StoreStorage { .. }
            | Opcode::StoreMemory { .. }
            | Opcode::StoreMeshOutput { .. }
            | Opcode::AtomicMemory { .. }
            | Opcode::AtomicGlobal { .. }
            | Opcode::CompareExchangeGlobal
            | Opcode::StoreAddress { .. }
            | Opcode::AtomicAddress { .. }
            | Opcode::CompareExchangeAddress
            | Opcode::AtomicStorage { .. }
            | Opcode::CompareExchangeStorage { .. }
            | Opcode::CompareExchangeMemory { .. }
            | Opcode::InterlockBegin
            | Opcode::InterlockEnd
            | Opcode::Synchronize { .. }
            | Opcode::Call(_)
    ) || super::texture::effect(operation.opcode)
        || operation
            .destinations
            .iter()
            .any(|destination| match destination {
                Value::Local(index) => used.contains(index),
                _ => true,
            })
}
