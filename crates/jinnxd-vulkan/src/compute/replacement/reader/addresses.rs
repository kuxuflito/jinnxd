//! Where the device addresses a module stores through come from. A stage in the block form
//! loads every address from the pushed block or from its stage block, so the tracer follows an
//! address back through address arithmetic, the pointers derived from it and the function
//! variables that hold it, to the pushed bytes or stage block word it was loaded from. An
//! address it cannot follow there has no root, and a store through it fails the checks. So does
//! a store through an address rebuilt from another address's bits: a value computed from an
//! address, of any type, is not data. The tracer follows values through no memory but the
//! function and private variables the code writes only by stores, and not through the code's
//! control flow.
use super::{DERIVED_POINTERS, Reader};
use jinnxd_shader::blocks::{
    BLOCK_WORD_BYTES, PUSHED_STAGES, PUSHED_WORDS, PushedBlock, TASK_PAYLOADS_ENTRY,
    pushed_words_entry,
};
use rspirv::{
    dr::{Instruction, Operand},
    spirv::{ExecutionModel, Op, StorageClass},
};
use std::{
    collections::{BTreeSet, HashMap, HashSet},
    fmt,
    mem::{offset_of, size_of},
};

/// The values the tracer evaluates for one module before it gives up on an address: a bound on
/// its work for a module whose address arithmetic loops back on itself many times.
const EVALUATION_BUDGET: usize = 100_000;
/// The low bits of an address that an AND with a constant may clear and keep the address's
/// roots: those of an alignment to a page or less.
const ALIGNMENT_BITS: u32 = 12;

/// What a device address is derived from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(in crate::compute::replacement) enum AddressRoot {
    /// The support bytes, or an address loaded from them: guest memory through the segment
    /// table, and its written-page bitmaps.
    Support,
    /// The address pushed for the stage with this index: its stage block.
    Pushed(u32),
    /// The draw's task payloads, which a task program run as compute stores and its mesh
    /// program loads, at the pushed address of the geometry stage that their draws lack.
    TaskPayloads,
    /// The address in word `index` of the block of the stage with index `stage`: a constant
    /// bank or a storage buffer, by the translation's block words.
    BlockWord { stage: u32, index: u32 },
}
impl fmt::Display for AddressRoot {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Support => formatter.write_str("the support bytes or guest memory"),
            Self::Pushed(stage) => write!(formatter, "the block of stage index {stage}"),
            Self::TaskPayloads => formatter.write_str("the task payloads"),
            Self::BlockWord { stage, index } => write!(
                formatter,
                "the address in word {index} of the block of stage index {stage}"
            ),
        }
    }
}

/// An address, as a root and its constant byte offset from the root where known.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Place {
    root: AddressRoot,
    offset: Option<u64>,
}

/// What the tracer knows of a value.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Value {
    /// A value of a cycle whose evaluation is still under way: it adds nothing to the values it
    /// meets, apart from making their constants unknown.
    Pending,
    /// A value no address flows into, with its constant where known.
    Data(Option<u64>),
    /// An address derived from each of the places.
    Address(BTreeSet<Place>),
    /// A value the tracer cannot follow.
    Unknown,
}
impl Value {
    fn address(root: AddressRoot) -> Self {
        Self::Address(BTreeSet::from([Place {
            root,
            offset: Some(0),
        }]))
    }

    /// `places` moved by `offset` bytes, or with unknown offsets where `offset` is unknown.
    fn moved(places: BTreeSet<Place>, offset: Option<u64>) -> Self {
        Self::Address(
            places
                .into_iter()
                .map(|place| Place {
                    root: place.root,
                    offset: place.offset.zip(offset).map(|(at, by)| at.wrapping_add(by)),
                })
                .collect(),
        )
    }

    /// The value that is either `self` or `other`.
    fn merge(self, other: Self) -> Self {
        match (self, other) {
            (Self::Unknown, _) | (_, Self::Unknown) => Self::Unknown,
            (Self::Pending, Self::Pending) => Self::Pending,
            (Self::Pending, Self::Data(_)) | (Self::Data(_), Self::Pending) => Self::Data(None),
            (Self::Pending, Self::Address(places)) | (Self::Address(places), Self::Pending) => {
                Self::moved(places, None)
            }
            (Self::Data(a), Self::Data(b)) => Self::Data(if a == b { a } else { None }),
            (Self::Address(mut a), Self::Address(b)) => {
                a.extend(b);
                Self::Address(a)
            }
            // A null address beside an address: the code checks it before use.
            (Self::Address(places), Self::Data(Some(0)))
            | (Self::Data(Some(0)), Self::Address(places)) => Self::Address(places),
            (Self::Address(_), Self::Data(_)) | (Self::Data(_), Self::Address(_)) => Self::Unknown,
        }
    }

    /// `self + other`.
    fn add(self, other: Self) -> Self {
        match (self, other) {
            (Self::Unknown, _) | (_, Self::Unknown) | (Self::Address(_), Self::Address(_)) => {
                Self::Unknown
            }
            (Self::Data(a), Self::Data(b)) => Self::Data(a.zip(b).map(|(a, b)| a.wrapping_add(b))),
            (Self::Address(places), Self::Data(by)) | (Self::Data(by), Self::Address(places)) => {
                Self::moved(places, by)
            }
            (Self::Address(places), Self::Pending) | (Self::Pending, Self::Address(places)) => {
                Self::moved(places, None)
            }
            (Self::Pending, _) | (_, Self::Pending) => Self::Pending,
        }
    }

    /// `self - other`: an address less an offset. The distance between two addresses is a value
    /// the tracer cannot follow, so that adding it to one of them gives no root.
    fn subtract(self, other: Self) -> Self {
        match (self, other) {
            (Self::Data(a), Self::Data(b)) => Self::Data(a.zip(b).map(|(a, b)| a.wrapping_sub(b))),
            (Self::Address(places), Self::Data(by)) => {
                Self::moved(places, by.map(u64::wrapping_neg))
            }
            (Self::Pending, Self::Data(_) | Self::Pending) | (Self::Data(_), Self::Pending) => {
                Self::Pending
            }
            _ => Self::Unknown,
        }
    }

    /// `self & other`: an address ANDed with a constant that clears only its low bits, as in
    /// aligning it, keeps its roots at unknown offsets.
    fn masked(self, other: Self) -> Self {
        let low_bits = (1u64 << ALIGNMENT_BITS) - 1;
        match (self, other) {
            (Self::Address(places), Self::Data(Some(mask)))
            | (Self::Data(Some(mask)), Self::Address(places))
                if mask | low_bits == u64::MAX =>
            {
                Self::moved(places, None)
            }
            (a, b) => a.combined(b),
        }
    }

    /// The result of arithmetic no address may flow through: one computed from an address is a
    /// value the tracer cannot follow.
    fn combined(self, other: Self) -> Self {
        match (self, other) {
            (Self::Data(_), Self::Data(_)) => Self::Data(None),
            (Self::Pending, Self::Data(_) | Self::Pending) | (Self::Data(_), Self::Pending) => {
                Self::Pending
            }
            _ => Self::Unknown,
        }
    }
}

/// Traces the addresses of one module.
pub(super) struct Addresses<'r, 'a> {
    reader: &'r Reader<'a>,
    /// The values stored to each function or private variable, by variable.
    stored: HashMap<u32, Vec<u32>>,
    /// Function and private variables written other than by a store of a traced value.
    untraced: HashSet<u32>,
    /// The function and position of each function parameter.
    parameters: HashMap<u32, (u32, usize)>,
    /// The arguments of each call of each function, by function.
    calls: HashMap<u32, Vec<&'a [Operand]>>,
    /// The values each function returns, by function.
    returns: HashMap<u32, Vec<u32>>,
    /// Whether the pushed address of the geometry stage holds the task payloads: in a compute,
    /// task or mesh module, whose draw has no geometry stage.
    pushed_payloads: bool,
    values: HashMap<u32, Value>,
    /// The values under evaluation, with their depth in the evaluation.
    tracing: HashMap<u32, usize>,
    evaluations: usize,
}

impl<'r, 'a> Addresses<'r, 'a> {
    pub(super) fn new(reader: &'r Reader<'a>) -> Self {
        let mut addresses = Self {
            reader,
            stored: HashMap::new(),
            untraced: HashSet::new(),
            parameters: HashMap::new(),
            calls: HashMap::new(),
            returns: HashMap::new(),
            pushed_payloads: reader.module.entry_points.iter().any(|entry| {
                matches!(
                    entry.operands.first(),
                    Some(Operand::ExecutionModel(
                        ExecutionModel::GLCompute
                            | ExecutionModel::TaskEXT
                            | ExecutionModel::MeshEXT
                    ))
                )
            }),
            values: HashMap::new(),
            tracing: HashMap::new(),
            evaluations: 0,
        };
        for function in &reader.module.functions {
            let Some(id) = function.def.as_ref().and_then(|def| def.result_id) else {
                continue;
            };
            for (position, parameter) in function.parameters.iter().enumerate() {
                if let Some(parameter) = parameter.result_id {
                    addresses.parameters.insert(parameter, (id, position));
                }
            }
            let returned = function
                .blocks
                .iter()
                .flat_map(|block| &block.instructions)
                .filter(|instruction| instruction.class.opcode == Op::ReturnValue)
                .filter_map(|instruction| match instruction.operands.first() {
                    Some(Operand::IdRef(value)) => Some(*value),
                    _ => None,
                });
            addresses.returns.insert(id, returned.collect());
        }
        for instruction in reader.instructions() {
            let operands = instruction.operands.as_slice();
            match (instruction.class.opcode, operands) {
                (Op::Variable, [Operand::StorageClass(_), Operand::IdRef(initializer)]) => {
                    if let Some(variable) = instruction.result_id {
                        addresses
                            .stored
                            .entry(variable)
                            .or_default()
                            .push(*initializer);
                    }
                }
                (Op::Store, [Operand::IdRef(pointer), Operand::IdRef(value), ..]) => {
                    if let Some(variable) = addresses.local_variable(*pointer) {
                        addresses.stored.entry(variable).or_default().push(*value);
                    }
                }
                (Op::FunctionCall, [Operand::IdRef(function), arguments @ ..]) => {
                    addresses
                        .calls
                        .entry(*function)
                        .or_default()
                        .push(arguments);
                    for argument in arguments {
                        if let Operand::IdRef(argument) = argument
                            && let Some(variable) = addresses.local_variable(*argument)
                        {
                            addresses.untraced.insert(variable);
                        }
                    }
                }
                (opcode, [Operand::IdRef(pointer), ..])
                    if super::POINTER_WRITES.contains(&opcode) =>
                {
                    if let Some(variable) = addresses.local_variable(*pointer) {
                        addresses.untraced.insert(variable);
                    }
                }
                _ => {}
            }
        }
        addresses
    }

    /// The roots of the address in `pointer`, a physical storage buffer pointer; none where it
    /// cannot be traced to a root.
    pub(super) fn roots(&mut self, pointer: u32) -> Option<BTreeSet<AddressRoot>> {
        match self.value(pointer).0 {
            Value::Address(places) => Some(places.into_iter().map(|place| place.root).collect()),
            _ => None,
        }
    }

    /// The stage indices whose block words the module loads: the stage a translation is of.
    pub(super) fn block_stages(&mut self) -> BTreeSet<u32> {
        let loads: Vec<u32> = self
            .reader
            .instructions()
            .filter(|instruction| instruction.class.opcode == Op::Load)
            .filter(|instruction| {
                instruction
                    .result_type
                    .is_some_and(|ty| self.holds_address(ty))
            })
            .filter_map(|instruction| instruction.result_id)
            .collect();
        let mut stages = BTreeSet::new();
        for load in loads {
            if let (Value::Address(places), _) = self.value(load) {
                stages.extend(places.iter().filter_map(|place| match place.root {
                    AddressRoot::BlockWord { stage, .. } => Some(stage),
                    _ => None,
                }));
            }
        }
        stages
    }

    /// The function or private variable `pointer` points into.
    fn local_variable(&self, pointer: u32) -> Option<u32> {
        let variable = self.reader.variable(pointer)?;
        matches!(
            self.reader.pointer_class(variable),
            Some(StorageClass::Function | StorageClass::Private)
        )
        .then_some(variable)
    }

    /// The value of `id`, with the lowest evaluation depth of a value under evaluation it met.
    fn value(&mut self, id: u32) -> (Value, usize) {
        if let Some(value) = self.values.get(&id) {
            return (value.clone(), usize::MAX);
        }
        if let Some(&depth) = self.tracing.get(&id) {
            return (Value::Pending, depth);
        }
        self.evaluations += 1;
        if self.evaluations > EVALUATION_BUDGET {
            return (Value::Unknown, usize::MAX);
        }
        let depth = self.tracing.len();
        self.tracing.insert(id, depth);
        let (value, lowest) = self.evaluate(id);
        self.tracing.remove(&id);
        // A value that met no value under evaluation other than itself is final.
        if lowest >= depth {
            self.values.insert(id, value.clone());
        }
        (value, lowest)
    }

    fn evaluate(&mut self, id: u32) -> (Value, usize) {
        let Some(instruction) = self.reader.definition(id) else {
            return (Value::Unknown, usize::MAX);
        };
        let holds_address = instruction
            .result_type
            .is_some_and(|ty| self.holds_address(ty));
        let mut lowest = usize::MAX;
        let value = match instruction.class.opcode {
            Op::Constant => Value::Data(self.reader.constant64(id)),
            Op::ConstantNull => Value::Data(Some(0)),
            Op::Undef => Value::Data(None),
            Op::Variable => self.held(id, &mut lowest),
            Op::Load => {
                let (value, depth) = self.load(instruction, holds_address);
                lowest = lowest.min(depth);
                value
            }
            Op::Select => {
                let a = self.operand(instruction, 1, &mut lowest);
                a.merge(self.operand(instruction, 2, &mut lowest))
            }
            Op::Phi => (0..instruction.operands.len())
                .step_by(2)
                .map(|index| self.operand(instruction, index, &mut lowest))
                .reduce(Value::merge)
                .unwrap_or(Value::Unknown),
            // A parameter holds what any call passes, a call what its function returns.
            Op::FunctionParameter => {
                let passed = self.parameters.get(&id).and_then(|(function, position)| {
                    let calls = self.calls.get(function)?;
                    calls
                        .iter()
                        .map(|arguments| match arguments.get(*position) {
                            Some(Operand::IdRef(argument)) => Some(*argument),
                            _ => None,
                        })
                        .collect::<Option<Vec<u32>>>()
                });
                self.merged(passed, &mut lowest)
            }
            Op::FunctionCall => {
                let returned = match instruction.operands.first() {
                    Some(Operand::IdRef(function)) => self.returns.get(function).cloned(),
                    _ => None,
                };
                self.merged(returned, &mut lowest)
            }
            _ if !holds_address => self.narrow(instruction, &mut lowest),
            Op::IAdd => {
                let a = self.operand(instruction, 0, &mut lowest);
                a.add(self.operand(instruction, 1, &mut lowest))
            }
            Op::ISub => {
                let a = self.operand(instruction, 0, &mut lowest);
                a.subtract(self.operand(instruction, 1, &mut lowest))
            }
            Op::BitwiseAnd => {
                let a = self.operand(instruction, 0, &mut lowest);
                a.masked(self.operand(instruction, 1, &mut lowest))
            }
            Op::IMul
            | Op::UDiv
            | Op::SDiv
            | Op::UMod
            | Op::SRem
            | Op::SMod
            | Op::BitwiseOr
            | Op::BitwiseXor
            | Op::ShiftLeftLogical
            | Op::ShiftRightLogical
            | Op::ShiftRightArithmetic => {
                let a = self.operand(instruction, 0, &mut lowest);
                a.combined(self.operand(instruction, 1, &mut lowest))
            }
            // The complement or negation of a value, or a wider integer from a narrower one,
            // which holds no whole address.
            Op::Not | Op::SNegate | Op::UConvert | Op::SConvert => self
                .operand(instruction, 0, &mut lowest)
                .combined(Value::Data(None)),
            Op::Bitcast | Op::CopyObject | Op::ConvertUToPtr | Op::ConvertPtrToU => {
                let value = self.operand(instruction, 0, &mut lowest);
                match instruction.operands.first() {
                    Some(Operand::IdRef(source)) if self.holds_address_value(*source) => value,
                    _ => value.combined(Value::Data(None)),
                }
            }
            Op::AccessChain
            | Op::InBoundsAccessChain
            | Op::PtrAccessChain
            | Op::InBoundsPtrAccessChain => match self.operand(instruction, 0, &mut lowest) {
                Value::Address(places) => {
                    Value::moved(places, self.reader.chain_offset(instruction))
                }
                value => value,
            },
            _ => Value::Unknown,
        };
        (value, lowest)
    }

    /// The value of `instruction`, of a type that cannot hold an address: data, unless an
    /// operand is an address or a value computed from one. A comparison is data: its result
    /// passes an address's bits on only through the code's control flow. So is what an atomic
    /// or another access reads through a pointer operand, as a load's value is.
    fn narrow(&mut self, instruction: &Instruction, lowest: &mut usize) -> Value {
        let comparison = instruction
            .result_type
            .is_some_and(|ty| self.reader.opcode(ty) == Some(Op::TypeBool));
        let mut value = Value::Data(None);
        if comparison {
            return value;
        }
        let converts_pointers = matches!(
            instruction.class.opcode,
            Op::Bitcast | Op::ConvertPtrToU | Op::PtrDiff
        );
        for (index, operand) in instruction.operands.iter().enumerate() {
            // Labels, functions and instruction sets are no values.
            let Operand::IdRef(id) = operand else {
                continue;
            };
            let Some(definition) = self.reader.definition(*id) else {
                continue;
            };
            let pointer = definition
                .result_type
                .is_some_and(|ty| self.reader.opcode(ty) == Some(Op::TypePointer));
            if converts_pointers || !pointer {
                value = value.combined(self.operand(instruction, index, lowest));
            }
        }
        value
    }

    /// The value the variable `variable` holds: the values stored to a function or private
    /// variable. One nothing stores to, or one written other than by a store, holds a value
    /// the tracer cannot follow, so a store through an address loaded from it fails the
    /// checks. A pointer to other memory is data.
    fn held(&mut self, variable: u32, lowest: &mut usize) -> Value {
        if self.local_variable(variable).is_none() {
            return Value::Data(None);
        }
        if self.untraced.contains(&variable) {
            return Value::Unknown;
        }
        let stored = self.stored.get(&variable).cloned();
        self.merged(stored, lowest)
    }

    /// The value that is any of `ids`, unknown where they are not known or none, lowering
    /// `lowest` to the depth of a value under evaluation they met.
    fn merged(&mut self, ids: Option<Vec<u32>>, lowest: &mut usize) -> Value {
        let mut merged = None;
        for id in ids.into_iter().flatten() {
            let (value, depth) = self.value(id);
            *lowest = (*lowest).min(depth);
            merged = Some(match merged {
                Some(merged) => Value::merge(merged, value),
                None => value,
            });
        }
        merged.unwrap_or(Value::Unknown)
    }

    /// The value of operand `index` of `instruction`, lowering `lowest` to the depth of a value
    /// under evaluation it met.
    fn operand(&mut self, instruction: &Instruction, index: usize, lowest: &mut usize) -> Value {
        let Some(Operand::IdRef(id)) = instruction.operands.get(index) else {
            return Value::Unknown;
        };
        let (value, depth) = self.value(*id);
        *lowest = (*lowest).min(depth);
        value
    }

    /// The value the load `instruction` loads, of a type that can hold an address where
    /// `holds_address`.
    fn load(&mut self, instruction: &Instruction, holds_address: bool) -> (Value, usize) {
        let Some(Operand::IdRef(pointer)) = instruction.operands.first() else {
            return (Value::Unknown, usize::MAX);
        };
        match self.reader.pointer_class(*pointer) {
            Some(StorageClass::PushConstant) => {
                let offset = self.reader.pushed_offset(*pointer);
                let bytes = instruction
                    .result_type
                    .and_then(|ty| self.reader.size(ty, None));
                let value = match (offset, bytes) {
                    (Some(offset), _) if holds_address => self.pushed(offset),
                    (Some(offset), Some(bytes)) if pushed_value(offset, u64::from(bytes)) => {
                        Value::Data(None)
                    }
                    _ => Value::Unknown,
                };
                (value, usize::MAX)
            }
            Some(StorageClass::PhysicalStorageBuffer) if holds_address => {
                let (from, depth) = self.value(*pointer);
                (loaded(from), depth)
            }
            Some(StorageClass::Function | StorageClass::Private) => {
                match self.local_variable(*pointer) {
                    Some(variable) if !self.untraced.contains(&variable) => self.value(variable),
                    // A value written other than by a store, such as through a pointer a call
                    // is passed: one that can hold an address cannot be followed.
                    _ if holds_address => (Value::Unknown, usize::MAX),
                    _ => (Value::Data(None), usize::MAX),
                }
            }
            // A value in a descriptor's buffer, workgroup memory or an input is data, and so is
            // a narrower value in device memory, such as a support word.
            _ => (Value::Data(None), usize::MAX),
        }
    }

    /// The address-holding value at byte `offset` of the pushed block.
    fn pushed(&self, offset: u64) -> Value {
        let support = offset_of!(PushedBlock, support) as u64;
        let stages = offset_of!(PushedBlock, stage) as u64;
        let words = offset_of!(PushedBlock, words) as u64;
        let word = u64::from(BLOCK_WORD_BYTES);
        if offset == support {
            return Value::address(AddressRoot::Support);
        }
        if !offset.is_multiple_of(word) {
            return Value::Unknown;
        }
        if (stages..stages + PUSHED_STAGES as u64 * word).contains(&offset) {
            let stage = ((offset - stages) / word) as usize;
            if self.pushed_payloads && stage == TASK_PAYLOADS_ENTRY {
                return Value::address(AddressRoot::TaskPayloads);
            }
            return Value::address(AddressRoot::Pushed(stage as u32));
        }
        if (words..size_of::<PushedBlock>() as u64).contains(&offset) {
            let word = ((offset - words) / word) as usize;
            let entry = word / PUSHED_WORDS;
            let stage = (0..PUSHED_STAGES).find(|&stage| pushed_words_entry(stage) == Some(entry));
            return stage.map_or(Value::Unknown, |stage| {
                Value::address(AddressRoot::BlockWord {
                    stage: stage as u32,
                    index: (word % PUSHED_WORDS) as u32,
                })
            });
        }
        Value::Unknown
    }

    /// Whether a value of type `ty` can hold an address: a 64-bit integer or a physical storage
    /// buffer pointer.
    fn holds_address(&self, ty: u32) -> bool {
        match (self.reader.opcode(ty), self.reader.operands(ty)) {
            (Some(Op::TypeInt), Some([Operand::LiteralBit32(64), ..])) => true,
            (Some(Op::TypePointer), Some([Operand::StorageClass(class), ..])) => {
                *class == StorageClass::PhysicalStorageBuffer
            }
            _ => false,
        }
    }

    fn holds_address_value(&self, id: u32) -> bool {
        self.reader
            .definition(id)
            .and_then(|instruction| instruction.result_type)
            .is_some_and(|ty| self.holds_address(ty))
    }
}

/// The value an address-holding load through an address of `from` loads: a stage block word
/// from a pushed stage block address at a known word, the address of a segment from the support
/// bytes, data from a bank, a buffer or the task payloads.
fn loaded(from: Value) -> Value {
    let Value::Address(places) = from else {
        return match from {
            Value::Pending => Value::Pending,
            _ => Value::Unknown,
        };
    };
    places
        .into_iter()
        .map(|place| match (place.root, place.offset) {
            (AddressRoot::Pushed(stage), Some(offset))
                if offset.is_multiple_of(u64::from(BLOCK_WORD_BYTES)) =>
            {
                u32::try_from(offset / u64::from(BLOCK_WORD_BYTES))
                    .map_or(Value::Unknown, |index| {
                        Value::address(AddressRoot::BlockWord { stage, index })
                    })
            }
            (AddressRoot::Pushed(_), _) => Value::Unknown,
            (AddressRoot::Support, _) => Value::Address(BTreeSet::from([Place {
                root: AddressRoot::Support,
                offset: None,
            }])),
            (AddressRoot::BlockWord { .. } | AddressRoot::TaskPayloads, _) => Value::Data(None),
        })
        .reduce(Value::merge)
        .unwrap_or(Value::Unknown)
}

/// Whether `bytes` bytes at byte `offset` of the pushed block hold no part of an address: the
/// pushed values between the stage addresses and the pushed words.
fn pushed_value(offset: u64, bytes: u64) -> bool {
    let start = offset_of!(PushedBlock, stage) + size_of::<[u64; PUSHED_STAGES]>();
    let end = offset_of!(PushedBlock, words);
    offset >= start as u64
        && offset
            .checked_add(bytes)
            .is_some_and(|last| last <= end as u64)
}

impl Reader<'_> {
    /// The variable `pointer` points into, through access chains and copies.
    pub(super) fn variable(&self, mut pointer: u32) -> Option<u32> {
        loop {
            let instruction = self.definition(pointer)?;
            match instruction.class.opcode {
                Op::Variable => return Some(pointer),
                opcode if DERIVED_POINTERS.contains(&opcode) => {
                    let Some(Operand::IdRef(base)) = instruction.operands.first() else {
                        return None;
                    };
                    pointer = *base;
                }
                _ => return None,
            }
        }
    }

    /// The constant byte offset of `pointer` into the push constant variable it points into.
    fn pushed_offset(&self, mut pointer: u32) -> Option<u64> {
        let mut offset = 0u64;
        loop {
            let instruction = self.definition(pointer)?;
            match instruction.class.opcode {
                Op::Variable => return Some(offset),
                Op::CopyObject => {}
                Op::AccessChain | Op::InBoundsAccessChain => {
                    offset = offset.checked_add(self.chain_offset(instruction)?)?;
                }
                _ => return None,
            }
            let Some(Operand::IdRef(base)) = instruction.operands.first() else {
                return None;
            };
            pointer = *base;
        }
    }

    /// The constant byte offset an access chain `instruction` adds to its base pointer, by the
    /// layout decorations of the types it steps through; none for an index that is not a
    /// constant or a type without them.
    fn chain_offset(&self, instruction: &Instruction) -> Option<u64> {
        let [Operand::IdRef(base), indices @ ..] = instruction.operands.as_slice() else {
            return None;
        };
        let base_type = self.definition(*base)?.result_type?;
        let mut ty = match self.operands(base_type)? {
            [Operand::StorageClass(_), Operand::IdRef(pointee)] => *pointee,
            _ => return None,
        };
        let mut offset = 0u64;
        let mut indices = indices.iter();
        if matches!(
            instruction.class.opcode,
            Op::PtrAccessChain | Op::InBoundsPtrAccessChain
        ) {
            let stride = self.decorations.get(&base_type)?.array_stride?;
            offset = self
                .index(indices.next()?)?
                .checked_mul(u64::from(stride))?;
        }
        for index in indices {
            let index = self.index(index)?;
            let (step, next) = match (self.opcode(ty)?, self.operands(ty)?) {
                (Op::TypeStruct, members) => {
                    let member = u32::try_from(index).ok()?;
                    let Operand::IdRef(next) = members.get(member as usize)? else {
                        return None;
                    };
                    (u64::from(self.members.get(&(ty, member))?.offset?), *next)
                }
                (Op::TypeArray | Op::TypeRuntimeArray, [Operand::IdRef(element), ..]) => {
                    let stride = self.decorations.get(&ty)?.array_stride?;
                    (index.checked_mul(u64::from(stride))?, *element)
                }
                (Op::TypeVector, [Operand::IdRef(component), _]) => {
                    let bytes = self.size(*component, None)?;
                    (index.checked_mul(u64::from(bytes))?, *component)
                }
                _ => return None,
            };
            offset = offset.checked_add(step)?;
            ty = next;
        }
        Some(offset)
    }

    /// The constant value of the index operand `index`.
    fn index(&self, index: &Operand) -> Option<u64> {
        match index {
            Operand::IdRef(id) => self.constant64(*id),
            _ => None,
        }
    }

    /// The value of the integer constant `id`, of 64 bits or fewer.
    fn constant64(&self, id: u32) -> Option<u64> {
        let instruction = self.definition(id)?;
        match (instruction.class.opcode, instruction.operands.as_slice()) {
            (Op::Constant, [Operand::LiteralBit32(value)]) => Some(u64::from(*value)),
            (Op::Constant, [Operand::LiteralBit64(value)]) => Some(*value),
            _ => None,
        }
    }
}
