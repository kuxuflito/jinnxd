//! Word and subgroup operations before register SSA and resource legalization.
//! Registers, arguments and CB inputs hold words; FP64 temporaries hold pairs.
//! Comparisons produce predicates represented by zero or all ones.

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Register {
    Gpr(u8),
    Predicate(u8),
    Flag(u8),
    /// Main-only mutable component forwarded from vertex A to vertex B.
    VertexOutput(u8),
    /// Ampere uniform register; every invocation of a warp holds the same value.
    Uniform(u8),
    /// Ampere uniform predicate, held as zero or all ones like `Predicate`.
    UniformPredicate(u8),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Value {
    Undefined,
    Argument(u16),
    Constant(u32),
    Register(Register),
    Local(u32),
    ConstantBuffer { slot: u8, word: u32 },
}

impl Value {
    pub fn gpr(index: u8) -> Self {
        if index == 255 {
            Self::Constant(0)
        } else {
            Self::Register(Register::Gpr(index))
        }
    }

    pub fn predicate(index: u8) -> Self {
        if index == 7 {
            Self::Constant(u32::MAX)
        } else {
            Self::Register(Register::Predicate(index))
        }
    }

    /// Uniform register 63 reads zero and discards writes.
    pub(crate) fn uniform(index: u8) -> Self {
        if index == 63 {
            Self::Constant(0)
        } else {
            Self::Register(Register::Uniform(index))
        }
    }

    /// Uniform predicate 7 reads true and discards writes.
    pub(crate) fn uniform_predicate(index: u8) -> Self {
        if index == 7 {
            Self::Constant(u32::MAX)
        } else {
            Self::Register(Register::UniformPredicate(index))
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum MemorySpace {
    Local(u32),
    Shared,
    /// A task program's output region, which its mesh workgroups read.
    TaskPayload,
    /// A mesh program's output attribute region, one word per element.
    MeshAttributes,
    /// A mesh program's map region, one word per map byte.
    MeshMap,
    /// The primitive count a mesh program writes to its map region.
    MeshPrimitiveCount,
    /// Workgroup memory through which the lanes of each warp exchange
    /// matrix fragments, a part of it per warp.
    FragmentExchange,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryWidth {
    Byte,
    Half,
    Word,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryLoadType {
    U8,
    S8,
    U16,
    S16,
    Word,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StorageAccess {
    Load(MemoryLoadType, Volatility),
    Store(MemoryWidth, Volatility),
    Atomic(AtomicOperation),
    CompareExchange,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AtomicOperation {
    Add,
    MinS32,
    MinU32,
    MaxS32,
    MaxU32,
    And,
    Or,
    Xor,
    Exchange,
}

/// How the host compiler may treat a global, address or storage-buffer
/// access.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Volatility {
    /// An access the host compiler may merge with others, move, repeat or
    /// drop.
    Plain,
    /// An access performed once, where the program places it, and not
    /// combined with other accesses: SPIR-V's `Volatile` memory operand.
    Volatile,
}

/// A stage interface location; its host type comes from the captured stage state.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Attribute {
    User(u8),
    PatchUser(u8),
    BuiltIn(rspirv::spirv::BuiltIn),
    Color(u8),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextureBinding {
    Guest(super::TextureKey),
    Bindless,
    Resolved(super::Binding),
    /// Finite descriptor array; the first source is its unsigned element index.
    Indexed(super::Binding),
    /// Separate pool arrays; the first two sources select image and sampler.
    SeparateIndexed {
        texture: super::Binding,
        sampler: super::Binding,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShuffleMode {
    Index,
    Up,
    Down,
    Xor,
}

/// The integer operation of a reduction over a warp's active invocations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WarpReduction {
    Add,
    BitwiseAnd,
    BitwiseOr,
    BitwiseExclusiveOr,
    MinimumU32,
    MinimumS32,
    MaximumU32,
    MaximumS32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageAtomicOperation {
    Word(AtomicOperation),
    Increment,
    Decrement,
    CompareExchange,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextureKind {
    Sample,
    Gather { component: Option<u8> },
    QueryLod,
    Fetch,
    QuerySize,
    QueryLevels,
    QuerySamples,
    Load,
    Store,
    Atomic(ImageAtomicOperation),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextureLod {
    Implicit,
    Bias,
    Level,
    Grad,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextureOffset {
    None,
    /// Signed spatial offsets following the LOD or gradients.
    Single,
    /// Four signed two-dimensional vectors following the coordinates/reference.
    Four,
    ConstantFour([[i32; 2]; 4]),
    /// Unused spatial lanes are zero. Resolved constants become image operands.
    Constant([i32; 3]),
}

/// Spatial coordinates precede an optional array layer, depth reference and
/// LOD/sample index, gradient vectors or image data, then dynamic offsets.
/// Bindless forms initially prepend a handle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextureInstruction {
    pub kind: TextureKind,
    pub lod: TextureLod,
    pub offset: TextureOffset,
    pub binding: TextureBinding,
    /// Instruction shape, including whether the instruction carries a comparison reference.
    pub shape: Option<super::TextureShape>,
    /// A one-coordinate fetch from a bound texture, which reads a texel buffer or a texture
    /// alike: `shape` is the one of the texture bound when it was translated.
    pub shape_from_texture: bool,
    /// Comparison state for a sample or gather lowered on a color view.
    pub shader_comparison: Option<super::ShaderComparison>,
    pub mask: u8,
    pub format: rspirv::spirv::ImageFormat,
    pub coherent: bool,
    pub normalized: bool,
    /// Render-scale helper index, assigned after every function registers resources.
    pub scale_index: Option<u8>,
}

impl TextureInstruction {
    pub(crate) fn has_comparison_reference(self) -> bool {
        matches!(self.kind, TextureKind::Sample | TextureKind::Gather { .. })
            && self.shape.is_some_and(|shape| shape.shadow)
    }

    pub(crate) fn has_shader_sample_offset(self) -> bool {
        self.kind == TextureKind::Sample
            && self.shader_comparison.is_some()
            && self.offset == TextureOffset::Single
    }

    pub(crate) fn declared_shape(self) -> Option<super::TextureShape> {
        self.shape.map(|mut shape| {
            shape.shadow &= self.shader_comparison.is_none();
            shape
        })
    }
}

/// What a guest operation reads of its warp, by the host subgroup operation it becomes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WarpUse {
    Shuffle,
    Reduction,
    Ballot,
    Vote,
    /// The invocation's lane or its host subgroup.
    Lane,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Opcode {
    /// Guest instruction boundary, emitted when assembly has an instruction context, as every
    /// production translation does. It emits no SPIR-V but keeps its block non-empty through
    /// block cleanup.
    Comment,
    /// Guest palette selector consumed during graphics program preparation.
    StoreShadingRateIndex,
    Texture(TextureInstruction),
    /// Stream-zero geometry output operations retain their instruction guard.
    EmitVertex,
    EndPrimitive,
    /// Per-vertex index precedes the loaded or stored component value.
    LoadVertexAttribute {
        attribute: Attribute,
        component: u8,
        output: bool,
    },
    StoreVertexAttribute {
        attribute: Attribute,
        component: u8,
    },
    /// Dynamic user location/component, preceded by a vertex index when present.
    LoadIndexedAttribute {
        output: bool,
        vertex: bool,
    },
    StoreIndexedAttribute {
        vertex: bool,
    },
    LoadAttribute {
        attribute: Attribute,
        component: u8,
        output: bool,
    },
    StoreAttribute {
        attribute: Attribute,
        component: u8,
    },
    /// Guest global byte address, split into low and high words before legalization.
    /// `words` is 1 for scalar or subword accesses, or 2 or 4 for naturally aligned
    /// word vectors.
    LoadGlobal {
        data_type: MemoryLoadType,
        volatility: Volatility,
        words: u8,
    },
    StoreGlobal {
        width: MemoryWidth,
        volatility: Volatility,
        words: u8,
    },
    AtomicGlobal {
        operation: AtomicOperation,
    },
    /// Address words, comparison value and replacement; returns the previous word.
    CompareExchangeGlobal,
    /// One, two or four words at a guest global address, low and high words, which the
    /// program translates to a host device address at run time
    /// (`crate::device_address`). Global-memory legalization emits the
    /// address opcodes for the Ampere accesses it cannot bind to a storage
    /// buffer, where `HostCapabilities::device_addresses` holds.
    LoadAddress {
        volatility: Volatility,
        words: u8,
    },
    /// Address words and the word or words to store.
    StoreAddress {
        volatility: Volatility,
        words: u8,
    },
    /// Address words and the operand; returns the previous word.
    AtomicAddress {
        operation: AtomicOperation,
    },
    /// Address words, comparison value and replacement; returns the previous word.
    CompareExchangeAddress,
    AtomicStorage {
        binding: u32,
        operation: AtomicOperation,
        scope: rspirv::spirv::Scope,
        semantics: rspirv::spirv::MemorySemantics,
    },
    /// Resolved storage binding and word offset.
    LoadStorage {
        binding: u32,
        volatility: Volatility,
    },
    CompareExchangeMemory {
        space: MemorySpace,
        scope: rspirv::spirv::Scope,
        semantics: rspirv::spirv::MemorySemantics,
    },
    CompareExchangeStorage {
        binding: u32,
        scope: rspirv::spirv::Scope,
        semantics: rspirv::spirv::MemorySemantics,
    },
    /// A storage word store with a word offset after global-memory legalization.
    StoreStorage {
        binding: u32,
        volatility: Volatility,
    },
    /// Update a memory word and return its previous value.
    AtomicMemory {
        space: MemorySpace,
        operation: AtomicOperation,
        scope: rspirv::spirv::Scope,
        semantics: rspirv::spirv::MemorySemantics,
    },
    /// Read a word from the current stage's memory allocation at a word offset.
    LoadMemory {
        space: MemorySpace,
    },
    /// Store a word at a word offset, or a shared byte/halfword at a byte offset.
    /// Shared subword stores require the backend's atomic compare-exchange lowering.
    StoreMemory {
        space: MemorySpace,
        width: MemoryWidth,
    },
    /// A mesh program's word for the attribute line `attribute`, per vertex
    /// or per primitive, stored straight to the output the line names.
    /// Sources: the vertex or primitive index, then the word.
    StoreMeshOutput {
        attribute: u16,
        per_primitive: bool,
    },
    /// Read a word at a dynamic word offset from a logical guest constant-buffer slot.
    LoadConstantBuffer {
        slot: u8,
    },
    /// Dynamic word offset in the caller-owned support uniform.
    LoadSupport,
    /// Dynamic word offset in the caller-owned vertex information uniform.
    LoadProgramInfo,
    /// A value the draw pushes beside the block addresses, in the block form.
    LoadPushed(crate::blocks::PushedValue),
    /// Destination-free synchronization; control barriers also require backend divergence policy.
    Synchronize {
        execution_scope: Option<rspirv::spirv::Scope>,
        memory_scope: rspirv::spirv::Scope,
        semantics: rspirv::spirv::MemorySemantics,
    },
    /// Read a built-in input as a 32-bit word; Boolean inputs use 0 or u32::MAX.
    LoadInput {
        builtin: rspirv::spirv::BuiltIn,
        component: u8,
    },
    /// Shuffle an opaque word from a physical subgroup invocation.
    Shuffle,
    /// Three sources (word, index, mask), two results (word, valid predicate).
    WarpShuffle {
        mode: ShuffleMode,
        subgroup_size: u32,
    },
    ShuffleXor {
        subgroup_size: u32,
    },
    /// Combine a word over the active invocations of the invocation's 32-lane
    /// group, a cluster of the host subgroup.
    WarpReduce(WarpReduction),
    SwizzleAdd,
    /// The two row words of an `HMMA` half-precision fragment D = A x B + C
    /// of K = `depth`, from the lane's `depth / 4` A words, `depth / 8` B
    /// words and two C words. Every lane of the warp executes it; stage
    /// preparation replaces it with a call to the shared helper.
    MatrixMultiplyAdd {
        depth: u8,
    },
    InterlockBegin,
    InterlockEnd,
    DerivativeX,
    DerivativeY,
    DerivativeXCoarse,
    DerivativeYCoarse,
    /// Extract a word of the active-invocation subgroup ballot.
    Ballot {
        component: u8,
    },
    /// Subgroup vote results use zero or all ones.
    VoteAll,
    VoteAny,
    VoteAllEqual,
    Call(u32),
    Copy,
    Add,
    Negate,
    AbsoluteS32,
    ClampS32,
    ClampU32,
    BitwiseAnd,
    BitwiseOr,
    BitwiseExclusiveOr,
    BitwiseNot,
    CompareEqual,
    CompareNotEqual,
    CompareLess,
    CompareLessU32,
    CompareGreaterOrEqualU32,
    MinimumU32,
    MinimumS32,
    MaximumU32,
    MaximumS32,
    CompareLessOrEqual,
    CompareLessOrEqualU32,
    CompareGreater,
    CompareGreaterU32,
    CompareGreaterOrEqual,
    // FP32 comparisons are ordered; NaN makes each primitive false.
    CompareEqualF32,
    CompareLessF32,
    CompareNotEqualF32,
    CompareLessOrEqualF32,
    CompareGreaterF32,
    CompareGreaterOrEqualF32,
    IsNanF32,
    CosineF32,
    SineF32,
    ExponentB2F32,
    LogarithmB2F32,
    DivideF32,
    ModuloF32,
    ReciprocalSquareRootF32,
    SquareRootF32,
    DivideF64,
    ReciprocalSquareRootF64,
    AddF32,
    MultiplyF32,
    FusedMultiplyAddF32,
    /// The third source, a single-precision value, plus the products of the
    /// half-precision values in the low halves and in the high halves of the
    /// first two: the host's mixed-precision dot product, whose order and
    /// precision of intermediate steps the host defines. Emitted only where
    /// `HostCapabilities::mixed_dot_product` is set.
    DotF16PairAddF32,
    AbsoluteF32,
    NegateF32,
    MinimumF32,
    MaximumF32,
    ClampF32,
    PackF16,
    UnpackF16Low,
    UnpackF16High,
    ConvertF64ToF32,
    ConvertF32ToS32,
    ConvertF32ToU32,
    ConvertF64ToS32,
    ConvertF64ToU32,
    ConvertS32ToF32,
    ConvertU32ToF32,
    ConvertS32ToF64,
    ConvertU32ToF64,
    RoundF32,
    /// The single-precision value rounded to the nearest half-precision
    /// value, ties to even, as a single-precision value: half subnormals are
    /// kept and magnitudes past the largest half become infinity. Emitted
    /// only where `HostCapabilities::exact_half_conversion` holds.
    RoundF32ToHalf,
    FloorF32,
    CeilF32,
    TruncateF32,
    RoundF64,
    FloorF64,
    CeilF64,
    TruncateF64,
    ClampF64,
    PackF64,
    UnpackF64Low,
    UnpackF64High,
    ConvertF32ToF64,
    AddF64,
    MultiplyF64,
    FusedMultiplyAddF64,
    AbsoluteF64,
    NegateF64,
    CompareEqualF64,
    CompareLessF64,
    CompareNotEqualF64,
    CompareLessOrEqualF64,
    CompareGreaterF64,
    CompareGreaterOrEqualF64,
    IsNanF64,
    MinimumF64,
    MaximumF64,
    ConditionalSelect,
    ShiftLeft,
    ShiftRightS32,
    ShiftRightU32,
    Multiply,
    MultiplyHighS32,
    MultiplyHighU32,
    Subtract,
    BitfieldExtractS32,
    BitfieldExtractU32,
    BitfieldInsert,
    BitfieldReverse,
    FindLSB,
    FindMSBS32,
    FindMSBU32,
    BitCount,
}

impl Opcode {
    /// What the operation reads of its warp. Guest prefix scans are built from these operations.
    /// The votes and ballots that address translation adds are not among them: they do not
    /// change the result of an access.
    pub(crate) fn warp_use(&self) -> Option<WarpUse> {
        use rspirv::spirv::BuiltIn;
        Some(match self {
            Self::Shuffle | Self::ShuffleXor { .. } | Self::WarpShuffle { .. } => WarpUse::Shuffle,
            Self::WarpReduce(_) => WarpUse::Reduction,
            Self::Ballot { .. } => WarpUse::Ballot,
            Self::VoteAll | Self::VoteAny | Self::VoteAllEqual => WarpUse::Vote,
            Self::SwizzleAdd => WarpUse::Lane,
            Self::LoadInput { builtin, .. } => match builtin {
                BuiltIn::SubgroupLocalInvocationId
                | BuiltIn::SubgroupId
                | BuiltIn::SubgroupSize => WarpUse::Lane,
                BuiltIn::SubgroupEqMask
                | BuiltIn::SubgroupLtMask
                | BuiltIn::SubgroupLeMask
                | BuiltIn::SubgroupGtMask
                | BuiltIn::SubgroupGeMask => WarpUse::Ballot,
                _ => return None,
            },
            _ => return None,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Operation {
    pub opcode: Opcode,
    pub destinations: Box<[Value]>,
    pub sources: Box<[Value]>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Guard {
    Always,
    Never,
    Predicate { index: u8, inverted: bool },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct InstructionBody {
    pub address: u64,
    pub guard: Guard,
    /// Local identities are scoped to this body until program assembly.
    pub operations: Vec<Operation>,
    pub warnings: Vec<String>,
}

pub(super) struct Builder {
    pub operations: Vec<Operation>,
    pub warnings: Vec<String>,
    next_local: u32,
}

impl Builder {
    pub fn new() -> Self {
        Self {
            operations: Vec::new(),
            warnings: Vec::new(),
            next_local: 0,
        }
    }

    pub fn with_next_local(next_local: u32) -> Self {
        Self {
            operations: Vec::new(),
            warnings: Vec::new(),
            next_local,
        }
    }

    pub fn emit(&mut self, opcode: Opcode, sources: impl Into<Box<[Value]>>) -> Value {
        let destination = Value::Local(self.next_local);
        self.next_local += 1;
        self.operations.push(Operation {
            opcode,
            destinations: Box::new([destination]),
            sources: sources.into(),
        });
        destination
    }

    pub fn emit_many(
        &mut self,
        opcode: Opcode,
        count: usize,
        sources: impl Into<Box<[Value]>>,
    ) -> Vec<Value> {
        let destinations: Vec<_> = (0..count)
            .map(|_| {
                let destination = Value::Local(self.next_local);
                self.next_local += 1;
                destination
            })
            .collect();
        self.operations.push(Operation {
            opcode,
            destinations: destinations.clone().into(),
            sources: sources.into(),
        });
        destinations
    }

    /// A new local that no operation defines yet.
    pub(crate) fn local(&mut self) -> Value {
        let local = Value::Local(self.next_local);
        self.next_local += 1;
        local
    }

    pub fn effect(&mut self, opcode: Opcode, sources: impl Into<Box<[Value]>>) {
        self.operations.push(Operation {
            opcode,
            destinations: Box::new([]),
            sources: sources.into(),
        });
    }

    pub fn copy(&mut self, destination: Value, source: Value) {
        if matches!(destination, Value::Constant(_)) {
            return;
        }
        self.operations.push(Operation {
            opcode: Opcode::Copy,
            destinations: Box::new([destination]),
            sources: Box::new([source]),
        });
    }

    pub fn unary(&mut self, opcode: Opcode, source: Value) -> Value {
        self.emit(opcode, [source])
    }

    pub fn binary(&mut self, opcode: Opcode, a: Value, b: Value) -> Value {
        self.emit(opcode, [a, b])
    }
}
