//! Warp-wide matrix instructions: `HMMA` multiply-adds of half-precision
//! fragments, `LDSM` loads of 8x8 matrices from shared memory and `MOVM`
//! transposes.
//!
//! Each instruction distributes a matrix over the 32 lanes of the guest warp
//! in the fragment layout PTX gives `mma.m16n8k8`, `mma.m16n8k16`,
//! `ldmatrix` and `movmatrix`: lane `t` of an 8x8 matrix of 16-bit elements
//! holds row `t / 4`, columns `2 (t % 4)` and `2 (t % 4) + 1`, the first in
//! the low half of its register. Translation computes every lane's own
//! elements. Loads and transposes fetch the elements other lanes hold with
//! subgroup shuffles, whose lane indices address the invocation's own
//! 32-lane group of a wider host subgroup, as for `SHFL`; multiply-adds
//! exchange them through workgroup memory and perform exactly the products
//! of the matrix product.
use super::alu::File;
use super::fields::Fields;
use super::floating::F32_SIGN;
use super::integer::Destination;
use super::memory::{Width, load_memory};
use super::subgroup::{WARP_SIZE, group_base};
use crate::cfg::{Block, ControlFlowGraph, Terminator};
use crate::context::FunctionRegisters;
use crate::functions::IrFunction;
use crate::ir::{Builder, MemorySpace, MemoryWidth, Opcode, Register, Value};
use crate::ssa::SsaGraph;
use crate::{ComputeState, HostCapabilities};
use rspirv::spirv::{BuiltIn, MemorySemantics, Scope};

#[derive(Clone, Copy)]
pub(super) enum Instruction {
    /// `HMMA.1688.F16` and `HMMA.16816.F16`: D = A x B + C with A 16 x
    /// `depth`, B `depth` x 8 and C and D 16 x 8, all of half precision.
    MultiplyAdd {
        destination: Destination,
        a: Destination,
        b: Destination,
        c: Destination,
        depth: u8,
    },
    /// `LDSM.16`, with or without `.MT88`: `count` 8x8 matrices whose rows the lanes
    /// address, matrix `m` from lanes `8m` to `8m + 7`, into consecutive
    /// registers; `.MT88` loads each transposed.
    Load {
        destination: Destination,
        base: Value,
        uniform: Value,
        offset: i32,
        count: u8,
        layout: Layout,
    },
    /// `MOVM.16.MT88`: the transpose of an 8x8 matrix.
    Transpose {
        destination: Destination,
        source: Value,
    },
}

pub(super) fn decode(opcode: u32, fields: &mut Fields) -> Option<Instruction> {
    let destination = Destination::decode(fields, File::Ordinary)?;
    Some(match opcode {
        0x23c => {
            // Bit 75 selects K = 16; bit 76, the single-precision
            // accumulator, and the other variants stay unread and are
            // rejected.
            let depth = if fields.bit(75) { 16 } else { 8 };
            let a = Destination::ordinary(fields.gpr(24));
            let b = Destination::ordinary(fields.gpr(32));
            let c = Destination::ordinary(fields.gpr(64));
            let aligned = destination.is_aligned(2)
                && a.is_aligned(depth / 4)
                && b.is_aligned(depth / 8)
                && c.is_aligned(2);
            aligned.then_some(Instruction::MultiplyAdd {
                destination,
                a,
                b,
                c,
                depth,
            })?
        }
        0x83b => {
            // Counts of one, two and four matrices; the fourth value is
            // unsupported.
            let count = match fields.get(72..74) {
                3 => return None,
                exponent => 1 << exponent,
            };
            let uniform = if fields.bit(91) {
                fields.uniform_value(32)?
            } else {
                fields.expect(32..40, 0)?;
                Value::Constant(0)
            };
            let instruction = Instruction::Load {
                destination,
                base: fields.gpr_value(24),
                uniform,
                offset: fields.signed(40..64),
                count,
                layout: if fields.bit(78) {
                    Layout::Transposed
                } else {
                    Layout::Rows
                },
            };
            destination.is_aligned(count).then_some(instruction)?
        }
        0x23a => Instruction::Transpose {
            destination,
            source: fields.gpr_value(24),
        },
        _ => return None,
    })
}

/// How `LDSM` places the elements of a stored matrix in its fragment.
#[derive(Clone, Copy)]
pub(super) enum Layout {
    /// Without `.MT88`: the stored rows are the fragment's rows.
    Rows,
    /// `.MT88`: the stored rows are the fragment's columns.
    Transposed,
}

/// The invocation's lane in its warp and the first lane of its warp in the
/// host subgroup.
struct Warp {
    base: Value,
    lane: Value,
}

impl Warp {
    fn read(builder: &mut Builder) -> Self {
        let lane = builder.emit(
            Opcode::LoadInput {
                builtin: BuiltIn::SubgroupLocalInvocationId,
                component: 0,
            },
            [],
        );
        Self {
            base: group_base(builder),
            lane: builder.binary(Opcode::BitwiseAnd, lane, Value::Constant(WARP_SIZE - 1)),
        }
    }

    /// `value` as held by the lane `lane` names within this warp.
    fn shuffle(&self, builder: &mut Builder, value: Value, lane: Value) -> Value {
        let index = builder.binary(Opcode::Add, self.base, lane);
        builder.binary(Opcode::Shuffle, value, index)
    }

    /// The lane's row of an 8x8 fragment, `lane / 4`.
    fn row(&self, builder: &mut Builder) -> Value {
        builder.binary(Opcode::ShiftRightU32, self.lane, Value::Constant(2))
    }

    /// The lane's column pair of an 8x8 fragment, `lane % 4`.
    fn pair(&self, builder: &mut Builder) -> Value {
        builder.binary(Opcode::BitwiseAnd, self.lane, Value::Constant(3))
    }
}

impl Instruction {
    /// The stage features the instruction needs.
    pub(super) fn usage(&self) -> u32 {
        let movement = match self {
            Self::Load { .. } => crate::Usage::SHUFFLE | crate::Usage::SHARED_MEMORY,
            Self::Transpose { .. } => crate::Usage::SHUFFLE,
            Self::MultiplyAdd { .. } => crate::Usage::SHUFFLE | crate::Usage::MATRIX_MULTIPLY_ADD,
        };
        crate::Usage::SUBGROUP | movement
    }

    pub(super) fn lower(self, builder: &mut Builder) {
        match self {
            Self::MultiplyAdd {
                destination,
                a,
                b,
                c,
                depth,
            } => lower_multiply_add(builder, destination, [a, b, c], depth),
            Self::Load {
                destination,
                base,
                uniform,
                offset,
                count,
                layout,
            } => {
                let warp = Warp::read(builder);
                let address = builder.binary(Opcode::Add, base, uniform);
                let values: Vec<_> = (0..count)
                    .map(|matrix| {
                        let first_row = u32::from(matrix) * 8;
                        match layout {
                            Layout::Rows => load_rows(builder, &warp, address, offset, first_row),
                            Layout::Transposed => {
                                load_transposed(builder, &warp, address, offset, first_row)
                            }
                        }
                    })
                    .collect();
                destination.write(builder, &values);
            }
            Self::Transpose {
                destination,
                source,
            } => {
                // Lane t receives T[r][2q] and T[r][2q + 1] with r = t / 4
                // and q = t % 4; T[r][j] = M[j][r], which lane 4j + r / 2
                // holds in half r % 2.
                let warp = Warp::read(builder);
                let pair = warp.pair(builder);
                let first = builder.binary(Opcode::ShiftLeft, pair, Value::Constant(3));
                let half = builder.binary(Opcode::ShiftRightU32, warp.lane, Value::Constant(3));
                let first = builder.binary(Opcode::Add, first, half);
                let second = builder.binary(Opcode::Add, first, Value::Constant(4));
                let row = warp.row(builder);
                let parity = builder.binary(Opcode::BitwiseAnd, row, Value::Constant(1));
                let shift = builder.binary(Opcode::ShiftLeft, parity, Value::Constant(4));
                let halves = [first, second].map(|lane| {
                    let word = warp.shuffle(builder, source, lane);
                    builder.emit(
                        Opcode::BitfieldExtractU32,
                        [word, shift, Value::Constant(16)],
                    )
                });
                let value = pack_halves(builder, halves);
                destination.write(builder, &[value]);
            }
        }
    }
}

/// Lane t receives the word at byte 4 (t % 4) of row t / 4.
fn load_rows(
    builder: &mut Builder,
    warp: &Warp,
    address: Value,
    offset: i32,
    first_row: u32,
) -> Value {
    let row = warp.row(builder);
    let lane = builder.binary(Opcode::Add, row, Value::Constant(first_row));
    let row_address = warp.shuffle(builder, address, lane);
    let pair = warp.pair(builder);
    let column = builder.binary(Opcode::ShiftLeft, pair, Value::Constant(2));
    let element = builder.binary(Opcode::Add, row_address, column);
    let element = builder.binary(Opcode::Add, element, Value::Constant(offset as u32));
    load_memory(builder, MemorySpace::Shared, element, Width::Words(1))[0]
}

/// Lane t receives the halfwords at column t / 4 of rows 2 (t % 4) and
/// 2 (t % 4) + 1, the transposed fragment.
fn load_transposed(
    builder: &mut Builder,
    warp: &Warp,
    address: Value,
    offset: i32,
    first_row: u32,
) -> Value {
    let pair = warp.pair(builder);
    let row = builder.binary(Opcode::ShiftLeft, pair, Value::Constant(1));
    let column = warp.row(builder);
    let column = builder.binary(Opcode::ShiftLeft, column, Value::Constant(1));
    let halves = [0, 1].map(|next| {
        let lane = builder.binary(Opcode::Add, row, Value::Constant(first_row + next));
        let row_address = warp.shuffle(builder, address, lane);
        let element = builder.binary(Opcode::Add, row_address, column);
        let element = builder.binary(Opcode::Add, element, Value::Constant(offset as u32));
        load_memory(builder, MemorySpace::Shared, element, Width::U16)[0]
    });
    pack_halves(builder, halves)
}

/// Two 16-bit values in one register, the first in the low half.
fn pack_halves(builder: &mut Builder, [low, high]: [Value; 2]) -> Value {
    builder.emit(
        Opcode::BitfieldInsert,
        [low, high, Value::Constant(16), Value::Constant(16)],
    )
}

/// Words of [`MemorySpace::FragmentExchange`] each warp of a workgroup uses:
/// one word per lane for each of the four A and two B registers of a
/// K = 16 multiply-add.
const WARP_EXCHANGE_WORDS: u32 = 6 * WARP_SIZE;

/// The words of the fragment exchange of a workgroup of `local_size` on a
/// host with subgroups of `subgroup_size` invocations: a part for each warp
/// of each subgroup the invocations fill, which also covers subgroups that
/// run narrower than `subgroup_size`. `None` when the count overflows.
pub(crate) fn fragment_exchange_words(local_size: [u32; 3], subgroup_size: u32) -> Option<u32> {
    let invocations = local_size
        .into_iter()
        .try_fold(1u32, |product, size| product.checked_mul(size))?;
    invocations
        .div_ceil(subgroup_size)
        .checked_mul(subgroup_size / WARP_SIZE)?
        .checked_mul(WARP_EXCHANGE_WORDS)
}

/// The host subgroups a compute program runs with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SubgroupWidth {
    /// Subgroups of the width the host reports, which may hold several warps.
    Reported,
    /// Full subgroups of the warp's 32 invocations, which the stage's
    /// creation requires. Every subgroup barrier of the fragment exchange is
    /// then reached by the whole subgroup.
    Warp,
}

impl SubgroupWidth {
    /// The subgroups of a compute program with `usage`: the warp's where it
    /// multiplies matrices, the host can require them and its workgroup's
    /// first dimension is a multiple of the warp, as full subgroups need.
    pub(crate) fn of(usage: &crate::Usage, state: &ComputeState, host: &HostCapabilities) -> Self {
        if usage.features & crate::Usage::MATRIX_MULTIPLY_ADD != 0
            && host.compute_warp_subgroups
            && state.local_size[0].is_multiple_of(WARP_SIZE)
        {
            Self::Warp
        } else {
            Self::Reported
        }
    }

    /// `host` with the subgroup size of this width.
    pub(crate) fn host(self, host: &HostCapabilities) -> HostCapabilities {
        match self {
            Self::Reported => *host,
            Self::Warp => HostCapabilities {
                subgroup_size: WARP_SIZE,
                ..*host
            },
        }
    }
}

/// How a multiply-add reads the A and B elements other lanes of its warp
/// hold.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum FragmentMovement {
    /// Through the warp's part of the fragment exchange, after a subgroup
    /// barrier.
    Exchange,
    /// With subgroup shuffles.
    Shuffle,
}

impl FragmentMovement {
    /// The movement of a compute workgroup's multiply-adds: the fragment
    /// exchange when it fits in the host's workgroup memory beside the
    /// guest's shared memory, else shuffles. Graphics stages always use
    /// shuffles.
    pub(crate) fn of(state: &ComputeState, host: &HostCapabilities) -> Self {
        let fits = fragment_exchange_words(state.local_size, host.subgroup_size)
            .and_then(|words| words.checked_mul(4))
            .and_then(|bytes| bytes.checked_add(state.shared_memory_bytes.next_multiple_of(4)))
            .is_some_and(|bytes| bytes <= host.max_compute_shared_memory);
        if fits { Self::Exchange } else { Self::Shuffle }
    }
}

/// Lane t = 4g + q holds A rows g and g + 8 at columns 2q, 2q + 1 (plus 8
/// in the second half of K = 16) in registers a, a + 1 (a + 2, a + 3), B
/// column g at rows 2q, 2q + 1 (plus 8) in b (b + 1), and C and D rows g
/// and g + 8 at columns 2q, 2q + 1 in c, c + 1. The whole multiply-add is
/// one [`Opcode::MatrixMultiplyAdd`], which [`multiply_add`] computes.
fn lower_multiply_add(
    builder: &mut Builder,
    destination: Destination,
    [a, b, c]: [Destination; 3],
    depth: u8,
) {
    let sources: Vec<_> = (0..depth / 4)
        .map(|offset| a.value(offset))
        .chain((0..depth / 8).map(|offset| b.value(offset)))
        .chain([c.value(0), c.value(1)])
        .collect();
    let rows = builder.emit_many(Opcode::MatrixMultiplyAdd { depth }, 2, sources);
    destination.write(builder, &rows);
}

/// Where a lane finds the A and B words its warp holds: lane l's word of
/// register r is at element l of register r's fragment.
enum Fragments {
    /// Register r's fragment is at `region + 32 r` of the fragment exchange.
    Exchange { region: Value },
    /// Register r's fragment is held by the lanes of the warp.
    Shuffle(Warp),
}

impl Fragments {
    /// Stores the lane's words of `registers` where the warp's lanes read
    /// them.
    fn publish(
        builder: &mut Builder,
        movement: FragmentMovement,
        warp: Warp,
        registers: u8,
    ) -> Self {
        if movement == FragmentMovement::Shuffle {
            return Self::Shuffle(warp);
        }
        // The warp's part: subgroup s holds warps s (size / 32) onwards. The
        // size is the subgroup's own, which can be narrower than the
        // reported one that sizes the exchange.
        let [subgroup, size] = [BuiltIn::SubgroupId, BuiltIn::SubgroupSize].map(|builtin| {
            builder.emit(
                Opcode::LoadInput {
                    builtin,
                    component: 0,
                },
                [],
            )
        });
        let warps = builder.binary(
            Opcode::ShiftRightU32,
            size,
            Value::Constant(WARP_SIZE.trailing_zeros()),
        );
        let first = builder.binary(Opcode::Multiply, subgroup, warps);
        let in_subgroup = builder.binary(
            Opcode::ShiftRightU32,
            warp.base,
            Value::Constant(WARP_SIZE.trailing_zeros()),
        );
        let index = builder.binary(Opcode::Add, first, in_subgroup);
        let region = builder.binary(
            Opcode::Multiply,
            index,
            Value::Constant(WARP_EXCHANGE_WORDS),
        );
        let own = builder.binary(Opcode::Add, region, warp.lane);
        synchronize_warp(builder);
        for register in 0..registers {
            let word = builder.binary(
                Opcode::Add,
                own,
                Value::Constant(u32::from(register) * WARP_SIZE),
            );
            builder.effect(
                Opcode::StoreMemory {
                    space: MemorySpace::FragmentExchange,
                    width: MemoryWidth::Word,
                },
                [word, Value::Argument(register.into())],
            );
        }
        synchronize_warp(builder);
        Self::Exchange { region }
    }

    /// The position of element `index` of a fragment, for [`Self::words`].
    fn element(&self, builder: &mut Builder, index: Value) -> Value {
        let base = match self {
            Self::Exchange { region } => *region,
            Self::Shuffle(warp) => warp.base,
        };
        builder.binary(Opcode::Add, base, index)
    }

    /// Elements `element` to `element + 3` of register `register`'s
    /// fragment.
    fn words(&self, builder: &mut Builder, register: u8, element: Value) -> [Value; 4] {
        std::array::from_fn(|word| {
            let word = word as u32;
            match self {
                Self::Exchange { .. } => {
                    let offset = u32::from(register) * WARP_SIZE + word;
                    let address = builder.binary(Opcode::Add, element, Value::Constant(offset));
                    builder.unary(
                        Opcode::LoadMemory {
                            space: MemorySpace::FragmentExchange,
                        },
                        address,
                    )
                }
                Self::Shuffle(_) => {
                    let lane = builder.binary(Opcode::Add, element, Value::Constant(word));
                    builder.binary(Opcode::Shuffle, Value::Argument(register.into()), lane)
                }
            }
        })
    }
}

/// The helper function an [`Opcode::MatrixMultiplyAdd`] calls, with its
/// sources as arguments and the two D words as outputs.
///
/// With [`FragmentMovement::Exchange`] each lane stores its A and B words in
/// its warp's part of the fragment exchange, register r at word 32 r + t, so
/// that the words of A row g are words 4g to 4g + 3 of its registers and
/// those of B column n words 4n to 4n + 3 of its registers, and after a
/// subgroup barrier loads the rows and columns its D elements need. Loads
/// from workgroup memory, unlike subgroup shuffles, are not merged between
/// multiply-adds that read the same registers, which would keep every
/// fetched fragment alive between them. The barrier before the stores keeps
/// them after the loads of the previous multiply-add. With
/// [`FragmentMovement::Shuffle`] the lane fetches the same words from the
/// lanes that hold them.
///
/// The lane adds the products A[row][k] B[k][column] to its single-precision
/// sums as `accumulation` says; the sums start from C and are rounded to
/// half precision, to nearest even, after every eight columns, as `rounding`
/// does it. A zero result is +0 where the program preserves the sign of
/// zero (`HostCapabilities::float32_signed_zero_inf_nan_preserve`).
pub(crate) fn multiply_add(
    depth: u8,
    movement: FragmentMovement,
    accumulation: Accumulation,
    rounding: HalfRounding,
) -> IrFunction {
    let mut builder = Builder::new();
    let a_registers = depth / 4;
    let registers = a_registers + depth / 8;
    let warp = Warp::read(&mut builder);
    let group = warp.row(&mut builder);
    let row_element = builder.binary(Opcode::ShiftLeft, group, Value::Constant(2));
    let pair = warp.pair(&mut builder);
    let column_element = builder.binary(Opcode::ShiftLeft, pair, Value::Constant(3));
    let fragments = Fragments::publish(&mut builder, movement, warp, registers);
    let rows = fragments.element(&mut builder, row_element);
    let columns = fragments.element(&mut builder, column_element);
    let c = [registers, registers + 1]
        .map(|argument| unpack(&mut builder, Value::Argument(argument.into())));
    // sums[r][n]: D row g + 8r, column 2q + n.
    let mut sums = c;
    for half in 0..depth / 8 {
        // Registers 2h and 2h + 1 hold rows g and g + 8 of A's columns 8h to
        // 8h + 7, and register a_registers + h those rows of B; the sums
        // are rounded after each such group of eight columns.
        let a = [0, 1].map(|row| fragments.words(&mut builder, 2 * half + row, rows));
        let b = [0, 4].map(|column| {
            let element = builder.binary(Opcode::Add, columns, Value::Constant(column));
            fragments.words(&mut builder, a_registers + half, element)
        });
        // Word w of an A row or a B column holds its columns or rows 2w
        // and 2w + 1.
        for word in 0..4 {
            let a = a.map(|row| row[word]);
            let b = b.map(|column| column[word]);
            accumulation.add(&mut builder, a, b, &mut sums);
        }
        sums = sums.map(|row| row.map(|sum| rounding.round(&mut builder, sum)));
    }
    // Adding +0 turns a zero result into +0, as the console returns every
    // zero, and leaves the others unchanged. Only the 32-bit
    // `SignedZeroInfNanPreserve` mode keeps the host compiler from folding
    // the addition away.
    for (output, row) in (registers + 2..).zip(sums) {
        let [low, high] = row.map(|sum| builder.binary(Opcode::AddF32, sum, Value::Constant(0)));
        let word = builder.binary(Opcode::PackF16, low, high);
        builder.copy(Value::Argument(output.into()), word);
    }
    IrFunction {
        graph: SsaGraph {
            phis: vec![Vec::new()],
            graph: ControlFlowGraph {
                blocks: vec![Block {
                    operations: builder.operations,
                    terminator: Terminator::Return,
                }],
            },
        },
        registers: FunctionRegisters {
            inputs: (0..registers + 2).map(Register::Gpr).collect(),
            outputs: (0..2)
                .map(|row| Register::Gpr(registers + 2 + row))
                .collect(),
        },
        returns_value: false,
    }
}

/// How a multiply-add adds its products to the single-precision sums.
#[derive(Clone, Copy)]
pub(crate) enum Accumulation {
    /// One fused multiply-add per column: the exact single-precision
    /// product added with one rounding.
    Sequential,
    /// One [`Opcode::DotF16PairAddF32`] per pair of columns, the host's
    /// mixed-precision dot product, for
    /// [`HostCapabilities::mixed_dot_product`].
    Pairs,
}

impl Accumulation {
    pub(crate) fn of(host: &HostCapabilities) -> Self {
        if host.mixed_dot_product {
            Self::Pairs
        } else {
            Self::Sequential
        }
    }

    /// Adds to `sums[r][n]` the products of the two columns in the words
    /// `a[r]` and `b[n]`, each holding a pair of halves.
    fn add(self, builder: &mut Builder, a: [Value; 2], b: [Value; 2], sums: &mut [[Value; 2]; 2]) {
        match self {
            Self::Sequential => {
                let a = a.map(|word| unpack(builder, word));
                let b = b.map(|word| unpack(builder, word));
                for k in 0..2 {
                    for (row, sums) in sums.iter_mut().enumerate() {
                        for (column, sum) in sums.iter_mut().enumerate() {
                            *sum = builder
                                .emit(Opcode::FusedMultiplyAddF32, [a[row][k], b[column][k], *sum]);
                        }
                    }
                }
            }
            Self::Pairs => {
                for (row, sums) in sums.iter_mut().enumerate() {
                    for (column, sum) in sums.iter_mut().enumerate() {
                        *sum = builder.emit(Opcode::DotF16PairAddF32, [a[row], b[column], *sum]);
                    }
                }
            }
        }
    }
}

/// Orders the fragment exchange accesses of the warp's lanes with a
/// subgroup barrier. Every lane of the warp executes it, as the guest
/// requires of a multiply-add. With [`SubgroupWidth::Warp`] the subgroup is
/// the warp; on a host subgroup wider than the warp the other warps of the
/// subgroup need not, which relies on the host assumption `Program::discover`
/// states.
fn synchronize_warp(builder: &mut Builder) {
    builder.effect(
        Opcode::Synchronize {
            execution_scope: Some(Scope::Subgroup),
            memory_scope: Scope::Subgroup,
            semantics: MemorySemantics::ACQUIRE_RELEASE | MemorySemantics::WORKGROUP_MEMORY,
        },
        [],
    );
}

fn unpack(builder: &mut Builder, word: Value) -> [Value; 2] {
    [Opcode::UnpackF16Low, Opcode::UnpackF16High].map(|opcode| builder.unary(opcode, word))
}

const F32_MANTISSA_BITS: u32 = 23;
const F32_EXPONENT_BIAS: u32 = 127;
const F32_EXPONENT: u32 = 0xff << F32_MANTISSA_BITS;
const HALF_MANTISSA_BITS: u32 = 10;

/// Single-precision bits of 2^`exponent`.
const fn power_of_two(exponent: i32) -> u32 {
    F32_EXPONENT_BIAS.wrapping_add_signed(exponent) << F32_MANTISSA_BITS
}

/// The smallest normal half, 2^-14; below it the half step stays 2^-24.
const HALF_MIN_NORMAL: u32 = power_of_two(-14);
/// 2^16, past the largest finite half; every larger magnitude rounds to
/// infinity, so the step of 2^16 serves them all.
const HALF_OVERFLOW: u32 = power_of_two(16);
/// Added to the bits of a power of two 2^e, the bits of 1.5 2^(e + 13),
/// whose last place is 2^(e - 10), the half step at 2^e.
const ROUNDING_OFFSET: u32 =
    ((F32_MANTISSA_BITS - HALF_MANTISSA_BITS) << F32_MANTISSA_BITS) | 1 << (F32_MANTISSA_BITS - 1);
/// Scaling by 2^112 overflows exactly the magnitudes of 2^16 and more.
const OVERFLOW_SCALE: i32 = 128 - 16;

/// How a multiply-add rounds its single-precision sums to half precision,
/// to nearest even. Both give the same result for every input but NaN,
/// given that a single-precision subnormal the host flushes to zero keeps
/// its sign, as RDNA's does; Vulkan does not promise it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HalfRounding {
    /// A conversion to half precision and back, one instruction each on
    /// RADV, where the host converts exactly
    /// (`HostCapabilities::exact_half_conversion`).
    Conversion,
    /// Single-precision additions, [`round_by_addition`].
    Addition,
}

impl HalfRounding {
    pub(crate) fn of(host: &HostCapabilities) -> Self {
        if host.exact_half_conversion {
            Self::Conversion
        } else {
            Self::Addition
        }
    }

    /// `value` rounded to the nearest half-precision value, ties to even,
    /// as single-precision bits.
    fn round(self, builder: &mut Builder, value: Value) -> Value {
        match self {
            Self::Conversion => builder.unary(Opcode::RoundF32ToHalf, value),
            Self::Addition => round_by_addition(builder, value),
        }
    }
}

/// Rounds the single-precision value in `value` to the nearest half-precision
/// value, ties to even, and returns that value's single-precision bits.
///
/// Let 2^e be the power of two at or below |x|, limited to [2^-14, 2^16].
/// For |x| < 2^17 every sum x + C with C = 1.5 2^(e + 13) lies in
/// [2^(e + 13), 2^(e + 14)), where single precision steps by 2^(e - 10), the
/// half step at x, and C is an even number of those steps, so the addition,
/// which rounds to nearest even, rounds x as half precision does;
/// subtracting C again is exact. Below 2^-14 the step is 2^-24, the half
/// subnormals' step. From 2^16 up C is fixed, so as rounding is monotonic
/// every larger magnitude also gives a result of 2^16 or more. A result of
/// 2^16 or more is past the largest finite half and becomes infinity:
/// scaling by 2^112 overflows exactly those, and scaling back by 2^-112 is
/// exact for the rest. Infinities and NaNs pass through. A result of zero
/// takes the sign of x back; for the others the sign bit is already set.
fn round_by_addition(builder: &mut Builder, value: Value) -> Value {
    let exponent = builder.binary(Opcode::BitwiseAnd, value, Value::Constant(F32_EXPONENT));
    let step = builder.binary(
        Opcode::MaximumU32,
        exponent,
        Value::Constant(HALF_MIN_NORMAL),
    );
    let step = builder.binary(Opcode::MinimumU32, step, Value::Constant(HALF_OVERFLOW));
    let offset = builder.binary(Opcode::Add, step, Value::Constant(ROUNDING_OFFSET));
    let sum = builder.binary(Opcode::AddF32, value, offset);
    let negative_offset = builder.unary(Opcode::NegateF32, offset);
    let rounded = builder.binary(Opcode::AddF32, sum, negative_offset);
    let scaled = builder.binary(
        Opcode::MultiplyF32,
        rounded,
        Value::Constant(power_of_two(OVERFLOW_SCALE)),
    );
    let rounded = builder.binary(
        Opcode::MultiplyF32,
        scaled,
        Value::Constant(power_of_two(-OVERFLOW_SCALE)),
    );
    let sign = builder.binary(Opcode::BitwiseAnd, value, Value::Constant(F32_SIGN));
    builder.binary(Opcode::BitwiseOr, rounded, sign)
}
