use super::*;
use crate::blocks::PushedValue;

fn constant(value: u32) -> Value {
    Value::Constant(value)
}

fn float(value: f32) -> Value {
    constant(value.to_bits())
}

fn support(b: &mut IrBuilder, word: Value) -> Value {
    b.emit(Opcode::LoadSupport, [word])
}

fn store(b: &mut IrBuilder, attribute: Attribute, component: u8, value: Value) {
    b.effect(
        Opcode::StoreAttribute {
            attribute,
            component,
        },
        [value],
    );
}

fn finish(graph: &mut ReturnGraph, block: usize, b: &mut IrBuilder, end: Terminator) {
    graph.blocks[block].operations.append(&mut b.operations);
    graph.blocks[block].terminator = end;
    graph.order.push(block);
}

fn new_block(graph: &mut ReturnGraph) -> usize {
    let index = graph.blocks.len();
    graph.blocks.push(cfg::Block {
        operations: Vec::new(),
        terminator: Terminator::Return,
    });
    index
}

fn branch(
    graph: &mut ReturnGraph,
    block: usize,
    b: &mut IrBuilder,
    condition: Value,
) -> (usize, usize) {
    let yes = new_block(graph);
    let no = new_block(graph);
    finish(
        graph,
        block,
        b,
        Terminator::Branch {
            condition,
            when_true: yes,
            when_false: no,
        },
    );
    (yes, no)
}

fn saturate(b: &mut IrBuilder, value: Value) -> Value {
    b.emit(Opcode::ClampF32, [value, float(0.0), float(1.0)])
}

/// Widest channel `narrow_unorm_level` converts exactly.
const NARROW_UNORM_BITS: u32 = 10;

/// The console's UNORM level in a `bits`-bit channel from `unorm_steps`:
/// `ceil(q * (2^bits - 1) / 2^(bits + 4) - 1/2)`. Every step is exact for
/// channels of up to 16 bits.
fn unorm_level(b: &mut IrBuilder, (q, inverse): (Value, Value)) -> Value {
    let a = b.binary(Opcode::MultiplyF32, q, float(1.0 / 16.0));
    let whole = b.unary(Opcode::FloorF32, a);
    let negative = b.unary(Opcode::NegateF32, whole);
    let fraction = b.binary(Opcode::AddF32, a, negative);
    let correction = b.binary(Opcode::MultiplyF32, q, inverse);
    let negative = b.unary(Opcode::NegateF32, correction);
    let fraction = b.binary(Opcode::AddF32, fraction, negative);
    let fraction = b.binary(Opcode::AddF32, fraction, float(-0.5));
    let fraction = b.unary(Opcode::CeilF32, fraction);
    b.binary(Opcode::AddF32, whole, fraction)
}

/// `unorm_level` in fewer operations, exact for up to `NARROW_UNORM_BITS`
/// bits: `q / 16 - 1/2` is exact, and `q * (2^bits - 1) / 2^(bits + 4)`
/// fits a float's significand, so subtracting `q / 2^(bits + 4)` rounds
/// nothing.
fn narrow_unorm_level(b: &mut IrBuilder, (q, inverse): (Value, Value)) -> Value {
    let a = b.binary(Opcode::MultiplyF32, q, float(1.0 / 16.0));
    let a = b.binary(Opcode::AddF32, a, float(-0.5));
    let correction = b.binary(Opcode::MultiplyF32, q, inverse);
    let negative = b.unary(Opcode::NegateF32, correction);
    let level = b.binary(Opcode::AddF32, a, negative);
    b.unary(Opcode::CeilF32, level)
}

/// `q`, the saturated `value` scaled by `2^(bits + 4)` and truncated, and
/// `2^-(bits + 4)`.
fn unorm_steps(b: &mut IrBuilder, value: Value, bits: Value) -> (Value, Value) {
    let exponent = b.binary(Opcode::Add, bits, constant(131));
    let d = b.binary(Opcode::ShiftLeft, exponent, constant(23));
    let exponent = b.binary(Opcode::Subtract, constant(123), bits);
    let inverse = b.binary(Opcode::ShiftLeft, exponent, constant(23));
    let value = saturate(b, value);
    let q = b.binary(Opcode::MultiplyF32, value, d);
    (b.unary(Opcode::FloorF32, q), inverse)
}

fn unorm(
    graph: &mut ReturnGraph,
    mut active: usize,
    b: &mut IrBuilder,
    target: u8,
    base: u8,
    mask: u32,
) -> usize {
    let bits = support(b, constant(400 + u32::from(target) * 4));
    let (convert, end) = branch(graph, active, b, bits);
    active = convert;
    for component in 0..4 {
        if mask & (1 << component) == 0 {
            continue;
        }
        let n = if component == 3 {
            b.binary(Opcode::ShiftRightU32, bits, constant(8))
        } else {
            bits
        };
        let n = b.binary(Opcode::BitwiseAnd, n, constant(255));
        let (convert, join) = branch(graph, active, b, n);
        active = convert;
        let register = Value::gpr(base + component);
        if component == 3 {
            let two = b.binary(Opcode::CompareEqual, n, constant(2));
            let (special, general) = branch(graph, active, b, two);
            let steps = unorm_steps(b, register, constant(10));
            let level = narrow_unorm_level(b, steps);
            let mut result = float(0.0);
            for threshold in [192.0, 512.0, 832.0] {
                let below = b.binary(Opcode::CompareLessF32, level, float(threshold));
                let step = b.emit(Opcode::ConditionalSelect, [below, float(0.0), float(1.0)]);
                result = b.binary(Opcode::AddF32, result, step);
            }
            let result = b.binary(Opcode::DivideF32, result, float(3.0));
            b.copy(register, result);
            finish(graph, special, b, Terminator::Jump(join));
            active = general;
        }
        let steps = unorm_steps(b, register, n);
        let wide = b.binary(Opcode::CompareGreaterU32, n, constant(NARROW_UNORM_BITS));
        let (wide, narrow) = branch(graph, active, b, wide);
        let level = unorm_level(b, steps);
        b.copy(register, level);
        let converted = new_block(graph);
        finish(graph, wide, b, Terminator::Jump(converted));
        let level = narrow_unorm_level(b, steps);
        b.copy(register, level);
        finish(graph, narrow, b, Terminator::Jump(converted));
        let levels = b.binary(Opcode::ShiftLeft, constant(1), n);
        let levels = b.binary(Opcode::Subtract, levels, constant(1));
        let levels = b.unary(Opcode::ConvertU32ToF32, levels);
        let result = b.binary(Opcode::DivideF32, register, levels);
        b.copy(register, result);
        finish(graph, converted, b, Terminator::Jump(join));
        active = join;
    }
    finish(graph, active, b, Terminator::Jump(end));
    end
}

fn dither(graph: &mut ReturnGraph, active: usize, b: &mut IrBuilder) -> usize {
    let mut cell = Vec::new();
    for component in 0..2 {
        let value = b.emit(
            Opcode::LoadAttribute {
                attribute: Attribute::BuiltIn(spv::BuiltIn::FragCoord),
                component,
                output: false,
            },
            [],
        );
        let value = b.unary(Opcode::ConvertF32ToU32, value);
        cell.push(b.binary(Opcode::BitwiseAnd, value, constant(1)));
    }
    let y = b.binary(Opcode::ShiftLeft, cell[1], constant(1));
    let xy = b.binary(Opcode::BitwiseOr, cell[0], y);
    let alpha = saturate(b, Value::gpr(3));
    let samples = support(b, constant(348));
    let multisampled = b.binary(Opcode::CompareGreaterU32, samples, constant(1));
    let (multi, single) = branch(graph, active, b, multisampled);
    let join = new_block(graph);
    let shift = b.binary(Opcode::ShiftLeft, xy, constant(2));
    let eighths = b.binary(Opcode::ShiftRightU32, constant(0x5137), shift);
    let eighths = b.binary(Opcode::BitwiseAnd, eighths, constant(15));
    let dither = b.unary(Opcode::ConvertU32ToF32, eighths);
    let dither = b.binary(Opcode::MultiplyF32, dither, float(0.125));
    let sample_float = b.unary(Opcode::ConvertU32ToF32, samples);
    let covered = b.binary(Opcode::MultiplyF32, alpha, sample_float);
    let covered = b.binary(Opcode::AddF32, covered, dither);
    let covered = b.unary(Opcode::ConvertF32ToU32, covered);
    let covered = b.binary(Opcode::MinimumU32, covered, samples);
    let index = b.binary(Opcode::ShiftRightU32, covered, constant(2));
    let cell = b.binary(Opcode::Multiply, xy, constant(3));
    let index = b.binary(Opcode::Add, index, cell);
    let index = b.binary(Opcode::Add, index, constant(1));
    let index = b.binary(Opcode::Multiply, index, constant(4));
    let index = b.binary(Opcode::Add, index, constant(348));
    let word = support(b, index);
    let shift = b.binary(Opcode::BitwiseAnd, covered, constant(3));
    let shift = b.binary(Opcode::ShiftLeft, shift, constant(3));
    let mask = b.binary(Opcode::ShiftRightU32, word, shift);
    let mask = b.binary(Opcode::BitwiseAnd, mask, constant(255));
    store(b, Attribute::BuiltIn(spv::BuiltIn::SampleMask), 0, mask);
    finish(graph, multi, b, Terminator::Jump(join));
    let scaled = b.binary(Opcode::MultiplyF32, alpha, float(8.0));
    let quantized = b.unary(Opcode::ConvertF32ToU32, scaled);
    let quantized = b.binary(Opcode::MinimumU32, quantized, constant(7));
    let shift = b.binary(Opcode::ShiftLeft, quantized, constant(2));
    let shift = b.binary(Opcode::BitwiseOr, shift, xy);
    let opaque = b.binary(Opcode::ShiftRightU32, constant(0xfbb9_9110), shift);
    let opaque = b.binary(Opcode::BitwiseAnd, opaque, constant(1));
    let discard = new_block(graph);
    finish(
        graph,
        single,
        b,
        Terminator::Branch {
            condition: opaque,
            when_true: join,
            when_false: discard,
        },
    );
    finish(graph, discard, &mut IrBuilder::new(), Terminator::Discard);
    join
}

pub(super) fn fragment(
    graph: &mut cfg::ControlFlowGraph,
    b: &mut IrBuilder,
    (header, state, pushed): (&GraphicsHeader, &GraphicsState, bool),
    host: &HostCapabilities,
) {
    let returns: Vec<_> = graph
        .blocks
        .iter()
        .enumerate()
        .filter_map(|(index, block)| (block.terminator == Terminator::Return).then_some(index))
        .collect();
    for index in returns.into_iter().rev() {
        let mut generated = ReturnGraph {
            blocks: vec![cfg::Block {
                operations: Vec::new(),
                terminator: Terminator::Return,
            }],
            order: Vec::new(),
        };
        fragment_return(&mut generated, b, (header, state, pushed), host);
        let mut positions = vec![0; generated.blocks.len()];
        for (position, &block) in generated.order.iter().enumerate() {
            positions[block] = position;
        }
        assert_eq!(generated.order.len(), generated.blocks.len());
        let count = generated.blocks.len();
        for block in &mut graph.blocks {
            remap(&mut block.terminator, |target| {
                if target > index {
                    target + count - 1
                } else {
                    target
                }
            });
        }
        let mut blocks: Vec<_> = generated
            .order
            .into_iter()
            .map(|block| {
                let mut block = generated.blocks[block].clone();
                remap(&mut block.terminator, |target| index + positions[target]);
                block
            })
            .collect();
        let mut operations = std::mem::take(&mut graph.blocks[index].operations);
        operations.append(&mut blocks[0].operations);
        blocks[0].operations = operations;
        graph.blocks.splice(index..=index, blocks);
    }
}

fn remap(terminator: &mut Terminator, map: impl Fn(usize) -> usize) {
    match terminator {
        Terminator::Jump(target) => *target = map(*target),
        Terminator::Branch {
            when_true,
            when_false,
            ..
        } => {
            *when_true = map(*when_true);
            *when_false = map(*when_false);
        }
        _ => {}
    }
}

struct ReturnGraph {
    blocks: Vec<cfg::Block>,
    order: Vec<usize>,
}

fn fragment_return(
    graph: &mut ReturnGraph,
    b: &mut IrBuilder,
    (header, state, pushed): (&GraphicsHeader, &GraphicsState, bool),
    host: &HostCapabilities,
) {
    let mut active = 0;

    if state.alpha_to_coverage
        && state.alpha_to_coverage_dither
        && header.fragment_output_map & 8 != 0
    {
        active = dither(graph, active, b);
    }
    if header.fragment_depth {
        store(
            b,
            Attribute::BuiltIn(spv::BuiltIn::FragDepth),
            0,
            Value::gpr(header.fragment_output_map.count_ones() as u8 + 1),
        );
    }
    if state.alpha_test == AlphaTest::Never {
        finish(graph, active, b, Terminator::Discard);
        return;
    }
    if state.alpha_test != AlphaTest::Always && header.fragment_output_map & 8 != 0 {
        let opcode = match state.alpha_test {
            AlphaTest::Less => Opcode::CompareLessF32,
            AlphaTest::Equal => Opcode::CompareEqualF32,
            AlphaTest::LessOrEqual => Opcode::CompareLessOrEqualF32,
            AlphaTest::Greater => Opcode::CompareGreaterF32,
            AlphaTest::NotEqual => Opcode::CompareNotEqualF32,
            AlphaTest::GreaterOrEqual => Opcode::CompareGreaterOrEqualF32,
            AlphaTest::Never | AlphaTest::Always => unreachable!(),
        };
        let reference = if pushed {
            b.emit(Opcode::LoadPushed(PushedValue::AlphaTestValue), [])
        } else {
            constant(state.alpha_test_reference_bits)
        };
        let pass = b.binary(opcode, Value::gpr(3), reference);
        let (yes, no) = branch(graph, active, b, pass);
        finish(graph, no, &mut IrBuilder::new(), Terminator::Discard);
        active = yes;
    }
    let mut base = 0;
    for target in 0..crate::capture::COLOR_TARGETS as u8 {
        let mask = header.color_target_components(usize::from(target));
        if mask == 0 {
            continue;
        }
        if host.unorm_output_rounding && !(state.dual_source_blend && target == 1) {
            active = unorm(graph, active, b, target, base, mask);
        }
        for component in 0..4 {
            if mask & (1 << component) == 0 {
                continue;
            }
            let value = Value::gpr(base + component);
            if !host.bgra_formats && matches!(component, 0 | 2) {
                let bgra = support(b, constant(4 + u32::from(target) * 4));
                let (swapped, normal) = branch(graph, active, b, bgra);
                let join = new_block(graph);
                store(b, Attribute::Color(target), component, value);
                finish(graph, normal, b, Terminator::Jump(join));
                store(b, Attribute::Color(target), 2 - component, value);
                finish(graph, swapped, b, Terminator::Jump(join));
                active = join;
            } else {
                store(b, Attribute::Color(target), component, value);
            }
        }
        base += 4;
    }
    finish(graph, active, b, Terminator::Return);
}

// Replace only immediate CB0 operands at the draw-parameter words (base vertex, base instance,
// draw index) with the matching built-ins; dynamic loads keep reading the buffer.
pub(super) fn draw_parameters(graph: &mut SsaGraph) -> Result<(), ShaderError> {
    let next = graph
        .next_local()
        .ok_or(ShaderError::Graph(cfg::GraphError::ValueLimit))?;
    let mut b = IrBuilder::with_next_local(next);
    for block in &mut graph.graph.blocks {
        for mut operation in std::mem::take(&mut block.operations) {
            for source in &mut operation.sources {
                let Some(builtin) = super::super::super::draw_parameters::builtin(*source) else {
                    continue;
                };
                *source = b.emit(
                    Opcode::LoadAttribute {
                        attribute: Attribute::BuiltIn(builtin),
                        component: 0,
                        output: false,
                    },
                    [],
                );
            }
            b.operations.push(operation);
        }
        block.operations = std::mem::take(&mut b.operations);
    }
    Ok(())
}
