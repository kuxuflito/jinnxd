use super::*;

/// Operations whose sources are all 32-bit floats.
pub(super) fn float_source(opcode: Opcode) -> bool {
    use Opcode::*;
    (float_result(opcode)
        && !matches!(
            opcode,
            ConvertS32ToF32 | ConvertU32ToF32 | UnpackF16Low | UnpackF16High | DotF16PairAddF32
        ))
        || matches!(
            opcode,
            CompareEqualF32
                | CompareNotEqualF32
                | CompareLessF32
                | CompareLessOrEqualF32
                | CompareGreaterF32
                | CompareGreaterOrEqualF32
                | IsNanF32
                | ConvertF32ToS32
                | ConvertF32ToU32
                | ConvertF32ToF64
                | PackF16
        )
}

/// Operations whose word result is a 32-bit float.
pub(super) fn float_result(opcode: Opcode) -> bool {
    use Opcode::*;
    matches!(
        opcode,
        AddF32
            | MultiplyF32
            | DivideF32
            | ModuloF32
            | NegateF32
            | ConvertS32ToF32
            | ConvertU32ToF32
            | UnpackF16Low
            | UnpackF16High
            | AbsoluteF32
            | MinimumF32
            | MaximumF32
            | ClampF32
            | FusedMultiplyAddF32
            | DotF16PairAddF32
            | CosineF32
            | SineF32
            | ExponentB2F32
            | LogarithmB2F32
            | ReciprocalSquareRootF32
            | SquareRootF32
            | RoundF32
            | RoundF32ToHalf
            | FloorF32
            | CeilF32
            | TruncateF32
            | SwizzleAdd
            | DerivativeX
            | DerivativeY
            | DerivativeXCoarse
            | DerivativeYCoarse
    )
}

pub(super) fn signature(opcode: Opcode) -> Option<(usize, AggregateType, AggregateType)> {
    const F64: AggregateType = AggregateType::F64;
    const WORD: AggregateType = AggregateType::U32;
    use Opcode::*;
    Some(match opcode {
        PackF64 => (2, WORD, F64),
        ConvertF32ToF64 | ConvertS32ToF64 | ConvertU32ToF64 => (1, WORD, F64),
        UnpackF64Low | UnpackF64High | ConvertF64ToF32 | ConvertF64ToS32 | ConvertF64ToU32
        | IsNanF64 => (1, F64, WORD),
        CompareEqualF64
        | CompareNotEqualF64
        | CompareLessF64
        | CompareLessOrEqualF64
        | CompareGreaterF64
        | CompareGreaterOrEqualF64 => (2, F64, WORD),
        AbsoluteF64
        | NegateF64
        | RoundF64
        | FloorF64
        | CeilF64
        | TruncateF64
        | ReciprocalSquareRootF64 => (1, F64, F64),
        AddF64 | MultiplyF64 | DivideF64 | MinimumF64 | MaximumF64 => (2, F64, F64),
        FusedMultiplyAddF64 | ClampF64 => (3, F64, F64),
        _ => return None,
    })
}

/// Copy, select and phi payloads share one type. Opcode signatures and word
/// boundaries anchor the classes, including cycles of loop-carried values.
pub(super) fn local_types(
    graph: &SsaGraph,
    locals: &[u32],
    function: usize,
    native: bool,
) -> Result<Vec<(u32, AggregateType)>, ShaderError> {
    struct Types {
        ids: BTreeMap<u32, usize>,
        parents: Vec<usize>,
        anchors: Vec<Option<AggregateType>>,
    }
    impl Types {
        fn root(&mut self, mut id: usize) -> usize {
            while self.parents[id] != id {
                self.parents[id] = self.parents[self.parents[id]];
                id = self.parents[id];
            }
            id
        }
        fn anchor(&mut self, value: Value, ty: AggregateType) -> bool {
            match value {
                Value::Undefined => true,
                Value::Local(local) => {
                    let root = self.root(self.ids[&local]);
                    if self.anchors[root].is_some_and(|known| known != ty) {
                        return false;
                    }
                    self.anchors[root] = Some(ty);
                    true
                }
                _ => ty == AggregateType::U32,
            }
        }
        fn join(&mut self, a: Value, b: Value) -> bool {
            match (a, b) {
                (Value::Undefined, _) | (_, Value::Undefined) => true,
                (Value::Local(a), Value::Local(b)) => {
                    let a = self.root(self.ids[&a]);
                    let b = self.root(self.ids[&b]);
                    if a == b {
                        return true;
                    }
                    match (self.anchors[a], self.anchors[b]) {
                        (Some(a), Some(b)) if a != b => return false,
                        (None, Some(ty)) => self.anchors[a] = Some(ty),
                        _ => {}
                    }
                    self.parents[b] = a;
                    true
                }
                (Value::Local(_), _) => self.anchor(a, AggregateType::U32),
                (_, Value::Local(_)) => self.anchor(b, AggregateType::U32),
                _ => true,
            }
        }
    }
    let mut types = Types {
        ids: locals
            .iter()
            .enumerate()
            .map(|(index, &local)| (local, index))
            .collect(),
        parents: (0..locals.len()).collect(),
        anchors: vec![None; locals.len()],
    };
    let invalid = |block| ShaderError::InvalidSsa {
        function,
        block,
        reason: "inconsistent word and double value types",
    };
    for (block, body) in graph.graph.blocks.iter().enumerate() {
        for phi in &graph.phis[block] {
            for &(_, value) in &phi.incoming {
                if !types.join(Value::Local(phi.destination), value) {
                    return Err(invalid(block));
                }
            }
        }
        for op in &body.operations {
            let valid = match op.opcode {
                Opcode::Copy => types.join(op.destinations[0], op.sources[0]),
                Opcode::ConditionalSelect => {
                    types.anchor(op.sources[0], AggregateType::U32)
                        && types.join(op.destinations[0], op.sources[1])
                        && types.join(op.destinations[0], op.sources[2])
                }
                opcode => {
                    let (_, source, destination) =
                        signature(opcode).unwrap_or((0, AggregateType::U32, AggregateType::U32));
                    op.sources.iter().all(|&value| types.anchor(value, source))
                        && op
                            .destinations
                            .iter()
                            .all(|&value| types.anchor(value, destination))
                }
            };
            if !valid {
                return Err(invalid(block));
            }
        }
        if let Terminator::Branch { condition, .. } | Terminator::ReturnValue(condition) =
            body.terminator
            && !types.anchor(condition, AggregateType::U32)
        {
            return Err(invalid(block));
        }
    }
    let result: Vec<_> = locals
        .iter()
        .map(|&local| {
            let root = types.root(types.ids[&local]);
            (local, types.anchors[root].unwrap_or(AggregateType::U32))
        })
        .collect();
    if native {
        let result: BTreeMap<_, _> = result.iter().copied().collect();
        let definitions: BTreeMap<_, _> = graph
            .graph
            .blocks
            .iter()
            .flat_map(|body| &body.operations)
            .flat_map(|op| {
                op.destinations.iter().filter_map(move |&value| {
                    if let Value::Local(local) = value {
                        Some((local, op))
                    } else {
                        None
                    }
                })
            })
            .collect();
        let static_word = |mut value| {
            let mut inverted = false;
            // Each step consumes a definition; cycles cannot reach a constant.
            for _ in 0..=definitions.len() {
                match value {
                    Value::Constant(word) => return Some(if inverted { !word } else { word }),
                    Value::Local(local) => {
                        let op = definitions.get(&local)?;
                        match op.opcode {
                            Opcode::Copy => {}
                            Opcode::BitwiseNot => inverted = !inverted,
                            _ => return None,
                        }
                        value = op.sources[0];
                    }
                    _ => return None,
                }
            }
            None
        };
        for body in &graph.graph.blocks {
            for op in &body.operations {
                if op.opcode == Opcode::ConditionalSelect
                    && matches!(op.destinations[0], Value::Local(local) if result[&local] == AggregateType::F64)
                    && static_word(op.sources[0]).is_none()
                {
                    return Err(ShaderError::UnsupportedState("dynamic double select"));
                }
            }
        }
    }
    Ok(result
        .into_iter()
        .filter(|&(_, ty)| ty == AggregateType::F64)
        .collect())
}

impl Emitter {
    pub(super) fn double_type(&mut self) -> u32 {
        *self.double.get_or_insert_with(|| {
            self.b.capability(spv::Capability::Float64);
            self.b.type_float(64, None)
        })
    }
    /// The 16-bit float type of `RoundF32ToHalf`. Conversions to it round to
    /// nearest even and keep subnormals under the entry point's execution
    /// modes. They also cover 64-bit floats: where a host's float controls
    /// independence is `32_BIT_ONLY`, Vulkan requires the 16- and 64-bit
    /// modes to match. Where its rounding-mode independence is `NONE`, all
    /// widths must match, and the rounding mode is declared for 32-bit floats
    /// too.
    pub(super) fn half_type(&mut self) -> u32 {
        if let Some(half) = self.half {
            return half;
        }
        self.b.capability(spv::Capability::Float16);
        self.b.capability(spv::Capability::RoundingModeRTE);
        self.enable_denorm_preserve();
        self.enable_float_controls();
        let entry = self.function_ids[0];
        for width in [16, 64] {
            self.b
                .execution_mode(entry, spv::ExecutionMode::RoundingModeRTE, [width]);
            self.b
                .execution_mode(entry, spv::ExecutionMode::DenormPreserve, [width]);
        }
        if self.shared_rounding_mode {
            self.b
                .execution_mode(entry, spv::ExecutionMode::RoundingModeRTE, [32]);
        }
        *self.half.insert(self.b.type_float(16, None))
    }
    fn precise_double(&mut self, result: u32) -> u32 {
        if !self.reduced_precision {
            self.b.decorate(result, spv::Decoration::NoContraction, []);
        }
        result
    }
    pub(super) fn double_operation(
        &mut self,
        opcode: Opcode,
        s: &[u32],
        boolean_result: bool,
    ) -> u32 {
        use Opcode::*;
        let f = if self.native_double {
            self.double_type()
        } else {
            self.float
        };
        if opcode == PackF64 {
            if !self.native_double {
                return self.double_to_float(s[0], s[1]);
            }
            let vector = self.b.type_vector(self.uint, 2);
            let pair = self
                .b
                .composite_construct(vector, None, s.iter().copied())
                .unwrap();
            return self.glsl(f, spv::GlslStd450Op::PackDouble2x32, &[pair]);
        }
        if matches!(opcode, UnpackF64Low | UnpackF64High) {
            let index = u32::from(opcode == UnpackF64High);
            if !self.native_double {
                return self.float_to_double(s[0])[index as usize];
            }
            let vector = self.b.type_vector(self.uint, 2);
            let pair = self.glsl(vector, spv::GlslStd450Op::UnpackDouble2x32, &[s[0]]);
            return self
                .b
                .composite_extract(self.uint, None, pair, [index])
                .unwrap();
        }
        match opcode {
            ConvertF32ToF64 | ConvertF64ToF32 => {
                if !self.native_double {
                    return s[0];
                }
                let source = if opcode == ConvertF32ToF64 {
                    self.cast(self.float, s[0])
                } else {
                    s[0]
                };
                let destination = if opcode == ConvertF32ToF64 {
                    f
                } else {
                    self.float
                };
                let result = self.b.f_convert(destination, None, source).unwrap();
                return if opcode == ConvertF32ToF64 {
                    result
                } else {
                    self.cast(self.uint, result)
                };
            }
            ConvertS32ToF64 | ConvertU32ToF64 => {
                let result = if opcode == ConvertS32ToF64 {
                    let source = self.cast(self.sint, s[0]);
                    self.b.convert_s_to_f(f, None, source)
                } else {
                    self.b.convert_u_to_f(f, None, s[0])
                }
                .unwrap();
                return if self.native_double {
                    result
                } else {
                    self.cast(self.uint, result)
                };
            }
            _ => {}
        }
        let values: Vec<_> = s
            .iter()
            .map(|&value| {
                if self.native_double {
                    value
                } else {
                    self.cast(f, value)
                }
            })
            .collect();
        let result = match opcode {
            ConvertF64ToS32 => {
                let result = self.b.convert_f_to_s(self.sint, None, values[0]).unwrap();
                return self.cast(self.uint, result);
            }
            ConvertF64ToU32 => return self.b.convert_f_to_u(self.uint, None, values[0]).unwrap(),
            CompareEqualF64
            | CompareNotEqualF64
            | CompareLessF64
            | CompareLessOrEqualF64
            | CompareGreaterF64
            | CompareGreaterOrEqualF64 => {
                let condition = match opcode {
                    CompareEqualF64 => self.b.f_ord_equal(self.boolean, None, values[0], values[1]),
                    CompareNotEqualF64 => {
                        self.b
                            .f_ord_not_equal(self.boolean, None, values[0], values[1])
                    }
                    CompareLessF64 => {
                        self.b
                            .f_ord_less_than(self.boolean, None, values[0], values[1])
                    }
                    CompareLessOrEqualF64 => {
                        self.b
                            .f_ord_less_than_equal(self.boolean, None, values[0], values[1])
                    }
                    CompareGreaterF64 => {
                        self.b
                            .f_ord_greater_than(self.boolean, None, values[0], values[1])
                    }
                    _ => self
                        .b
                        .f_ord_greater_than_equal(self.boolean, None, values[0], values[1]),
                }
                .unwrap();
                return if boolean_result {
                    condition
                } else {
                    self.word_bool(condition)
                };
            }
            IsNanF64 => {
                let condition = self.b.is_nan(self.boolean, None, values[0]).unwrap();
                return if boolean_result {
                    condition
                } else {
                    self.word_bool(condition)
                };
            }
            AddF64 | MultiplyF64 | DivideF64 => {
                let result = match opcode {
                    AddF64 => self.b.f_add(f, None, values[0], values[1]),
                    MultiplyF64 => self.b.f_mul(f, None, values[0], values[1]),
                    _ => self.b.f_div(f, None, values[0], values[1]),
                }
                .unwrap();
                self.precise_double(result)
            }
            NegateF64 => self.b.f_negate(f, None, values[0]).unwrap(),
            opcode => {
                let [minimum, maximum, clamp] = self.minimum_maximum_clamp();
                let op = match opcode {
                    AbsoluteF64 => spv::GlslStd450Op::FAbs,
                    MinimumF64 => minimum,
                    MaximumF64 => maximum,
                    FusedMultiplyAddF64 => spv::GlslStd450Op::Fma,
                    RoundF64 => spv::GlslStd450Op::RoundEven,
                    FloorF64 => spv::GlslStd450Op::Floor,
                    CeilF64 => spv::GlslStd450Op::Ceil,
                    TruncateF64 => spv::GlslStd450Op::Trunc,
                    ClampF64 => clamp,
                    ReciprocalSquareRootF64 => spv::GlslStd450Op::InverseSqrt,
                    _ => unreachable!("validated double opcode"),
                };
                let result = self.glsl(f, op, &values);
                if matches!(
                    opcode,
                    MinimumF64 | MaximumF64 | FusedMultiplyAddF64 | ClampF64
                ) {
                    self.precise_double(result)
                } else {
                    result
                }
            }
        };
        if self.native_double {
            result
        } else {
            self.cast(self.uint, result)
        }
    }

    fn word_op(&mut self, opcode: Opcode, sources: &[u32]) -> u32 {
        self.operation(opcode, sources).unwrap()
    }
    fn masked(&mut self, value: u32, mask: u32) -> u32 {
        let mask = self.constant(mask);
        self.word_op(Opcode::BitwiseAnd, &[value, mask])
    }
    fn shifted(&mut self, opcode: Opcode, value: u32, shift: u32) -> u32 {
        let shift = self.constant(shift);
        self.word_op(opcode, &[value, shift])
    }
    fn added(&mut self, value: u32, addend: u32) -> u32 {
        let addend = self.constant(addend);
        self.word_op(Opcode::Add, &[value, addend])
    }
    fn selected(&mut self, condition: u32, yes: u32, no: u32) -> u32 {
        self.word_op(Opcode::ConditionalSelect, &[condition, yes, no])
    }
    fn double_to_float(&mut self, low: u32, high: u32) -> u32 {
        let low_bits = self.masked(low, (1 << 22) - 1);
        let low = self.shifted(Opcode::ShiftRightU32, low, 22);
        let high_mantissa = self.masked(high, 0xfffff);
        let high_mantissa = self.shifted(Opcode::ShiftLeft, high_mantissa, 10);
        let mantissa = self.word_op(Opcode::BitwiseOr, &[low, high_mantissa]);
        let one = self.constant(1);
        let zero = self.constant(0);
        let sticky = self.selected(low_bits, one, zero);
        let mantissa = self.word_op(Opcode::BitwiseOr, &[mantissa, sticky]);
        let exp = self.shifted(Opcode::ShiftRightU32, high, 20);
        let exp = self.masked(exp, 0x7ff);
        let sign = self.shifted(Opcode::ShiftRightS32, high, 31);
        let sign = self.shifted(Opcode::ShiftLeft, sign, 31);
        let not_zero = self.word_op(Opcode::BitwiseOr, &[mantissa, exp]);
        let infinity = self.constant(0x7ff);
        let ordinary = self.word_op(Opcode::CompareNotEqual, &[exp, infinity]);
        let implicit = self.constant(0x40000000);
        let mantissa = self.word_op(Opcode::BitwiseOr, &[mantissa, implicit]);
        let exp = self.added(exp, 0u32.wrapping_sub(0x381));
        let round = self.masked(mantissa, 0x7f);
        let midpoint = self.constant(0x40);
        let round = self.word_op(Opcode::BitwiseExclusiveOr, &[round, midpoint]);
        let mantissa = self.added(mantissa, 0x40);
        let mantissa = self.shifted(Opcode::ShiftRightU32, mantissa, 7);
        let all = self.constant(u32::MAX);
        let even = self.constant(!1);
        let mask = self.selected(round, all, even);
        let mantissa = self.word_op(Opcode::BitwiseAnd, &[mantissa, mask]);
        let exp = self.selected(mantissa, exp, zero);
        let infinity = self.constant(0xff);
        let exp = self.selected(ordinary, exp, infinity);
        let exp = self.shifted(Opcode::ShiftLeft, exp, 23);
        let result = self.word_op(Opcode::Add, &[mantissa, exp]);
        let result = self.word_op(Opcode::Add, &[result, sign]);
        self.selected(not_zero, result, sign)
    }
    fn float_to_double(&mut self, value: u32) -> [u32; 2] {
        let mantissa = self.masked(value, 0x7fffff);
        let exp = self.shifted(Opcode::ShiftRightU32, value, 23);
        let exp = self.masked(exp, 0xff);
        let sign = self.shifted(Opcode::ShiftRightS32, value, 31);
        let infinity = self.constant(0xff);
        let zero = self.constant(0);
        let ordinary = self.word_op(Opcode::CompareNotEqual, &[exp, infinity]);
        let exp_nonzero = self.word_op(Opcode::CompareNotEqual, &[exp, zero]);
        let mantissa_zero = self.word_op(Opcode::CompareEqual, &[mantissa, zero]);
        let not_denorm = self.word_op(Opcode::BitwiseOr, &[exp_nonzero, mantissa_zero]);
        let exp = self.added(exp, 0x380);
        let msb = self.word_op(Opcode::FindMSBU32, &[mantissa]);
        let width = self.constant(32);
        let shift = self.word_op(Opcode::Subtract, &[width, msb]);
        let norm_exp = self.word_op(Opcode::Negate, &[shift]);
        // A zero mantissa (shift 33) or a mantissa of 1 (shift 32) shifts out of range, which
        // SPIR-V leaves undefined; the selection below keeps that result, as in the recorded
        // reference.
        let norm_mantissa = self.word_op(Opcode::ShiftLeft, &[mantissa, shift]);
        let infinity = self.constant(0x7ff);
        let exp = self.selected(ordinary, exp, infinity);
        let exp = self.selected(not_denorm, exp, norm_exp);
        let mantissa = self.selected(exp_nonzero, mantissa, norm_mantissa);
        let low = self.shifted(Opcode::ShiftLeft, mantissa, 29);
        let high = self.shifted(Opcode::ShiftRightU32, mantissa, 3);
        let exp = self.shifted(Opcode::ShiftLeft, exp, 20);
        let sign = self.shifted(Opcode::ShiftLeft, sign, 31);
        let high = self.word_op(Opcode::Add, &[high, exp]);
        let high = self.word_op(Opcode::Add, &[high, sign]);
        [low, high]
    }
}
