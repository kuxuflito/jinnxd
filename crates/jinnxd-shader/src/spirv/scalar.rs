use super::*;
pub(super) fn arity(opcode: Opcode) -> Option<(usize, usize)> {
    use Opcode::*;
    if matches!(opcode, WarpShuffle { .. }) {
        return Some((3, 2));
    }
    Some((
        match opcode {
            VoteAll
            | VoteAny
            | VoteAllEqual
            | Ballot { .. }
            | WarpReduce(_)
            | Copy
            | DerivativeX
            | DerivativeY
            | DerivativeXCoarse
            | DerivativeYCoarse
            | Negate
            | AbsoluteS32
            | BitwiseNot
            | BitfieldReverse
            | FindLSB
            | FindMSBS32
            | FindMSBU32
            | BitCount
            | IsNanF32
            | CosineF32
            | SineF32
            | ExponentB2F32
            | LogarithmB2F32
            | ReciprocalSquareRootF32
            | SquareRootF32
            | AbsoluteF32
            | NegateF32
            | UnpackF16Low
            | UnpackF16High
            | ConvertF32ToS32
            | ConvertF32ToU32
            | ConvertS32ToF32
            | ConvertU32ToF32
            | RoundF32
            | RoundF32ToHalf
            | FloorF32
            | CeilF32
            | TruncateF32 => 1,
            Shuffle
            | Add
            | Subtract
            | Multiply
            | MultiplyHighS32
            | MultiplyHighU32
            | BitwiseAnd
            | BitwiseOr
            | BitwiseExclusiveOr
            | CompareEqual
            | CompareNotEqual
            | CompareLess
            | CompareLessU32
            | CompareGreaterOrEqualU32
            | MinimumU32
            | MinimumS32
            | MaximumU32
            | MaximumS32
            | CompareLessOrEqual
            | CompareLessOrEqualU32
            | CompareGreater
            | CompareGreaterU32
            | CompareGreaterOrEqual
            | CompareEqualF32
            | CompareLessF32
            | CompareNotEqualF32
            | CompareLessOrEqualF32
            | CompareGreaterF32
            | CompareGreaterOrEqualF32
            | DivideF32
            | ModuloF32
            | AddF32
            | MultiplyF32
            | MinimumF32
            | MaximumF32
            | PackF16
            | ShiftLeft
            | ShiftRightS32
            | ShiftRightU32 => 2,
            ShuffleXor { .. }
            | SwizzleAdd
            | ClampS32
            | ClampU32
            | ClampF32
            | FusedMultiplyAddF32
            | DotF16PairAddF32
            | ConditionalSelect
            | BitfieldExtractS32
            | BitfieldExtractU32 => 3,
            BitfieldInsert => 4,
            _ => return None,
        },
        1,
    ))
}
impl Emitter {
    pub(super) fn glsl(&mut self, ty: u32, op: spv::GlslStd450Op, values: &[u32]) -> u32 {
        self.b
            .ext_inst(
                ty,
                None,
                self.ext,
                op as u32,
                values.iter().copied().map(Operand::IdRef),
            )
            .unwrap()
    }
    /// Word `component` of the mask of active subgroup lanes in which `predicate` holds.
    fn ballot(&mut self, predicate: u32, component: u8) -> u32 {
        let scope = self.constant(spv::Scope::Subgroup as u32);
        let vector = self.b.type_vector(self.uint, 4);
        let predicate = self.in_active_lanes(predicate);
        let ballot = self
            .b
            .group_non_uniform_ballot(vector, None, scope, predicate)
            .unwrap();
        self.b
            .composite_extract(self.uint, None, ballot, [u32::from(component)])
            .unwrap()
    }
    /// `predicate` as a ballot or vote must take it. On
    /// [`HostCapabilities::ballots_include_inactive_lanes`] it is combined with the lane's own
    /// bit of the active lanes, so that the host's compiler never sees a condition that all
    /// active lanes share. Masking the ballot's result instead is not enough: the compiler merges
    /// a branch's condition into the ballots under it, the ballot of the active lanes included.
    fn in_active_lanes(&mut self, predicate: u32) -> u32 {
        if !self.ballots_include_inactive_lanes {
            return predicate;
        }
        let scope = self.constant(spv::Scope::Subgroup as u32);
        let vector = self.b.type_vector(self.uint, 4);
        let every_lane = self.constant_bool(true);
        let active = self
            .b
            .group_non_uniform_ballot(vector, None, scope, every_lane)
            .unwrap();
        let active = self
            .b
            .group_non_uniform_inverse_ballot(self.boolean, None, scope, active)
            .unwrap();
        self.b
            .logical_and(self.boolean, None, predicate, active)
            .unwrap()
    }
    /// Whether `predicate` holds in any active subgroup lane.
    fn vote_any(&mut self, predicate: u32) -> u32 {
        let scope = self.constant(spv::Scope::Subgroup as u32);
        let predicate = self.in_active_lanes(predicate);
        self.b
            .group_non_uniform_any(self.boolean, None, scope, predicate)
            .unwrap()
    }
    /// Whether `predicate` holds in every active subgroup lane.
    fn vote_all(&mut self, predicate: u32) -> u32 {
        let scope = self.constant(spv::Scope::Subgroup as u32);
        let predicate = self.in_active_lanes(predicate);
        self.b
            .group_non_uniform_all(self.boolean, None, scope, predicate)
            .unwrap()
    }
    /// Whether `predicate` is the same in every active subgroup lane.
    fn vote_all_equal(&mut self, predicate: u32) -> u32 {
        let scope = self.constant(spv::Scope::Subgroup as u32);
        let predicate = self.in_active_lanes(predicate);
        self.b
            .group_non_uniform_all_equal(self.boolean, None, scope, predicate)
            .unwrap()
    }
    /// Combines `value` over the active invocations of each cluster of
    /// [`crate::WARP_SIZE`] consecutive subgroup invocations, the lanes that
    /// share a `group_base`.
    fn warp_reduce(&mut self, reduction: ir::WarpReduction, value: u32) -> u32 {
        use ir::WarpReduction::*;
        let u = self.uint;
        let scope = self.constant(spv::Scope::Subgroup as u32);
        let cluster = Some(self.constant(crate::WARP_SIZE));
        let operation = spv::GroupOperation::ClusteredReduce;
        let b = &mut self.b;
        match reduction {
            Add => b.group_non_uniform_i_add(u, None, scope, operation, value, cluster),
            BitwiseAnd => {
                b.group_non_uniform_bitwise_and(u, None, scope, operation, value, cluster)
            }
            BitwiseOr => b.group_non_uniform_bitwise_or(u, None, scope, operation, value, cluster),
            BitwiseExclusiveOr => {
                b.group_non_uniform_bitwise_xor(u, None, scope, operation, value, cluster)
            }
            MinimumU32 => b.group_non_uniform_u_min(u, None, scope, operation, value, cluster),
            MinimumS32 => b.group_non_uniform_s_min(u, None, scope, operation, value, cluster),
            MaximumU32 => b.group_non_uniform_u_max(u, None, scope, operation, value, cluster),
            MaximumS32 => b.group_non_uniform_s_max(u, None, scope, operation, value, cluster),
        }
        .unwrap()
    }
    pub(super) fn warp_shuffle(
        &mut self,
        mode: ir::ShuffleMode,
        subgroup_size: u32,
        s: &[u32],
    ) -> [u32; 2] {
        let u = self.uint;
        let raw = self.load_attribute(
            Attribute::BuiltIn(spv::BuiltIn::SubgroupLocalInvocationId),
            0,
            false,
        );
        let c31 = self.constant(31);
        let c8 = self.constant(8);
        let lane = if subgroup_size <= 32 {
            raw
        } else {
            self.b.bitwise_and(u, None, raw, c31).unwrap()
        };
        let shifted = self.b.shift_right_logical(u, None, s[2], c8).unwrap();
        let segment = self.b.bitwise_and(u, None, shifted, c31).unwrap();
        let minimum = self.b.bitwise_and(u, None, lane, segment).unwrap();
        let delta = self.b.bitwise_and(u, None, s[1], c31).unwrap();
        let (source, valid) = if mode == ir::ShuffleMode::Up {
            let source = self.b.i_sub(u, None, lane, delta).unwrap();
            let a = self.cast(self.sint, source);
            let b = self.cast(self.sint, minimum);
            let valid = self
                .b
                .s_greater_than_equal(self.boolean, None, a, b)
                .unwrap();
            (source, valid)
        } else {
            let outside = self.b.not(u, None, segment).unwrap();
            let clamp = self.b.bitwise_and(u, None, s[2], c31).unwrap();
            let clamped = self.b.bitwise_and(u, None, clamp, outside).unwrap();
            let maximum = self.b.bitwise_or(u, None, clamped, minimum).unwrap();
            let source = match mode {
                ir::ShuffleMode::Index => {
                    let selected = self.b.bitwise_and(u, None, delta, outside).unwrap();
                    self.b.bitwise_or(u, None, selected, minimum).unwrap()
                }
                ir::ShuffleMode::Down => self.b.i_add(u, None, lane, delta).unwrap(),
                ir::ShuffleMode::Xor => self.b.bitwise_xor(u, None, lane, delta).unwrap(),
                ir::ShuffleMode::Up => unreachable!(),
            };
            let valid = self
                .b
                .u_less_than_equal(self.boolean, None, source, maximum)
                .unwrap();
            (source, valid)
        };
        // An invalid shuffle keeps the lane's own value, so it reads its own
        // lane: the guest index may name a lane outside the warp or the host
        // subgroup, and the host leaves a shuffle from such a lane undefined.
        let source = self.b.select(u, None, valid, source, lane).unwrap();
        let physical = if subgroup_size <= 32 {
            source
        } else {
            let mask = self.constant(0x60);
            let group = self.b.bitwise_and(u, None, raw, mask).unwrap();
            self.b.bitwise_or(u, None, group, source).unwrap()
        };
        let scope = self.constant(spv::Scope::Subgroup as u32);
        let shuffled = self
            .b
            .group_non_uniform_shuffle(u, None, scope, s[0], physical)
            .unwrap();
        let result = self.b.select(u, None, valid, shuffled, s[0]).unwrap();
        self.known_types.insert(valid, self.boolean);
        [result, valid]
    }
    pub(super) fn integer_operation(
        &mut self,
        opcode: Opcode,
        sources: &[u32],
        payload: aggregate_type::AggregateType,
    ) -> Option<u32> {
        use Opcode::*;
        if !matches!(
            opcode,
            Add | Subtract
                | Multiply
                | Negate
                | BitwiseAnd
                | BitwiseOr
                | BitwiseExclusiveOr
                | BitwiseNot
                | ShiftLeft
                | ShiftRightS32
        ) {
            return None;
        }
        let ty = self.physical_type(payload);
        let first = self.convert_value(sources[0], payload);
        let second = sources
            .get(1)
            .map(|&value| self.convert_value(value, payload));
        let result = match opcode {
            Add => self.b.i_add(ty, None, first, second.unwrap()),
            Subtract => self.b.i_sub(ty, None, first, second.unwrap()),
            Multiply => self.b.i_mul(ty, None, first, second.unwrap()),
            BitwiseAnd => self.b.bitwise_and(ty, None, first, second.unwrap()),
            BitwiseOr => self.b.bitwise_or(ty, None, first, second.unwrap()),
            BitwiseExclusiveOr => self.b.bitwise_xor(ty, None, first, second.unwrap()),
            BitwiseNot => self.b.not(ty, None, first),
            ShiftLeft => self.b.shift_left_logical(ty, None, first, second.unwrap()),
            ShiftRightS32 => {
                let value = self.cast(self.sint, first);
                self.b
                    .shift_right_arithmetic(self.sint, None, value, second.unwrap())
            }
            Negate => {
                let value = self.cast(self.sint, first);
                self.b.s_negate(self.sint, None, value)
            }
            _ => unreachable!(),
        }
        .unwrap();
        Some(self.cast(ty, result))
    }
    pub(super) fn operation(&mut self, opcode: Opcode, s: &[u32]) -> Option<u32> {
        self.operation_with_bool(opcode, s, false)
    }
    pub(super) fn operation_with_bool(
        &mut self,
        opcode: Opcode,
        s: &[u32],
        boolean_result: bool,
    ) -> Option<u32> {
        if double::signature(opcode).is_some() {
            return Some(self.double_operation(opcode, s, boolean_result));
        }
        if let Some(result) = self.integer_operation(opcode, s, aggregate_type::AggregateType::U32)
        {
            return Some(result);
        }
        use Opcode::*;
        let u = self.uint;
        let i = self.sint;
        let f = self.float;
        let boolean = self.boolean;
        let word = match opcode {
            LoadConstantBuffer { slot } => self.load_constant(slot, s[0]),
            LoadSupport => self.support_word(s[0]),
            LoadPushed(value) => self.pushed_value(value),
            LoadProgramInfo => self.load_program_info(s[0]),
            LoadStorage { binding, .. }
            | StoreStorage { binding, .. }
            | CompareExchangeStorage { binding, .. }
            | AtomicStorage { binding, .. } => {
                return self.storage_operation(binding, opcode, s);
            }
            LoadAddress { .. }
            | StoreAddress { .. }
            | AtomicAddress { .. }
            | CompareExchangeAddress => {
                unreachable!("address operations are emitted by ast_instruction");
            }
            LoadMemory { space }
            | StoreMemory { space, .. }
            | AtomicMemory { space, .. }
            | CompareExchangeMemory { space, .. } => {
                return self.memory_operation(space, opcode, s);
            }
            StoreMeshOutput {
                attribute,
                per_primitive,
            } => {
                self.store_mesh_output(attribute, per_primitive, s[0], s[1]);
                return None;
            }
            InterlockBegin | InterlockEnd => {
                interlock::emit(&mut self.b, opcode, self.fragment_interlock);
                return None;
            }
            Synchronize {
                execution_scope,
                memory_scope,
                semantics,
            } => {
                let memory = self.constant(memory_scope as u32);
                let semantics = self.constant(semantics.bits());
                if let Some(scope) = execution_scope {
                    let execution = self.constant(scope as u32);
                    self.b
                        .control_barrier(execution, memory, semantics)
                        .unwrap();
                } else {
                    self.b.memory_barrier(memory, semantics).unwrap();
                }
                return None;
            }
            LoadInput { builtin, component } => {
                self.load_attribute(Attribute::BuiltIn(builtin), component, false)
            }
            LoadIndexedAttribute { output, vertex } => {
                let start = usize::from(vertex);
                self.load_indexed_attribute(output, vertex.then_some(s[0]), s[start], s[start + 1])
            }
            StoreIndexedAttribute { vertex } => {
                let start = usize::from(vertex);
                self.store_indexed_attribute(
                    vertex.then_some(s[0]),
                    s[start],
                    s[start + 1],
                    s[start + 2],
                );
                return None;
            }
            LoadAttribute {
                attribute,
                component,
                output,
            } => self.load_attribute(attribute, component, output),
            LoadVertexAttribute {
                attribute,
                component,
                output,
            } => self.load_vertex_attribute(attribute, component, output, Some(s[0])),
            StoreVertexAttribute {
                attribute,
                component,
            } => {
                self.store_vertex_attribute(attribute, component, Some(s[0]), s[1]);
                return None;
            }
            EmitVertex => {
                self.b.emit_vertex().unwrap();
                return None;
            }
            EndPrimitive => {
                self.b.end_primitive().unwrap();
                return None;
            }
            StoreAttribute {
                attribute,
                component,
            } => {
                self.store_attribute(attribute, component, s[0]);
                return None;
            }
            Shuffle => {
                let scope = self.constant(spv::Scope::Subgroup as u32);
                self.b
                    .group_non_uniform_shuffle(u, None, scope, s[0], s[1])
                    .unwrap()
            }
            ShuffleXor { subgroup_size } => {
                self.warp_shuffle(ir::ShuffleMode::Xor, subgroup_size, s)[0]
            }
            WarpShuffle { .. } => unreachable!("multi-result shuffle is emitted by operations"),
            WarpReduce(reduction) => self.warp_reduce(reduction, s[0]),
            SwizzleAdd => {
                let lane = self.load_attribute(
                    Attribute::BuiltIn(spv::BuiltIn::SubgroupLocalInvocationId),
                    0,
                    false,
                );
                let three = self.constant(3);
                let one = self.constant(1);
                let lane = self.b.bitwise_and(u, None, lane, three).unwrap();
                let shift = self.b.shift_left_logical(u, None, lane, one).unwrap();
                let shifted = self.b.shift_right_logical(u, None, s[2], shift).unwrap();
                let index = self.b.bitwise_and(u, None, shifted, three).unwrap();
                let coefficients = |e: &mut Self, values: [f32; 4]| {
                    let ty = e.b.type_vector(e.float, 4);
                    let values = values.map(|value| e.constant_bits(e.float, value.to_bits()));
                    let lut = e.constant_composite(ty, values.to_vec());
                    e.b.vector_extract_dynamic(e.float, None, lut, index)
                        .unwrap()
                };
                let x = self.cast(f, s[0]);
                let y = self.cast(f, s[1]);
                let x_coefficient = coefficients(self, [1., -1., 1., 0.]);
                let y_coefficient = coefficients(self, [1., 1., -1., 1.]);
                let x = self.b.f_mul(f, None, x, x_coefficient).unwrap();
                let y = self.b.f_mul(f, None, y, y_coefficient).unwrap();
                let result = self.b.f_add(f, None, x, y).unwrap();
                self.cast(u, result)
            }
            DerivativeX | DerivativeY | DerivativeXCoarse | DerivativeYCoarse => {
                self.b.capability(spv::Capability::DerivativeControl);
                let value = self.cast(f, s[0]);
                let result = match opcode {
                    // FSWZADD derivatives are per quad row and column. Plain
                    // OpDPdx leaves the choice to the host, and AMD picks
                    // coarse (one value for the whole quad).
                    DerivativeX => self.b.d_pdx_fine(f, None, value),
                    DerivativeY => self.b.d_pdy_fine(f, None, value),
                    // Translator-added texture LOD derivatives match the host's
                    // implicit LOD, which is coarse.
                    DerivativeXCoarse => self.b.d_pdx_coarse(f, None, value),
                    _ => self.b.d_pdy_coarse(f, None, value),
                }
                .unwrap();
                self.cast(u, result)
            }
            Ballot { component } => {
                let predicate = self.nonzero(s[0]);
                self.ballot(predicate, component)
            }
            VoteAll | VoteAny | VoteAllEqual => {
                let predicate = self.nonzero(s[0]);
                let result = match opcode {
                    VoteAll => self.vote_all(predicate),
                    VoteAny => self.vote_any(predicate),
                    _ => self.vote_all_equal(predicate),
                };
                if boolean_result {
                    result
                } else {
                    self.word_bool(result)
                }
            }
            Copy => s[0],
            AbsoluteS32 => {
                let value = self.cast(i, s[0]);
                let result = self.glsl(i, spv::GlslStd450Op::SAbs, &[value]);
                self.cast(u, result)
            }
            ShiftRightU32 => self.b.shift_right_logical(u, None, s[0], s[1]).unwrap(),
            CompareEqual
            | CompareNotEqual
            | CompareLess
            | CompareLessU32
            | CompareLessOrEqual
            | CompareLessOrEqualU32
            | CompareGreater
            | CompareGreaterU32
            | CompareGreaterOrEqual
            | CompareGreaterOrEqualU32 => {
                let signed = matches!(
                    opcode,
                    CompareLess | CompareLessOrEqual | CompareGreater | CompareGreaterOrEqual
                );
                let a = if signed { self.cast(i, s[0]) } else { s[0] };
                let b = if signed { self.cast(i, s[1]) } else { s[1] };
                let condition = match opcode {
                    CompareEqual => self.b.i_equal(boolean, None, a, b),
                    CompareNotEqual => self.b.i_not_equal(boolean, None, a, b),
                    CompareLess => self.b.s_less_than(boolean, None, a, b),
                    CompareLessU32 => self.b.u_less_than(boolean, None, a, b),
                    CompareLessOrEqual => self.b.s_less_than_equal(boolean, None, a, b),
                    CompareLessOrEqualU32 => self.b.u_less_than_equal(boolean, None, a, b),
                    CompareGreater => self.b.s_greater_than(boolean, None, a, b),
                    CompareGreaterU32 => self.b.u_greater_than(boolean, None, a, b),
                    CompareGreaterOrEqual => self.b.s_greater_than_equal(boolean, None, a, b),
                    _ => self.b.u_greater_than_equal(boolean, None, a, b),
                }
                .unwrap();
                if boolean_result {
                    condition
                } else {
                    self.word_bool(condition)
                }
            }
            CompareEqualF32
            | CompareNotEqualF32
            | CompareLessF32
            | CompareLessOrEqualF32
            | CompareGreaterF32
            | CompareGreaterOrEqualF32 => {
                let a = self.cast(f, s[0]);
                let b = self.cast(f, s[1]);
                let condition = match opcode {
                    CompareEqualF32 => self.b.f_ord_equal(boolean, None, a, b),
                    CompareNotEqualF32 => self.b.f_ord_not_equal(boolean, None, a, b),
                    CompareLessF32 => self.b.f_ord_less_than(boolean, None, a, b),
                    CompareLessOrEqualF32 => self.b.f_ord_less_than_equal(boolean, None, a, b),
                    CompareGreaterF32 => self.b.f_ord_greater_than(boolean, None, a, b),
                    _ => self.b.f_ord_greater_than_equal(boolean, None, a, b),
                }
                .unwrap();
                if boolean_result {
                    condition
                } else {
                    self.word_bool(condition)
                }
            }
            IsNanF32 => {
                let a = self.cast(f, s[0]);
                let condition = self.b.is_nan(boolean, None, a).unwrap();
                if boolean_result {
                    condition
                } else {
                    self.word_bool(condition)
                }
            }
            ConditionalSelect => {
                let condition = self.nonzero(s[0]);
                self.b.select(u, None, condition, s[1], s[2]).unwrap()
            }
            MultiplyHighS32 | MultiplyHighU32 => {
                let signed = opcode == MultiplyHighS32;
                let ty = if signed { i } else { u };
                let a = if signed { self.cast(i, s[0]) } else { s[0] };
                let b = if signed { self.cast(i, s[1]) } else { s[1] };
                let pair = self.b.type_struct([ty, ty]);
                let result = if signed {
                    self.b.s_mul_extended(pair, None, a, b)
                } else {
                    self.b.u_mul_extended(pair, None, a, b)
                }
                .unwrap();
                let high = self.b.composite_extract(ty, None, result, [1]).unwrap();
                if signed { self.cast(u, high) } else { high }
            }
            BitfieldExtractU32 => self
                .b
                .bit_field_u_extract(u, None, s[0], s[1], s[2])
                .unwrap(),
            BitfieldExtractS32 => {
                let a = self.cast(i, s[0]);
                let result = self.b.bit_field_s_extract(i, None, a, s[1], s[2]).unwrap();
                self.cast(u, result)
            }
            BitfieldInsert => self
                .b
                .bit_field_insert(u, None, s[0], s[1], s[2], s[3])
                .unwrap(),
            BitfieldReverse => self.b.bit_reverse(u, None, s[0]).unwrap(),
            BitCount => self.b.bit_count(u, None, s[0]).unwrap(),
            MinimumU32 | MaximumU32 | ClampU32 => {
                let op = match opcode {
                    MinimumU32 => spv::GlslStd450Op::UMin,
                    MaximumU32 => spv::GlslStd450Op::UMax,
                    _ => spv::GlslStd450Op::UClamp,
                };
                self.glsl(u, op, s)
            }
            MinimumS32 | MaximumS32 | ClampS32 | FindMSBS32 => {
                let values: Vec<_> = s.iter().map(|&word| self.cast(i, word)).collect();
                let op = match opcode {
                    MinimumS32 => spv::GlslStd450Op::SMin,
                    MaximumS32 => spv::GlslStd450Op::SMax,
                    ClampS32 => spv::GlslStd450Op::SClamp,
                    _ => spv::GlslStd450Op::FindSMsb,
                };
                let result = self.glsl(i, op, &values);
                self.cast(u, result)
            }
            FindLSB | FindMSBU32 => {
                let op = if opcode == FindLSB {
                    spv::GlslStd450Op::FindILsb
                } else {
                    spv::GlslStd450Op::FindUMsb
                };
                let result = self.glsl(i, op, s);
                self.cast(u, result)
            }
            AddF32 | MultiplyF32 | DivideF32 | ModuloF32 | NegateF32 => {
                let a = self.cast(f, s[0]);
                let result = if opcode == NegateF32 {
                    self.b.f_negate(f, None, a).unwrap()
                } else {
                    let b = self.cast(f, s[1]);
                    match opcode {
                        AddF32 => self.b.f_add(f, None, a, b),
                        ModuloF32 => self.b.f_mod(f, None, a, b),
                        MultiplyF32 => self.b.f_mul(f, None, a, b),
                        _ => self.b.f_div(f, None, a, b),
                    }
                    .unwrap()
                };
                self.b.decorate(result, spv::Decoration::NoContraction, []);
                self.cast(u, result)
            }
            ConvertS32ToF32 => {
                let a = self.cast(i, s[0]);
                let result = self.b.convert_s_to_f(f, None, a).unwrap();
                self.cast(u, result)
            }
            ConvertU32ToF32 => {
                let result = self.b.convert_u_to_f(f, None, s[0]).unwrap();
                self.cast(u, result)
            }
            ConvertF32ToS32 => {
                let a = self.cast(f, s[0]);
                let result = self.b.convert_f_to_s(i, None, a).unwrap();
                self.cast(u, result)
            }
            ConvertF32ToU32 => {
                let a = self.cast(f, s[0]);
                self.b.convert_f_to_u(u, None, a).unwrap()
            }
            PackF16 => {
                let a = self.cast(f, s[0]);
                let b = self.cast(f, s[1]);
                let vector = self.b.type_vector(f, 2);
                let packed = self.b.composite_construct(vector, None, [a, b]).unwrap();
                self.glsl(u, spv::GlslStd450Op::PackHalf2x16, &[packed])
            }
            UnpackF16Low | UnpackF16High => {
                let vector = self.b.type_vector(f, 2);
                let result = self.glsl(vector, spv::GlslStd450Op::UnpackHalf2x16, s);
                let lane = self
                    .b
                    .composite_extract(f, None, result, [u32::from(opcode == UnpackF16High)])
                    .unwrap();
                self.cast(u, lane)
            }
            AbsoluteF32
            | MinimumF32
            | MaximumF32
            | ClampF32
            | FusedMultiplyAddF32
            | CosineF32
            | SineF32
            | ExponentB2F32
            | LogarithmB2F32
            | ReciprocalSquareRootF32
            | SquareRootF32
            | RoundF32
            | FloorF32
            | CeilF32
            | TruncateF32 => {
                let values: Vec<_> = s.iter().map(|&word| self.cast(f, word)).collect();
                let [minimum, maximum, clamp] = self.minimum_maximum_clamp();
                let op = match opcode {
                    AbsoluteF32 => spv::GlslStd450Op::FAbs,
                    MinimumF32 => minimum,
                    MaximumF32 => maximum,
                    ClampF32 => clamp,
                    FusedMultiplyAddF32 => spv::GlslStd450Op::Fma,
                    CosineF32 => spv::GlslStd450Op::Cos,
                    SineF32 => spv::GlslStd450Op::Sin,
                    ExponentB2F32 => spv::GlslStd450Op::Exp2,
                    LogarithmB2F32 => spv::GlslStd450Op::Log2,
                    ReciprocalSquareRootF32 => spv::GlslStd450Op::InverseSqrt,
                    SquareRootF32 => spv::GlslStd450Op::Sqrt,
                    RoundF32 => spv::GlslStd450Op::RoundEven,
                    FloorF32 => spv::GlslStd450Op::Floor,
                    CeilF32 => spv::GlslStd450Op::Ceil,
                    _ => spv::GlslStd450Op::Trunc,
                };
                let result = self.glsl(f, op, &values);
                if opcode == FusedMultiplyAddF32 && self.exact_fused_multiply_add() {
                    self.b.decorate(result, spv::Decoration::NoContraction, []);
                }
                self.cast(u, result)
            }
            DotF16PairAddF32 => {
                let half = self.half_type();
                let pair = self.b.type_vector(half, 2);
                let words = [s[0], s[1]].map(|word| {
                    let word = self.cast(u, word);
                    self.b.bitcast(pair, None, word).unwrap()
                });
                let sum = self.cast(f, s[2]);
                let result = self.mixed_dot_product(f, words, sum);
                self.cast(u, result)
            }
            RoundF32ToHalf => {
                let value = self.cast(f, s[0]);
                let half = self.half_type();
                let rounded = self.b.f_convert(half, None, value).unwrap();
                let result = self.b.f_convert(f, None, rounded).unwrap();
                // Exact operations keep the driver from folding the pair
                // into its operand.
                for id in [rounded, result] {
                    self.b.decorate(id, spv::Decoration::NoContraction, []);
                }
                self.cast(u, result)
            }
            _ => unreachable!("unsupported opcode validated before emission"),
        };
        Some(word)
    }
}
