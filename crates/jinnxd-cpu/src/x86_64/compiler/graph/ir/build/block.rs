use super::*;

struct RoutedBranch {
    pc: u64,
    next: u64,
    mode: ExecutionMode,
    call: bool,
    branch: Branch,
    comparison: Option<flags::BranchComparison>,
    operands: Vec<Operand>,
    clobbers: PRegSet,
}

pub(super) struct BlockBuilder<'a> {
    graph: &'a mut Ir,
    policy: &'a BuildPolicy,
    builder: lower::Builder,
    block_index: usize,
    start: usize,
    routed_branch: Option<RoutedBranch>,
    return_predicate: Option<VReg>,
}

impl<'a> BlockBuilder<'a> {
    pub(super) fn new(
        graph: &'a mut Ir,
        policy: &'a BuildPolicy,
        index: usize,
        parameter_homes: &[lower::Home],
        entry_input: Option<(lower::Home, VReg)>,
    ) -> Self {
        let block_index = index + 1;
        let start = graph.nodes.len();
        let inputs = parameter_homes
            .iter()
            .copied()
            .zip(graph.blocks[block_index].params.iter().copied())
            .collect();
        let mut builder = if let Some(input) = entry_input {
            graph
                .locals
                .as_mut()
                .unwrap()
                .events
                .push((graph.nodes.len(), baseline::Event::Start));
            lower::Builder::with_locals(graph.values, policy.abi, input)
        } else {
            lower::Builder::with_homes(graph.values, inputs, policy.abi)
        };
        builder.native_memory = graph.native_memory.is_some();
        builder.precise_system_calls = policy.bounded;
        builder.configure_pinned(policy.pinned);
        if policy.linked && !policy.bounded {
            builder.reload_context_from_chain();
        }
        Self {
            graph,
            policy,
            builder,
            block_index,
            start,
            routed_branch: None,
            return_predicate: None,
        }
    }

    pub(super) fn build(mut self, block: &GuestBlock, indices: &HashMap<u64, Block>) {
        let segments = block_ranges(&block.instructions, self.policy.bounded);
        for (instruction_index, (pc, decoded)) in block.instructions.iter().enumerate() {
            let segment = segments
                .iter()
                .find(|(segment_start, _)| *segment_start == instruction_index);
            if !self.policy.linked || segment.is_some() {
                self.begin_segment(pc);
            }
            self.poll_back_edge(block, instruction_index, pc, decoded);
            let mut next = Some(decode::next(*pc, *decoded));
            if self.policy.linked
                && !self.policy.bounded
                && decoded.mode() != ExecutionMode::A64
                && decode::is_native_return(*decoded)
            {
                self.return_predicate = Some(self.builder.transfer_predicate(*decoded));
                self.graph.append_scalar(&mut self.builder);
            }
            if let Some(Instruction::Branch(branch)) = decoded.a64_fast() {
                next = self.lower_a64_branch(branch, pc, decoded, next);
            } else if self.policy.linked
                && !self.policy.bounded
                && decode::is_register_call(*decoded)
            {
                next = self.lower_a32_register_call(pc, decoded);
            } else if self.policy.linked
                && let Some((branch, predicate, call)) = self.builder.a32_branch(*decoded, *pc)
            {
                next = self.lower_a32_branch(branch, predicate, call, pc, decoded);
            } else if self.policy.linked
                && !self.policy.bounded
                && let crate::guest::Semantics::System(
                    crate::guest::system::SystemInstruction::Cache {
                        id: 0x5ba9,
                        register,
                    },
                ) = decoded.semantics()
            {
                let address = self.builder.invalidate_cache_address(register);
                self.graph.append_scalar(&mut self.builder);
                self.graph.nodes.push(Node {
                    operation: Operation::InvalidateCache,
                    operands: vec![Operand::reg_use(address)],
                    clobbers: crypto_call::clobbers(self.policy.abi),
                });
            } else if let Some(value) = decoded.a64_fast() {
                self.builder.instruction(value, *pc);
                self.graph.append_scalar(&mut self.builder);
            } else if let Some(guarded) = self
                .builder
                .guarded_memory(*decoded, *pc)
                .or_else(|| self.builder.guarded_crypto(*decoded))
                .or_else(|| self.builder.guarded_a32(*decoded, *pc))
                .or_else(|| self.builder.guarded_simd(*decoded, *pc))
                .or_else(|| self.builder.guarded_floating_a32(*decoded, *pc))
            {
                next = self.append_guarded(guarded, pc, decoded);
            } else if self.builder.guest_instruction(*decoded, *pc) {
                self.graph.append_scalar(&mut self.builder);
                next = (decoded.native_boundary() == NativeBoundary::Continue)
                    .then(|| decode::next(*pc, *decoded));
            } else {
                next = self.lower_native(pc, decoded);
            }
            let finished = segments.iter().find(|(segment_start, length)| {
                *segment_start + usize::from(*length) == instruction_index + 1
            });
            if !self.policy.linked || finished.is_some() {
                self.commit_segment(next);
            }
        }
        self.finish(block, indices);
    }

    fn begin_segment(&mut self, pc: &u64) {
        // Unbounded BlockStart only marks the accounting region.
        // Keep lazy context loads after this resume-entry marker.
        let snapshot = if self.policy.baseline && self.policy.linked {
            Vec::new()
        } else {
            self.builder.graph_snapshots(&self.graph.homes)
        };
        self.graph.append_scalar(&mut self.builder);
        self.graph.nodes.push(Node {
            operation: if self.policy.linked {
                Operation::BlockStart {
                    homes: Vec::new(),
                    pc: *pc,
                    poll: false,
                    nzcv: true,
                }
            } else {
                Operation::Checkpoint {
                    homes: Vec::new(),
                    pc: *pc,
                    poll: false,
                    nzcv: true,
                }
            },
            operands: snapshot_operands(&self.graph.homes, snapshot),
            clobbers: scratch(),
        });
    }

    fn poll_back_edge(
        &mut self,
        block: &GuestBlock,
        instruction_index: usize,
        pc: &u64,
        decoded: &DecodedInstruction,
    ) {
        // Ordinary backward branches poll; recursive call labels do not.
        if self.policy.linked
            && !self.policy.bounded
            && instruction_index + 1 == block.instructions.len()
            && !decode::is_call(*decoded)
            && block.successors.iter().any(|target| *target <= *pc)
        {
            let snapshot = self.builder.graph_snapshots(&self.graph.homes);
            self.graph.append_scalar(&mut self.builder);
            self.graph.nodes.push(Node {
                operation: Operation::Checkpoint {
                    homes: Vec::new(),
                    pc: *pc,
                    poll: true,
                    nzcv: true,
                },
                operands: snapshot_operands(&self.graph.homes, snapshot),
                clobbers: poll_clobbers(
                    self.policy.abi,
                    self.policy.optimization == Optimization::Optimized
                        && decoded.mode() == ExecutionMode::A64,
                ),
            });
        }
    }

    fn lower_a64_branch(
        &mut self,
        branch: Branch,
        pc: &u64,
        decoded: &DecodedInstruction,
        mut next: Option<u64>,
    ) -> Option<u64> {
        let (comparison, mut operands) = if let Branch::Conditional { condition, .. } = branch {
            let (comparison, values) = self.builder.branch_condition(condition);
            (
                comparison,
                values.into_iter().map(Operand::reg_use).collect::<Vec<_>>(),
            )
        } else {
            (
                None,
                branch_register(branch)
                    .map(|register| Operand::reg_use(self.builder.branch_input(register)))
                    .into_iter()
                    .collect(),
            )
        };
        if !self.policy.linked {
            operands.push(context_operand(self.builder.context()));
        }
        self.graph.append_scalar(&mut self.builder);
        let clobbers = if matches!(branch, Branch::Conditional { .. }) {
            [10].into_iter()
                .map(|register| PReg::new(register, RegClass::Int))
                .collect()
        } else {
            scratch()
        };
        if self.policy.linked
            && !self.policy.bounded
            && branch_link(branch)
            && !decode::is_recursive_call(self.graph.entry, *pc, *decoded)
        {
            let elide_flags = self.graph.call_flags.elides()
                && !crate::dispatch::call_flags::session().must_sync_call(*pc);
            self.builder.branch_link(*pc);
            if elide_flags {
                self.builder.discard_call_flags();
            }
            self.builder.flush_guest_call();
            self.push_guest_call(pc, decoded, branch, operands);
            if elide_flags {
                self.builder.initialize_dead_call_flags();
            }
            self.graph.append_scalar(&mut self.builder);
            next = Some(decode::next(*pc, *decoded));
        } else if self.policy.linked {
            self.routed_branch = Some(RoutedBranch {
                pc: *pc,
                next: decode::next(*pc, *decoded),
                mode: decoded.mode(),
                call: branch_link(branch),
                branch,
                comparison,
                operands,
                clobbers: scratch(),
            });
            next = None;
        } else {
            self.graph.nodes.push(Node {
                operation: Operation::Branch {
                    pc: *pc,
                    branch,
                    comparison,
                },
                operands,
                clobbers,
            });
        }
        if branch_link(branch)
            && (self.policy.bounded
                || !self.policy.linked
                || decode::is_recursive_call(self.graph.entry, *pc, *decoded))
        {
            self.builder.branch_link(*pc);
            self.graph.append_scalar(&mut self.builder);
        }
        if !self.policy.linked {
            next = None;
        }
        next
    }

    fn lower_a32_branch(
        &mut self,
        branch: Branch,
        predicate: Option<VReg>,
        call: bool,
        pc: &u64,
        decoded: &DecodedInstruction,
    ) -> Option<u64> {
        let operands: Vec<_> = predicate.into_iter().map(Operand::reg_use).collect();
        self.graph.append_scalar(&mut self.builder);
        if !self.policy.bounded
            && call
            && !decode::is_recursive_call(self.graph.entry, *pc, *decoded)
        {
            self.builder.flush();
            self.push_guest_call(pc, decoded, branch, operands);
            self.graph.append_scalar(&mut self.builder);
            Some(decode::next(*pc, *decoded))
        } else {
            self.routed_branch = Some(RoutedBranch {
                pc: *pc,
                next: decode::next(*pc, *decoded),
                mode: decoded.mode(),
                call,
                branch,
                comparison: None,
                operands,
                clobbers: scratch(),
            });
            None
        }
    }

    fn lower_a32_register_call(&mut self, pc: &u64, decoded: &DecodedInstruction) -> Option<u64> {
        let (branch, target) = self.builder.a32_register_call(*decoded, *pc);
        self.graph.append_scalar(&mut self.builder);
        self.builder.flush();
        self.push_guest_call(pc, decoded, branch, vec![Operand::reg_use(target)]);
        self.graph.append_scalar(&mut self.builder);
        Some(decode::next(*pc, *decoded))
    }

    fn push_guest_call(
        &mut self,
        pc: &u64,
        decoded: &DecodedInstruction,
        branch: Branch,
        mut operands: Vec<Operand>,
    ) {
        if !self.policy.baseline {
            operands.push(call_context(self.builder.context()));
        }
        self.graph.append_scalar(&mut self.builder);
        self.graph.nodes.push(Node {
            operation: Operation::GuestCall {
                pc: *pc,
                next: pc.wrapping_add(u64::from(decoded.size())),
                mode: decoded.mode(),
                branch,
            },
            operands,
            clobbers: guest_call_clobbers(),
        });
        self.builder.invalidate_guest_call();
    }

    fn append_guarded(
        &mut self,
        guarded: lower::GuardedInstruction,
        pc: &u64,
        decoded: &DecodedInstruction,
    ) -> Option<u64> {
        let lower::GuardedInstruction {
            predicate,
            mut body,
            homes,
            skipped,
            written,
        } = guarded;
        self.graph.append_scalar(&mut self.builder);
        let body_index = self.graph.blocks.len();
        let skip_index = body_index + 1;
        let merge_index = body_index + 2;
        for _ in 0..3 {
            self.graph.blocks.push(BasicBlock {
                range: InstRange::new(Inst::new(0), Inst::new(0)),
                params: vec![],
                successors: vec![],
                predecessors: vec![],
                arguments: vec![],
            });
        }
        self.graph.nodes.push(Node {
            operation: Operation::Predicate,
            operands: vec![Operand::reg_use(predicate)],
            clobbers: PRegSet::empty(),
        });
        self.graph.blocks[self.block_index].range =
            InstRange::new(Inst::new(self.start), Inst::new(self.graph.nodes.len()));
        self.graph.blocks[self.block_index].successors =
            vec![Block::new(body_index), Block::new(skip_index)];
        self.graph.blocks[self.block_index].arguments = if self.policy.baseline {
            vec![]
        } else {
            vec![vec![], vec![]]
        };
        self.append_guarded_body(&mut body, body_index, merge_index, written);
        self.append_guarded_skip(pc, decoded, skip_index, merge_index, skipped);
        self.start = self.graph.nodes.len();
        self.block_index = merge_index;
        if let Some(locals) = &mut self.graph.locals {
            locals
                .events
                .push((self.start, baseline::Event::Join(homes.clone())));
        }
        for home in homes {
            if self.policy.baseline {
                self.builder.merge_local(home);
                continue;
            }
            let value = VReg::new(self.builder.ir.values, home.class());
            self.builder.ir.values += 1;
            self.graph.blocks[merge_index].params.push(value);
            self.builder.merge_guarded_home(home, value);
        }
        self.builder.advance_it(*decoded);
        self.graph.append_scalar(&mut self.builder);
        (decoded.native_boundary() == NativeBoundary::Continue).then(|| decode::next(*pc, *decoded))
    }

    fn append_guarded_body(
        &mut self,
        body: &mut lower::Builder,
        body_index: usize,
        merge_index: usize,
        written: Vec<VReg>,
    ) {
        let body_start = self.graph.nodes.len();
        if let Some(locals) = &mut self.graph.locals {
            locals.events.push((body_start, baseline::Event::Fork));
        }
        self.graph.append_scalar(body);
        self.graph.nodes.push(Node {
            operation: Operation::Jump,
            operands: vec![],
            clobbers: PRegSet::empty(),
        });
        self.graph.blocks[body_index].range =
            InstRange::new(Inst::new(body_start), Inst::new(self.graph.nodes.len()));
        self.graph.blocks[body_index].successors = vec![Block::new(merge_index)];
        self.graph.blocks[body_index].arguments = if self.policy.baseline {
            vec![]
        } else {
            vec![written]
        };
    }

    fn append_guarded_skip(
        &mut self,
        pc: &u64,
        decoded: &DecodedInstruction,
        skip_index: usize,
        merge_index: usize,
        skipped: Vec<VReg>,
    ) {
        let skip_start = self.graph.nodes.len();
        if let Some(locals) = &mut self.graph.locals {
            locals.events.push((skip_start, baseline::Event::Restore));
        }
        let mut skip = self.builder.clone();
        skip.skipped_memory_pc(*decoded, *pc);
        self.graph.append_scalar(&mut skip);
        self.builder.ir.values = skip.ir.values;
        self.graph.nodes.push(Node {
            operation: Operation::Jump,
            operands: vec![],
            clobbers: PRegSet::empty(),
        });
        self.graph.blocks[skip_index].range =
            InstRange::new(Inst::new(skip_start), Inst::new(self.graph.nodes.len()));
        self.graph.blocks[skip_index].successors = vec![Block::new(merge_index)];
        self.graph.blocks[skip_index].arguments = if self.policy.baseline {
            vec![]
        } else {
            vec![skipped]
        };
    }

    fn lower_native(&mut self, pc: &u64, decoded: &DecodedInstruction) -> Option<u64> {
        self.builder.flush();
        let context = self.builder.context();
        self.graph.append_scalar(&mut self.builder);
        let tag = if let Some(event) = decoded.trap_event(*pc) {
            self.graph.events.push(event);
            self.graph.events.len() as u32
        } else {
            0
        };
        self.graph.nodes.push(Node {
            operation: Operation::Native {
                pc: *pc,
                decoded: *decoded,
                tag,
            },
            operands: vec![Operand::reg_fixed_use(
                context,
                PReg::new(11, RegClass::Int),
            )],
            clobbers: native_clobbers(*decoded, self.policy.abi, self.policy.linked),
        });
        self.builder.invalidate_native(*decoded);
        self.graph.append_scalar(&mut self.builder);
        (decoded.native_boundary() == NativeBoundary::Continue
            || matches!(
                decoded.trap_event(*pc),
                Some(GuestEvent::SupervisorCall { .. })
            ))
        .then(|| decode::next(*pc, *decoded))
    }

    fn commit_segment(&mut self, next: Option<u64>) {
        let operands = next
            .map(|_| context_operand(self.builder.context()))
            .into_iter()
            .collect();
        self.graph.append_scalar(&mut self.builder);
        self.graph.nodes.push(Node {
            operation: if self.policy.linked {
                Operation::BlockCommit { next }
            } else {
                Operation::Complete { next }
            },
            operands,
            clobbers: if next.is_some() {
                scratch()
            } else {
                PRegSet::empty()
            },
        });
    }

    fn finish(&mut self, block: &GuestBlock, indices: &HashMap<u64, Block>) {
        let elide_return_flags = self.graph.call_flags.elides()
            && self.routed_branch.as_ref().is_some_and(|route| {
                route.mode == ExecutionMode::A64
                    && block
                        .instructions
                        .last()
                        .is_some_and(|(_, decoded)| decode::is_native_return(*decoded))
                    && !crate::dispatch::call_flags::session().must_sync_return(route.pc)
            });
        if elide_return_flags {
            self.builder.discard_call_flags();
        }
        let values = self.builder.graph_snapshots(&self.graph.homes);
        self.graph.append_scalar(&mut self.builder);
        let targets: Vec<_> = block
            .successors
            .iter()
            .filter_map(|pc| indices.get(pc).map(|block| (*pc, *block)))
            .collect();
        self.graph.blocks[self.block_index].successors =
            targets.iter().map(|(_, block)| *block).collect();
        self.graph.blocks[self.block_index].arguments = if self.policy.baseline {
            Vec::new()
        } else {
            targets.iter().map(|_| values.clone()).collect()
        };
        if let Some(route) = self.routed_branch.take() {
            self.emit_routed_branch(block, route, values, targets, elide_return_flags);
        } else if self.falls_through(block, &targets) {
            self.graph.nodes.push(Node {
                operation: Operation::Jump,
                operands: vec![],
                clobbers: PRegSet::empty(),
            });
        } else {
            self.emit_exit(block, values, targets);
        }
        self.graph.blocks[self.block_index].range =
            InstRange::new(Inst::new(self.start), Inst::new(self.graph.nodes.len()));
    }

    fn emit_routed_branch(
        &mut self,
        block: &GuestBlock,
        route: RoutedBranch,
        values: Vec<VReg>,
        targets: Vec<(u64, Block)>,
        elide_return_flags: bool,
    ) {
        let RoutedBranch {
            pc,
            next,
            mode,
            call,
            branch,
            comparison,
            mut operands,
            clobbers,
        } = route;
        let returns = !self.policy.bounded
            && block
                .instructions
                .last()
                .is_some_and(|(_, decoded)| decode::is_native_return(*decoded));
        if returns && matches!(branch, Branch::Register { .. }) {
            operands[0] =
                Operand::reg_fixed_use_at_end(operands[0].vreg(), PReg::new(0, RegClass::Int));
        }
        // A branch between blocks of this unit publishes nothing; the context
        // is stored only in exit blocks.
        let internal = !call && internal_targets(pc, next, branch, &targets);
        let mut snapshot = snapshot_operands(&self.graph.homes, values);
        if elide_return_flags
            && let Some(slot) = self
                .graph
                .homes
                .iter()
                .position(|home| *home == lower::Home::Nzcv)
        {
            snapshot.remove(slot);
        }
        if !internal {
            operands.extend(snapshot);
        }
        self.graph.nodes.push(Node {
            operation: Operation::RouteBranch {
                homes: Vec::new(),
                pc,
                next,
                mode,
                call,
                returns,
                branch,
                comparison,
                nzcv: !elide_return_flags && !internal,
                targets,
            },
            operands,
            clobbers,
        });
    }

    fn falls_through(&self, block: &GuestBlock, targets: &[(u64, Block)]) -> bool {
        targets.len() == 1
            && block.instructions.last().is_none_or(|(_, value)| {
                if self.policy.linked {
                    value.native_boundary() == NativeBoundary::Continue
                        || !self.policy.bounded && decode::is_cache_invalidation(*value)
                        || !self.policy.bounded
                            && decode::is_host_call(*value)
                            && !decode::is_recursive_call(
                                self.graph.entry,
                                block.instructions.last().unwrap().0,
                                *value,
                            )
                } else {
                    !value.ends_block()
                }
            })
    }

    fn emit_exit(&mut self, block: &GuestBlock, values: Vec<VReg>, targets: Vec<(u64, Block)>) {
        let context = self.builder.context();
        self.graph.append_scalar(&mut self.builder);
        self.graph.nodes.push(Node {
            operation: Operation::ExitCheck {
                homes: Vec::new(),
                nzcv: true,
                returns: self.return_predicate.is_some(),
                addresses: targets.iter().map(|(pc, _)| *pc).collect(),
                // A register call is excluded: its guest call never sets the
                // call-taken slot, and its bounded native form leaves through
                // the mode and address checks as any other A32 branch does.
                call: self.policy.linked
                    && block.instructions.last().is_some_and(|(_, decoded)| {
                        decode::is_host_call(*decoded)
                            && !decode::is_register_call(*decoded)
                            && !matches!(decoded.a64_fast(), Some(Instruction::Branch(_)))
                            && !matches!(
                                decoded.semantics(),
                                crate::guest::Semantics::A32(
                                    crate::guest::a32::A32Instruction::Flow(
                                        crate::guest::a32::flow::Flow::Direct { .. }
                                    )
                                )
                            )
                    }),
                external: if self.policy.linked {
                    block
                        .instructions
                        .last()
                        .into_iter()
                        .flat_map(|(pc, decoded)| decode::external_keys(*pc, *decoded))
                        .filter_map(|key| {
                            self.graph
                                .targets
                                .iter()
                                .position(|target| *target == key)
                                .map(|index| index as u32)
                        })
                        .collect()
                } else {
                    vec![]
                },
            },
            operands: {
                debug_assert_eq!(values[0], context);
                let mut operands = snapshot_operands(&self.graph.homes, values);
                if let Some(predicate) = self.return_predicate {
                    operands.push(Operand::reg_use(predicate));
                }
                operands
            },
            clobbers: scratch(),
        });
        self.graph.nodes.push(Node {
            operation: Operation::Transfer { targets },
            operands: vec![context_operand(self.builder.context())],
            clobbers: scratch(),
        });
    }
}
