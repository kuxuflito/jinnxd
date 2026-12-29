use super::super::{address, baseline, decode, synchronization, vector_zero};
use super::*;
mod block;
use crate::x86_64::compiler::{a32, call_convention, crypto_call, flags};
use block::BlockBuilder;

#[derive(Clone, Copy)]
struct BuildPolicy {
    optimization: Optimization,
    linked: bool,
    bounded: bool,
    abi: crate::x86_64::Abi,
    baseline: bool,
    pinned: bool,
    a64: bool,
}

impl Ir {
    #[expect(
        clippy::too_many_arguments,
        reason = "construction consumes guest, platform and native publication policy"
    )]
    pub(in crate::x86_64::compiler::graph) fn build_policy_memory(
        entry: u64,
        blocks: &[GuestBlock],
        optimization: Optimization,
        linked: bool,
        bounded: bool,
        abi: crate::x86_64::Abi,
        native_memory: Option<jinnxd_memory::NativeMemoryView>,
        noticed: &[u64],
        polls: PollPublication,
    ) -> Self {
        let native_memory = native_memory.filter(|_| linked && !bounded);
        let a64 = blocks
            .first()
            .and_then(|block| block.instructions.first())
            .is_some_and(|(_, decoded)| decoded.mode() == ExecutionMode::A64);
        // Debugger mode keeps every call boundary's flags.
        let call_flags = if linked && !bounded && a64 && polls != PollPublication::Debugger {
            crate::dispatch::call_flags::Emission::current()
        } else {
            Default::default()
        };
        let baseline = optimization == Optimization::Baseline && !bounded;
        let pinned = linked
            && !bounded
            && optimization == Optimization::Optimized
            && call_convention::CONVENTION.enabled(abi)
            && a64;
        let policy = BuildPolicy {
            optimization,
            linked,
            bounded,
            abi,
            baseline,
            pinned,
            a64,
        };
        let homes = collect_homes(blocks, &policy, native_memory.is_some());
        let mut result = Self {
            entry,
            nodes: Vec::new(),
            blocks: Vec::new(),
            homes,
            mutable_homes: None,
            split_edges: Vec::new(),
            locals: baseline.then(baseline::Program::default),
            values: 0,
            events: Vec::new(),
            targets: Vec::new(),
            linked,
            bounded,
            polls,
            call_flags,
            native_memory,
        };
        let indices: HashMap<_, _> = blocks
            .iter()
            .enumerate()
            .map(|(i, block)| (block.pc, Block::new(i + 1)))
            .collect();
        if linked {
            result.targets = decode::symbolic_targets(entry, blocks);
        }
        let parameter_homes = result.homes.clone();
        result.initialize_blocks(&policy, &parameter_homes, blocks.len());
        let entry_input = result.initialize_entry(&indices, &policy);
        for (index, block) in blocks.iter().enumerate() {
            BlockBuilder::new(&mut result, &policy, index, &parameter_homes, entry_input)
                .build(block, &indices);
        }
        result.finish_construction(&policy, noticed);
        result
    }

    fn initialize_blocks(
        &mut self,
        policy: &BuildPolicy,
        parameter_homes: &[lower::Home],
        count: usize,
    ) {
        let baseline = policy.baseline;
        for index in 0..=count {
            let params = if index == 0 || baseline {
                Vec::new()
            } else {
                parameter_homes
                    .iter()
                    .map(|home| {
                        let value = VReg::new(self.values, home.class());
                        self.values += 1;
                        value
                    })
                    .collect()
            };
            self.blocks.push(BasicBlock {
                range: InstRange::new(Inst::new(0), Inst::new(0)),
                params,
                successors: Vec::new(),
                predecessors: Vec::new(),
                arguments: Vec::new(),
            });
        }
    }

    fn initialize_entry(
        &mut self,
        indices: &HashMap<u64, Block>,
        policy: &BuildPolicy,
    ) -> Option<(lower::Home, VReg)> {
        let BuildPolicy {
            abi,
            baseline,
            linked,
            bounded,
            pinned,
            optimization,
            a64,
        } = *policy;
        let entry = self.entry;
        let mut builder = lower::Builder::with_homes(self.values, HashMap::new(), abi);
        builder.configure_pinned(pinned);
        // The context arrives in the first argument register.
        let entry_context = builder.context();
        if linked && !bounded {
            builder.reload_context_from_chain();
            self.append_scalar(&mut builder);
            self.nodes.push(Node {
                operation: Operation::EntryPoll,
                operands: vec![Operand::reg_use(entry_context)],
                clobbers: poll_clobbers(abi, optimization == Optimization::Optimized && a64),
            });
        }
        if linked && !bounded && baseline {
            self.nodes.push(Node {
                operation: Operation::Heat,
                operands: vec![],
                clobbers: poll_clobbers(abi, false),
            });
        }
        let values = if baseline {
            vec![entry_context]
        } else {
            builder.graph_snapshots(&self.homes)
        };
        let entry_input = baseline.then(|| (self.homes[0], values[0]));
        self.append_scalar(&mut builder);
        if let Some(locals) = &mut self.locals {
            locals.events.push((
                self.nodes.len(),
                baseline::Event::Initialize {
                    context: entry_context,
                },
            ));
        }
        self.nodes.push(Node {
            operation: Operation::Jump,
            operands: vec![],
            clobbers: PRegSet::empty(),
        });
        self.blocks[0].range = InstRange::new(Inst::new(0), Inst::new(self.nodes.len()));
        self.blocks[0].successors = vec![indices[&entry]];
        self.blocks[0].arguments = if baseline { vec![] } else { vec![values] };
        entry_input
    }

    fn finish_construction(&mut self, policy: &BuildPolicy, noticed: &[u64]) {
        let BuildPolicy {
            baseline,
            linked,
            bounded,
            ..
        } = *policy;
        let postorder = if baseline {
            Some(baseline::materialize(self))
        } else {
            None
        };
        self.connect();
        if !baseline {
            self.split_critical_edges();
        }
        self.order_blocks(postorder);
        if linked {
            self.repair_loop_polls(bounded);
        }
        self.elide_internal_commits();
        if baseline {
            self.clean_local_nzcv();
        } else {
            self.clean_nzcv();
        }
        self.populate_snapshot_homes();
        self.optimize_construction(policy, noticed);
    }

    fn repair_loop_polls(&mut self, bounded: bool) {
        // Every cycle contains a retreating edge in reverse postorder.
        let mut headers: BTreeSet<_> = self
            .blocks
            .iter()
            .enumerate()
            .flat_map(|(index, block)| {
                block
                    .successors
                    .iter()
                    .filter(move |target| target.index() <= index)
                    .map(|target| target.index())
            })
            .collect();
        let mut pending: Vec<_> = headers.iter().copied().collect();
        while let Some(index) = pending.pop() {
            if !self.blocks[index].range.iter().any(|inst| {
                matches!(
                    self.nodes[inst.index()].operation,
                    Operation::BlockStart { .. }
                )
            }) {
                for successor in &self.blocks[index].successors {
                    if headers.insert(successor.index()) {
                        pending.push(successor.index());
                    }
                }
            }
        }
        for (index, block) in self.blocks.iter().enumerate() {
            let mut first = true;
            for inst in block.range.iter() {
                if let Operation::BlockStart { poll, .. } = &mut self.nodes[inst.index()].operation
                {
                    *poll = bounded && first && headers.contains(&index);
                    first = false;
                    if !bounded && !*poll {
                        self.nodes[inst.index()].operands.clear();
                    }
                }
            }
        }
    }

    fn elide_internal_commits(&mut self) {
        let linked = self.linked;
        // Internal fallthrough commits have no guest-PC store. Count updates,
        // when enabled, operate directly on the frame and need no register.
        for block in &self.blocks {
            let internal = linked
                && matches!(
                    self.nodes[block.range.last().index()].operation,
                    Operation::Jump
                );
            for inst in block.range.iter() {
                let node = &mut self.nodes[inst.index()];
                if let Operation::BlockCommit { next, .. } = &mut node.operation {
                    if internal {
                        *next = None;
                    }
                    if next.is_none() {
                        node.operands.clear();
                        node.clobbers = PRegSet::empty();
                    }
                }
            }
        }
    }

    fn populate_snapshot_homes(&mut self) {
        for node in &mut self.nodes {
            let nzcv = node.operation.snapshot_nzcv();
            let populated = node.operands.len() > node.operation.snapshot_prefix();
            let all = &self.homes;
            if let Some(homes) = node.operation.snapshot_homes_mut() {
                *homes = all
                    .iter()
                    .copied()
                    .filter(|home| populated && (nzcv || *home != lower::Home::Nzcv))
                    .collect();
            }
        }
    }

    fn optimize_construction(&mut self, policy: &BuildPolicy, noticed: &[u64]) {
        let BuildPolicy {
            optimization,
            baseline,
            pinned,
            abi,
            ..
        } = *policy;
        if optimization == Optimization::Optimized {
            self.fold();
            self.simplify();
            self.fold();
            vector_zero::run(self);
        }
        self.lower_operands();
        address::notice_stores(self, noticed);
        address::fold(self, abi);
        if optimization == Optimization::Optimized {
            synchronization::run(self, pinned, abi);
            self.fuse_integer_selects();
        }
        self.remove_dead_values();
        if !baseline {
            loop {
                let before = self.nodes.len()
                    + self
                        .blocks
                        .iter()
                        .map(|block| block.params.len())
                        .sum::<usize>();
                self.remove_dead_parameters();
                self.remove_dead_values();
                let after = self.nodes.len()
                    + self
                        .blocks
                        .iter()
                        .map(|block| block.params.len())
                        .sum::<usize>();
                if before == after {
                    break;
                }
            }
        }
        self.compact_events();
    }
}

fn collect_homes(
    blocks: &[GuestBlock],
    policy: &BuildPolicy,
    native_memory: bool,
) -> Vec<lower::Home> {
    let BuildPolicy {
        baseline,
        abi,
        bounded,
        linked,
        pinned,
        ..
    } = *policy;
    let mut homes = if baseline {
        Vec::new()
    } else {
        let mut probe = lower::Builder::new_for_abi(abi);
        probe.native_memory = native_memory;
        probe.precise_system_calls = bounded;
        for block in blocks {
            for (pc, decoded) in &block.instructions {
                if linked && probe.a32_branch(*decoded, *pc).is_some() {
                    continue;
                }
                if let Some(Instruction::Branch(branch)) = decoded.a64_fast() {
                    if let Some(register) = branch_register(branch) {
                        probe.branch_input(register);
                    }
                    if branch_link(branch) {
                        probe.branch_link(*pc);
                    }
                } else if let crate::guest::Semantics::System(
                    crate::guest::system::SystemInstruction::Cache {
                        id: 0x5ba9,
                        register,
                    },
                ) = decoded.semantics()
                {
                    probe.invalidate_cache_address(register);
                } else if let Some(value) = decoded.a64_fast() {
                    probe.instruction(value, *pc);
                } else {
                    probe.guest_instruction(*decoded, *pc);
                }
            }
        }
        probe.flush();
        probe
            .ir
            .nodes
            .iter()
            .filter_map(|node| match node.operation {
                Scalar::Store(offset) if offset == a32::pc_offset() => None,
                Scalar::Store8(offset)
                    if offset
                        == a32::relative(std::mem::offset_of!(crate::guest::GuestState, mode)) =>
                {
                    None
                }
                Scalar::Store(offset) | Scalar::Store32(offset) | Scalar::Store8(offset) => {
                    Some(lower::Home::Scalar(offset))
                }
                Scalar::StoreVector(offset) => Some(lower::Home::Vector(offset)),
                Scalar::PackedFlags(flags::Packed::Store) => Some(lower::Home::Nzcv),
                _ => None,
            })
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect()
    };
    if pinned {
        homes.extend(
            call_convention::CONVENTION
                .pinned_homes()
                .map(|(offset, _)| lower::Home::Scalar(offset)),
        );
        homes.sort_unstable();
        homes.dedup();
    }
    // The context pointer leads every snapshot: polls read the
    // synchronization counter through it and exits publish through it.
    homes.insert(0, lower::Home::Context);
    homes
}
