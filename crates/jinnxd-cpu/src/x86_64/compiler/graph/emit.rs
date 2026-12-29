mod atomic_rmw;
mod memory;
use super::super::super::{Abi, CompileError, NativeAssembler};
use super::super::encoding::{self, R10, R11, RAX, RDI, RSP, Size};
use super::super::{
    a32,
    backend::{self, Place},
    fp_mode,
    link::{ChainContext, ChainContextInputs, NativeReturnReason},
    native, unwind,
};
use super::{
    frame::Frame,
    ir::{Ir, Operation},
};
use crate::{
    a64::Branch,
    guest::{ExecutionMode, GuestState},
};
use dynasmrt::{DynasmApi, DynasmLabelApi, dynasm};
use regalloc2::{Block, Edit, InstOrEdit, Output};
use std::mem::offset_of;

const TAG: i32 = 32;
const CALL_TAKEN: i32 = TAG + 4;
/// The helper frame slot of the code pointer (`link::CodeContext`), which
/// helpers receive.
const CHAIN: i32 = native::CONTEXT_SLOT;
pub(super) const SPILLS: i32 = native::FRAME_SIZE;

/// Whether optimized System V A64 linked code keeps guest homes in context
/// registers and slots (`Plan::context_homes`).
pub(super) fn context_homes(
    ir: &Ir,
    abi: Abi,
    mode: ExecutionMode,
    optimization: super::super::Optimization,
) -> bool {
    cfg!(target_os = "linux")
        && optimization == super::super::Optimization::Optimized
        && matches!(abi, Abi::SystemV)
        && mode == ExecutionMode::A64
        && ir.linked
        && !ir.bounded
}

/// Whether a unit with context homes is entered through the register-passing
/// convention (`Plan::fast`).
pub(super) fn fast(context_homes: bool, abi: Abi) -> bool {
    context_homes && super::super::call_convention::CONVENTION.enabled(abi)
}

pub(super) fn generate(
    ir: &Ir,
    output: &Output,
    abi: Abi,
    mode: ExecutionMode,
    optimization: super::super::Optimization,
    bindings: Option<crate::dispatch::provider::NativeBindings>,
    layout: Frame,
) -> Result<(super::super::artifact::NativeImage, Plan), CompileError> {
    let spills = output
        .num_spillslots
        .checked_mul(8)
        .ok_or_else(|| CompileError::Allocation("spill frame overflow".into()))?;
    let scratch =
        super::super::simd_table::scratch(ir.nodes.iter().filter_map(
            |node| match node.operation {
                Operation::Scalar(operation) => Some(operation),
                _ => None,
            },
        ));
    let frame = u32::try_from(SPILLS as usize + ((spills + 15) & !15) + scratch as usize)
        .map_err(|_| CompileError::Allocation("spill frame overflow".into()))?;
    let mut blocks = Vec::new();
    for (index, _) in ir.blocks.iter().enumerate() {
        let mut block = Vec::new();
        for item in output.block_insts_and_edits(ir, Block::new(index)) {
            block.push(match item {
                InstOrEdit::Edit(Edit::Swap { a, b }) => Allocated::Swap {
                    a: Place::allocation(regalloc2::Allocation::reg(*a), a.class()),
                    b: Place::allocation(regalloc2::Allocation::reg(*b), b.class()),
                },
                InstOrEdit::Edit(Edit::Move { from, to }) => {
                    let (from, to) = Place::edit(*from, *to);
                    Allocated::Move { from, to }
                }
                InstOrEdit::Inst(inst)
                    if matches!(ir.nodes[inst.index()].operation, Operation::LocalCopy) =>
                {
                    continue;
                }
                InstOrEdit::Inst(inst) => Allocated::Node {
                    operation: ir.nodes[inst.index()].operation.clone(),
                    places: output
                        .inst_allocs(inst)
                        .iter()
                        .copied()
                        .zip(&ir.nodes[inst.index()].operands)
                        .map(|(place, operand)| Place::allocation(place, operand.vreg().class()))
                        .collect(),
                },
            });
        }
        blocks.push(block);
    }
    let cleanup = optimization == super::super::Optimization::Optimized;
    let empty_edges = if cleanup {
        let edges = super::move_cleanup::empty_edges(ir, &blocks);
        super::move_cleanup::run(ir, &mut blocks);
        edges
    } else {
        Vec::new()
    };
    let mut plan = Plan {
        entry: ir.entry,
        bindings,
        frame,
        layout,
        native_memory: ir.native_memory.clone(),
        checked_memory: false,
        accesses: Vec::new(),
        successors: ir
            .blocks
            .iter()
            .map(|block| block.successors.iter().map(|block| block.index()).collect())
            .collect(),
        blocks,
        targets: ir.targets.clone(),
        linked: ir.linked,
        bounded: ir.bounded,
        polls: ir.polls,
        call_flags: ir.call_flags,
        context_homes: context_homes(ir, abi, mode, optimization),
        static_limit: 0,
        epilogues: Vec::new(),
    };
    super::move_cleanup::prune_edges(&mut plan, &empty_edges);
    plan.frame = plan.spill_base(abi) + ((spills as u32 + 15) & !15) + scratch;
    let actions = if plan.context_homes {
        super::context_homes::analyze(&plan)
    } else {
        Vec::new()
    };
    plan.frame = super::super::frame::checked(plan.frame)?;
    let mut epilogues = Vec::new();
    let mut accesses = Vec::new();
    let image = super::super::artifact::collect(|| {
        let (bytes, ranges) = encode_body(&plan, abi, mode, Some(&actions), &mut accesses)?;
        epilogues = ranges;
        Ok(bytes)
    })?;
    plan.epilogues = epilogues;
    plan.accesses = accesses;
    Ok((image, plan))
}

#[derive(Clone)]
pub(super) enum Allocated {
    Swap {
        a: Place,
        b: Place,
    },
    Move {
        from: Place,
        to: Place,
    },
    Node {
        operation: Operation,
        places: Vec<Place>,
    },
}
#[derive(Clone)]
pub(super) struct Plan {
    pub entry: u64,
    pub bindings: Option<crate::dispatch::provider::NativeBindings>,
    pub frame: u32,
    pub layout: Frame,
    pub native_memory: Option<jinnxd_memory::NativeMemoryView>,
    pub(super) checked_memory: bool,
    pub(super) accesses: Vec<jinnxd_memory::NativeMemoryAccess>,
    pub successors: Vec<Vec<usize>>,
    pub blocks: Vec<Vec<Allocated>>,
    pub targets: Vec<(u64, ExecutionMode)>,
    pub linked: bool,
    pub bounded: bool,
    pub polls: super::ir::PollPublication,
    pub call_flags: crate::dispatch::call_flags::Emission,
    pub context_homes: bool,
    pub static_limit: u32,
    pub epilogues: Vec<unwind::Epilogue>,
}

impl Plan {
    fn call_area(&self) -> u32 {
        self.layout.area()
    }
    pub(super) fn fast(&self, abi: Abi) -> bool {
        fast(self.context_homes, abi)
    }
    pub(super) fn used_registers(&self, abi: Abi) -> u32 {
        if self.fast(abi) {
            0
        } else {
            used_registers(&self.blocks, abi)
        }
    }
    pub(super) fn spill_base(&self, abi: Abi) -> u32 {
        super::super::frame::spill_base(abi, self.call_area(), self.used_registers(abi))
    }
    pub(super) fn saves(&self, abi: Abi) -> Vec<super::super::frame::Save> {
        super::super::frame::description(
            abi,
            self.call_area(),
            self.used_registers(abi),
            self.frame,
        )
    }
}

#[expect(
    clippy::useless_conversion,
    reason = "dynasm converts register operands to their own type"
)]
fn encode_body(
    plan: &Plan,
    abi: Abi,
    mode: ExecutionMode,
    prepared: Option<&[super::context_homes::Homes]>,
    accesses: &mut Vec<jinnxd_memory::NativeMemoryAccess>,
) -> Result<(Vec<u8>, Vec<unwind::Epilogue>), CompileError> {
    let _flags = super::super::flags::ContextScope::new(mode == ExecutionMode::A64);
    let reconstructed;
    let home_actions = if let Some(actions) = prepared {
        actions
    } else {
        reconstructed = if plan.context_homes {
            super::context_homes::analyze(plan)
        } else {
            Vec::new()
        };
        &reconstructed
    };
    let empty_homes = super::context_homes::Homes::default();
    let frame = plan.frame;
    let spills = plan.spill_base(abi) as i32;
    let used = plan.used_registers(abi);
    let mut epilogues = Vec::new();
    let mut asm = NativeAssembler::new(0);
    super::super::frame::allocate(&mut asm, frame);
    super::super::frame::save(&mut asm, abi, plan.call_area(), used);
    let guard_bailout = asm.new_dynamic_label();
    super::super::stack_guard::emit_entry(
        &mut asm,
        encoding::first_argument(abi),
        plan.entry,
        guard_bailout,
    );
    if plan.layout == Frame::Helper {
        match abi {
            Abi::SystemV => encoding::store(&mut asm, Size::Qword, RSP, CHAIN, RDI),
            Abi::Windows => encoding::store(&mut asm, Size::Qword, RSP, CHAIN, 1),
        }
    }
    if plan.blocks.iter().flatten().any(|item| match item {
        Allocated::Node {
            operation: Operation::ExitCheck { .. },
            ..
        } => true,
        Allocated::Node {
            operation: Operation::Native { decoded, .. },
            ..
        } => decoded.trap_event(0).is_some(),
        _ => false,
    }) {
        encoding::store_immediate(&mut asm, Size::Dword, RSP, TAG, 0);
    }
    if plan.blocks.iter().flatten().any(|item| {
        matches!(
            item,
            Allocated::Node {
                operation: Operation::ExitCheck { call: true, .. },
                ..
            }
        )
    }) {
        encoding::store_immediate(&mut asm, Size::Byte, RSP, CALL_TAKEN, 0);
    }
    let labels: Vec<_> = (0..plan.blocks.len())
        .map(|_| asm.new_dynamic_label())
        .collect();
    let exits = Exits::new(&mut asm, plan.targets.len());
    let mut cold_system = Vec::new();
    let mut cold_alignment = Vec::new();
    let mut noticed_stores = Vec::new();
    let notices = plan
        .native_memory
        .as_ref()
        .and_then(jinnxd_memory::NativeMemoryView::notice_tables);
    let mut cold_polls = Vec::new();
    let mut position = 0;
    // The body's final jump to an exit, dropped when that exit follows it.
    let mut tail = None;
    for (block_index, block) in plan.blocks.iter().enumerate() {
        dynasm!(asm; .arch x64; =>labels[block_index]);
        let last_block = block_index + 1 == plan.blocks.len();
        for (item_index, item) in block.iter().enumerate() {
            let context_homes = home_actions.get(position).unwrap_or(&empty_homes);
            position += 1;
            if context_homes.omit {
                continue;
            }
            match item {
                Allocated::Swap { a, b } => emit_swap(&mut asm, *a, *b),
                Allocated::Move { from, to } => {
                    if context_homes.spill {
                        continue;
                    }
                    if let Some((address, offset)) = context_homes.store {
                        let base = context_address(&mut asm, address, spills);
                        match from {
                            Place::Register(register) => {
                                encoding::store(&mut asm, Size::Qword, base, offset, *register)
                            }
                            Place::VectorRegister(register) => {
                                encoding::store_vector(&mut asm, base, offset, *register)
                            }
                            _ => unreachable!("context spill has a register source"),
                        }
                        continue;
                    }
                    if let Some((address, offset)) = context_homes.loads.get(&(position - 1)) {
                        let base = context_address(&mut asm, *address, spills);
                        match to {
                            Place::Register(register) => {
                                encoding::load(&mut asm, Size::Qword, *register, base, *offset)
                            }
                            Place::VectorRegister(register) => {
                                encoding::load_vector(&mut asm, *register, base, *offset)
                            }
                            _ => unreachable!("spill reload has a register destination"),
                        }
                    } else {
                        emit_move(&mut asm, *from, *to, spills);
                    }
                }
                Allocated::Node { operation, places } => {
                    match operation {
                        Operation::LocalCopy => unreachable!("unallocated local copy"),
                        Operation::GuestCall {
                            pc,
                            next,
                            mode,
                            branch,
                        } => {
                            emit_guest_call(
                                &mut asm, *pc, *next, *mode, *branch, places, plan, abi, &exits,
                            )?;
                        }
                        Operation::SystemRead {
                            pc,
                            frequency,
                            homes,
                        } => {
                            if plan.bounded {
                                let failed = asm.new_dynamic_label();
                                snapshot(
                                    &mut asm,
                                    homes,
                                    &places[1..],
                                    spills,
                                    &super::context_homes::Homes::default(),
                                    plan.layout,
                                );
                                home_pc(&mut asm, *pc, plan.layout);
                                super::super::system::inputs::emit_allocated(
                                    &mut asm, *pc, *frequency, abi, failed,
                                );
                                cold_system.push((failed, *pc, homes, &places[1..]));
                            } else {
                                debug_assert!(homes.is_empty());
                                super::super::system::inputs::emit_native(
                                    &mut asm, *frequency, abi,
                                );
                            }
                        }
                        Operation::InvalidateCache => {
                            let address = integer_register(places[0]);
                            match abi {
                                Abi::SystemV => dynasm!(asm; .arch x64
                                    ; mov rdx, Rq(address); mov esi, 3; xor ecx, ecx),
                                Abi::Windows => dynasm!(asm; .arch x64
                                    ; mov r8, Rq(address); mov edx, 3; xor r9d, r9d),
                            }
                            emit_kernel_callback(
                                &mut asm,
                                plan.layout,
                                abi,
                                false,
                                false,
                                plan.fast(abi),
                                exits.control.target(),
                            );
                        }
                        Operation::Heat => emit_heat(&mut asm, plan.entry, mode, abi),
                        Operation::EntryPoll => {
                            synchronization_poll(
                                &mut asm,
                                integer_register(places[0]),
                                plan.entry,
                                (&[], &[]),
                                context_homes,
                                &mut cold_polls,
                            );
                        }
                        Operation::Scalar(super::super::ir::Operation::ContextLoad) => {
                            load_context(&mut asm, integer_register(places[0]), plan.layout);
                        }
                        Operation::Scalar(super::super::ir::Operation::MemoryBase) => {
                            let base = plan
                                .native_memory
                                .as_ref()
                                .expect("native memory capability")
                                .base();
                            let register = integer_register(places[0]);
                            super::super::artifact::record_symbol(
                                asm.offset().0 + 2,
                                super::super::artifact::symbols::Address::new(
                                    base,
                                    super::super::artifact::symbols::Symbol::MemoryBase,
                                ),
                            );
                            dynasm!(asm; .arch x64; mov Rq(register), QWORD base as i64);
                        }
                        Operation::Scalar(
                            operation @ (super::super::ir::Operation::GuestAccess { .. }
                            | super::super::ir::Operation::GuestExclusiveStore {
                                ..
                            }),
                        ) => {
                            memory::emit(
                                &mut asm,
                                *operation,
                                places,
                                abi,
                                accesses,
                                &mut noticed_stores,
                                notices.as_ref(),
                            );
                        }
                        Operation::Scalar(
                            operation @ super::super::ir::Operation::GuestAtomicRmw { .. },
                        ) => {
                            atomic_rmw::emit(
                                &mut asm,
                                *operation,
                                places,
                                abi,
                                accesses,
                                &mut cold_alignment,
                            );
                        }
                        Operation::Scalar(operation) => {
                            let registers: Vec<_> = places
                                .iter()
                                .map(|value| match value {
                                    Place::Register(register) | Place::VectorRegister(register) => {
                                        *register
                                    }
                                    Place::Stack(_) | Place::VectorStack(_) => {
                                        unreachable!("scalar operands require registers")
                                    }
                                })
                                .collect();
                            if matches!(operation, super::super::ir::Operation::Inline { .. }) {
                                register_file(&mut asm, places[0]);
                            }
                            backend::emit_node(&mut asm, *operation, &registers, frame);
                        }
                        Operation::Checkpoint {
                            pc, poll, homes, ..
                        }
                        | Operation::BlockStart {
                            pc, poll, homes, ..
                        } => {
                            if *poll && !plan.bounded {
                                // The snapshot leads with the context; the cold
                                // path publishes through a reloaded copy of it,
                                // saving the scratch registers it uses.
                                debug_assert_eq!(homes[0], super::super::lower::Home::Context);
                                synchronization_poll(
                                    &mut asm,
                                    integer_register(places[0]),
                                    *pc,
                                    (&homes[1..], &places[1..]),
                                    context_homes,
                                    &mut cold_polls,
                                );
                            }
                        }
                        Operation::Branch {
                            pc,
                            branch,
                            comparison,
                        } => {
                            if matches!(
                                branch,
                                Branch::Direct { link: true, .. }
                                    | Branch::Register { link: true, .. }
                            ) {
                                encoding::store_immediate(&mut asm, Size::Byte, RSP, CALL_TAKEN, 1);
                            }
                            emit_branch(&mut asm, *branch, *pc, places, *comparison)
                        }
                        Operation::Native { pc, decoded, tag } => {
                            let failed = asm.new_dynamic_label();
                            let done = asm.new_dynamic_label();
                            if decoded.native_boundary() == crate::guest::NativeBoundary::Flow {
                                // The same predicate as native::emit is sampled
                                // before that instruction advances Thumb IT.
                                a32::predicate(&mut asm, decoded.mode(), decoded.condition());
                                encoding::store(&mut asm, Size::Byte, RSP, CALL_TAKEN, 8);
                            }
                            register_file(&mut asm, places[0]);
                            native::emit(
                                &mut asm,
                                *decoded,
                                *pc,
                                abi,
                                failed,
                                native::TrapMarker {
                                    offset: TAG,
                                    tag: *tag,
                                },
                                !plan.linked
                                    || decoded.native_boundary()
                                        != crate::guest::NativeBoundary::Continue,
                            );
                            // Only helper calls branch to `failed`; compact frames
                            // contain none.
                            if native::uses_helper(*decoded, abi) {
                                debug_assert!(plan.layout == Frame::Helper);
                                dynasm!(asm; .arch x64; jmp =>done; =>failed);
                                dynasm!(asm; .arch x64; jmp =>exits.failure.target(); =>done);
                            }
                            if let Some(event) = decoded.trap_event(*pc) {
                                let skipped = asm.new_dynamic_label();
                                // A32 predication sets the marker only for an executed trap.
                                encoding::compare_immediate(&mut asm, Size::Dword, RSP, TAG, 0);
                                dynasm!(asm; .arch x64; je =>skipped);
                                let (kind, address, value) = match event {
                                    crate::guest::GuestEvent::SupervisorCall {
                                        address,
                                        immediate,
                                    } => (0, address, immediate),
                                    crate::guest::GuestEvent::Breakpoint { address, immediate } => {
                                        (1, address, immediate)
                                    }
                                    crate::guest::GuestEvent::Undefined { address, word } => {
                                        (2, address, word)
                                    }
                                    crate::guest::GuestEvent::InvalidateCacheLine { .. } => {
                                        unreachable!()
                                    }
                                };
                                match abi {
                                    Abi::SystemV => {
                                        dynasm!(asm; .arch x64; mov esi, kind; mov ecx, value as i32);
                                        backend::move_immediate(&mut asm, 2, address);
                                    }
                                    Abi::Windows => {
                                        dynasm!(asm; .arch x64; mov edx, kind; mov r9d, value as i32);
                                        backend::move_immediate(&mut asm, 8, address);
                                    }
                                }
                                emit_kernel_callback(
                                    &mut asm,
                                    plan.layout,
                                    abi,
                                    false,
                                    true,
                                    plan.fast(abi),
                                    exits.control.target(),
                                );
                                encoding::store_immediate(&mut asm, Size::Dword, RSP, TAG, 0);
                                dynasm!(asm; .arch x64; =>skipped);
                            }
                        }
                        Operation::Complete { next } | Operation::BlockCommit { next, .. } => {
                            if let Some(pc) = next {
                                let context = integer_register(places[0]);
                                let offset = a32::pc_offset();
                                encoding::store_address(&mut asm, context, offset, *pc, R10);
                            }
                        }
                        Operation::Predicate => {
                            let predicate = integer_register(places[0]);
                            let taken = plan.successors[block_index][0];
                            let skipped = plan.successors[block_index][1];
                            dynasm!(asm; .arch x64; test Rq(predicate), Rq(predicate));
                            if taken == block_index + 1 {
                                dynasm!(asm; .arch x64; jz =>labels[skipped]);
                            } else {
                                dynasm!(asm; .arch x64; jnz =>labels[taken]);
                                if skipped != block_index + 1 {
                                    dynasm!(asm; .arch x64; jmp =>labels[skipped]);
                                }
                            }
                        }
                        Operation::Jump => {
                            let target = plan.successors[block_index][0];
                            if target != block_index + 1 {
                                dynasm!(asm; .arch x64; jmp =>labels[target]);
                            }
                        }
                        Operation::ExitCheck {
                            homes,
                            nzcv: _,
                            addresses,
                            external: indices,
                            call,
                            returns,
                        } => {
                            // The snapshot leads with the context.
                            let context = integer_register(places[0]);
                            let leave = asm.new_dynamic_label();
                            let resume = asm.new_dynamic_label();
                            encoding::compare_immediate(&mut asm, Size::Dword, RSP, TAG, 0);
                            dynasm!(asm; .arch x64; jne =>leave);
                            if *returns {
                                let predicate = integer_register(*places.last().unwrap());
                                dynasm!(asm; .arch x64; test Rq(predicate), Rq(predicate); jne =>leave);
                            } else if *call {
                                encoding::compare_immediate(
                                    &mut asm,
                                    Size::Byte,
                                    RSP,
                                    CALL_TAKEN,
                                    0,
                                );
                                dynasm!(asm; .arch x64; jne =>leave);
                            }
                            let mode_offset = a32::relative(offset_of!(GuestState, mode));
                            encoding::compare_immediate(
                                &mut asm,
                                Size::Byte,
                                context,
                                mode_offset,
                                mode as i32,
                            );
                            dynasm!(asm; .arch x64; jne =>leave);
                            let pc_offset = a32::pc_offset();
                            for pc in addresses {
                                compare_address(&mut asm, context, pc_offset, *pc);
                                dynasm!(asm; .arch x64; je =>resume);
                            }
                            dynasm!(asm; .arch x64; =>leave);
                            snapshot(&mut asm, homes, places, spills, context_homes, plan.layout);
                            encoding::compare_immediate(&mut asm, Size::Dword, RSP, TAG, 0);
                            dynasm!(asm; .arch x64; jne =>exits.event.target());
                            if *returns {
                                dynasm!(asm; .arch x64; jmp =>exits.unit.target());
                            } else if plan.linked && !plan.bounded {
                                for index in indices {
                                    let (pc, target_mode) =
                                        *plan.targets.get(*index as usize).ok_or_else(|| {
                                            CompileError::Artifact(
                                                "invalid native target index".into(),
                                            )
                                        })?;
                                    let next = asm.new_dynamic_label();
                                    encoding::compare_immediate(
                                        &mut asm,
                                        Size::Byte,
                                        context,
                                        mode_offset,
                                        target_mode as i32,
                                    );
                                    dynasm!(asm; .arch x64; jne =>next);
                                    compare_address(&mut asm, context, pc_offset, pc);
                                    dynasm!(asm; .arch x64; je =>exits.external[*index as usize].target(); =>next);
                                }
                                dynasm!(asm; .arch x64; jmp =>exits.dynamic_reload.target());
                            } else {
                                dynasm!(asm; .arch x64; jmp =>exits.unit.target());
                            }
                            dynasm!(asm; .arch x64; =>resume);
                        }
                        Operation::RouteBranch {
                            homes,
                            pc,
                            next,
                            mode,
                            call,
                            returns,
                            branch,
                            comparison,
                            nzcv: _,
                            targets,
                        } => {
                            let operand_count = comparison.map_or_else(
                                || usize::from(!matches!(branch, Branch::Direct { .. })),
                                |value| value.inputs(),
                            );
                            let values = &places[operand_count..];
                            if !*call
                                && internal_branch(
                                    &mut asm,
                                    *pc,
                                    *next,
                                    *branch,
                                    *comparison,
                                    &places[..operand_count],
                                    targets,
                                    &labels,
                                    block_index + 1,
                                )
                            {
                                continue;
                            }
                            let taken = asm.new_dynamic_label();
                            let register = || match places[0] {
                                Place::Register(r) => r,
                                _ => unreachable!(),
                            };
                            let (target, conditional) = match *branch {
                                Branch::Direct { offset, .. } => {
                                    (Some(pc.wrapping_add_signed(offset)), false)
                                }
                                Branch::Register { .. } => {
                                    let r = register();
                                    if !returns {
                                        dynasm!(asm; .arch x64; mov r10, Rq(r));
                                    }
                                    (None, false)
                                }
                                Branch::Conditional { offset, condition } => {
                                    if let Some(comparison) = comparison {
                                        let other = asm.new_dynamic_label();
                                        let registers: Vec<_> = places[..operand_count]
                                            .iter()
                                            .map(|place| match place {
                                                Place::Register(r) | Place::VectorRegister(r) => *r,
                                                _ => unreachable!("comparison register"),
                                            })
                                            .collect();
                                        super::super::flags::branch(
                                            &mut asm,
                                            *comparison,
                                            &registers,
                                            taken,
                                            other,
                                        );
                                        dynasm!(asm; .arch x64; =>other);
                                    } else {
                                        let r = register();
                                        encoding::test(&mut asm, Size::Byte, r, r);
                                        dynasm!(asm; .arch x64; jnz =>taken);
                                    }
                                    let _ = condition;
                                    (Some(pc.wrapping_add_signed(offset)), true)
                                }
                                Branch::Compare {
                                    offset,
                                    width,
                                    nonzero,
                                    ..
                                } => {
                                    let r = register();
                                    encoding::test(&mut asm, width.into(), r, r);
                                    if nonzero {
                                        dynasm!(asm; .arch x64; jnz =>taken);
                                    } else {
                                        dynasm!(asm; .arch x64; jz =>taken);
                                    }
                                    (Some(pc.wrapping_add_signed(offset)), true)
                                }
                                Branch::Test {
                                    offset,
                                    bit,
                                    nonzero,
                                    ..
                                } => {
                                    let r = register();
                                    dynasm!(asm; .arch x64; bt Rq(r), bit as i8);
                                    if nonzero {
                                        dynasm!(asm; .arch x64; jc =>taken);
                                    } else {
                                        dynasm!(asm; .arch x64; jnc =>taken);
                                    }
                                    (Some(pc.wrapping_add_signed(offset)), true)
                                }
                            };
                            if conditional {
                                let exit = route_target(
                                    &mut asm,
                                    *pc,
                                    Some(*next),
                                    *mode,
                                    false,
                                    false,
                                    targets,
                                    (homes, values),
                                    plan,
                                    abi,
                                    &labels,
                                    &exits,
                                    spills,
                                    context_homes,
                                    &mut epilogues,
                                );
                                jump_to(&mut asm, exit);
                                dynasm!(asm; .arch x64; =>taken);
                            }
                            let exit = route_target(
                                &mut asm,
                                *pc,
                                target,
                                *mode,
                                *call,
                                *returns,
                                targets,
                                (homes, values),
                                plan,
                                abi,
                                &labels,
                                &exits,
                                spills,
                                context_homes,
                                &mut epilogues,
                            );
                            if last_block && item_index + 1 == block.len() {
                                tail = exit;
                            } else {
                                jump_to(&mut asm, exit);
                            }
                        }
                        Operation::Transfer { targets } => {
                            let context = integer_register(places[0]);
                            let pc_offset = a32::pc_offset();
                            // The preceding exit check resumed here only for one of
                            // these addresses, so the last needs no compare.
                            let Some(((_, last), rest)) = targets.split_last() else {
                                dynasm!(asm; .arch x64; jmp =>exits.unit.target());
                                continue;
                            };
                            for (pc, destination) in rest {
                                compare_address(&mut asm, context, pc_offset, *pc);
                                dynasm!(asm; .arch x64; je =>labels[destination.index()]);
                            }
                            if last.index() != block_index + 1 {
                                dynasm!(asm; .arch x64; jmp =>labels[last.index()]);
                            }
                        }
                    }
                }
            }
        }
    }
    for (index, label) in exits.external.iter().enumerate() {
        if label.used() {
            bind(&mut asm, &mut tail, label.label);
            emit_tail_jump(
                &mut asm,
                Some(plan.targets[index].0),
                plan,
                abi,
                &mut epilogues,
            )?;
        }
    }
    if exits.dynamic_reload.used() {
        bind(&mut asm, &mut tail, exits.dynamic_reload.label);
        let context = plan.layout.chain_base(&mut asm, R11);
        encoding::load(&mut asm, Size::Qword, R10, context, a32::pc_offset());
        exits.dynamic.target();
    }
    if exits.dynamic.used() {
        bind(&mut asm, &mut tail, exits.dynamic.label);
        emit_tail_jump(&mut asm, None, plan, abi, &mut epilogues)?;
    }
    for (failed, pc, homes, places) in cold_system {
        bind(&mut asm, &mut tail, failed);
        // Without a leading context, the snapshot loads it from the chain.
        // Sparse homes retain architectural identities alongside their operands.
        snapshot(
            &mut asm,
            homes,
            places,
            spills,
            &super::context_homes::Homes::default(),
            plan.layout,
        );
        let context = plan.layout.chain_base(&mut asm, R11);
        let offset = a32::pc_offset();
        encoding::store_address(&mut asm, context, offset, pc, R10);
        dynasm!(asm; .arch x64; jmp =>exits.system_failure.target());
    }
    for failure in cold_alignment {
        bind(&mut asm, &mut tail, failure.label);
        atomic_rmw::emit_alignment_failure(&mut asm, &failure, plan.layout, abi, &exits);
    }
    memory::emit_noticed_stores(
        &mut asm,
        &mut tail,
        noticed_stores,
        notices.as_ref(),
        abi,
        accesses,
    );
    if !accesses.is_empty() {
        jump_to(&mut asm, tail.take());
        // Fault handlers enter only here, in the faulting instruction's existing
        // frame. Each linked caller then returns through its own ordinary RET.
        let landing = asm.offset().0 as u32;
        for access in accesses.iter_mut() {
            access.landing = landing;
        }
        exit_with(&mut asm, plan.layout, NativeReturnReason::Fault, &exits);
    }
    if exits.failure.used() {
        bind(&mut asm, &mut tail, exits.failure.label);
        exits.system_failure.target();
    }
    if exits.system_failure.used() {
        bind(&mut asm, &mut tail, exits.system_failure.label);
        encoding::store_immediate(&mut asm, Size::Dword, RSP, TAG, -1);
        exit_with(&mut asm, plan.layout, NativeReturnReason::Fault, &exits);
    }
    if exits.event.used() {
        bind(&mut asm, &mut tail, exits.event.label);
        exit_with(&mut asm, plan.layout, NativeReturnReason::Event, &exits);
    }
    let polls = cold_polls.len();
    if polls > 0 {
        jump_to(&mut asm, tail.take());
    }
    for (index, poll) in cold_polls.into_iter().enumerate() {
        poll.emit(
            &mut asm,
            plan,
            abi,
            spills,
            &exits.control,
            index + 1 == polls,
        );
    }
    if exits.control.used() {
        bind(&mut asm, &mut tail, exits.control.label);
        let reason = crate::x86_64::compiler::layout::chain(offset_of!(ChainContext, reason));
        let chain = plan.layout.chain_base(&mut asm, R10);
        encoding::store_immediate(
            &mut asm,
            Size::Dword,
            chain,
            reason,
            NativeReturnReason::Control as i32,
        );
        exits.exit.target();
    }
    if exits.exit.used() {
        // Exceptional exits return the stop address 0, which no call continuation equals, so each
        // caller returns in turn.
        bind(&mut asm, &mut tail, exits.exit.label);
        encoding::zero(&mut asm, RAX);
        let returned = exits.returned.target();
        // Without the unit block, the return path follows directly.
        if exits.unit.used() {
            dynasm!(asm; .arch x64; jmp =>returned);
        }
    }
    if exits.unit.used() {
        bind(&mut asm, &mut tail, exits.unit.label);
        let chain = plan.layout.chain_base(&mut asm, RAX);
        encoding::load(
            &mut asm,
            Size::Qword,
            RAX,
            chain,
            super::super::layout::state(offset_of!(GuestState, pc)),
        );
        exits.returned.target();
    }
    if exits.returned.used() {
        bind(&mut asm, &mut tail, exits.returned.label);
        let chain = plan.layout.chain_base(&mut asm, R10);
        emit_return(&mut asm, plan, abi, chain, &mut epilogues);
    }
    bind(&mut asm, &mut tail, guard_bailout);
    super::super::frame::restore(&mut asm, abi, plan.call_area(), used);
    encoding::release_stack(&mut asm, frame);
    let restored = asm.offset().0;
    dynasm!(asm; .arch x64; ret);
    epilogues.push(unwind::Epilogue {
        restored,
        end: asm.offset().0,
    });
    Ok((asm.finalize().map_err(CompileError::Assembly)?, epilogues))
}

/// A cold label emitted only when some branch refers to it.
struct ColdLabel {
    label: dynasmrt::DynamicLabel,
    used: std::cell::Cell<bool>,
}
impl ColdLabel {
    fn new(asm: &mut NativeAssembler) -> Self {
        Self {
            label: asm.new_dynamic_label(),
            used: std::cell::Cell::new(false),
        }
    }
    /// The label as a branch target; the label is then emitted.
    fn target(&self) -> dynasmrt::DynamicLabel {
        self.used.set(true);
        self.label
    }
    fn used(&self) -> bool {
        self.used.get()
    }
}

/// The unit's shared exit paths, emitted after the body.
struct Exits {
    /// Normal completion: returns the published PC.
    unit: ColdLabel,
    /// Returns RAX to the caller.
    returned: ColdLabel,
    /// Exceptional completion after the chain reason is set.
    exit: ColdLabel,
    failure: ColdLabel,
    system_failure: ColdLabel,
    event: ColdLabel,
    control: ColdLabel,
    /// Tail lookup of the address in R10.
    dynamic: ColdLabel,
    /// Tail lookup of the published PC.
    dynamic_reload: ColdLabel,
    /// Direct tail jumps, one per `Plan::targets` entry.
    external: Vec<ColdLabel>,
}
impl Exits {
    fn new(asm: &mut NativeAssembler, targets: usize) -> Self {
        Self {
            unit: ColdLabel::new(asm),
            returned: ColdLabel::new(asm),
            exit: ColdLabel::new(asm),
            failure: ColdLabel::new(asm),
            system_failure: ColdLabel::new(asm),
            event: ColdLabel::new(asm),
            control: ColdLabel::new(asm),
            dynamic: ColdLabel::new(asm),
            dynamic_reload: ColdLabel::new(asm),
            external: (0..targets).map(|_| ColdLabel::new(asm)).collect(),
        }
    }
}

/// Sets the chain's return reason and leaves through the exceptional exit.
fn exit_with(asm: &mut NativeAssembler, layout: Frame, reason: NativeReturnReason, exits: &Exits) {
    let chain = layout.chain_base(asm, R10);
    let offset = crate::x86_64::compiler::layout::chain(offset_of!(ChainContext, reason));
    encoding::store_immediate(asm, Size::Dword, chain, offset, reason as i32);
    dynasm!(asm; .arch x64; jmp =>exits.exit.target());
}

fn emit_return(
    asm: &mut NativeAssembler,
    plan: &Plan,
    abi: Abi,
    context: u8,
    epilogues: &mut Vec<unwind::Epilogue>,
) {
    if plan.fast(abi) && plan.layout == Frame::Helper {
        dynasm!(asm; .arch x64; mov rdi, r10);
    }
    super::super::stack_guard::emit_return(asm, context);
    super::super::frame::restore(asm, abi, plan.call_area(), plan.used_registers(abi));
    encoding::release_stack(asm, plan.frame);
    let restored = asm.offset().0;
    dynasm!(asm; .arch x64; ret);
    epilogues.push(unwind::Epilogue {
        restored,
        end: asm.offset().0,
    });
}

/// Guest calls keep this allocated frame live. The following IR definitions
/// reload architectural homes; an unexpected return unwinds this same frame.
#[expect(
    clippy::too_many_arguments,
    clippy::useless_conversion,
    reason = "the emitter passes the frame layout and operand places separately; dynasm converts register operands to their own type"
)]
fn emit_guest_call(
    asm: &mut NativeAssembler,
    pc: u64,
    next: u64,
    mode: ExecutionMode,
    branch: Branch,
    places: &[Place],
    plan: &Plan,
    abi: Abi,
    exits: &Exits,
) -> Result<(), CompileError> {
    let resume = asm.new_dynamic_label();
    let target = match branch {
        Branch::Direct { offset, .. } => Some(pc.wrapping_add_signed(offset)),
        Branch::Register { .. } => {
            let register = integer_register(places[0]);
            if mode == ExecutionMode::A64 {
                dynasm!(asm; .arch x64; mov r10, Rq(register));
            } else {
                dynasm!(asm; .arch x64; mov r10d, Rd(register));
            }
            None
        }
        Branch::Compare {
            offset,
            width,
            nonzero,
            ..
        } => {
            let predicate = integer_register(places[0]);
            encoding::test(asm, width.into(), predicate, predicate);
            if nonzero {
                dynasm!(asm; .arch x64; jz =>resume);
            } else {
                dynasm!(asm; .arch x64; jnz =>resume);
            }
            Some(pc.wrapping_add_signed(offset))
        }
        _ => {
            return Err(CompileError::Artifact(
                "invalid native guest call branch".into(),
            ));
        }
    };
    let audit = plan.call_flags.policy == crate::dispatch::call_flags::BoundaryPolicy::Audit;
    if let (Some(target), true) = (target, audit) {
        backend::move_immediate(asm, R10, target);
    }
    emit_call_flags_audit(asm, plan, abi, pc, false);
    // Optimized units pass the context after the branch input, in R11 or, in
    // a compact frame, RDI; the audit helper call does not preserve R11.
    let inputs = usize::from(!matches!(branch, Branch::Direct { .. }));
    let context = match places.get(inputs) {
        Some(place) if !audit => integer_register(*place),
        _ => plan.layout.chain_base(asm, R11),
    };
    let pc_offset = a32::pc_offset();
    match target {
        Some(target) => encoding::store_address(asm, context, pc_offset, target, R10),
        None => {
            if mode != ExecutionMode::A64 {
                a32::interwork(asm, context, R10);
            }
            encoding::store(asm, Size::Qword, context, pc_offset, R10)
        }
    }
    emit_target_pointer(asm, target, plan, abi)?;
    dynasm!(asm; .arch x64; call rax);
    // The callee returns where execution continues; any other address,
    // including an exceptional exit's 0, returns through this unit as well.
    match backend::sign_extended_immediate(next) {
        Some(next) => dynasm!(asm; .arch x64; cmp rax, next),
        None => dynasm!(asm; .arch x64; mov r11, QWORD next as i64; cmp rax, r11),
    }
    dynasm!(asm; .arch x64; jne =>exits.returned.target());
    // An A32 callee can return to the continuation in the other instruction set;
    // that return leaves this unit, which is compiled for the caller's.
    if mode != ExecutionMode::A64 {
        let chain = plan.layout.chain_base(asm, R11);
        encoding::compare_immediate(asm, Size::Byte, chain, a32::mode_offset(), mode as i32);
        dynasm!(asm; .arch x64; jne =>exits.returned.target());
    }
    dynasm!(asm; .arch x64; =>resume);
    Ok(())
}

/// Audit helpers run after full publication. Save target and volatile pins in
/// instruction scratch; no architectural observer is admitted by this probe.
fn emit_call_flags_audit(
    asm: &mut NativeAssembler,
    plan: &Plan,
    abi: Abi,
    site: u64,
    returns: bool,
) {
    if plan.call_flags.policy != crate::dispatch::call_flags::BoundaryPolicy::Audit {
        return;
    }
    let scratch = plan.layout.scratch();
    encoding::store(asm, Size::Qword, RSP, scratch, R10);
    if plan.fast(abi) {
        for (_, register) in super::super::call_convention::CONVENTION
            .pinned()
            .filter(|(_, register)| matches!(register, 6 | 8))
        {
            let slot = scratch + if register == 6 { 8 } else { 16 };
            encoding::store(asm, Size::Qword, RSP, slot, register);
        }
    }
    match abi {
        Abi::SystemV => {
            encoding::load(asm, Size::Qword, RDI, RSP, CHAIN);
            encoding::load(asm, Size::Qword, 6, RSP, scratch);
            dynasm!(asm; .arch x64; mov rdx, QWORD site as i64; mov ecx, returns as i32)
        }
        Abi::Windows => {
            encoding::load(asm, Size::Qword, 1, RSP, CHAIN);
            encoding::load(asm, Size::Qword, 2, RSP, scratch);
            dynasm!(asm; .arch x64; mov r8, QWORD site as i64; mov r9d, returns as i32)
        }
    }
    let address = super::super::link::audit_symbol(abi);
    let symbol = super::super::artifact::symbols::Symbol::CallFlagsAudit;
    let callee = fp_mode::Callee::Helper(symbol);
    fp_mode::enter(asm, callee, encoding::first_argument(abi));
    super::super::artifact::record_symbol(
        asm.offset().0 + 2,
        super::super::artifact::symbols::Address::new(address, symbol),
    );
    dynasm!(asm; .arch x64; mov rax, QWORD address as i64; call rax);
    fp_mode::resume_from(asm, callee, CHAIN, R11);
    if plan.fast(abi) {
        encoding::load(asm, Size::Qword, RDI, RSP, CHAIN);
        for (_, register) in super::super::call_convention::CONVENTION
            .pinned()
            .filter(|(_, register)| matches!(register, 6 | 8))
        {
            let slot = scratch + if register == 6 { 8 } else { 16 };
            encoding::load(asm, Size::Qword, register, RSP, slot);
        }
    }
    encoding::load(asm, Size::Qword, R10, RSP, scratch);
}

/// Resolves a direct `target`, or the address in R10, without borrowing
/// architectural state in Rust.
fn emit_target_pointer(
    asm: &mut NativeAssembler,
    target: Option<u64>,
    plan: &Plan,
    abi: Abi,
) -> Result<(), CompileError> {
    // The transfer publishes architectural PC before resolving this pointer.
    // R10 can then be normalized without retaining a second address copy.
    let cell = match (target, &plan.bindings) {
        (Some(target), Some(bindings)) if bindings.is_valid(target) => Some((
            target,
            bindings
                .resolve_cell(target)
                .map_err(CompileError::Memory)?,
        )),
        _ => None,
    };
    let sparse = plan
        .bindings
        .as_ref()
        .map(|bindings| bindings.layout())
        .filter(|layout| layout.levels.len() == 1);
    if let Some(cell) = cell {
        super::super::artifact::record_symbol(
            asm.offset().0 + 2,
            super::super::artifact::symbols::Address::new(
                cell.1,
                super::super::artifact::symbols::Symbol::FunctionCell(cell.0),
            ),
        );
        dynasm!(asm; .arch x64; mov rax, QWORD cell.1 as i64; mov rax, [rax]);
    } else if let Some(layout) = sparse {
        if let Some(target) = target {
            backend::move_immediate(asm, R10, target);
        }
        let level = layout.levels[0];
        let left = (64 - level.shift - level.bits) as i8;
        let right = (64 - level.bits) as i8;
        dynasm!(asm; .arch x64; shl r10, left; shr r10, right);
        super::super::artifact::record_symbol(
            asm.offset().0 + 2,
            super::super::artifact::symbols::Address::new(
                layout.base as usize,
                super::super::artifact::symbols::Symbol::FunctionTable,
            ),
        );
        dynasm!(asm; .arch x64; mov rax, QWORD layout.base as i64; mov rax, [rax + r10 * 8]);
    } else {
        // Multilevel tables and code compiled without a retained table walk the
        // published PC in the dispatch stub.
        let dispatcher = crate::x86_64::compiler::layout::chain(offset_of!(ChainContext, inputs))
            + offset_of!(ChainContextInputs, dispatcher) as i32;
        let chain = plan.layout.chain_base(asm, RAX);
        encoding::load(asm, Size::Qword, RAX, chain, dispatcher);
    }
    match abi {
        Abi::SystemV => plan.layout.load_chain(asm, RDI),
        Abi::Windows => plan.layout.load_chain(asm, 1),
    }
    if plan.fast(abi) {
        let offset = super::super::call_convention::CONVENTION.entry_offset() as i32;
        encoding::arithmetic_immediate(asm, encoding::Arithmetic::Add, true, encoding::RAX, offset);
    }
    Ok(())
}

fn emit_tail_jump(
    asm: &mut NativeAssembler,
    target: Option<u64>,
    plan: &Plan,
    abi: Abi,
    epilogues: &mut Vec<unwind::Epilogue>,
) -> Result<(), CompileError> {
    emit_target_pointer(asm, target, plan, abi)?;
    let context = encoding::first_argument(abi);
    super::super::stack_guard::emit_return(asm, context);
    super::super::frame::restore(asm, abi, plan.call_area(), plan.used_registers(abi));
    encoding::release_stack(asm, plan.frame);
    let restored = asm.offset().0;
    dynasm!(asm; .arch x64; jmp rax);
    epilogues.push(unwind::Epilogue {
        restored,
        end: asm.offset().0,
    });
    Ok(())
}

fn emit_heat(asm: &mut NativeAssembler, address: u64, mode: ExecutionMode, abi: Abi) {
    let done = asm.new_dynamic_label();
    super::super::artifact::record_symbol(
        asm.offset().0 + 2,
        super::super::artifact::symbols::Address::new(
            0,
            super::super::artifact::symbols::Symbol::NativeCounter,
        ),
    );
    // The owner retains this aligned atomic cell. The generated relaxed
    // load/store permits concurrent callers to lose increments.
    dynasm!(asm; .arch x64; mov rax, QWORD 0
        ; mov ecx, [rax]; lea edx, [rcx + 1]; mov [rax], edx
        ; cmp ecx, 100; jne =>done);
    let promote = crate::x86_64::compiler::layout::chain(offset_of!(ChainContext, inputs))
        + offset_of!(ChainContextInputs, promote) as i32;
    match abi {
        Abi::SystemV => {
            backend::move_immediate(asm, 6, address);
            encoding::load(asm, Size::Qword, RDI, RSP, CHAIN);
            encoding::load(asm, Size::Qword, RAX, RDI, promote);
            dynasm!(asm; .arch x64; mov edx, mode as i32);
        }
        Abi::Windows => {
            backend::move_immediate(asm, 2, address);
            encoding::load(asm, Size::Qword, 1, RSP, CHAIN);
            encoding::load(asm, Size::Qword, RAX, 1, promote);
            dynasm!(asm; .arch x64; mov r8d, mode as i32);
        }
    }
    fp_mode::enter(asm, fp_mode::Callee::Promote, encoding::first_argument(abi));
    dynasm!(asm; .arch x64; call rax);
    fp_mode::resume_from(asm, fp_mode::Callee::Promote, CHAIN, R11);
    if matches!(abi, Abi::SystemV) {
        encoding::load(asm, Size::Qword, RDI, RSP, CHAIN);
    }
    dynasm!(asm; .arch x64; =>done);
}

/// The caller has published its architectural homes and consumed all volatile
/// operands. A returning callback resumes this frame with fresh context loads.
fn emit_kernel_callback(
    asm: &mut NativeAssembler,
    layout: Frame,
    abi: Abi,
    synchronize: bool,
    reload_architecture: bool,
    fast: bool,
    stop: dynasmrt::DynamicLabel,
) {
    debug_assert!(
        layout == Frame::Helper,
        "kernel callbacks select a helper frame"
    );
    let context = encoding::first_argument(abi);
    let function = crate::x86_64::compiler::layout::chain(offset_of!(ChainContext, inputs))
        + if synchronize {
            offset_of!(ChainContextInputs, synchronize) as i32
        } else {
            offset_of!(ChainContextInputs, event) as i32
        };
    let callee = if synchronize {
        fp_mode::Callee::Synchronize
    } else {
        fp_mode::Callee::Event
    };
    encoding::load(asm, Size::Qword, context, RSP, CHAIN);
    encoding::load(asm, Size::Qword, RAX, context, function);
    fp_mode::enter(asm, callee, context);
    dynasm!(asm; .arch x64; call rax);
    // The callback may have written the architecture, FPCR included.
    load_context(asm, R11, layout);
    fp_mode::resume(asm, callee, R11);
    if matches!(abi, Abi::SystemV) {
        encoding::load(asm, Size::Qword, RDI, RSP, CHAIN);
    }
    if reload_architecture {
        encoding::store(asm, Size::Byte, RSP, CALL_TAKEN, RAX);
        if fast {
            super::super::call_convention::CONVENTION.transfer_pinned(asm, false);
        }
        encoding::compare_immediate(asm, Size::Byte, RSP, CALL_TAKEN, 0);
        dynasm!(asm; .arch x64; jne =>stop);
    } else if fast {
        let continuing = asm.new_dynamic_label();
        dynasm!(asm; .arch x64; test eax, eax; jz =>continuing);
        super::super::call_convention::CONVENTION.transfer_pinned(asm, false);
        dynasm!(asm; .arch x64; jmp =>stop; =>continuing);
    } else {
        dynasm!(asm; .arch x64; test eax, eax; jnz =>stop);
    }
}

/// Internal edges need neither a context snapshot nor a routing trampoline.
#[expect(
    clippy::too_many_arguments,
    clippy::useless_conversion,
    reason = "internal routing combines branch operands with block targets, labels and fallthrough order; dynasm converts register operands to their own type"
)]
fn internal_branch(
    asm: &mut NativeAssembler,
    pc: u64,
    next: u64,
    branch: Branch,
    comparison: Option<super::super::flags::BranchComparison>,
    places: &[Place],
    targets: &[(u64, regalloc2::Block)],
    labels: &[dynasmrt::DynamicLabel],
    following: usize,
) -> bool {
    let offset = match branch {
        Branch::Direct { offset, .. }
        | Branch::Conditional { offset, .. }
        | Branch::Compare { offset, .. }
        | Branch::Test { offset, .. } => offset,
        Branch::Register { .. } => return false,
    };
    let find = |pc| {
        targets
            .iter()
            .find(|(target, _)| *target == pc)
            .map(|(_, b)| b.index())
    };
    let Some(mut taken) = find(pc.wrapping_add_signed(offset)) else {
        return false;
    };
    if matches!(branch, Branch::Direct { .. }) {
        if taken != following {
            dynasm!(asm; .arch x64; jmp =>labels[taken]);
        }
        return true;
    }
    let Some(mut other) = find(next) else {
        return false;
    };
    let invert = taken == following;
    if invert {
        std::mem::swap(&mut taken, &mut other);
    }
    let taken = labels[taken];
    let fallthrough = asm.new_dynamic_label();
    match branch {
        Branch::Conditional { condition, .. } => {
            // AL and NV both mean always; neither has an inverse ARM condition.
            if condition >= 14 {
                let target = if invert {
                    other
                } else {
                    find(pc.wrapping_add_signed(offset)).unwrap()
                };
                if target != following {
                    dynasm!(asm; .arch x64; jmp =>labels[target]);
                }
                return true;
            }
            if let Some(mut comparison) = comparison {
                if invert {
                    match &mut comparison.comparison {
                        super::super::flags::Comparison::Integer { condition, .. }
                        | super::super::flags::Comparison::Floating { condition, .. } => {
                            *condition ^= 1
                        }
                    }
                    comparison.fallback = comparison.fallback.map(|value| !value);
                }
                let registers: Vec<_> = places
                    .iter()
                    .map(|p| match p {
                        Place::Register(r) | Place::VectorRegister(r) => *r,
                        _ => unreachable!(),
                    })
                    .collect();
                super::super::flags::branch(asm, comparison, &registers, taken, fallthrough);
            } else {
                let r = integer_register(places[0]);
                encoding::test(asm, Size::Byte, r, r);
                if invert {
                    dynasm!(asm; .arch x64; jz =>taken);
                } else {
                    dynasm!(asm; .arch x64; jnz =>taken);
                }
            }
        }
        Branch::Compare { width, nonzero, .. } => {
            let r = integer_register(places[0]);
            encoding::test(asm, width.into(), r, r);
            if nonzero ^ invert {
                dynasm!(asm; .arch x64; jnz =>taken);
            } else {
                dynasm!(asm; .arch x64; jz =>taken);
            }
        }
        Branch::Test { bit, nonzero, .. } => {
            let r = integer_register(places[0]);
            dynasm!(asm; .arch x64; bt Rq(r), bit as i8);
            if nonzero ^ invert {
                dynasm!(asm; .arch x64; jc =>taken);
            } else {
                dynasm!(asm; .arch x64; jnc =>taken);
            }
        }
        _ => unreachable!(),
    }
    dynasm!(asm; .arch x64; =>fallthrough);
    if other != following {
        dynasm!(asm; .arch x64; jmp =>labels[other]);
    }
    true
}

#[expect(
    clippy::too_many_arguments,
    reason = "target routing combines guest control flow, allocated homes and native frame and unwind state"
)]
fn route_target(
    asm: &mut NativeAssembler,
    site: u64,
    pc: Option<u64>,
    mode: ExecutionMode,
    call: bool,
    returns: bool,
    targets: &[(u64, Block)],
    (homes, values): (&[super::super::lower::Home], &[Place]),
    plan: &Plan,
    abi: Abi,
    labels: &[dynasmrt::DynamicLabel],
    exits: &Exits,
    spills: i32,
    context_homes: &super::context_homes::Homes,
    epilogues: &mut Vec<unwind::Epilogue>,
) -> Option<dynasmrt::DynamicLabel> {
    if !returns
        && (!call || pc == Some(plan.entry))
        && let Some(pc) = pc
        && let Some((_, block)) = targets.iter().find(|(target, _)| *target == pc)
    {
        dynasm!(asm; .arch x64; jmp =>labels[block.index()]);
        return None;
    }
    if returns {
        // The target is returned directly; only the outer invocation publishes its normal
        // completion PC. Fault and control exits keep their own PC.
        native_snapshot(asm, plan, abi, (homes, values), None, spills, context_homes);
        if plan.call_flags.policy == crate::dispatch::call_flags::BoundaryPolicy::Audit {
            dynasm!(asm; .arch x64; mov r10, rax);
            emit_call_flags_audit(asm, plan, abi, site, true);
            dynasm!(asm; .arch x64; mov rax, r10);
        }
        let chain = plan.layout.chain_base(asm, R10);
        emit_return(asm, plan, abi, chain, epilogues);
        return None;
    }
    let mut clobbered = native_snapshot(
        asm,
        plan,
        abi,
        (homes, values),
        Some(pc.map_or(PublishedPc::Register(10), PublishedPc::Immediate)),
        spills,
        context_homes,
    );
    if call && plan.call_flags.policy == crate::dispatch::call_flags::BoundaryPolicy::Audit {
        load_context(asm, R11, plan.layout);
        encoding::load(asm, Size::Qword, R10, R11, a32::pc_offset());
        emit_call_flags_audit(asm, plan, abi, site, false);
        clobbered = false;
    }
    if plan.bounded {
        return Some(exits.unit.target());
    }
    let target = match pc {
        Some(pc) => match plan.targets.iter().position(|key| *key == (pc, mode)) {
            Some(index) => exits.external[index].target(),
            None => exits.dynamic_reload.target(),
        },
        // R10 still holds the register target unless publication used it.
        None if clobbered => exits.dynamic_reload.target(),
        None => exits.dynamic.target(),
    };
    Some(target)
}

/// Jumps to `target`, the exit a route selected.
fn jump_to(asm: &mut NativeAssembler, target: Option<dynasmrt::DynamicLabel>) {
    if let Some(target) = target {
        dynasm!(asm; .arch x64; jmp =>target);
    }
}

/// Binds an out-of-line label. The body's final jump is emitted first unless
/// it targets this label, which then follows it directly.
fn bind(
    asm: &mut NativeAssembler,
    tail: &mut Option<dynasmrt::DynamicLabel>,
    label: dynasmrt::DynamicLabel,
) {
    if let Some(jump) = tail.take()
        && jump != label
    {
        dynasm!(asm; .arch x64; jmp =>jump);
    }
    dynasm!(asm; .arch x64; =>label);
}

/// A poll's slow path, emitted out of line after the function body.
struct ColdPoll<'a> {
    slow: dynasmrt::DynamicLabel,
    continuing: dynasmrt::DynamicLabel,
    pc: u64,
    values: &'a [Place],
    homes: &'a [super::super::lower::Home],
    context_homes: &'a super::context_homes::Homes,
}

/// The inline poll tests the context's synchronization counter and branches
/// to its cold slow path.
fn synchronization_poll<'a>(
    asm: &mut NativeAssembler,
    context: u8,
    pc: u64,
    (homes, values): (&'a [super::super::lower::Home], &'a [Place]),
    context_homes: &'a super::context_homes::Homes,
    cold: &mut Vec<ColdPoll<'a>>,
) {
    let slow = asm.new_dynamic_label();
    let continuing = asm.new_dynamic_label();
    let counter = super::super::layout::SYNCHRONIZATION_COUNTER;
    encoding::compare_immediate(asm, Size::Dword, context, counter, 0);
    dynasm!(asm; .arch x64; je =>slow; =>continuing);
    cold.push(ColdPoll {
        slow,
        continuing,
        pc,
        values,
        homes,
        context_homes,
    });
}

impl ColdPoll<'_> {
    fn emit(
        self,
        asm: &mut NativeAssembler,
        plan: &Plan,
        abi: Abi,
        spills: i32,
        stop: &ColdLabel,
        last: bool,
    ) {
        dynasm!(asm; .arch x64; =>self.slow);
        // The poll address and its homes are stored before the callback,
        // which may park this thread and expose its context; a stop then
        // returns with the context as the callback left it. Entry polls hold
        // non-pinned homes only in the context.
        if self.values.is_empty() && plan.fast(abi) {
            publish_entry_pins(asm, plan.layout);
        }
        Publication {
            homes: self.homes,
            values: self.values,
            pc: Some(PublishedPc::Immediate(self.pc)),
            mode: PublicationMode::Continuing,
            layout: plan.layout,
            pinned: PinnedHomes::Store,
        }
        .emit(asm, spills, self.context_homes);
        if plan.fast(abi) && super::super::call_convention::CONVENTION.poll_stub(abi) {
            let poll = super::super::layout::chain(offset_of!(ChainContext, inputs))
                + offset_of!(ChainContextInputs, poll) as i32;
            plan.layout.load_chain(asm, RDI);
            encoding::call_memory(asm, RDI, poll);
            dynasm!(asm; .arch x64; test eax, eax; jz =>self.continuing);
            super::super::call_convention::CONVENTION.transfer_pinned(asm, false);
            // The stop path directly follows the last cold poll.
            let stop = stop.target();
            if !last {
                dynasm!(asm; .arch x64; jmp =>stop);
            }
        } else {
            emit_kernel_callback(
                asm,
                plan.layout,
                abi,
                true,
                false,
                plan.fast(abi),
                stop.target(),
            );
            dynasm!(asm; .arch x64; jmp =>self.continuing);
        }
    }
}

/// Stores the pinned host registers into their homes at an entry poll.
fn publish_entry_pins(asm: &mut NativeAssembler, layout: Frame) {
    if super::super::call_convention::CONVENTION
        .pinned_homes()
        .next()
        .is_none()
    {
        return;
    }
    let saved = layout.save_scratch(asm);
    load_context(asm, R11, layout);
    for (offset, host) in super::super::call_convention::CONVENTION.pinned_homes() {
        match host {
            10 | 11 => {
                let slot = if host == 10 {
                    saved.r10.expect("full scratch save")
                } else {
                    saved.r11
                };
                encoding::load(asm, Size::Qword, R10, RSP, slot);
                encoding::store(asm, Size::Qword, R11, offset, R10);
            }
            host => encoding::store(asm, Size::Qword, R11, offset, host),
        }
    }
    layout.restore_scratch(asm, saved);
}

/// Native and inline operation bodies address the register file through R11;
/// a compact frame's context is in RDI (`Ir::keep_context_in_rdi`).
fn register_file(asm: &mut NativeAssembler, context: Place) {
    if context == Place::Register(RDI) {
        dynasm!(asm; .arch x64; mov r11, rdi);
    }
}

/// The code pointer into the native storage (`link::CodeContext`), into `register`.
// dynasm converts each register operand with `.into()`, already a `u8` here.
#[expect(
    clippy::useless_conversion,
    reason = "dynasm converts register operands to their own type"
)]
fn load_context(asm: &mut NativeAssembler, register: u8, layout: Frame) {
    let chain = layout.chain_base(asm, register);
    if chain != register {
        dynasm!(asm; .arch x64; mov Rq(register), Rq(chain));
    }
}

fn home_pc(asm: &mut NativeAssembler, pc: u64, layout: Frame) {
    let saved = layout.save_scratch(asm);
    load_context(asm, R11, layout);
    encoding::store_address(asm, R11, a32::pc_offset(), pc, R10);
    layout.restore_scratch(asm, saved);
}

fn snapshot(
    asm: &mut NativeAssembler,
    offsets: &[super::super::lower::Home],
    values: &[Place],
    spills: i32,
    context_homes: &super::context_homes::Homes,
    layout: Frame,
) {
    Publication {
        homes: offsets,
        values,
        pc: None,
        mode: PublicationMode::Continuing,
        layout,
        pinned: PinnedHomes::Store,
    }
    .emit(asm, spills, context_homes);
}

/// Publishes a terminal boundary; returns whether R10 was overwritten.
#[expect(
    clippy::useless_conversion,
    reason = "dynasm converts register operands to their own type"
)]
fn native_snapshot(
    asm: &mut NativeAssembler,
    plan: &Plan,
    abi: Abi,
    (homes, values): (&[super::super::lower::Home], &[Place]),
    pc: Option<PublishedPc>,
    spills: i32,
    context_homes: &super::context_homes::Homes,
) -> bool {
    if plan.fast(abi)
        && super::super::call_convention::CONVENTION
            .pinned_homes()
            .next()
            .is_some()
    {
        let saved = plan.layout.save_scratch(asm);
        for (offset, host) in super::super::call_convention::CONVENTION.pinned_homes() {
            let (home, source) = homes
                .iter()
                .zip(values)
                .find(|(home, _)| **home == super::super::lower::Home::Scalar(offset))
                .expect("configured pinned home in native boundary");
            match *source {
                Place::Register(R10) => {
                    let slot = saved.r10.expect("full scratch save");
                    encoding::load(asm, Size::Qword, host, RSP, slot);
                }
                Place::Register(R11) => encoding::load(asm, Size::Qword, host, RSP, saved.r11),
                Place::Register(source) => dynasm!(asm; .arch x64; mov Rq(host), Rq(source)),
                Place::Stack(slot) if context_homes.slots.get(&slot) == Some(&home.offset()) => {
                    load_context(asm, R11, plan.layout);
                    encoding::load(asm, Size::Qword, host, R11, offset);
                }
                Place::Stack(slot) => {
                    let from = spills + saved.shift + slot as i32 * 8;
                    encoding::load(asm, Size::Qword, host, RSP, from);
                }
                Place::VectorRegister(_) | Place::VectorStack(_) => {
                    unreachable!("integer pinned home")
                }
            }
        }
        plan.layout.restore_scratch(asm, saved);
    }
    Publication {
        homes,
        values,
        pc,
        mode: PublicationMode::Terminal,
        layout: plan.layout,
        pinned: if plan.fast(abi) {
            PinnedHomes::Skip
        } else {
            PinnedHomes::Store
        },
    }
    .emit(asm, spills, context_homes)
}

/// Volatile in both host ABIs and never a published PC or return target.
const TERMINAL_CONTEXT: [u8; 5] = [11, 1, 2, 8, 9];
enum PublishedPc {
    Immediate(u64),
    Register(u8),
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum PublicationMode {
    Continuing,
    Terminal,
}
/// Whether a publication stores the pinned guest registers' homes; a terminal
/// boundary of a fast unit transfers them in their host registers instead.
#[derive(Clone, Copy, PartialEq, Eq)]
enum PinnedHomes {
    Store,
    Skip,
}
/// One architectural publication. Continuing polls retain live scratch;
/// terminal boundaries save only scratch that is itself a pending home input.
struct Publication<'a> {
    homes: &'a [super::super::lower::Home],
    values: &'a [Place],
    pc: Option<PublishedPc>,
    mode: PublicationMode,
    layout: Frame,
    pinned: PinnedHomes,
}
impl Publication<'_> {
    /// Returns whether R10 was overwritten after the PC store.
    fn emit(
        self,
        asm: &mut NativeAssembler,
        spills: i32,
        context_homes: &super::context_homes::Homes,
    ) -> bool {
        let Self {
            homes: offsets,
            values,
            pc,
            mode,
            layout,
            pinned: pinned_homes,
        } = self;
        let homes = offsets.iter().zip(values).filter(|(home, original)| {
            let pinned = matches!(home, super::super::lower::Home::Scalar(offset)
                if super::super::call_convention::CONVENTION.pinned_homes()
                    .any(|(pinned, _)| pinned == *offset));
            let context = matches!(home, super::super::lower::Home::Context);
            let skipped = pinned_homes == PinnedHomes::Skip && pinned;
            let homed = matches!(original, Place::Stack(slot) | Place::VectorStack(slot)
                if context_homes.slots.get(slot) == Some(&home.offset()));
            !(context || skipped || homed)
        });
        if homes.clone().next().is_none() && pc.is_none() {
            return false;
        }
        let continuing = mode == PublicationMode::Continuing;
        let indirect = offsets.first() != Some(&super::super::lower::Home::Context);
        let holds = |register| {
            homes
                .clone()
                .any(|(_, value)| *value == Place::Register(register))
        };
        // R10 is written only as a home temporary or for a 64-bit PC.
        let wide_pc = matches!(pc, Some(PublishedPc::Immediate(pc))
            if i32::try_from(pc as i64).is_err());
        let through_r10 = wide_pc
            || homes.clone().any(|(home, value)| {
                matches!(value, Place::Stack(_) | Place::VectorStack(_))
                    || home.store() == Some(super::super::lower::HomeStore::Flags)
            });
        // R10 and R11 as saved for the duration of this publication, if any.
        let mut saved = None;
        // A continuing publication preserves every register, so one that
        // stores through R10 saves it even when its snapshot holds the context.
        let context = if !(indirect || (continuing && through_r10)) {
            integer_register(values[0])
        } else if continuing {
            saved = Some(if homes.clone().next().is_some() || wide_pc {
                layout.save_scratch(asm)
            } else {
                layout.save_context_scratch(asm)
            });
            load_context(asm, R11, layout);
            11
        } else {
            // Optimized units carry the context in their terminal snapshots;
            // only helper frames publish a terminal boundary without it. That
            // boundary has no continuation that reads scratch registers, so
            // its context pointer takes a volatile register no home occupies.
            debug_assert!(layout == Frame::Helper);
            let free = TERMINAL_CONTEXT.into_iter().find(|register| {
                !holds(*register)
                    && !super::super::call_convention::CONVENTION
                        .pinned()
                        .any(|(_, host)| host == *register)
            });
            if holds(10) || holds(11) && free.is_none() {
                saved = Some(layout.save_scratch(asm));
            }
            let context = free.unwrap_or(11);
            load_context(asm, context, layout);
            context
        };
        if let Some(pc) = pc {
            let offset = a32::pc_offset();
            match pc {
                PublishedPc::Immediate(pc) => {
                    encoding::store_address(asm, context, offset, pc, R10)
                }
                PublishedPc::Register(register) => {
                    encoding::store(asm, Size::Qword, context, offset, register);
                }
            }
        }
        let shift = saved.map_or(0, |saved| saved.shift);
        // A terminal publication moves a spilled vector through a vector
        // register no home occupies, volatile in both host ABIs; a continuing
        // one keeps every vector register and moves the halves through R10.
        let vector_scratch = (!continuing)
            .then(|| {
                (0..6).find(|register| {
                    !homes
                        .clone()
                        .any(|(_, value)| *value == Place::VectorRegister(*register))
                })
            })
            .flatten();
        let mut clobbered = false;
        for (home, original) in homes {
            // A saved R10 or R11 is reloaded from its slot through R10.
            let borrowed = match (original, saved) {
                (Place::Register(10), Some(saved)) => saved.r10,
                (Place::Register(11), Some(saved)) => Some(saved.r11),
                _ => None,
            };
            if let Some(slot) = borrowed {
                encoding::load(asm, Size::Qword, R10, RSP, slot);
            }
            let value = if borrowed.is_some() {
                &Place::Register(10)
            } else {
                original
            };
            clobbered |=
                store_published_home(asm, context, home, value, spills + shift, vector_scratch)
                    || borrowed.is_some_and(|_| *original != Place::Register(10));
        }
        if continuing && let Some(saved) = saved {
            layout.restore_scratch(asm, saved);
            return false;
        }
        clobbered
    }
}
/// Stores one home; returns whether R10 served as a temporary.
// dynasm converts each register operand with `.into()`, already a `u8` here.
#[expect(
    clippy::useless_conversion,
    reason = "dynasm converts register operands to their own type"
)]
fn store_published_home(
    asm: &mut NativeAssembler,
    context: u8,
    home: &super::super::lower::Home,
    value: &Place,
    spills: i32,
    vector_scratch: Option<u8>,
) -> bool {
    use super::super::lower::HomeStore;
    let offset = home.offset();
    let source = match *value {
        Place::VectorRegister(register) => {
            encoding::store_vector(asm, context, offset, register);
            return false;
        }
        Place::VectorStack(slot) => {
            let from = spills + slot as i32 * 8;
            if let Some(scratch) = vector_scratch {
                encoding::load_vector(asm, scratch, RSP, from);
                encoding::store_vector(asm, context, offset, scratch);
                return false;
            }
            for half in [0, 8] {
                encoding::load(asm, Size::Qword, R10, RSP, from + half);
                encoding::store(asm, Size::Qword, context, offset + half, R10);
            }
            return true;
        }
        Place::Register(register) => register,
        Place::Stack(slot) => {
            encoding::load(asm, Size::Qword, R10, RSP, spills + slot as i32 * 8);
            10
        }
    };
    match home.store().expect("published home has context storage") {
        HomeStore::Byte => encoding::store(asm, Size::Byte, context, offset, source),
        HomeStore::Word => encoding::store(asm, Size::Dword, context, offset, source),
        HomeStore::Flags => {
            if source != 10 {
                dynasm!(asm; .arch x64; mov r10d, Rd(source));
            }
            dynasm!(asm; .arch x64; and r10d, super::super::lower::FLAG_BYTES);
            encoding::store(asm, Size::Dword, context, offset, R10);
            return true;
        }
        HomeStore::Quad => encoding::store(asm, Size::Qword, context, offset, source),
        HomeStore::Vector => unreachable!("vector home in an integer place"),
    }
    matches!(value, Place::Stack(_))
}
fn emit_move(asm: &mut NativeAssembler, from: Place, to: Place, spills: i32) {
    backend::emit_move(asm, from, to, spills);
}

#[expect(
    clippy::useless_conversion,
    reason = "dynasm converts register operands to their own type"
)]
fn emit_branch(
    asm: &mut NativeAssembler,
    branch: Branch,
    pc: u64,
    operands: &[Place],
    comparison: Option<super::super::flags::BranchComparison>,
) {
    let context = integer_register(*operands.last().unwrap());
    let register = || match operands[0] {
        Place::Register(register) => register,
        _ => unreachable!("branch operand requires an integer register"),
    };
    match branch {
        Branch::Direct { offset, .. } => {
            backend::move_immediate(asm, R10, pc.wrapping_add_signed(offset));
        }
        Branch::Register { .. } => {
            let register = register();
            dynasm!(asm; .arch x64; mov r10, Rq(register));
        }
        Branch::Conditional { offset, condition } => {
            let _ = condition;
            if let Some(comparison) = comparison {
                let taken = asm.new_dynamic_label();
                let done = asm.new_dynamic_label();
                let other = asm.new_dynamic_label();
                let registers: Vec<_> = operands[..operands.len() - 1]
                    .iter()
                    .map(|place| match place {
                        Place::Register(register) | Place::VectorRegister(register) => *register,
                        _ => unreachable!("comparison register"),
                    })
                    .collect();
                super::super::flags::branch(asm, comparison, &registers, taken, other);
                let following = pc.wrapping_add(4);
                let target = pc.wrapping_add_signed(offset);
                dynasm!(asm; .arch x64; =>other);
                select_address(asm, following, target, taken, done);
            } else {
                let input = register();
                encoding::test(asm, Size::Byte, input, input);
                select_target(asm, pc, offset, true);
            }
        }
        Branch::Compare {
            offset,
            width,
            nonzero,
            ..
        } => {
            let register = register();
            encoding::test(asm, width.into(), register, register);
            select_target(asm, pc, offset, nonzero);
        }
        Branch::Test {
            offset,
            bit,
            nonzero,
            ..
        } => {
            let register = register();
            dynasm!(asm; .arch x64; bt Rq(register), bit as i8);
            let taken = asm.new_dynamic_label();
            let done = asm.new_dynamic_label();
            if nonzero {
                dynasm!(asm; .arch x64; jc =>taken);
            } else {
                dynasm!(asm; .arch x64; jnc =>taken);
            }
            let following = pc.wrapping_add(4);
            let target = pc.wrapping_add_signed(offset);
            select_address(asm, following, target, taken, done);
        }
    }
    encoding::store(asm, Size::Qword, context, a32::pc_offset(), R10);
}
fn select_target(asm: &mut NativeAssembler, pc: u64, offset: i64, nonzero: bool) {
    let taken = asm.new_dynamic_label();
    let done = asm.new_dynamic_label();
    if nonzero {
        dynasm!(asm; .arch x64; jnz =>taken);
    } else {
        dynasm!(asm; .arch x64; jz =>taken);
    }
    let following = pc.wrapping_add(4);
    let target = pc.wrapping_add_signed(offset);
    select_address(asm, following, target, taken, done);
}
/// Selects the published PC in R10: `following` on fall-through, `target`
/// at the `taken` label.
fn select_address(
    asm: &mut NativeAssembler,
    following: u64,
    target: u64,
    taken: dynasmrt::DynamicLabel,
    done: dynasmrt::DynamicLabel,
) {
    backend::move_immediate(asm, R10, following);
    dynasm!(asm; .arch x64; jmp =>done; =>taken);
    backend::move_immediate(asm, R10, target);
    dynasm!(asm; .arch x64; =>done);
}
/// Compares the guest address at `[base + offset]` with `value`; R10 carries
/// a value without a sign-extended 32-bit form.
fn compare_address(asm: &mut NativeAssembler, base: u8, offset: i32, value: u64) {
    match backend::sign_extended_immediate(value) {
        Some(value) => encoding::compare_immediate(asm, Size::Qword, base, offset, value),
        None => {
            dynasm!(asm; .arch x64; mov r10, QWORD value as i64);
            encoding::compare_store(asm, Size::Qword, base, offset, R10);
        }
    }
}

fn integer_register(place: Place) -> u8 {
    match place {
        Place::Register(r) => r,
        _ => unreachable!("integer register operand"),
    }
}

/// Windows bodies retain their ordinary used-only host preservation contract.
/// Ordinary bodies preserve the allocated nonvolatile host registers.
pub(super) fn used_registers(blocks: &[Vec<Allocated>], _abi: Abi) -> u32 {
    let mut used = 0;
    for item in blocks.iter().flatten() {
        match item {
            Allocated::Swap { a: from, b: to } | Allocated::Move { from, to } => {
                super::super::frame::include_place(&mut used, *from);
                super::super::frame::include_place(&mut used, *to);
            }
            Allocated::Node { operation, places } => {
                for place in places {
                    super::super::frame::include_place(&mut used, *place);
                }
                // Fixed registers an instruction writes itself (RBX of CMPXCHG16B) are used
                // registers too, like the fixed intervals the allocators count.
                if let Operation::Scalar(operation) = operation {
                    used |= u32::from(operation.integer_clobbers());
                }
            }
        }
    }
    used
}

fn context_address(
    asm: &mut NativeAssembler,
    address: super::context_homes::Address,
    spills: i32,
) -> u8 {
    let register = address.register;
    if let Some(slot) = address.reload {
        let offset = spills + slot as i32 * 8;
        encoding::load(asm, Size::Qword, register, RSP, offset);
    }
    register
}

#[expect(
    clippy::useless_conversion,
    reason = "dynasm converts register operands to their own type"
)]
fn emit_swap(asm: &mut NativeAssembler, a: Place, b: Place) {
    assert!(a != b);
    match (a, b) {
        (Place::Register(a), Place::Register(b)) => {
            dynasm!(asm; .arch x64; xor Rq(a), Rq(b); xor Rq(b), Rq(a); xor Rq(a), Rq(b));
        }
        (Place::VectorRegister(a), Place::VectorRegister(b)) => {
            encoding::sse(asm, encoding::sse::PXOR, a, b);
            encoding::sse(asm, encoding::sse::PXOR, b, a);
            encoding::sse(asm, encoding::sse::PXOR, a, b);
        }
        _ => unreachable!("swap requires distinct registers of one class"),
    }
}

#[cfg(all(test, target_os = "linux"))]
mod swap_tests {
    use super::*;
    #[test]
    fn swap_executes_integer_and_full_vector_cycles() {
        let mut asm = NativeAssembler::new(0);
        dynasm!(asm; .arch x64; mov rax,[rdi]; mov rcx,[rdi+8]; movdqu xmm0,[rdi+16]; movdqu xmm1,[rdi+32]);
        emit_swap(&mut asm, Place::Register(0), Place::Register(1));
        emit_swap(&mut asm, Place::VectorRegister(0), Place::VectorRegister(1));
        dynasm!(asm; .arch x64; mov [rdi],rax; mov [rdi+8],rcx; movdqu [rdi+16],xmm0; movdqu [rdi+32],xmm1; ret);
        let code = crate::x86_64::CodeStorage::new()
            .publish(&asm.finalize().unwrap())
            .unwrap();
        let mut values = [
            0x0123456789abcdefu64,
            0xfedcba9876543210,
            0x1111222233334444,
            0x5555666677778888,
            0x9999aaaabbbbcccc,
            0xddddeeeeffff0000,
        ];
        let before = values;
        unsafe {
            let invoke: unsafe extern "sysv64" fn(*mut u64) =
                std::mem::transmute(code.ptr(dynasmrt::AssemblyOffset(0)));
            invoke(values.as_mut_ptr());
        }
        assert_eq!(
            values,
            [
                before[1], before[0], before[4], before[5], before[2], before[3]
            ]
        );
    }
}

#[cfg(test)]
pub(super) mod tests;
