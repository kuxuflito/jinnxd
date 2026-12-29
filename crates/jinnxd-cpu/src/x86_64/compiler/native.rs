use super::artifact::symbols::Address;
use crate::x86_64::compiler::encoding::{self, RAX};
pub(super) mod effects;
use super::{
    super::{Abi, CompileError, NativeAssembler},
    a32, crypto, floating, integer_conversion, movement, permutation, system, vector_integer,
    width_conversion,
};
use crate::{
    a64::Instruction,
    guest::{
        DecodedInstruction, ExecutionMode, GuestEvent, GuestState, SemanticFault, Semantics,
        SystemRegisterSource, SystemRegisters,
        a32::{A32Instruction, flow::Flow},
    },
};
use dynasmrt::{DynamicLabel, DynasmApi, DynasmLabelApi, dynasm};
use jinnxd_memory::GuestMemory;
use std::mem::offset_of;

pub(super) const DYNAMIC_EVENT: u32 = u32::MAX - 1;
pub(super) const FRAME_SIZE: i32 = 120;
pub(super) const CONTEXT_SLOT: i32 = 40;
// FP helpers use snapshots in 48..112. Ordinary memory reuses 48..104 for its
// preparation record. Each instruction finishes before the next reuses scratch;
// the context pointer at 40 remains live.
// The pointer at 40 is the code pointer into the native storage
// (`link::CodeContext`); graph tags occupy 32..40.
pub(super) const MEMORY_SLOT: i32 = 48;

/// The architecture of a guest context's native storage and the scratch that
/// synchronous native helpers share. Helpers receive the code pointer
/// (`link::CodeContext`) and borrow the running invocation's capabilities.
/// The state comes last: the native fields after it share the code
/// pointer's one-byte displacement window with the register file.
#[repr(C)]
pub(super) struct Context {
    pub failed: u32,
    pub fault: Option<SemanticFault>,
    pub system: Option<SystemRegisters>,
    pub event: Option<GuestEvent>,
    pub native_system_data: *const (),
    pub native_system_calls: [usize; 4],
    /// The running invocation's capabilities; null between invocations.
    capabilities: *const Capabilities<'static>,
    pub state: GuestState,
}
const _: () = assert!(
    offset_of!(Context, state) + std::mem::size_of::<GuestState>()
        == std::mem::size_of::<Context>()
);
impl Default for Context {
    fn default() -> Self {
        Self {
            state: GuestState::default(),
            failed: 0,
            fault: None,
            system: None,
            event: None,
            native_system_data: std::ptr::null(),
            native_system_calls: [0; 4],
            capabilities: std::ptr::null(),
        }
    }
}
impl Context {
    /// The capabilities of the running invocation, read without borrowing the
    /// storage, so the reference may span callbacks that reenter it.
    ///
    /// # Safety
    /// `this` names live native storage of a running invocation
    /// (`link::Installed`), and the reference does not outlive that invocation.
    pub(super) unsafe fn capabilities<'a>(this: *const Self) -> &'a Capabilities<'a> {
        // SAFETY: the caller names live storage; this copies one field.
        let capabilities = unsafe { (*this).capabilities };
        debug_assert!(
            !capabilities.is_null(),
            "native helper outside an invocation"
        );
        // SAFETY: `link::Installed` sets this pointer to capabilities that
        // outlive the installation and clears it before they end.
        unsafe { &*capabilities.cast::<Capabilities<'a>>() }
    }
    /// Records a helper fault for the generated failure path.
    ///
    /// # Safety
    /// `this` names live native storage and no reference to it is live.
    pub(super) unsafe fn fail(this: *mut Self, fault: SemanticFault) {
        // SAFETY: the caller names live, unborrowed storage.
        unsafe {
            (*this).fault = Some(fault);
            (*this).failed = 1;
        }
    }
    /// Installs `capabilities` and returns the replaced pointer.
    pub(super) fn swap_capabilities(
        &mut self,
        capabilities: *const Capabilities<'_>,
    ) -> *const Capabilities<'static> {
        std::mem::replace(&mut self.capabilities, capabilities.cast())
    }
}
/// Borrowed services of one synchronous native invocation. They live on the
/// invoking stack frame while their context runs generated code.
#[derive(Clone, Copy, Default)]
pub(crate) struct Capabilities<'a> {
    pub(crate) memory: Option<&'a dyn GuestMemory>,
    pub(crate) system_source: Option<&'a dyn SystemRegisterSource>,
    pub(crate) resolver: Option<&'a dyn super::link::NativeCodeResolver>,
    pub(crate) callbacks: Option<&'a crate::guest::NativeKernelCallbacks<'a>>,
}
pub(super) struct TrapMarker {
    pub offset: i32,
    pub tag: u32,
}

/// Native instruction bodies share predication, PC and helper-fault boundaries.
/// Callers own instruction accounting and the common unwind epilogue.
pub(super) fn emit(
    asm: &mut NativeAssembler,
    decoded: DecodedInstruction,
    pc: u64,
    abi: Abi,
    failure: DynamicLabel,
    trap: TrapMarker,
    commit_next: bool,
) {
    let mode = decoded.mode();
    let options = decoded.options();
    let instruction = decoded.semantics();
    let fast = decoded.a64_fast();
    let next = if mode == ExecutionMode::A64 {
        pc.wrapping_add(u64::from(decoded.size()))
    } else {
        u64::from((pc as u32).wrapping_add(u32::from(decoded.size())))
    };
    let pc_offset = a32::pc_offset();
    if commit_next
        && !(mode == ExecutionMode::A64
            && matches!(
                instruction,
                Semantics::Memory(_)
                    | Semantics::Atomic(_)
                    | Semantics::AtomicRmw(_)
                    | Semantics::VectorMemory(_)
            ))
    {
        super::encoding::store_address(asm, 11, pc_offset, next, 0);
    }
    let skipped = asm.new_dynamic_label();
    if mode != ExecutionMode::A64 {
        a32::predicate(asm, mode, decoded.condition());
        dynasm!(asm; .arch x64; test r8b, r8b; jz =>skipped);
    }
    if let Some(value) = fast {
        if super::flags::context_enabled() {
            super::flags::inline(asm, value, pc);
        } else {
            super::super::emit_instruction(asm, value, pc);
        }
        if matches!(value, Instruction::Branch(_)) {
            encoding::store(asm, encoding::Size::Qword, encoding::R11, pc_offset, RAX);
        }
    } else {
        match instruction {
            Semantics::Floating(value) if floating::supported(value, options) => floating::emit(
                asm,
                value,
                options,
                abi,
                failure,
                pc,
                commit_next.then_some(next),
            ),
            Semantics::Floating(value) => {
                super::encoding::store_address(asm, 11, pc_offset, pc, 0);
                floating::emit_software(asm, value, abi, failure);
                if commit_next {
                    super::encoding::store_address(asm, 11, pc_offset, next, 0);
                }
            }
            Semantics::FloatConvert(value) => {
                if width_conversion::uses_helper(value, options) {
                    super::encoding::store_address(asm, 11, pc_offset, pc, 0);
                }
                width_conversion::emit(asm, value, options, abi, failure);
                if commit_next {
                    super::encoding::store_address(asm, 11, pc_offset, next, 0);
                }
            }
            Semantics::IntegerConvert(value) => {
                if integer_conversion::uses_helper(value, options) {
                    super::encoding::store_address(asm, 11, pc_offset, pc, 0);
                }
                integer_conversion::emit(asm, value, options, abi, failure);
                if commit_next {
                    super::encoding::store_address(asm, 11, pc_offset, next, 0);
                }
            }
            Semantics::A32(A32Instruction::Memory(value)) => {
                super::encoding::store_address(asm, 11, pc_offset, pc, 0);
                super::memory32::emit(asm, value, pc, mode, next, abi, failure);
            }
            Semantics::A32(A32Instruction::Alu(value)) => a32::alu(asm, value, pc, mode),
            Semantics::A32(A32Instruction::Flow(value)) => a32::flow(asm, value, pc, mode),
            Semantics::A32(A32Instruction::Multiply(value)) => {
                super::multiply32::emit(asm, value, pc, mode)
            }
            Semantics::A32(A32Instruction::Dsp(value)) => super::dsp32::emit(asm, value, pc, mode),
            Semantics::System(value) => {
                system::emit(asm, value, pc, abi, failure, &trap, commit_next)
            }
            Semantics::A32(A32Instruction::System(value)) => {
                system::emit_a32(asm, value, pc, mode, abi, failure, commit_next)
            }
            Semantics::VectorMove(value) => movement::emit(asm, value, pc, mode),
            Semantics::VectorPermutation(value) => permutation::emit(asm, value, options),
            Semantics::Crypto(value) if crypto::supported(value) => {
                let helper = crypto::uses_helper(value);
                if helper {
                    super::encoding::store_address(asm, 11, pc_offset, pc, 0);
                }
                crypto::emit(asm, value, abi, failure);
                if helper && commit_next {
                    super::encoding::store_address(asm, 11, pc_offset, next, 0);
                }
            }
            Semantics::VectorInteger(value) if vector_integer::supported(value) => {
                vector_integer::emit(asm, value);
            }
            Semantics::VectorMemory(value) if super::vector_memory::supported(value) => {
                super::encoding::store_address(asm, 11, pc_offset, pc, 0);
                if mode == ExecutionMode::A64 {
                    super::vector_memory::emit(asm, value, abi, failure);
                    if commit_next {
                        super::encoding::store_address(asm, 11, pc_offset, next, 0);
                    }
                } else {
                    super::vector_memory32::emit(asm, value, pc, mode, next, abi, failure);
                }
            }
            Semantics::Memory(value) => {
                super::encoding::store_address(asm, 11, pc_offset, pc, 0);
                super::memory::emit_a64(asm, value, pc, abi, failure);
                if commit_next {
                    super::encoding::store_address(asm, 11, pc_offset, next, 0);
                }
            }
            Semantics::AtomicRmw(value) => super::atomic_rmw::emit(asm, value, pc, abi, failure),
            Semantics::Atomic(value) => super::atomic::emit(asm, value, pc, mode, abi, failure),
            Semantics::Noop => {}
            Semantics::Barrier => {
                dynasm!(asm; .arch x64; .bytes &[0xf0, 0x83, 0x0c, 0x24, 0x00]);
            }
            Semantics::ClearExclusive => {
                let address = a32::relative(
                    offset_of!(GuestState, exclusive)
                        + offset_of!(crate::guest::ExclusiveMonitor, address),
                );
                encoding::store_immediate(asm, encoding::Size::Qword, encoding::R11, address, -1);
            }
            Semantics::Trap(_) => {
                let event = decoded.trap_event(pc).unwrap();
                if !matches!(event, GuestEvent::SupervisorCall { .. }) {
                    super::encoding::store_address(asm, 11, pc_offset, pc, 0);
                }
                let TrapMarker { offset, tag } = trap;
                encoding::store_immediate(
                    asm,
                    encoding::Size::Dword,
                    encoding::RSP,
                    offset,
                    tag as i32,
                );
            }
            Semantics::A64(_)
            | Semantics::Crypto(_)
            | Semantics::VectorInteger(_)
            | Semantics::VectorMemory(_)
            | Semantics::NotImplemented => {
                unreachable!("native admission excludes unsupported operands")
            }
        }
    }
    if mode == ExecutionMode::Thumb
        && matches!(
            instruction,
            Semantics::A32(A32Instruction::Flow(Flow::It(_)))
        )
    {
        let done = asm.new_dynamic_label();
        dynasm!(asm; .arch x64; jmp =>done; =>skipped);
        a32::advance_it(asm);
        dynasm!(asm; .arch x64; =>done);
    } else {
        dynasm!(asm; .arch x64; =>skipped);
        if mode == ExecutionMode::Thumb {
            a32::advance_it(asm);
        }
    }
}

pub(super) fn supported(decoded: DecodedInstruction, abi: Abi) -> bool {
    if decoded.a64_fast().is_some() {
        return true;
    }
    match decoded.semantics() {
        Semantics::A32(
            A32Instruction::Memory(_)
            | A32Instruction::Alu(_)
            | A32Instruction::Flow(_)
            | A32Instruction::Multiply(_)
            | A32Instruction::Dsp(_),
        )
        | Semantics::Noop
        | Semantics::Barrier
        | Semantics::ClearExclusive
        | Semantics::Trap(_)
        | Semantics::FloatConvert(_)
        | Semantics::IntegerConvert(_)
        | Semantics::VectorMove(_)
        | Semantics::VectorPermutation(_) => true,
        Semantics::Floating(value) => {
            floating::supported(value, decoded.options())
                || super::fp_helpers::select(value, abi).is_some()
        }
        Semantics::VectorInteger(value) => vector_integer::supported(value),
        Semantics::Crypto(value) => crypto::supported(value),
        Semantics::VectorMemory(value) => super::vector_memory::supported(value),
        Semantics::Memory(_) | Semantics::AtomicRmw(_) => true,
        Semantics::System(value) => system::supported(value),
        Semantics::A32(A32Instruction::System(value)) => system::supported_a32(value),
        Semantics::Atomic(value) => super::atomic::supported(value, decoded.mode()),
        // These forms have no native emitter.
        Semantics::A64(_) | Semantics::NotImplemented => false,
    }
}

pub(super) fn uses_helper(decoded: DecodedInstruction, abi: Abi) -> bool {
    let options = decoded.options();
    match decoded.semantics() {
        Semantics::Floating(value) => {
            (floating::may_call_helper(value) || !floating::supported(value, options))
                && super::fp_helpers::select(value, abi).is_some()
        }
        Semantics::FloatConvert(value) => width_conversion::uses_helper(value, options),
        Semantics::IntegerConvert(value) => integer_conversion::uses_helper(value, options),
        Semantics::Crypto(value) => crypto::uses_helper(value),
        Semantics::VectorMemory(value) => super::vector_memory::supported(value),
        Semantics::Memory(_)
        | Semantics::A32(A32Instruction::Memory(_))
        | Semantics::Atomic(_)
        | Semantics::AtomicRmw(_) => true,
        Semantics::System(value) => system::uses_helper(value),
        Semantics::A32(A32Instruction::System(value)) => system::uses_helper_a32(value),
        _ => false,
    }
}

pub(super) fn validate_host(
    decoded: impl Iterator<Item = DecodedInstruction>,
    options: crate::guest::SemanticOptions,
) -> Result<(), CompileError> {
    if options.fma
        && !(std::is_x86_feature_detected!("fma") && std::is_x86_feature_detected!("avx"))
    {
        return Err(CompileError::HostFeature("FMA and AVX state support"));
    }
    for (enabled, available, name) in [
        (
            options.avx,
            std::is_x86_feature_detected!("avx"),
            "AVX state support",
        ),
        (options.sse3, std::is_x86_feature_detected!("sse3"), "SSE3"),
        (
            options.sse41,
            std::is_x86_feature_detected!("sse4.1"),
            "SSE4.1",
        ),
    ] {
        if enabled && !available {
            return Err(CompileError::HostFeature(name));
        }
    }
    let mut native_round = false;
    let mut native_half = false;
    for decoded in decoded {
        match decoded.semantics() {
            Semantics::Floating(value) => {
                native_round |=
                    matches!(value.operation, crate::guest::floating::Operation::Round(_))
                        && floating::supported(value, options);
            }
            Semantics::FloatConvert(value) => {
                use crate::guest::floating::format::Format;
                native_half |= options.f16c
                    && (value.source == Format::Half || value.destination == Format::Half);
            }
            Semantics::IntegerConvert(value) => {
                native_round |= integer_conversion::needs_round(value, options);
            }
            _ => {}
        }
    }
    if native_round && !std::is_x86_feature_detected!("sse4.1") {
        return Err(CompileError::HostFeature("SSE4.1 rounding"));
    }
    if native_half
        && !(std::is_x86_feature_detected!("f16c") && std::is_x86_feature_detected!("avx"))
    {
        return Err(CompileError::HostFeature("F16C and AVX state support"));
    }
    Ok(())
}

pub(super) fn helper_call(
    asm: &mut NativeAssembler,
    helper: Address,
    abi: super::super::Abi,
    failure: dynasmrt::DynamicLabel,
) {
    use super::encoding::{self, RSP, Size};
    let context_failed = super::layout::helper(offset_of!(Context, failed));
    let context = encoding::first_argument(abi);
    encoding::load(asm, Size::Qword, context, RSP, CONTEXT_SLOT);
    match abi {
        super::super::Abi::SystemV => {
            dynasm!(asm; .arch x64; mov rsi, rax; mov rdx, r10; mov rcx, r9)
        }
        super::super::Abi::Windows => dynasm!(asm; .arch x64; mov rdx, rax; mov r8, r10),
    }
    let callee = super::fp_mode::Callee::Helper(helper.symbol);
    super::fp_mode::enter(asm, callee, context);
    super::artifact::record_symbol(asm.offset().0 + 2, helper);
    let helper = helper.value;
    dynasm!(asm; .arch x64; mov rax, QWORD helper as i64; call rax);

    // R11: the context, which addresses the architecture. A failed helper
    // leaves the chain, whose entry restores the host MXCSR.
    encoding::load(asm, Size::Qword, 11, RSP, CONTEXT_SLOT);
    encoding::compare_immediate(asm, Size::Dword, 11, context_failed, 0);
    dynasm!(asm; .arch x64; jne =>failure);
    super::fp_mode::resume(asm, callee, 11);
    dynasm!(asm; .arch x64; mov edx, 0);
}
