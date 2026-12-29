//! Stack storage and chain-pointer homes consumed by one emitted unit.
use super::super::encoding::{self, R10, R11, RDI, Size};
use super::ir::Ir;
use crate::x86_64::{Abi, NativeAssembler};
use dynasmrt::{DynasmApi, dynasm};

/// Where `Frame::save_scratch` keeps R10 and R11, as RSP offsets, and how
/// far RSP moved, which RSP-relative spill offsets add until the restore.
#[derive(Clone, Copy)]
pub(super) struct SavedScratch {
    pub r10: Option<i32>,
    pub r11: i32,
    pub shift: i32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(super) enum Frame {
    Helper = 0,
    Compact = 1,
}
impl Frame {
    /// A compact frame has no helper slots: it is chosen only when no
    /// operation calls a helper, a kernel callback or a Rust boundary, so no
    /// helper failure exit, chain slot or instruction scratch is reachable.
    /// Emission relies on this wherever it skips those paths.
    /// Chosen before allocation: a compact frame also keeps the context in
    /// RDI for the whole body (`Ir::keep_context_in_rdi`).
    pub(super) fn select(ir: &Ir, abi: Abi, fast: bool) -> Self {
        if !fast
            || !super::super::call_convention::CONVENTION.poll_stub(abi)
            || ir.call_flags.policy == crate::dispatch::call_flags::BoundaryPolicy::Audit
        {
            return Self::Helper;
        }
        let helper = ir.nodes.iter().any(|node| node.operation.calls_host(abi));
        if helper { Self::Helper } else { Self::Compact }
    }
    pub(super) fn area(self) -> u32 {
        match self {
            Self::Helper => super::super::native::FRAME_SIZE as u32,
            // Only aligns the native call stack: `sub rsp, 8`, as in a leaf.
            Self::Compact => 8,
        }
    }
    /// The helper frame's instruction scratch slots.
    pub(super) fn scratch(self) -> i32 {
        debug_assert!(self == Self::Helper, "compact frames have no scratch slots");
        super::super::native::MEMORY_SLOT
    }
    /// Preserves R10 and R11 across a continuing boundary: in the helper
    /// frame's scratch slots, or pushed in a compact frame.
    pub(super) fn save_scratch(self, asm: &mut NativeAssembler) -> SavedScratch {
        self.save(asm, true)
    }
    /// Preserves only R11, for a boundary that writes no other scratch.
    pub(super) fn save_context_scratch(self, asm: &mut NativeAssembler) -> SavedScratch {
        self.save(asm, false)
    }
    fn save(self, asm: &mut NativeAssembler, r10: bool) -> SavedScratch {
        match self {
            Self::Helper => {
                let slot = self.scratch();
                if r10 {
                    encoding::store(asm, Size::Qword, encoding::RSP, slot, R10);
                }
                encoding::store(asm, Size::Qword, encoding::RSP, slot + 8, R11);
                SavedScratch {
                    r10: r10.then_some(slot),
                    r11: slot + 8,
                    shift: 0,
                }
            }
            Self::Compact if r10 => {
                dynasm!(asm; .arch x64; push r10; push r11);
                SavedScratch {
                    r10: Some(8),
                    r11: 0,
                    shift: 16,
                }
            }
            Self::Compact => {
                dynasm!(asm; .arch x64; push r11);
                SavedScratch {
                    r10: None,
                    r11: 0,
                    shift: 8,
                }
            }
        }
    }
    pub(super) fn restore_scratch(self, asm: &mut NativeAssembler, saved: SavedScratch) {
        match self {
            Self::Helper => {
                if let Some(slot) = saved.r10 {
                    encoding::load(asm, Size::Qword, R10, encoding::RSP, slot);
                }
                encoding::load(asm, Size::Qword, R11, encoding::RSP, saved.r11);
            }
            Self::Compact => {
                dynasm!(asm; .arch x64; pop r11);
                if saved.r10.is_some() {
                    dynasm!(asm; .arch x64; pop r10);
                }
            }
        }
    }
    #[expect(
        clippy::useless_conversion,
        reason = "dynasm converts register operands to their own type"
    )]
    pub(super) fn load_chain(self, asm: &mut NativeAssembler, register: u8) {
        match self {
            Self::Helper => {
                let slot = super::super::native::CONTEXT_SLOT;
                encoding::load(asm, Size::Qword, register, encoding::RSP, slot);
            }
            Self::Compact if register != RDI => {
                dynasm!(asm; .arch x64; mov Rq(register), rdi);
            }
            Self::Compact => {}
        }
    }
    /// The register holding the chain pointer: the reserved RDI argument in a
    /// compact frame, otherwise `scratch` loaded from the helper frame slot.
    pub(super) fn chain_base(self, asm: &mut NativeAssembler, scratch: u8) -> u8 {
        match self {
            Self::Helper => {
                self.load_chain(asm, scratch);
                scratch
            }
            Self::Compact => RDI,
        }
    }
    pub(super) fn parse(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::Helper),
            1 => Some(Self::Compact),
            _ => None,
        }
    }
}
