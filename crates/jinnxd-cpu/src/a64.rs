//! A64 register semantics and basic-block exits, without instruction fetch or dispatch.

mod block;
mod system;
pub(crate) use system::TlsRead;
mod memory;
pub(crate) use memory::TAG_GRANULE;
pub use memory::{Address, Index, LoadStore, RegisterBank, Transfer};
pub(crate) mod fp;
pub(crate) use fp::{FPCR_MASK, FPSR_MASK, FpInstruction};
mod integer;
mod scalar;
pub(crate) mod simd;
pub use integer::IntegerAlu;
pub use integer::{AluOperation, Operand, Shift};
pub use scalar::ScalarInteger;
pub use scalar::{BitfieldOperation, ScalarOperation};
pub(crate) use scalar::{ReverseOperation, SelectTransform};
pub(crate) use simd::SimdInstruction;
mod move_wide;
pub(crate) use block::condition_holds;
pub use block::{Branch, Instruction};
pub use move_wide::{MoveOperation, MoveWide};

/// Architectural condition flags, stored independently of any host flags.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Nzcv {
    pub negative: bool,
    pub zero: bool,
    pub carry: bool,
    pub overflow: bool,
}

impl Nzcv {
    pub fn bits(self) -> u32 {
        (u32::from(self.negative) << 31)
            | (u32::from(self.zero) << 30)
            | (u32::from(self.carry) << 29)
            | (u32::from(self.overflow) << 28)
    }
    pub fn from_bits(value: u32) -> Self {
        Self {
            negative: value & (1 << 31) != 0,
            zero: value & (1 << 30) != 0,
            carry: value & (1 << 29) != 0,
            overflow: value & (1 << 28) != 0,
        }
    }
}

/// Caller-owned A64 registers for evaluation and native execution. Vector words store low/high
/// 64-bit lanes as raw bits; PC and exception state belong to callers. FPCR/FPSR register
/// instructions expose only the supported bits (`FPCR_MASK`, `FPSR_MASK`). FPCR is written only
/// through [`A64State::set_fpcr`], which also derives the MXCSR that translated code runs under.
#[repr(C, align(16))]
#[derive(Clone)]
pub struct A64State {
    pub v: [[u64; 2]; 32],
    /// Canonical storage for unpacked mode; use the NZCV accessors.
    pub nzcv: Nzcv,
    fpcr: u32,
    pub fpsr: u32,
    /// MXCSR for translated code, derived from `fpcr` by `set_fpcr` alone.
    guest_mxcsr: u32,
    /// The integer file ends the state, followed by the fields translated code touches most, so
    /// that they share the one-byte displacement window of the code pointer.
    pub x: [u64; 31],
    pub sp: u64,
    /// Thread TLS address supplied by the runtime; guest access is read-only.
    pub tpidrro_el0: u64,
    /// Packed context NZCV: N15, Z14, C8, V0 (LAHF/SETO layout).
    #[doc(hidden)]
    pub packed_nzcv: u32,
    #[doc(hidden)]
    pub packed_mode: bool,
}

impl Default for A64State {
    fn default() -> Self {
        Self {
            x: [0; 31],
            sp: 0,
            v: [[0; 2]; 32],
            nzcv: Nzcv::default(),
            fpcr: 0,
            fpsr: 0,
            guest_mxcsr: guest_mxcsr(0),
            tpidrro_el0: 0,
            packed_nzcv: 0,
            packed_mode: false,
        }
    }
}

/// The MXCSR that runs guest arithmetic under `fpcr`, derived from the default host value: every
/// exception masked, FZ selects FTZ and DAZ (UM and DM are masked already), and RMode (nearest,
/// plus, minus, zero) maps to RC (nearest, minus, plus, zero) by swapping its two bits.
pub(crate) const fn guest_mxcsr(fpcr: u32) -> u32 {
    const DEFAULT: u32 = 0x1f80;
    const FLUSH: u32 = (1 << 15) | (1 << 6);
    let rounding = (fpcr >> 22) & 3;
    let control = ((rounding & 1) << 1) | (rounding >> 1);
    DEFAULT | (control << 13) | if fpcr & (1 << 24) != 0 { FLUSH } else { 0 }
}

impl A64State {
    /// Offsets read by translated code; writes go through `set_fpcr` or the
    /// emitted equivalent, `fp_mode::set_fpcr`.
    pub(crate) const FPCR_OFFSET: usize = std::mem::offset_of!(A64State, fpcr);
    pub(crate) const GUEST_MXCSR_OFFSET: usize = std::mem::offset_of!(A64State, guest_mxcsr);

    #[inline]
    pub fn fpcr(&self) -> u32 {
        self.fpcr
    }
    /// The only FPCR writer: keeps the derived guest MXCSR in step.
    #[inline]
    pub fn set_fpcr(&mut self, value: u32) {
        self.fpcr = value;
        self.guest_mxcsr = guest_mxcsr(value);
    }
    #[inline]
    pub fn nzcv(&self) -> Nzcv {
        if self.packed_mode {
            Nzcv {
                negative: self.packed_nzcv & 0x8000 != 0,
                zero: self.packed_nzcv & 0x4000 != 0,
                carry: self.packed_nzcv & 0x100 != 0,
                overflow: self.packed_nzcv & 1 != 0,
            }
        } else {
            self.nzcv
        }
    }
    #[inline]
    pub fn set_nzcv(&mut self, flags: Nzcv) {
        if self.packed_mode {
            self.packed_nzcv = (u32::from(flags.negative) << 15)
                | (u32::from(flags.zero) << 14)
                | (u32::from(flags.carry) << 8)
                | u32::from(flags.overflow);
        } else {
            self.nzcv = flags;
        }
    }
    #[inline]
    pub fn update_nzcv(&mut self, update: impl FnOnce(&mut Nzcv)) {
        let mut flags = self.nzcv();
        update(&mut flags);
        self.set_nzcv(flags);
    }
    #[inline]
    pub fn packed_mode(&self) -> bool {
        self.packed_mode
    }
    /// Convert only when execution mode changes, independently of native entry.
    #[inline]
    pub fn set_packed_mode(&mut self, packed: bool) {
        if packed != self.packed_mode {
            let flags = self.nzcv();
            self.packed_mode = packed;
            self.set_nzcv(flags);
        }
    }
}

impl std::fmt::Debug for A64State {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("A64State")
            .field("x", &self.x)
            .field("sp", &self.sp)
            .field("v", &self.v)
            .field("nzcv", &self.nzcv())
            .field("fpcr", &self.fpcr)
            .field("fpsr", &self.fpsr)
            .field("guest_mxcsr", &self.guest_mxcsr)
            .field("tpidrro_el0", &self.tpidrro_el0)
            .finish()
    }
}
impl PartialEq for A64State {
    fn eq(&self, other: &Self) -> bool {
        self.x == other.x
            && self.sp == other.sp
            && self.v == other.v
            && self.nzcv() == other.nzcv()
            && self.fpcr == other.fpcr
            && self.fpsr == other.fpsr
            && self.guest_mxcsr == other.guest_mxcsr
            && self.tpidrro_el0 == other.tpidrro_el0
    }
}
impl Eq for A64State {}

const _: () = {
    assert!(std::mem::align_of::<A64State>() == 16);
    assert!(std::mem::offset_of!(A64State, v) == 0);
    assert!(std::mem::size_of::<[u64; 2]>() == 16);
    assert!(std::mem::offset_of!(A64State, nzcv) == 512);
    assert!(std::mem::offset_of!(A64State, fpcr) == 516);
    assert!(std::mem::offset_of!(A64State, fpsr) == 520);
    assert!(std::mem::offset_of!(A64State, guest_mxcsr) == 524);
    assert!(std::mem::offset_of!(A64State, x) == 528);
    assert!(std::mem::offset_of!(A64State, sp) == 776);
    assert!(std::mem::offset_of!(A64State, tpidrro_el0) == 784);
    assert!(std::mem::offset_of!(A64State, packed_nzcv) == 792);
    assert!(std::mem::size_of::<A64State>() == 800);
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnsupportedInstruction(pub u32);

impl std::fmt::Display for UnsupportedInstruction {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "unsupported A64 instruction: {:#010x}", self.0)
    }
}

impl std::error::Error for UnsupportedInstruction {}

/// A64 operand width; W results are zero-extended to the backing X register/SP.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Width {
    W32,
    X64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Operation {
    Add,
    Subtract,
}

/// Validated A64 add/subtract-immediate operands, independent of execution state.
/// Private fields ensure execution only sees register indices in 0..=31.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AddSubImmediate {
    width: Width,
    operation: Operation,
    sets_flags: bool,
    source: u8,
    destination: u8,
    immediate: u64,
}

impl AddSubImmediate {
    /// Accepts this instruction family only. The error does not distinguish
    /// architecturally unallocated words from instructions not yet implemented.
    pub fn decode(word: u32) -> Result<Self, UnsupportedInstruction> {
        if word & 0x1f80_0000 != 0x1100_0000 {
            return Err(UnsupportedInstruction(word));
        }
        Ok(Self {
            width: if word & (1 << 31) != 0 {
                Width::X64
            } else {
                Width::W32
            },
            operation: if word & (1 << 30) != 0 {
                Operation::Subtract
            } else {
                Operation::Add
            },
            sets_flags: word & (1 << 29) != 0,
            source: ((word >> 5) & 31) as u8,
            destination: (word & 31) as u8,
            immediate: u64::from((word >> 10) & 0xfff) << (((word >> 22) & 1) * 12),
        })
    }

    pub fn width(&self) -> Width {
        self.width
    }
    pub fn operation(&self) -> Operation {
        self.operation
    }
    pub fn sets_flags(&self) -> bool {
        self.sets_flags
    }
    /// Register encoding. 31 means SP/WSP for this instruction family.
    pub fn source(&self) -> u8 {
        self.source
    }
    /// Register encoding. 31 means SP/WSP without flags and ZR with flags.
    pub fn destination(&self) -> u8 {
        self.destination
    }
    /// Immediate after the optional 12-bit left shift.
    pub fn immediate(&self) -> u64 {
        self.immediate
    }

    /// Evaluates integer effects only. No instruction fetch, PC update, exception
    /// dispatch, memory access, scheduling or host code generation occurs here.
    pub fn execute(&self, state: &mut A64State) {
        let mask = match self.width {
            Width::W32 => u64::from(u32::MAX),
            Width::X64 => u64::MAX,
        };
        let source = if self.source == 31 {
            state.sp
        } else {
            state.x[usize::from(self.source)]
        } & mask;
        let result = match self.operation {
            Operation::Add => source.wrapping_add(self.immediate),
            Operation::Subtract => source.wrapping_sub(self.immediate),
        } & mask;
        if self.sets_flags {
            let sign_bit = match self.width {
                Width::W32 => 1 << 31,
                Width::X64 => 1 << 63,
            };
            let (carry, overflow) = match self.operation {
                Operation::Add => (
                    result < source,
                    (!(source ^ self.immediate) & (source ^ result) & sign_bit) != 0,
                ),
                Operation::Subtract => (
                    source >= self.immediate,
                    ((source ^ self.immediate) & (source ^ result) & sign_bit) != 0,
                ),
            };
            state.set_nzcv(Nzcv {
                negative: result & sign_bit != 0,
                zero: result == 0,
                carry,
                overflow,
            });
        }
        if self.destination == 31 {
            if !self.sets_flags {
                state.sp = result;
            }
        } else {
            state.x[usize::from(self.destination)] = result;
        }
    }
}
