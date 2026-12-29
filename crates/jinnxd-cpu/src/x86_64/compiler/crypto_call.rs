//! Operand-only software crypto fallbacks, called with 128-bit vector values in the host C ABI.
#![deny(clippy::float_arithmetic)]
use super::artifact::symbols::{Address, Symbol};
use super::encoding::sse;
use super::{
    super::{Abi, NativeAssembler},
    ir::{Node, Operation},
};
use crate::guest::crypto::{Sha1Function, aes, hash};
use crate::x86_64::compiler::encoding::{self, R8, R9, RAX, RCX, RDI, RDX, RSI, RSP};
use dynasmrt::{DynasmApi, dynasm};
use regalloc2::{Operand, PReg, PRegSet, RegClass, VReg};

const SYSTEM_V_ARGUMENT_REGISTERS: [u8; 6] = [RDI, RSI, RDX, RCX, R8, R9];
const SYSTEM_V_RESULT_REGISTERS: [u8; 2] = [RAX, RDX];
const WINDOWS_ARGUMENT_REGISTERS: [u8; 3] = [RDX, R8, R9];
const WINDOWS_VECTOR_RESULT_REGISTER: u8 = 0;

#[derive(Clone, Copy, Debug)]
#[repr(u8)]
pub(super) enum Kind {
    Encrypt = 0,
    Decrypt = 1,
    Mix = 2,
    InverseMix = 3,
    Choose = 4,
    Majority = 5,
    Parity = 6,
    Sha1Schedule0 = 7,
    Sha1Schedule1 = 8,
    Lower = 9,
    Upper = 10,
    Sha256Schedule0 = 11,
    Sha256Schedule1 = 12,
    Polynomial = 13,
}
impl Kind {
    pub fn decode(value: u8) -> Option<Self> {
        Some(match value {
            0 => Self::Encrypt,
            1 => Self::Decrypt,
            2 => Self::Mix,
            3 => Self::InverseMix,
            4 => Self::Choose,
            5 => Self::Majority,
            6 => Self::Parity,
            7 => Self::Sha1Schedule0,
            8 => Self::Sha1Schedule1,
            9 => Self::Lower,
            10 => Self::Upper,
            11 => Self::Sha256Schedule0,
            12 => Self::Sha256Schedule1,
            13 => Self::Polynomial,
            _ => return None,
        })
    }
    // True denotes a V128; false denotes the SHA1 word or polynomial qword.
    pub fn shape(self) -> &'static [bool] {
        match self {
            Self::Mix | Self::InverseMix => &[true],
            Self::Encrypt | Self::Decrypt | Self::Sha1Schedule1 | Self::Sha256Schedule0 => {
                &[true, true]
            }
            Self::Choose | Self::Majority | Self::Parity => &[true, false, true],
            Self::Polynomial => &[false, false],
            _ => &[true, true, true],
        }
    }
    pub fn scratch(self) -> u32 {
        16 * (1 + self.shape().iter().filter(|vector| **vector).count() as u32)
    }
}
pub(super) fn clobbers(abi: Abi) -> PRegSet {
    let mut result: PRegSet = (0..16)
        .filter(|r| super::crc::integer_clobbers(abi) & (1 << r) != 0)
        .map(|r| PReg::new(r, RegClass::Int))
        .collect();
    for r in 0..if matches!(abi, Abi::SystemV) { 16 } else { 6 } {
        result.add(PReg::new(r, RegClass::Float));
    }
    result
}
pub(super) fn node(kind: Kind, abi: Abi, args: &[VReg], results: &[VReg]) -> Node {
    let mut clobbers = clobbers(abi);
    let operands = if matches!(abi, Abi::SystemV) {
        let mut operands: Vec<_> = args
            .iter()
            .zip(SYSTEM_V_ARGUMENT_REGISTERS)
            .map(|(v, r)| Operand::reg_fixed_use(*v, PReg::new(usize::from(r), RegClass::Int)))
            .collect();
        for (v, r) in results.iter().zip(SYSTEM_V_RESULT_REGISTERS) {
            clobbers.remove(PReg::new(usize::from(r), RegClass::Int));
            operands.push(Operand::reg_fixed_def(
                *v,
                PReg::new(usize::from(r), RegClass::Int),
            ));
        }
        operands
    } else {
        // Scalar arguments occupy their ABI register; vectors are staged before the call.
        let mut operands: Vec<_> = args
            .iter()
            .enumerate()
            .map(|(i, v)| {
                if kind.shape()[i] {
                    Operand::reg_use(*v)
                } else {
                    Operand::reg_fixed_use(
                        *v,
                        PReg::new(usize::from(WINDOWS_ARGUMENT_REGISTERS[i]), RegClass::Int),
                    )
                }
            })
            .collect();
        clobbers.remove(PReg::new(
            usize::from(WINDOWS_VECTOR_RESULT_REGISTER),
            RegClass::Float,
        ));
        operands.push(Operand::reg_fixed_def(
            results[0],
            PReg::new(usize::from(WINDOWS_VECTOR_RESULT_REGISTER), RegClass::Float),
        ));
        operands
    };
    Node {
        operation: Operation::CryptoCall { kind, abi },
        operands,
        clobbers,
    }
}
pub(super) fn emit(asm: &mut NativeAssembler, kind: Kind, abi: Abi, registers: &[u8], frame: u32) {
    if matches!(abi, Abi::Windows) {
        let base = (frame - kind.scratch()) as i32;
        let mut slot = base + 16;
        for (i, vector) in kind.shape().iter().enumerate() {
            if *vector {
                let src = registers[i];
                super::encoding::store_vector(asm, super::encoding::RSP, slot, src);
                slot += 16;
            }
        }
        encoding::load_address(asm, true, RCX, encoding::Address::based(RSP, base));
        let mut slot = base + 16;
        for (i, vector) in kind.shape().iter().enumerate() {
            if *vector {
                let arg = WINDOWS_ARGUMENT_REGISTERS[i];
                encoding::load_address(asm, true, arg, encoding::Address::based(RSP, slot));
                slot += 16;
            }
        }
    }
    let address = address(kind, abi);
    let symbol = Symbol::AllocatedCrypto(kind as u8);
    super::fp_mode::guest_only(super::fp_mode::Callee::Helper(symbol));
    dynasm!(asm;.arch x64;mov rax,QWORD address as i64);
    super::artifact::record_symbol(asm.offset().0 - 8, Address::new(address, symbol));
    dynasm!(asm;.arch x64;call rax);
    if matches!(abi, Abi::Windows) {
        let base = (frame - kind.scratch()) as i32;
        encoding::load_vector(asm, WINDOWS_VECTOR_RESULT_REGISTER, RSP, base);
    }
}
pub(super) fn emit_sha(asm: &mut NativeAssembler, kind: u8, r: &[u8]) {
    let d = r[r.len() - 1];
    let m = r[1];
    let operation = match kind {
        0 => sse::SHA256MSG1,
        1 => sse::SHA256MSG2,
        2 => sse::SHA256RNDS2,
        _ => unreachable!(),
    };
    super::encoding::sse(asm, operation, d, m);
}
#[derive(Clone, Copy)]
#[repr(C)]
struct Vector {
    lo: u64,
    hi: u64,
}
impl Vector {
    fn bytes(self) -> [u8; 16] {
        (u128::from(self.lo) | (u128::from(self.hi) << 64)).to_le_bytes()
    }
    fn new(value: [u8; 16]) -> Self {
        let value = u128::from_le_bytes(value);
        Self {
            lo: value as u64,
            hi: (value >> 64) as u64,
        }
    }
}
macro_rules! helper {
    ($sys:ident,$win:ident,($($arg:ident:$ty:ty),*),$body:expr)=> {
        extern "sysv64" fn $sys($($arg:$ty),*)->Vector {Vector::new($body)}
        extern "win64" fn $win($($arg:$ty),*)->Vector {Vector::new($body)}
    }
}
fn sha1(d: Vector, n: u32, m: Vector, f: Sha1Function) -> [u8; 16] {
    let mut e = [0; 16];
    e[..4].copy_from_slice(&n.to_le_bytes());
    hash::sha1(d.bytes(), e, m.bytes(), f)
}
fn polynomial(n: u64, m: u64) -> [u8; 16] {
    let mut r = 0u128;
    for i in 0..64 {
        if n & (1 << i) != 0 {
            r ^= u128::from(m) << i;
        }
    }
    r.to_le_bytes()
}
macro_rules! helper_kinds {
    ($emit:ident) => {
        $emit! {
            Kind::Encrypt => encrypt_s,encrypt_w,(d:Vector,n:Vector),aes::round(d.bytes(),n.bytes(),false);
            Kind::Decrypt => decrypt_s,decrypt_w,(d:Vector,n:Vector),aes::round(d.bytes(),n.bytes(),true);
            Kind::Mix => mix_s,mix_w,(n:Vector),aes::mix_columns(n.bytes(),false);
            Kind::InverseMix => inverse_s,inverse_w,(n:Vector),aes::mix_columns(n.bytes(),true);
            Kind::Choose => choose_s,choose_w,(d:Vector,n:u32,m:Vector),sha1(d,n,m,Sha1Function::Choose);
            Kind::Majority => majority_s,majority_w,(d:Vector,n:u32,m:Vector),sha1(d,n,m,Sha1Function::Majority);
            Kind::Parity => parity_s,parity_w,(d:Vector,n:u32,m:Vector),sha1(d,n,m,Sha1Function::Parity);
            Kind::Sha1Schedule0 => sha10_s,sha10_w,(d:Vector,n:Vector,m:Vector),hash::sha1_schedule0(d.bytes(),n.bytes(),m.bytes());
            Kind::Sha1Schedule1 => sha11_s,sha11_w,(d:Vector,n:Vector),hash::sha1_schedule1(d.bytes(),n.bytes());
            Kind::Lower => lower_s,lower_w,(d:Vector,n:Vector,m:Vector),hash::sha256(d.bytes(),n.bytes(),m.bytes(),false);
            Kind::Upper => upper_s,upper_w,(d:Vector,n:Vector,m:Vector),hash::sha256(d.bytes(),n.bytes(),m.bytes(),true);
            Kind::Sha256Schedule0 => sha260_s,sha260_w,(d:Vector,n:Vector),hash::sha256_schedule0(d.bytes(),n.bytes());
            Kind::Sha256Schedule1 => sha261_s,sha261_w,(d:Vector,n:Vector,m:Vector),hash::sha256_schedule1(d.bytes(),n.bytes(),m.bytes());
            Kind::Polynomial => poly_s,poly_w,(n:u64,m:u64),polynomial(n,m);
        }
    };
}
macro_rules! define_addresses {
    ($($kind:path => $system:ident, $windows:ident, ($($arg:ident: $ty:ty),*), $body:expr;)*) => {
        pub(in crate::x86_64::compiler) fn address(kind: Kind, abi: Abi) -> usize {
            match kind {
                $($kind => match abi {
                    Abi::SystemV => self::$system as *const () as usize,
                    Abi::Windows => self::$windows as *const () as usize,
                },)*
            }
        }
    };
}
macro_rules! define_helpers {
    ($($kind:path => $system:ident, $windows:ident, ($($arg:ident: $ty:ty),*), $body:expr;)*) => {
        $(helper!($system, $windows, ($($arg: $ty),*), $body);)*
        define_addresses!($($kind => $system, $windows, ($($arg: $ty),*), $body;)*);
    };
}
helper_kinds!(define_helpers);

#[cfg(test)]
pub(in crate::x86_64::compiler) mod fixture;
