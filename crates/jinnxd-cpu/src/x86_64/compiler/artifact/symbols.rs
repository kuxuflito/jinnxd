//! Portable identities for addresses embedded in native code.
use super::super::fp_mode::Env;
use super::super::{
    atomic, atomic_rmw, crc, crypto, crypto_call, fp_helpers, fp_math, integer_conversion, memory,
    system, width_conversion,
};
use crate::x86_64::Abi;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::x86_64::compiler) enum Symbol {
    Memory {
        bytes: u8,
        write: bool,
        precise: bool,
    },
    Atomic {
        bytes: u8,
        store: bool,
        exclusive: bool,
        precise: bool,
    },
    AtomicRmw,
    AtomicAlignment,
    FloatingHalf,
    Floating {
        operation: u8,
        double: bool,
        standard: bool,
    },
    Width {
        source: u8,
        destination: u8,
        a32: bool,
    },
    Integer,
    Crypto(u8),
    AllocatedCrypto(u8),
    Crc {
        bytes: u8,
        castagnoli: bool,
    },
    Math {
        double: bool,
        bits: u8,
        signed: bool,
        mode: u8,
    },
    System {
        frequency: bool,
        allocated: bool,
    },
    Invalidate,
    MemoryBase,
    FunctionCell(u64),
    FunctionTable,
    NativeCounter,
    CallFlagsAudit,
}
#[derive(Clone, Copy, Debug)]
pub(in crate::x86_64::compiler) struct Address {
    pub value: usize,
    pub symbol: Symbol,
}
impl Address {
    pub const fn new(value: usize, symbol: Symbol) -> Self {
        Self { value, symbol }
    }
}
impl Symbol {
    /// The registered floating-point environment of a helper symbol's
    /// functions, or `None` for a data address. Guest helpers are called with
    /// the guest MXCSR loaded and live in modules that deny float arithmetic;
    /// Host helpers may run any Rust.
    pub(in crate::x86_64::compiler) fn environment(self) -> Option<Env> {
        match self {
            // Memory slow paths, CRC, AES/SHA/PMULL, the software FP helpers, the width and
            // integer conversions, the math rounding and saturation, counter
            // reads and the cache-maintenance event.
            Self::Memory { .. }
            | Self::Atomic { .. }
            | Self::AtomicRmw
            | Self::AtomicAlignment
            | Self::FloatingHalf
            | Self::Crypto(_)
            | Self::AllocatedCrypto(_)
            | Self::Crc { .. }
            | Self::Floating { .. }
            | Self::Width { .. }
            | Self::Integer
            | Self::Math { .. }
            | Self::System { .. }
            | Self::Invalidate => Some(Env::Guest),
            // The call-flags audit logs.
            Self::CallFlagsAudit => Some(Env::Host),
            // The memory base, function cells and table, and the native
            // counter cell.
            Self::MemoryBase
            | Self::FunctionCell(_)
            | Self::FunctionTable
            | Self::NativeCounter => None,
        }
    }
    pub fn encode(self) -> [u8; 8] {
        let mut out = [0; 8];
        if let Self::FunctionCell(address) = self {
            assert_eq!(
                address >> 48,
                0,
                "native function-cell address exceeds table domain"
            );
            out[0] = 18;
            out[1..7].copy_from_slice(&address.to_le_bytes()[..6]);
            return out;
        }
        let fields: &[u8] = &match self {
            Self::Memory {
                bytes,
                write,
                precise,
            } => [1, bytes, write as u8, precise as u8, 0, 0],
            Self::Atomic {
                bytes,
                store,
                exclusive,
                precise,
            } => [2, bytes, store as u8, exclusive as u8, precise as u8, 0],
            Self::Floating {
                operation,
                double,
                standard,
            } => [3, operation, double as u8, standard as u8, 0, 0],
            Self::Width {
                source,
                destination,
                a32,
            } => [4, source, destination, a32 as u8, 0, 0],
            Self::Integer => [5, 0, 0, 0, 0, 0],
            Self::Crypto(kind) => [6, kind, 0, 0, 0, 0],
            Self::AllocatedCrypto(kind) => [7, kind, 0, 0, 0, 0],
            Self::Crc { bytes, castagnoli } => [8, bytes, castagnoli as u8, 0, 0, 0],
            Self::Math {
                double,
                bits,
                signed,
                mode,
            } => [9, double as u8, bits, signed as u8, mode, 0],
            Self::System {
                frequency,
                allocated,
            } => [10, frequency as u8, allocated as u8, 0, 0, 0],
            Self::Invalidate => [11, 0, 0, 0, 0, 0],
            Self::MemoryBase => [13, 0, 0, 0, 0, 0],
            Self::NativeCounter => [17, 0, 0, 0, 0, 0],
            Self::CallFlagsAudit => [19, 0, 0, 0, 0, 0],
            Self::FunctionTable => [20, 0, 0, 0, 0, 0],
            Self::AtomicRmw => [21, 0, 0, 0, 0, 0],
            Self::FloatingHalf => [22, 0, 0, 0, 0, 0],
            Self::AtomicAlignment => [23, 0, 0, 0, 0, 0],
            Self::FunctionCell(_) => unreachable!("function-cell encoding uses its guest address"),
        };
        out[..fields.len()].copy_from_slice(fields);
        out
    }
    pub fn parse(raw: [u8; 8]) -> Option<Self> {
        if raw[0] == 18 {
            if raw[7] != 0 {
                return None;
            }
            let mut address = [0; 8];
            address[..6].copy_from_slice(&raw[1..7]);
            return Some(Self::FunctionCell(u64::from_le_bytes(address)));
        }
        let [kind, a, b, c, d, _, _, _] = raw;
        let symbol = match kind {
            1 if matches!(a, 1 | 2 | 4 | 8 | 16) && b < 2 && c < 2 => Self::Memory {
                bytes: a,
                write: b != 0,
                precise: c != 0,
            },
            2 if matches!(a, 1 | 2 | 4 | 8 | 16)
                && b < 2
                && c < 2
                && d < 2
                && (b != 0 || c == 0) =>
            {
                Self::Atomic {
                    bytes: a,
                    store: b != 0,
                    exclusive: c != 0,
                    precise: d != 0,
                }
            }
            3 if a <= 33 && b < 2 && c < 2 => Self::Floating {
                operation: a,
                double: b != 0,
                standard: c != 0,
            },
            4 if a < 3 && b < 3 && a != b && c < 2 => Self::Width {
                source: a,
                destination: b,
                a32: c != 0,
            },
            5 => Self::Integer,
            6 if a < 13 => Self::Crypto(a),
            7 if a < 14 => Self::AllocatedCrypto(a),
            8 if matches!(a, 1 | 2 | 4 | 8) && b < 2 => Self::Crc {
                bytes: a,
                castagnoli: b != 0,
            },
            9 if a < 2 && matches!(b, 0 | 32 | 64) && c < 2 && (d <= 5 || b == 0 && d <= 9) => {
                Self::Math {
                    double: a != 0,
                    bits: b,
                    signed: c != 0,
                    mode: d,
                }
            }
            10 if a < 2 && b < 2 => Self::System {
                frequency: a != 0,
                allocated: b != 0,
            },
            11 => Self::Invalidate,
            13 => Self::MemoryBase,
            17 => Self::NativeCounter,
            19 => Self::CallFlagsAudit,
            20 => Self::FunctionTable,
            21 => Self::AtomicRmw,
            22 => Self::FloatingHalf,
            23 => Self::AtomicAlignment,
            _ => return None,
        };
        (symbol.encode() == raw).then_some(symbol)
    }
    pub(crate) fn resolve_bound(
        self,
        abi: Abi,
        memory: Option<&jinnxd_memory::NativeMemoryView>,
        bindings: Option<&crate::dispatch::provider::NativeBindings>,
    ) -> Option<usize> {
        Some(match self {
            Self::Memory {
                bytes,
                write,
                precise,
            } => memory::symbol_address(bytes, write, precise, abi),
            Self::Atomic {
                bytes,
                store,
                exclusive,
                precise,
            } => atomic::symbol_address(bytes, store, exclusive, precise, abi),
            Self::Floating {
                operation,
                double,
                standard,
            } => fp_helpers::symbol_address(operation, double, standard, abi),
            Self::Width {
                source,
                destination,
                a32,
            } => width_conversion::symbol_address(source, destination, a32, abi),
            Self::Integer => integer_conversion::symbol_address(abi),
            Self::AtomicRmw => atomic_rmw::helper(abi).value,
            Self::FloatingHalf => fp_helpers::half_address(abi).value,
            Self::AtomicAlignment => atomic_rmw::alignment_helper(abi).value,
            Self::Crypto(kind) => crypto::helpers::symbol_address(kind, abi),
            Self::AllocatedCrypto(kind) => {
                crypto_call::address(crypto_call::Kind::decode(kind)?, abi)
            }
            Self::Crc { bytes, castagnoli } => crc::helper(bytes, castagnoli, abi),
            Self::Math {
                double,
                bits,
                signed,
                mode,
            } => fp_math::symbol_address(double, bits, signed, abi, mode),
            Self::System {
                frequency,
                allocated,
            } => system::inputs::symbol_address(frequency, allocated, abi),
            Self::Invalidate => system::cache::symbol_address(abi),
            Self::MemoryBase => memory?.base(),
            Self::FunctionCell(address) => bindings?.resolve_cell(address).ok()?,
            Self::FunctionTable => bindings?.layout().base as usize,
            // The publication owner supplies a fresh aligned cell after all
            // portable code and relocation validation has completed.
            Self::NativeCounter => 0,
            Self::CallFlagsAudit => super::super::link::audit_symbol(abi),
        })
    }
}
