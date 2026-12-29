use super::{GuestState, SemanticFault, decode::Entry};
use jinnxd_memory::{GuestMemory, GuestMemoryError};

/// LSE accesses fault when they cross a region of this many bytes.
pub(crate) const ATOMIC_REGION_BYTES: u64 = 16;

pub(crate) fn check_alignment(pc: u64, address: u64, bytes: u8) -> Result<(), SemanticFault> {
    // Crossing this region faults even with LSE2 and relaxed alignment controls.
    if (address & (ATOMIC_REGION_BYTES - 1)) + u64::from(bytes) > ATOMIC_REGION_BYTES {
        return Err(SemanticFault::UnsupportedAtomicAlignment { pc, address, bytes });
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Operation {
    Add,
    Clear,
    Xor,
    Set,
    SignedMax,
    SignedMin,
    UnsignedMax,
    UnsignedMin,
    Swap,
    CompareSwap,
    CompareSwapPair,
}

impl Operation {
    pub(crate) fn compares(self) -> bool {
        matches!(self, Self::CompareSwap | Self::CompareSwapPair)
    }

    pub(crate) fn access(
        self,
        memory: &dyn GuestMemory,
        address: u64,
        bytes: u8,
        expected: u128,
        operand: u128,
    ) -> Result<u128, GuestMemoryError> {
        let mask = u128::MAX >> (128 - u32::from(bytes) * 8);
        let operand = operand & mask;
        if self.compares() {
            return memory.compare_exchange(address, bytes, expected & mask, operand);
        }
        let mut observed = memory.atomic_read(address, bytes)?;
        loop {
            let desired = self.combine(observed, operand, bytes) & mask;
            // The locked host operation supplies acquire and release ordering
            // even for encodings that request neither.
            let prior = memory.compare_exchange(address, bytes, observed, desired)?;
            if prior == observed {
                return Ok(prior);
            }
            observed = prior;
        }
    }

    fn combine(self, prior: u128, operand: u128, bytes: u8) -> u128 {
        let sign = 1u128 << (u32::from(bytes) * 8 - 1);
        match self {
            Self::Add => prior.wrapping_add(operand),
            Self::Clear => prior & !operand,
            Self::Xor => prior ^ operand,
            Self::Set => prior | operand,
            Self::SignedMax => (prior ^ sign).max(operand ^ sign) ^ sign,
            Self::SignedMin => (prior ^ sign).min(operand ^ sign) ^ sign,
            Self::UnsignedMax => prior.max(operand),
            Self::UnsignedMin => prior.min(operand),
            Self::Swap => operand,
            Self::CompareSwap | Self::CompareSwapPair => unreachable!("direct compare-exchange"),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct AtomicRmw {
    pub(crate) operation: Operation,
    pub(crate) base: u8,
    pub(crate) source: u8,
    pub(crate) destination: u8,
    pub(crate) bytes: u8,
}

impl AtomicRmw {
    pub(super) fn decode(word: u32, entry: &Entry) -> Option<Self> {
        if entry.factory != "OpCodeAtomicRmw" {
            return None;
        }
        let operation = match entry.name {
            "Ldadd" => Operation::Add,
            "Ldclr" => Operation::Clear,
            "Ldeor" => Operation::Xor,
            "Ldset" => Operation::Set,
            "Ldsmax" => Operation::SignedMax,
            "Ldsmin" => Operation::SignedMin,
            "Ldumax" => Operation::UnsignedMax,
            "Ldumin" => Operation::UnsignedMin,
            "Swp" => Operation::Swap,
            "Cas" => Operation::CompareSwap,
            "Casp" => Operation::CompareSwapPair,
            _ => return None,
        };
        Some(Self {
            operation,
            base: ((word >> 5) & 31) as u8,
            source: ((word >> 16) & 31) as u8,
            destination: (word & 31) as u8,
            bytes: if operation == Operation::CompareSwapPair {
                8 << ((word >> 30) & 1)
            } else {
                1 << (word >> 30)
            },
        })
    }

    /// Consecutive registers per operand: two for a pair, one otherwise.
    pub(crate) fn registers(self) -> u8 {
        if self.operation == Operation::CompareSwapPair {
            2
        } else {
            1
        }
    }

    pub(crate) fn register_bytes(self) -> u8 {
        self.bytes / self.registers()
    }

    pub(super) fn execute(
        self,
        state: &mut GuestState,
        memory: &dyn GuestMemory,
    ) -> Result<(), SemanticFault> {
        let address = if self.base == 31 {
            state.registers.sp
        } else {
            state.registers.x[usize::from(self.base)]
        };
        check_alignment(state.pc, address, self.bytes)?;
        let bits = self.register_bytes() * 8;
        let mask = u64::MAX >> (64 - bits);
        let read = |register| {
            if register == 31 {
                0
            } else {
                u128::from(state.registers.x[usize::from(register)] & mask)
            }
        };
        let operand = |register| {
            (0..self.registers()).fold(0, |operand, index| {
                operand | read(register + index) << (u32::from(bits) * u32::from(index))
            })
        };
        let (expected, value, result_register) = if self.operation.compares() {
            (operand(self.source), operand(self.destination), self.source)
        } else {
            (0, operand(self.source), self.destination)
        };
        state.exclusive.address = u64::MAX;
        let result = self
            .operation
            .access(memory, address, self.bytes, expected, value)
            .map_err(|error| {
                SemanticFault::memory_access(memory, address, self.bytes, true, error)
            })?;
        for index in 0..self.registers() {
            let register = result_register + index;
            if register != 31 {
                state.registers.x[usize::from(register)] =
                    (result >> (u32::from(bits) * u32::from(index))) as u64 & mask;
            }
        }
        Ok(())
    }
}
