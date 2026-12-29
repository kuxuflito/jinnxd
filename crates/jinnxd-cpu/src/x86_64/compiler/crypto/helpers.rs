use super::super::artifact::symbols::{Address, Symbol};
use super::super::native::Context;
use crate::{
    guest::crypto::{Operation, Sha1Function, aes, hash},
    x86_64::Abi,
};

fn bytes(value: [u64; 2]) -> [u8; 16] {
    (u128::from(value[0]) | (u128::from(value[1]) << 64)).to_le_bytes()
}

fn apply(
    context: *mut Context,
    registers: u64,
    arithmetic: impl FnOnce([u8; 16], [u8; 16], [u8; 16]) -> [u8; 16],
) {
    // SAFETY: The synchronous native call retains exclusive context/state
    // ownership. Lowering encodes validated physical vector register indices.
    let state = unsafe { &mut (*context).state };
    let destination = (registers & 31) as usize;
    let n = ((registers >> 8) & 31) as usize;
    let m = ((registers >> 16) & 31) as usize;
    let result = arithmetic(
        bytes(state.registers.v[destination]),
        bytes(state.registers.v[n]),
        bytes(state.registers.v[m]),
    );
    let result = u128::from_le_bytes(result);
    state.registers.v[destination] = [result as u64, (result >> 64) as u64];
}

// Each entry has a fixed arithmetic operation and the generated caller's ABI.
macro_rules! entries {
    ($system:ident, $windows:ident, $arithmetic:expr) => {
        extern "sysv64" fn $system(
            context: crate::x86_64::compiler::link::CodeContext,
            registers: u64,
        ) {
            apply(context.helper(), registers, $arithmetic);
        }
        extern "win64" fn $windows(
            context: crate::x86_64::compiler::link::CodeContext,
            registers: u64,
        ) {
            apply(context.helper(), registers, $arithmetic);
        }
    };
}
entries!(encrypt_system, encrypt_windows, |d, n, _| aes::round(
    d, n, false
));
entries!(decrypt_system, decrypt_windows, |d, n, _| aes::round(
    d, n, true
));
entries!(mix_system, mix_windows, |_, n, _| aes::mix_columns(
    n, false
));
entries!(inverse_mix_system, inverse_mix_windows, |_, n, _| {
    aes::mix_columns(n, true)
});
entries!(choose_system, choose_windows, |d, n, m| hash::sha1(
    d,
    n,
    m,
    Sha1Function::Choose
));
entries!(majority_system, majority_windows, |d, n, m| hash::sha1(
    d,
    n,
    m,
    Sha1Function::Majority
));
entries!(parity_system, parity_windows, |d, n, m| hash::sha1(
    d,
    n,
    m,
    Sha1Function::Parity
));
entries!(
    sha1_schedule0_system,
    sha1_schedule0_windows,
    hash::sha1_schedule0
);
entries!(sha1_schedule1_system, sha1_schedule1_windows, |d, n, _| {
    hash::sha1_schedule1(d, n)
});
entries!(lower_system, lower_windows, |d, n, m| hash::sha256(
    d, n, m, false
));
entries!(upper_system, upper_windows, |d, n, m| hash::sha256(
    d, n, m, true
));
entries!(
    sha256_schedule0_system,
    sha256_schedule0_windows,
    |d, n, _| hash::sha256_schedule0(d, n)
);
entries!(
    sha256_schedule1_system,
    sha256_schedule1_windows,
    hash::sha256_schedule1
);

pub(super) fn address(operation: Operation, abi: Abi) -> Address {
    let kind = match operation {
        Operation::AesRound { decrypt: false } => 0,
        Operation::AesRound { decrypt: true } => 1,
        Operation::AesMixColumns { inverse: false } => 2,
        Operation::AesMixColumns { inverse: true } => 3,
        Operation::Sha1Hash(Sha1Function::Choose) => 4,
        Operation::Sha1Hash(Sha1Function::Majority) => 5,
        Operation::Sha1Hash(Sha1Function::Parity) => 6,
        Operation::Sha1Schedule0 => 7,
        Operation::Sha1Schedule1 => 8,
        Operation::Sha256Hash { part2: false } => 9,
        Operation::Sha256Hash { part2: true } => 10,
        Operation::Sha256Schedule0 => 11,
        Operation::Sha256Schedule1 => 12,
        _ => unreachable!("native crypto helper"),
    };
    Address::new(symbol_address(kind, abi), Symbol::Crypto(kind))
}
macro_rules! helper_kinds {
    ($emit:ident) => {
        $emit! {
            0 => encrypt_system, encrypt_windows;
            1 => decrypt_system, decrypt_windows;
            2 => mix_system, mix_windows;
            3 => inverse_mix_system, inverse_mix_windows;
            4 => choose_system, choose_windows;
            5 => majority_system, majority_windows;
            6 => parity_system, parity_windows;
            7 => sha1_schedule0_system, sha1_schedule0_windows;
            8 => sha1_schedule1_system, sha1_schedule1_windows;
            9 => lower_system, lower_windows;
            10 => upper_system, upper_windows;
            11 => sha256_schedule0_system, sha256_schedule0_windows;
            12 => sha256_schedule1_system, sha256_schedule1_windows;
        }
    };
}
macro_rules! define_addresses {
    ($($kind:literal => $system:ident, $windows:ident;)*) => {
        pub(in crate::x86_64::compiler) fn symbol_address(kind: u8, abi: Abi) -> usize {
            match kind {
                $($kind => match abi {
                    Abi::SystemV => self::$system as *const () as usize,
                    Abi::Windows => self::$windows as *const () as usize,
                },)*
                _ => unreachable!("native crypto helpers require a fixed round or schedule"),
            }
        }
    };
}
helper_kinds!(define_addresses);

#[cfg(test)]
pub(in crate::x86_64::compiler) mod fixture;
