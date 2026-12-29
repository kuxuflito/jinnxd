use jinnxd_memory as memory_api;
#[path = "../../../../jinnxd-memory/tests/support/native_mapping.rs"]
mod native_mapping;
#[path = "../../../../jinnxd-memory/tests/support/native_memory.rs"]
pub(super) mod native_memory;
use super::{
    artifact::{self, symbols::Symbol},
    crypto, crypto_call, fp_helpers, integer_conversion, width_conversion,
};
use crate::x86_64::{Abi, CompileError};

thread_local! {
    pub(super) static INSPECTOR: std::cell::Cell<Option<fn()>> = const { std::cell::Cell::new(None) };
}
pub(super) fn inspect() {
    INSPECTOR.with(|hook| {
        if let Some(inspect) = hook.get() {
            inspect();
        }
    });
}
pub(super) fn rebind(image: &mut artifact::NativeImage, abi: Abi) -> Result<(), CompileError> {
    for (relocation, symbol) in &image.relocations {
        let selected = match *symbol {
            Symbol::Floating {
                operation,
                double,
                standard,
            } => fp_helpers::fixture::symbol_address(operation, double, standard, abi),
            Symbol::Width {
                source,
                destination,
                a32,
            } => width_conversion::fixture::symbol_address(source, destination, a32, abi),
            Symbol::Integer => integer_conversion::fixture::symbol_address(abi),
            Symbol::Crypto(kind) => crypto::helpers::fixture::symbol_address(kind, abi),
            Symbol::AllocatedCrypto(kind) => crypto_call::fixture::address(
                crypto_call::Kind::decode(kind)
                    .ok_or_else(|| CompileError::Artifact("invalid fixture crypto kind".into()))?,
                abi,
            ),
            _ => continue,
        };
        let offset = *relocation as usize;
        let original = symbol
            .resolve_bound(abi, None, None)
            .ok_or_else(|| CompileError::Artifact("unresolved fixture helper".into()))?;
        if image.code.get(offset..offset + 8) != Some(&(original as u64).to_le_bytes()) {
            return Err(CompileError::Artifact(
                "fixture helper literal differs".into(),
            ));
        }
        image.code[offset..offset + 8].copy_from_slice(&(selected as u64).to_le_bytes());
    }
    Ok(())
}
