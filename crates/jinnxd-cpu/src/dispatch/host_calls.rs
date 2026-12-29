//! The native entries of a process's host functions, built when dispatch first reaches each
//! address and kept for the engine's life.
use super::{function_table::NativeBindings, lifecycle::ExecutionExit, provider::*};
use crate::{
    guest::{ExecutionMode, HostFunctions},
    x86_64::{CodeStorage, compiler::host_call::HostCallCode},
};
use jinnxd_memory::GuestMemory;
use rustc_hash::FxHashMap;
use std::{
    ops::Range,
    sync::{Arc, Mutex, OnceLock},
};

pub(super) struct HostCalls {
    functions: OnceLock<Arc<HostFunctions>>,
    storage: Arc<CodeStorage>,
    /// Locked only when dispatch first reaches an address: the function table's cell then holds
    /// the entry, and translated calls reach it without dispatch.
    entries: Mutex<FxHashMap<u64, Arc<HostCallCode>>>,
}
impl HostCalls {
    pub(super) fn new() -> Self {
        Self {
            functions: OnceLock::new(),
            storage: Arc::new(CodeStorage::new()),
            entries: Mutex::default(),
        }
    }
    pub(super) fn bind(&self, functions: Arc<HostFunctions>) {
        let bound = self.functions.get_or_init(|| functions.clone());
        assert!(
            Arc::ptr_eq(bound, &functions),
            "an engine runs the host functions of one process"
        );
    }
    /// The entry of the host function at `address`, or of the function a redirected `address`
    /// branches to while `memory` holds that branch; None when the address runs as guest code.
    pub(super) fn entry(
        &self,
        address: u64,
        mode: ExecutionMode,
        bindings: &NativeBindings,
        memory: &dyn GuestMemory,
    ) -> Option<Result<Arc<dyn ExecutableTranslation>, ExecutionExit>> {
        if mode != ExecutionMode::A64 {
            return None;
        }
        let functions = self.functions.get()?;
        let function = functions
            .get(address)
            .or_else(|| functions.get(functions.redirected(address, memory)?))?;
        let mut entries = self.entries.lock().unwrap();
        let code = match entries.get(&address) {
            Some(code) => code.clone(),
            None => match HostCallCode::new(address, function, functions.owner(), &self.storage) {
                Ok(code) => entries.entry(address).or_insert(Arc::new(code)).clone(),
                Err(error) => {
                    return Some(Err(ExecutionExit::Compile(TranslationError(format!(
                        "host function entry: {error}"
                    )))));
                }
            },
        };
        drop(entries);
        if bindings.is_valid(address) {
            match bindings.cell(address) {
                Ok(cell) => cell.store(code.native_entry().expect("host entry").code() as usize),
                Err(error) => {
                    return Some(Err(ExecutionExit::Compile(TranslationError(format!(
                        "native cell: {error}"
                    )))));
                }
            }
        }
        Some(Ok(code))
    }
    /// Returns the cells of redirected addresses whose branch overlaps `range` to `resolver`, so
    /// the next call there checks the code again.
    pub(super) fn invalidate(
        &self,
        range: &Range<u64>,
        bindings: &NativeBindings,
        resolver: usize,
    ) {
        let Some(functions) = self.functions.get() else {
            return;
        };
        let redirected = functions.redirects_in(range);
        if redirected.is_empty() {
            return;
        }
        let entries = self.entries.lock().unwrap();
        for address in redirected {
            if entries.contains_key(&address) && bindings.is_valid(address) {
                // A resolved entry materialized its cell.
                let cell = bindings
                    .cell(address)
                    .expect("a resolved entry's cell exists");
                cell.store(resolver);
            }
        }
    }
}
