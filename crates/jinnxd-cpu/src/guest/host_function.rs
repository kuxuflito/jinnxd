//! Host functions: Rust functions that guest code calls at reserved addresses with the AArch64
//! procedure call standard.
use super::GuestState;
use jinnxd_memory::GuestMemory;
use rustc_hash::FxHashMap;
use std::{
    any::Any,
    marker::PhantomData,
    ops::Range,
    sync::{Arc, OnceLock, RwLock},
};

/// Bytes between consecutive host function addresses: one A64 instruction.
const ENTRY_SIZE: u64 = 4;
/// The longest guest code a redirect compares.
const LONGEST_REDIRECT: usize = 16;

/// A host function. It reads its arguments and writes its results through `HostCall`; returning
/// `Ok` continues the guest at `x30`, or at another PC the function sets, or at the called
/// address again after `HostCall::restart`.
pub type HostFunctionCall = fn(&mut HostCall<'_>) -> Result<(), HostCallFailed>;

/// The subsystem responsible for a host function, independent of its exported name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostFunctionFacility {
    /// The host graphics driver, whose failures require restarting on the emulated GPU.
    HostDriver,
}

#[derive(Clone, Copy, Debug)]
pub struct HostFunction {
    /// Shown in logs and faults for the function's address.
    pub name: &'static str,
    /// The subsystem to identify in a fault, or None for ordinary guest-fault reporting.
    pub facility: Option<HostFunctionFacility>,
    pub call: HostFunctionCall,
    /// Passed to every call, for entries that share one Rust body, such as the NVN driver's
    /// one body for every unimplemented entry, which reads the entry's name index here.
    pub data: u64,
}

/// The call cannot complete. The thread stops with `SemanticFault::HostFunction`; the function
/// can retain a typed cause through `HostCall::fail` or log the reason itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostCallFailed;

/// The guest context of one host function call. Guest registers are read and written through
/// short borrows: a kernel wait inside the call may admit a debugger to the same registers, so no
/// borrow may span one.
pub struct HostCall<'a> {
    state: *mut GuestState,
    memory: &'a dyn GuestMemory,
    address: u64,
    data: u64,
    owner: Option<&'a (dyn Any + Send + Sync)>,
    restart: bool,
    failure: Option<Box<dyn std::error::Error + Send + Sync>>,
    _state: PhantomData<&'a mut GuestState>,
}
impl<'a> HostCall<'a> {
    /// # Safety
    /// `state` is the calling thread's live architecture, admitted to this call until it returns,
    /// and no reference to it is live while the call runs.
    pub(crate) unsafe fn new(
        state: *mut GuestState,
        memory: &'a dyn GuestMemory,
        address: u64,
        data: u64,
        owner: Option<&'a (dyn Any + Send + Sync)>,
    ) -> Self {
        Self {
            state,
            memory,
            address,
            data,
            owner,
            restart: false,
            failure: None,
            _state: PhantomData,
        }
    }
    /// Runs the call again from the start when the thread next runs, with the arguments it had:
    /// for a wait the kernel ended before the operation could complete. Whatever the function
    /// did before must be safe to repeat.
    pub fn restart(&mut self) {
        self.restart = true;
    }
    pub(crate) fn restarting(&self) -> bool {
        self.restart
    }
    /// Retains the cause for a returned call failure. Returning `Err` with this marker
    /// transfers the cause to the guest's host-function fault; a panic retains no such cause.
    pub fn fail(&mut self, cause: Box<dyn std::error::Error + Send + Sync>) -> HostCallFailed {
        self.failure = Some(cause);
        HostCallFailed
    }
    pub(crate) fn take_failure(&mut self) -> Option<Box<dyn std::error::Error + Send + Sync>> {
        self.failure.take()
    }
    /// The address the guest called.
    pub fn address(&self) -> u64 {
        self.address
    }
    pub fn data(&self) -> u64 {
        self.data
    }
    /// The table's owner (`HostFunctions::set_owner`), when it is a `T`.
    pub fn owner<T: Any>(&self) -> Option<&'a T> {
        self.owner?.downcast_ref()
    }
    /// Guest memory, for arguments passed on the stack and for pointed-to data.
    pub fn memory(&self) -> &'a dyn GuestMemory {
        self.memory
    }
    /// Runs `access` with the guest registers. `access` must not wait in the kernel. The PC is
    /// the called address while the function runs.
    pub fn state<R>(&mut self, access: impl FnOnce(&mut GuestState) -> R) -> R {
        // SAFETY: `new` admits the architecture to this call; the borrow ends with `access`, and
        // `&mut self` keeps it from overlapping another.
        access(unsafe { &mut *self.state })
    }
}

/// The host functions of one process, at consecutive addresses of a range that the process's
/// address space never maps. Entries are only appended, so a translated call that embeds an
/// entry stays valid for the table's life.
pub struct HostFunctions {
    range: Range<u64>,
    entries: RwLock<Vec<HostFunction>>,
    /// Guest addresses run as a host function while their code is the recorded branch to it, by
    /// address; and the span of those addresses.
    redirects: RwLock<(FxHashMap<u64, Redirect>, Range<u64>)>,
    /// The state the registered functions share, such as a driver; every call can reach it.
    owner: OnceLock<Arc<dyn Any + Send + Sync>>,
}

/// The host function a redirected guest address runs, and the code at that address that branches
/// to it.
struct Redirect {
    target: u64,
    code: [u8; LONGEST_REDIRECT],
    len: usize,
}
impl HostFunctions {
    pub fn new(range: Range<u64>) -> Self {
        assert!(
            range.start.is_multiple_of(ENTRY_SIZE) && range.start < range.end,
            "host function range {range:x?} is empty or misaligned"
        );
        Self {
            range,
            entries: RwLock::new(Vec::new()),
            redirects: RwLock::new((FxHashMap::default(), 0..0)),
            owner: OnceLock::new(),
        }
    }
    /// Sets the state the functions share, once, before guest code calls any of them. Returns
    /// false when the table already has an owner.
    pub fn set_owner(&self, owner: Arc<dyn Any + Send + Sync>) -> bool {
        self.owner.set(owner).is_ok()
    }
    pub(crate) fn owner(&self) -> Option<Arc<dyn Any + Send + Sync>> {
        self.owner.get().cloned()
    }
    /// Appends `function` and returns its guest address.
    pub fn register(&self, function: HostFunction) -> Result<u64, HostFunctionsFull> {
        let mut entries = self.entries.write().unwrap();
        let address = self.range.start + entries.len() as u64 * ENTRY_SIZE;
        if address >= self.range.end {
            return Err(HostFunctionsFull);
        }
        entries.push(function);
        Ok(address)
    }
    /// The function registered at `address`.
    pub fn get(&self, address: u64) -> Option<HostFunction> {
        if !self.range.contains(&address) || !address.is_multiple_of(ENTRY_SIZE) {
            return None;
        }
        let index = (address - self.range.start) / ENTRY_SIZE;
        self.entries.read().unwrap().get(index as usize).copied()
    }
    /// Runs guest calls to `address` as the host function at `target` while the guest code at
    /// `address` is `code`, a branch to `target`: a call that dispatches to `address` reaches
    /// the function without running the branch. Code written over `code` runs as written once the
    /// write invalidates the address's translations.
    pub fn redirect(&self, address: u64, target: u64, code: &[u8]) {
        assert!(
            self.range.contains(&target) && code.len() <= LONGEST_REDIRECT,
            "a redirect branches to a host function in at most {LONGEST_REDIRECT} bytes"
        );
        let mut recorded = [0; LONGEST_REDIRECT];
        recorded[..code.len()].copy_from_slice(code);
        let mut redirects = self.redirects.write().unwrap();
        let (by_address, span) = &mut *redirects;
        by_address.insert(
            address,
            Redirect {
                target,
                code: recorded,
                len: code.len(),
            },
        );
        let end = address + code.len() as u64;
        *span = match span.is_empty() {
            true => address..end,
            false => span.start.min(address)..span.end.max(end),
        };
    }
    /// The host function a call to the redirected `address` reaches, while `memory` holds its
    /// recorded branch there.
    pub(crate) fn redirected(&self, address: u64, memory: &dyn GuestMemory) -> Option<u64> {
        let (target, recorded, len) = {
            let redirects = self.redirects.read().unwrap();
            let redirect = redirects.0.get(&address)?;
            (redirect.target, redirect.code, redirect.len)
        };
        let mut code = [0; LONGEST_REDIRECT];
        memory.read(address, &mut code[..len]).ok()?;
        (code[..len] == recorded[..len]).then_some(target)
    }
    /// The redirected addresses whose recorded branch overlaps `range`.
    pub(crate) fn redirects_in(&self, range: &Range<u64>) -> Vec<u64> {
        let redirects = self.redirects.read().unwrap();
        let (by_address, span) = &*redirects;
        if span.start >= range.end || range.start >= span.end {
            return Vec::new();
        }
        by_address
            .iter()
            .filter(|&(&address, redirect)| {
                address < range.end && range.start < address + redirect.len as u64
            })
            .map(|(&address, _)| address)
            .collect()
    }
}

/// Every address of the host function range has a function.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostFunctionsFull;
impl std::fmt::Display for HostFunctionsFull {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("the host function range is full")
    }
}
impl std::error::Error for HostFunctionsFull {}
