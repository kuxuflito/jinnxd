//! Windows reservations and immutable region-relative unwind lookup records.
use std::{
    collections::BTreeMap,
    ffi::c_void,
    io,
    ptr::NonNull,
    sync::{Arc, RwLock},
};
use windows_sys::Win32::System::{
    Diagnostics::Debug::{
        FlushInstructionCache, IMAGE_RUNTIME_FUNCTION_ENTRY, IMAGE_RUNTIME_FUNCTION_ENTRY_0,
        RtlDeleteFunctionTable, RtlInstallFunctionTableCallback,
    },
    Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE,
        PAGE_NOACCESS, VirtualAlloc, VirtualFree, VirtualProtect,
    },
    SystemInformation::{GetSystemInfo, SYSTEM_INFO},
    Threading::GetCurrentProcess,
};

#[derive(Debug)]
pub(super) struct Mapping {
    pointer: NonNull<c_void>,
    length: usize,
    page: usize,
}
// SAFETY: Publication serializes page transitions and writes exclusively
// allocated intervals. The region reservation has no thread affinity.
unsafe impl Send for Mapping {}
unsafe impl Sync for Mapping {}
impl Mapping {
    pub(super) fn reserve(length: usize) -> io::Result<Self> {
        // SAFETY: A fresh reserved range; pages become accessible only on commit.
        let pointer = NonNull::new(unsafe {
            VirtualAlloc(std::ptr::null(), length, MEM_RESERVE, PAGE_NOACCESS)
        })
        .ok_or_else(io::Error::last_os_error)?;
        // SAFETY: GetSystemInfo initializes the native system information record.
        let mut info: SYSTEM_INFO = unsafe { std::mem::zeroed() };
        unsafe {
            GetSystemInfo(&mut info);
        }
        Ok(Self {
            pointer,
            length,
            page: info.dwPageSize as usize,
        })
    }
    pub(super) fn base(&self) -> *mut u8 {
        self.pointer.as_ptr().cast()
    }
    pub(super) fn len(&self) -> usize {
        self.length
    }
    pub(super) fn page_size(&self) -> usize {
        self.page
    }
    pub(super) fn commit(&self, offset: usize, length: usize) -> io::Result<()> {
        // SAFETY: A complete 64KiB range inside the reservation, not yet published.
        if unsafe {
            VirtualAlloc(
                self.base().add(offset).cast(),
                length,
                MEM_COMMIT,
                PAGE_EXECUTE_READ,
            )
        }
        .is_null()
        {
            Err(io::Error::last_os_error())
        } else {
            Ok(())
        }
    }
    pub(super) fn protect(&self, offset: usize, length: usize, writable: bool) -> io::Result<()> {
        let mut previous = 0;
        // SAFETY: Complete committed pages within one reservation. EXEC remains
        // enabled for neighbors throughout the serialized publication transition.
        if unsafe {
            VirtualProtect(
                self.base().add(offset).cast(),
                length,
                if writable {
                    PAGE_EXECUTE_READWRITE
                } else {
                    PAGE_EXECUTE_READ
                },
                &mut previous,
            )
        } == 0
        {
            Err(io::Error::last_os_error())
        } else {
            Ok(())
        }
    }
    pub(super) fn flush(&self, offset: usize, length: usize) -> io::Result<()> {
        // SAFETY: The copied interval is live and executable; publication is pending.
        if unsafe {
            FlushInstructionCache(GetCurrentProcess(), self.base().add(offset).cast(), length)
        } == 0
        {
            Err(io::Error::last_os_error())
        } else {
            Ok(())
        }
    }
}
impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: Region teardown deregisters the callback before releasing code.
        unsafe {
            VirtualFree(self.pointer.as_ptr(), 0, MEM_RELEASE);
        }
    }
}

struct Lookup {
    base: usize,
    entries: RwLock<BTreeMap<u32, Box<IMAGE_RUNTIME_FUNCTION_ENTRY>>>,
}
pub(super) struct FunctionTable {
    lookup: Arc<Lookup>,
}
impl std::fmt::Debug for FunctionTable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FunctionTable").finish_non_exhaustive()
    }
}
impl FunctionTable {
    pub(super) fn new(base: usize, length: usize) -> io::Result<Self> {
        let length = u32::try_from(length).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "unwind region exceeds u32 range",
            )
        })?;
        let lookup = Arc::new(Lookup {
            base,
            entries: RwLock::new(BTreeMap::new()),
        });
        // SAFETY: Low identifier bits select callback mode. Arc's pointee stays
        // fixed until deletion completes. Lookup never takes the allocator lock.
        if !unsafe {
            RtlInstallFunctionTableCallback(
                (base as u64) | 3,
                base as u64,
                length,
                Some(lookup_function),
                Arc::as_ptr(&lookup).cast(),
                std::ptr::null(),
            )
        } {
            return Err(io::Error::last_os_error());
        }
        Ok(Self { lookup })
    }
    pub(super) fn insert(
        &self,
        offset: usize,
        length: usize,
        image_length: usize,
    ) -> io::Result<Membership> {
        let unwind = length
            .checked_add(3)
            .map(|value| value & !3)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "unwind image overflow"))?;
        if unwind.checked_add(4).is_none_or(|end| end > image_length) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "missing native unwind image",
            ));
        }
        let checked = |value| {
            u32::try_from(value).map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidInput, "unwind offset exceeds region")
            })
        };
        let begin = checked(offset)?;
        let entry = Box::new(IMAGE_RUNTIME_FUNCTION_ENTRY {
            BeginAddress: begin,
            EndAddress: checked(offset + length)?,
            Anonymous: IMAGE_RUNTIME_FUNCTION_ENTRY_0 {
                UnwindInfoAddress: checked(offset + unwind)?,
            },
        });
        let mut entries = self.lookup.entries.write().unwrap();
        if entries.contains_key(&begin) {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                "duplicate native unwind range",
            ));
        }
        entries.insert(begin, entry);
        Ok(Membership {
            lookup: self.lookup.clone(),
            begin,
        })
    }
    pub(super) fn delete(&self) -> bool {
        // SAFETY: Delete the exact callback identifier while context remains live.
        unsafe {
            RtlDeleteFunctionTable(
                ((self.lookup.base as u64) | 3) as *const IMAGE_RUNTIME_FUNCTION_ENTRY,
            )
        }
    }
    pub(super) fn retain_context(&self) {
        std::mem::forget(self.lookup.clone());
    }
}
unsafe extern "system" fn lookup_function(
    pc: u64,
    context: *const c_void,
) -> *mut IMAGE_RUNTIME_FUNCTION_ENTRY {
    // SAFETY: Region owns the callback context until table deletion completes.
    let lookup = unsafe { &*context.cast::<Lookup>() };
    let Some(offset) = (pc as usize)
        .checked_sub(lookup.base)
        .and_then(|offset| u32::try_from(offset).ok())
    else {
        return std::ptr::null_mut();
    };
    let entries = lookup.entries.read().unwrap();
    let Some((_, entry)) = entries.range(..=offset).next_back() else {
        return std::ptr::null_mut();
    };
    if offset >= entry.EndAddress {
        return std::ptr::null_mut();
    }
    // The immutable Box stays fixed across inventory growth. Native invocation
    // and stack-walk owners retain the function through consumption of this
    // returned record, just as they retain its code and UNWIND_INFO.
    (&**entry as *const IMAGE_RUNTIME_FUNCTION_ENTRY).cast_mut()
}
pub(super) struct Membership {
    lookup: Arc<Lookup>,
    begin: u32,
}
impl Drop for Membership {
    fn drop(&mut self) {
        // Writers drain callbacks holding lookup guards before removing exactly
        // this record. Native owners have already drained before registration drop.
        self.lookup.entries.write().unwrap().remove(&self.begin);
    }
}
