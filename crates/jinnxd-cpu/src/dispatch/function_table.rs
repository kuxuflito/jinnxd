//! Address-keyed code pointers retained for the lifetime of the CPU context.

use super::lifecycle::ProcessArchitecture;
use jinnxd_memory::{
    Access, AddressTable, AddressTableLevel, HostMemoryLayout, SharedMemory, SparseMemoryBlock,
};
use std::{
    arch::asm,
    collections::BTreeMap,
    io,
    marker::PhantomData,
    ptr::NonNull,
    sync::{
        Arc, Mutex,
        atomic::{Ordering, compiler_fence},
    },
};

const ORDINARY_A64: [AddressTableLevel; 5] = [
    AddressTableLevel::new(31, 17),
    AddressTableLevel::new(23, 8),
    AddressTableLevel::new(15, 8),
    AddressTableLevel::new(7, 8),
    AddressTableLevel::new(2, 5),
];
const ORDINARY_A32: [AddressTableLevel; 5] = [
    AddressTableLevel::new(31, 17),
    AddressTableLevel::new(23, 8),
    AddressTableLevel::new(15, 8),
    AddressTableLevel::new(7, 8),
    AddressTableLevel::new(1, 6),
];
const SPARSE_A64: [AddressTableLevel; 1] = [AddressTableLevel::new(2, 37)];
const SPARSE_A32: [AddressTableLevel; 1] = [AddressTableLevel::new(1, 31)];

#[derive(Clone, Copy)]
pub(crate) struct Layout {
    pub base: *const u64,
    pub mask: u64,
    pub levels: &'static [AddressTableLevel],
}

/// An aligned private cell, borrowed from its retained table. It contains no
/// translation metadata or owning reference to an executable target.
#[derive(Clone, Copy)]
pub(crate) struct Cell<'table>(NonNull<u64>, PhantomData<&'table CodeTable>);
impl Cell<'_> {
    pub(crate) fn address(self) -> usize {
        self.0.as_ptr() as usize
    }
    /// Invokers separately retain executable targets loaded from this cell.
    pub(crate) fn store(self, value: usize) {
        compiler_fence(Ordering::Release);
        // SAFETY: cell() materializes private storage before lending this cell.
        // Aligned x86 MOV supplies release order without a locked instruction;
        // no Rust reference points into a transient sparse view.
        unsafe {
            asm!("mov qword ptr [{cell}], {value}", cell = in(reg) self.0.as_ptr(),
                value = in(reg) value, options(nostack, preserves_flags));
        }
    }
}

pub(crate) enum CodeTable {
    Ordinary {
        table: AddressTable,
        levels: &'static [AddressTableLevel],
    },
    Sparse {
        block: Arc<SparseMemoryBlock>,
        level: &'static [AddressTableLevel],
    },
}

/// Runtime owners for portable native call relocations. Cells contain only code
/// pointers; this capability retains their storage and resolving stubs while a
/// translation embeds their addresses.
#[derive(Clone)]
pub struct NativeBindings(Arc<BindingsInner>);
struct BindingsInner {
    table: CodeTable,
    dispatcher: Arc<crate::x86_64::compiler::link::NativeDispatchStub>,
    /// Guest PCs of stores that faulted on a write-notice page. Compiles give the stores at
    /// these PCs the noticed store form.
    noticed: Mutex<NoticedStores>,
}
/// The noticed stores, each with the generation that recorded it.
#[derive(Default)]
struct NoticedStores {
    /// The generation of the latest store recorded.
    generation: u64,
    stores: BTreeMap<u64, u64>,
}
impl std::fmt::Debug for NativeBindings {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("NativeBindings")
            .finish_non_exhaustive()
    }
}
impl NativeBindings {
    pub(crate) fn new(
        architecture: ProcessArchitecture,
        sparse: bool,
        dispatcher: Arc<crate::x86_64::compiler::link::NativeDispatchStub>,
    ) -> io::Result<Self> {
        let table = CodeTable::new(architecture, sparse, dispatcher.resolver_pointer() as usize)?;
        Ok(Self(Arc::new(BindingsInner {
            table,
            dispatcher,
            noticed: Mutex::new(NoticedStores::default()),
        })))
    }
    pub(crate) fn layout(&self) -> Layout {
        self.0.table.layout()
    }
    pub(crate) fn cell(&self, address: u64) -> io::Result<Cell<'_>> {
        self.0.table.cell(address)
    }
    pub(crate) fn dispatcher(&self) -> &crate::x86_64::compiler::link::NativeDispatchStub {
        &self.0.dispatcher
    }
    pub(crate) fn is_valid(&self, address: u64) -> bool {
        address & !self.layout().mask == 0
    }
    pub(crate) fn resolve_cell(&self, address: u64) -> io::Result<usize> {
        self.0.table.resolve_cell(address)
    }
    /// Records the store at `pc` as noticed; false when it already was.
    pub(crate) fn notice_store(&self, pc: u64) -> bool {
        let mut noticed = self.0.noticed.lock().unwrap();
        if noticed.stores.contains_key(&pc) {
            return false;
        }
        noticed.generation += 1;
        let generation = noticed.generation;
        noticed.stores.insert(pc, generation);
        true
    }
    /// The generation of the latest noticed store. A compile that reads the noticed stores
    /// after taking it finds every store recorded up to it.
    pub(crate) fn notice_generation(&self) -> u64 {
        self.0.noticed.lock().unwrap().generation
    }
    /// The noticed store PCs among `pcs`.
    pub(crate) fn noticed_stores(&self, pcs: impl Iterator<Item = u64>) -> Vec<u64> {
        let noticed = self.0.noticed.lock().unwrap();
        if noticed.stores.is_empty() {
            return Vec::new();
        }
        pcs.filter(|pc| noticed.stores.contains_key(pc)).collect()
    }
    /// Whether a noticed store lies in `range`.
    pub(crate) fn has_noticed_store(&self, range: std::ops::Range<u64>) -> bool {
        self.noticed_after(range, 0)
    }
    /// Whether a store in `range` was noticed after generation `generation`.
    pub(crate) fn noticed_after(&self, range: std::ops::Range<u64>, generation: u64) -> bool {
        self.0
            .noticed
            .lock()
            .unwrap()
            .stores
            .range(range)
            .any(|(_, &recorded)| recorded > generation)
    }
    /// Forgets the noticed stores in `range`, whose code changed.
    pub(crate) fn forget_noticed_stores(&self, range: std::ops::Range<u64>) {
        let mut noticed = self.0.noticed.lock().unwrap();
        let forgotten: Vec<_> = noticed.stores.range(range).map(|(&pc, _)| pc).collect();
        for pc in forgotten {
            noticed.stores.remove(&pc);
        }
    }
}

impl CodeTable {
    pub(crate) fn new(
        architecture: ProcessArchitecture,
        sparse: bool,
        fill: usize,
    ) -> io::Result<Self> {
        assert_ne!(fill, 0, "a function table needs its resolving entry");
        if !sparse {
            let (a64, levels): (bool, &'static [AddressTableLevel]) = match architecture {
                ProcessArchitecture::Aarch64 => (true, &ORDINARY_A64),
                ProcessArchitecture::Aarch32 => (false, &ORDINARY_A32),
            };
            return Ok(Self::Ordinary {
                table: AddressTable::for_arm(a64, fill as u64)?,
                levels,
            });
        }
        let level: &'static [AddressTableLevel] = match architecture {
            ProcessArchitecture::Aarch64 => &SPARSE_A64,
            ProcessArchitecture::Aarch32 => &SPARSE_A32,
        };
        let fill_size = HostMemoryLayout::query().page_size << 10;
        let backing = SharedMemory::new(fill_size)?;
        let view = backing.map(0, fill_size, Access::ReadWrite)?;
        // SAFETY: the unpublished fill has one writable mapping. Every native
        // reader and private-page initializer sees the completed pointer values.
        unsafe {
            let base = view.as_ptr().cast_mut().cast::<usize>();
            for index in 0..fill_size / size_of::<usize>() {
                base.add(index).write(fill);
            }
        }
        let initialize = Arc::new(move |bytes: &mut [u8]| {
            for cell in bytes.chunks_exact_mut(size_of::<usize>()) {
                cell.copy_from_slice(&fill.to_ne_bytes());
            }
        });
        let size = (1usize << level[0].bits) * size_of::<usize>();
        let block = SparseMemoryBlock::new(size, Some(backing), initialize)?;
        Ok(Self::Sparse { block, level })
    }

    pub(crate) fn layout(&self) -> Layout {
        match self {
            Self::Ordinary { table, levels } => Layout {
                base: table.as_ptr().cast(),
                mask: table.mask(),
                levels,
            },
            Self::Sparse { block, level } => Layout {
                base: block.as_ptr().cast(),
                mask: level[0].mask(),
                levels: level,
            },
        }
    }

    /// Sparse relocations read the initialized resolver fill until publication
    /// replaces its page. Only a writer needs private cell storage.
    fn resolve_cell(&self, address: u64) -> io::Result<usize> {
        match self {
            Self::Ordinary { .. } => self.cell(address).map(Cell::address),
            Self::Sparse { block, level } => {
                let offset = sparse_offset(level[0], address)?;
                Ok(block.as_ptr().wrapping_add(offset) as usize)
            }
        }
    }

    /// Allocates private storage before lending a writable cell with a stable address.
    pub(crate) fn cell(&self, address: u64) -> io::Result<Cell<'_>> {
        let pointer = match self {
            Self::Ordinary { table, .. } => table.entry(address)?.as_ptr(),
            Self::Sparse { block, level } => {
                let offset = sparse_offset(level[0], address)?;
                block.ensure_mapped(offset)?;
                // SAFETY: the validated index lies inside the retained reservation.
                unsafe { block.as_ptr().add(offset).cast::<u64>() }
            }
        };
        Ok(Cell(
            NonNull::new(pointer).expect("function table cells are non-null"),
            PhantomData,
        ))
    }
}

fn sparse_offset(level: AddressTableLevel, address: u64) -> io::Result<usize> {
    if address & !level.mask() != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "address is not represented by the function table",
        ));
    }
    Ok((address >> level.shift) as usize * size_of::<usize>())
}

#[cfg(test)]
pub(crate) mod tests {
    /// Reads a code-pointer cell the way generated code does: one aligned load.
    ///
    /// # Safety
    /// The pointer is an initialized aligned cell in a retained ordinary table or
    /// readable sparse reservation with its native retry registration still live.
    unsafe fn load_code_pointer(pointer: *const u64) -> usize {
        let value: usize;
        // SAFETY: the caller retains the aligned cell and its mapping registration.
        unsafe {
            std::arch::asm!("mov {value}, qword ptr [{cell}]", value = out(reg) value,
            cell = in(reg) pointer, options(nostack, preserves_flags));
        }
        std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::Acquire);
        value
    }

    pub(crate) fn load_cell(cell: super::Cell<'_>) -> usize {
        // SAFETY: the cell borrow retains its table and fault registration.
        unsafe { load_code_pointer(cell.address() as *const u64) }
    }

    use super::*;

    #[test]
    fn code_cells_have_address_identity_and_acquire_replacements() {
        let table = CodeTable::new(ProcessArchitecture::Aarch32, false, 0x1000).unwrap();
        let first = table.cell(0x2002).unwrap();
        let adjacent = table.cell(0x2004).unwrap();
        assert_eq!(first.address(), table.cell(0x2002).unwrap().address());
        assert_ne!(first.address(), adjacent.address());
        assert_eq!(load_cell(first), 0x1000);
        first.store(0x3000);
        assert_eq!(load_cell(table.cell(0x2002).unwrap()), 0x3000);
        assert_eq!(load_cell(adjacent), 0x1000);
        assert!(table.cell(0x2003).is_err());
    }

    #[test]
    fn a64_cells_reject_unaligned_targets_and_keep_full_domain() {
        let table = CodeTable::new(ProcessArchitecture::Aarch64, false, 0x1000).unwrap();
        assert!(table.cell(0x2002).is_err());
        assert!(table.cell((1 << 48) - 4).is_ok());
        assert!(table.cell(1 << 48).is_err());
    }

    #[test]
    fn sparse_code_cell_publication_preserves_shared_fill_aliases() {
        let table = CodeTable::new(ProcessArchitecture::Aarch64, true, 0x1000).unwrap();
        let address = 0x1000;
        let alias = address + ((HostMemoryLayout::query().page_size as u64) << 9);
        let unmaterialized = |address: u64| {
            let pointer = table.resolve_cell(address).unwrap() as *const u64;
            // SAFETY: the retained sparse table owns this readable fill alias
            // and its fault registration. No Rust reference enters the view.
            unsafe { load_code_pointer(pointer) }
        };
        assert_eq!(unmaterialized(address), 0x1000);
        assert_eq!(unmaterialized(alias), 0x1000);
        let private = table.cell(address).unwrap();
        private.store(0x3000);
        assert_eq!(load_cell(private), 0x3000);
        assert_eq!(unmaterialized(address), 0x3000);
        assert_eq!(unmaterialized(alias), 0x1000);
        assert_eq!(private.address(), table.cell(address).unwrap().address());
    }
}
