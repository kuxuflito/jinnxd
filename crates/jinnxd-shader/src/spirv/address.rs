//! Global accesses through device addresses, in the program's
//! [`AddressTranslation`].
//!
//! In the table form each access calls a function that translates its guest
//! GPU virtual address through the tables of [`crate::device_address`] to the
//! device address of the page's current copy, and accesses the word there.
//! Each invocation keeps the last two pages its reads translated, so a read
//! of either skips the tables. An address that reaches no copy reads zero and
//! drops the write. A page guest DRAM holds no data for reads zero until a
//! write claims a page of the pool for it, which then holds its copy.
//!
//! In the segment form an access reads its segment's entry of the segment
//! table, adds the address's offset in the segment's stride to the segment's
//! device address and accesses the word there, without a branch: the device
//! translates the rest.
use super::*;
use crate::AddressTranslation;
use crate::device_address as layout;
use crate::ir::Volatility;

mod pool;
mod read_cache;
mod support;
mod uniform;
mod walk;

/// The bits of a high address word below the top of the GPU address space.
const HIGH_ADDRESS_BITS: u32 = layout::GPU_ADDRESS_BITS - 32;
/// The bits of the byte offset within a GPU table leaf.
const LEAF_OFFSET_BITS: u32 = layout::PAGE_BITS + layout::LEAF_PAGE_BITS;
/// The byte offset within a page.
const PAGE_OFFSET_MASK: u32 = (1 << layout::PAGE_BITS) - 1;
/// The page index within a leaf.
const LEAF_PAGE_MASK: u32 = layout::LEAF_PAGES as u32 - 1;
/// The byte offset within a segment's stride, of an address's low word.
const SEGMENT_OFFSET_MASK: u32 = (layout::SEGMENT_STRIDE - 1) as u32;
/// The bits of a high address word that select a segment, above the low
/// word's top bit.
const SEGMENT_HIGH_SHIFT: u32 = 32 - layout::SEGMENT_STRIDE_BITS;
// An absent leaf of either table reads in place of a leaf through the GPU
// table directory.
const _: () = assert!(
    layout::GPU_DIRECTORY_BYTES >= layout::COPY_LEAF_BYTES
        && layout::GPU_DIRECTORY_BYTES >= layout::LEAF_PAGES as u64 * 4
);

/// The types and functions of a program's address accesses.
#[derive(Clone, Copy)]
pub(super) struct DeviceAddresses {
    translation: AddressTranslation,
    ulong: u32,
    uvec2: u32,
    uvec4: u32,
    word_pointer: u32,
    vec2_pointer: u32,
    vec4_pointer: u32,
    entry_pointer: u32,
    readonly_word_pointer: u32,
    readonly_entry_pointer: u32,
    readonly_vec4_pointer: u32,
    /// Whether the stage supports subgroup-uniform page-table translation via
    /// `OpGroupNonUniformBroadcastFirst` and `OpGroupNonUniformAll`.
    pub(super) subgroup_uniform: bool,
    /// Whether the translations are declared `DontInline`
    /// ([`crate::HostCapabilities::dont_inline_address_translations`]).
    dont_inline_translations: bool,
    /// The translation for reads and the one for writes, once an access
    /// calls it.
    translations: [Option<u32>; 3],
    fault: u32,
    /// The read translation's cache, once a read calls it.
    read_cache: Option<[CacheEntry; 2]>,
}

/// An entry of the read translation's cache: Private variables holding a
/// page key (the address words without the page offset bits) and the
/// device address of that page's copy.
#[derive(Clone, Copy)]
struct CacheEntry {
    key_low: u32,
    key_high: u32,
    base: u32,
}

/// The GPU table walk of an address: whether it lies beyond the GPU
/// address space, its directory entry and leaf, and the CPU page the leaf
/// maps it to, with whether that page is present or sparse.
struct GpuPage {
    beyond: u32,
    directory_index: u32,
    leaf_sparse: u32,
    leaf_table: u32,
    page: u32,
    cpu_page: u32,
    page_present: u32,
    sparse: u32,
}

/// The table walk of an address, as conditions of the translation: whether
/// it lies within the GPU address space, its CPU page and copy table entry,
/// whether that entry is a hole or a copy holding the page, what a write
/// there marks, and the address's offset in its page.
#[derive(Clone, Copy)]
struct Walk {
    within: u32,
    leaf_sparse: u32,
    sparse: u32,
    cpu_page: u32,
    copy: u32,
    hole: u32,
    copied: u32,
    written: Written,
    offset: u32,
}

/// What a write marks: the page's GPU table leaf and directory entry, its
/// index in the leaf and its copy table entry.
#[derive(Clone, Copy)]
struct Written {
    gpu_directory: u32,
    directory_index: u32,
    leaf: u32,
    page: u32,
    copy: u32,
}

/// The process's pool as a program finds it: the device addresses of its
/// keys, written words, pages and claimed-slot list, and its slot count and
/// index bits, which the copy table directory gives.
#[derive(Clone, Copy)]
struct Pool {
    keys: u32,
    written: u32,
    pages: u32,
    claimed: u32,
    slots: u32,
    bits: u32,
}

/// What an access does at the address it translates. A write marks its page
/// written for the back's readback.
#[derive(Clone, Copy)]
enum Access {
    Read,
    Write,
    /// A read of an exited invocation: an unmapped address reads zero without
    /// recording a fault.
    Probe,
}

impl DeviceAddresses {
    /// Declares the physical addressing an address access needs. The module
    /// must use the `PhysicalStorageBuffer64` addressing model.
    pub(super) fn declare(
        b: &mut Builder,
        uint: u32,
        host: &crate::HostCapabilities,
        translation: AddressTranslation,
    ) -> Self {
        b.extension("SPV_KHR_physical_storage_buffer");
        b.capability(spv::Capability::PhysicalStorageBufferAddresses);
        b.capability(spv::Capability::Int64);
        let ulong = b.type_int(64, 0);
        let uvec2 = b.type_vector(uint, 2);
        let uvec4 = b.type_vector(uint, 4);
        let readonly_word_block = b.type_struct([uint]);
        b.decorate(readonly_word_block, spv::Decoration::Block, []);
        b.member_decorate(
            readonly_word_block,
            0,
            spv::Decoration::Offset,
            [Operand::LiteralBit32(0)],
        );
        b.member_decorate(readonly_word_block, 0, spv::Decoration::NonWritable, []);
        let readonly_entry_block = b.type_struct([ulong]);
        b.decorate(readonly_entry_block, spv::Decoration::Block, []);
        b.member_decorate(
            readonly_entry_block,
            0,
            spv::Decoration::Offset,
            [Operand::LiteralBit32(0)],
        );
        b.member_decorate(readonly_entry_block, 0, spv::Decoration::NonWritable, []);
        let readonly_vec4_block = b.type_struct([uvec4]);
        b.decorate(readonly_vec4_block, spv::Decoration::Block, []);
        b.member_decorate(
            readonly_vec4_block,
            0,
            spv::Decoration::Offset,
            [Operand::LiteralBit32(0)],
        );
        b.member_decorate(readonly_vec4_block, 0, spv::Decoration::NonWritable, []);
        Self {
            translation,
            ulong,
            uvec2,
            uvec4,
            word_pointer: b.type_pointer(None, spv::StorageClass::PhysicalStorageBuffer, uint),
            vec2_pointer: b.type_pointer(None, spv::StorageClass::PhysicalStorageBuffer, uvec2),
            vec4_pointer: b.type_pointer(None, spv::StorageClass::PhysicalStorageBuffer, uvec4),
            entry_pointer: b.type_pointer(None, spv::StorageClass::PhysicalStorageBuffer, ulong),
            readonly_word_pointer: b.type_pointer(
                None,
                spv::StorageClass::PhysicalStorageBuffer,
                readonly_word_block,
            ),
            readonly_entry_pointer: b.type_pointer(
                None,
                spv::StorageClass::PhysicalStorageBuffer,
                readonly_entry_block,
            ),
            readonly_vec4_pointer: b.type_pointer(
                None,
                spv::StorageClass::PhysicalStorageBuffer,
                readonly_vec4_block,
            ),
            subgroup_uniform: host.subgroup_uniform_address,
            dont_inline_translations: host.dont_inline_address_translations,
            translations: [None; 3],
            fault: b.id(),
            read_cache: None,
        }
    }
}

impl Emitter {
    fn addresses(&self) -> &DeviceAddresses {
        self.addresses
            .as_ref()
            .expect("validated programs with address accesses declare them")
    }

    /// Emits an address access; `s` holds its sources, the address words
    /// first.
    pub(super) fn address_operation(&mut self, opcode: Opcode, s: &[u32]) -> Vec<u32> {
        let access = match opcode {
            Opcode::LoadAddress { .. } => Access::Read,
            _ => Access::Write,
        };
        self.address_access(opcode, access, s)
    }

    /// Emits the load `opcode` for an exited invocation, which records no
    /// fault; `s` holds its sources.
    pub(super) fn address_probe(&mut self, opcode: Opcode, s: &[u32]) -> Vec<u32> {
        self.address_access(opcode, Access::Probe, s)
    }

    fn address_access(&mut self, opcode: Opcode, access: Access, s: &[u32]) -> Vec<u32> {
        let words = match opcode {
            Opcode::LoadAddress { words, .. } | Opcode::StoreAddress { words, .. } => words,
            _ => 1,
        };
        if self.addresses().translation == AddressTranslation::Segments {
            let address = self.segment_address(access, s[0], s[1]);
            let loaded = self.emit_access(opcode, address, s);
            return loaded.map_or_else(Vec::new, |(_, value, words)| {
                self.loaded_words(value, words)
            });
        }
        let translation = self.translation(access);
        let ulong = self.addresses().ulong;
        let address = match access {
            Access::Read | Access::Probe => self
                .b
                .function_call(ulong, None, translation, [s[0], s[1]])
                .unwrap(),
            Access::Write => {
                let word_mask = self.constant((1u32 << words) - 1);
                self.b
                    .function_call(ulong, None, translation, [s[0], s[1], word_mask])
                    .unwrap()
            }
        };
        let none = self.constant_bits64(ulong, 0);
        let reached = self
            .b
            .i_not_equal(self.boolean, None, address, none)
            .unwrap();
        let header = self.current_label;
        let [inside, merge] = [(); 2].map(|()| self.b.id());
        self.b
            .selection_merge(merge, spv::SelectionControl::NONE)
            .unwrap();
        self.b
            .branch_conditional(reached, inside, merge, [])
            .unwrap();
        self.begin(inside);
        let loaded = self.emit_access(opcode, address, s);
        let inside = self.current_label;
        self.b.branch(merge).unwrap();
        self.begin(merge);
        self.merge_loaded(loaded, inside, header)
    }

    /// The device address of the address `low`, `high` in its segment. A
    /// store or atomic first marks the address's page written in its
    /// segment's bitmap and, where it finds the page's bit clear, the
    /// segment in the summary: a page bit found set was set by an invocation
    /// that marks the summary after it, and the back clears a segment's page
    /// bits only together with its summary bit.
    fn segment_address(&mut self, access: Access, low: u32, high: u32) -> u32 {
        let ulong = self.addresses().ulong;
        let shift = self.constant(SEGMENT_HIGH_SHIFT);
        let high_part = self
            .b
            .shift_left_logical(self.uint, None, high, shift)
            .unwrap();
        let shift = self.constant(layout::SEGMENT_STRIDE_BITS);
        let low_part = self
            .b
            .shift_right_logical(self.uint, None, low, shift)
            .unwrap();
        let index = self
            .b
            .bitwise_or(self.uint, None, high_part, low_part)
            .unwrap();
        let index = self.mask(index, layout::SEGMENT_ENTRIES as u32 - 1);
        let table = self.support_address(layout::SUPPORT_SEGMENT_TABLE_OFFSET);
        let entry = self.table_element(table, 0, index, layout::SEGMENT_ENTRY_BYTES);
        let base = self.load_address(entry);
        let offset = self.mask(low, SEGMENT_OFFSET_MASK);
        if let Access::Write = access {
            let written = self.table_element(
                table,
                layout::SEGMENT_WRITTEN_ADDRESS_OFFSET,
                index,
                layout::SEGMENT_ENTRY_BYTES,
            );
            let written = self.load_address(written);
            let shift = self.constant(layout::PAGE_BITS);
            let page = self
                .b
                .shift_right_logical(self.uint, None, offset, shift)
                .unwrap();
            self.set_bit(written, page, |emitter| {
                let summary = emitter.support_address(layout::SUPPORT_SEGMENT_SUMMARY_OFFSET);
                emitter.set_bit(summary, index, |_| ());
            });
        }
        let wide_offset = self.b.u_convert(ulong, None, offset).unwrap();
        self.b.i_add(ulong, None, base, wide_offset).unwrap()
    }

    /// Emits the access of `opcode` to the word or words at device address `address`; `s`
    /// holds its sources. Returns the type, value and word count of what it loads.
    fn emit_access(&mut self, opcode: Opcode, address: u32, s: &[u32]) -> Option<(u32, u32, u8)> {
        let DeviceAddresses {
            uvec2,
            uvec4,
            word_pointer,
            vec2_pointer,
            vec4_pointer,
            ..
        } = *self.addresses();
        let scope = spv::Scope::Device;
        let semantics = spv::MemorySemantics::empty();
        match opcode {
            Opcode::LoadAddress {
                volatility,
                words: 1,
            } => {
                let pointer = self
                    .b
                    .convert_u_to_ptr(word_pointer, None, address)
                    .unwrap();
                let value = self.load_guest(self.uint, pointer, Some(4), volatility);
                Some((self.uint, value, 1))
            }
            Opcode::LoadAddress { volatility, words } => {
                let (vec_ty, ptr_ty) = if words == 2 {
                    (uvec2, vec2_pointer)
                } else {
                    (uvec4, vec4_pointer)
                };
                let pointer = self.b.convert_u_to_ptr(ptr_ty, None, address).unwrap();
                let value =
                    self.load_guest(vec_ty, pointer, Some(u32::from(words) * 4), volatility);
                Some((vec_ty, value, words))
            }
            Opcode::StoreAddress { volatility, words } => {
                self.emit_store(volatility, words, address, s);
                None
            }
            Opcode::AtomicAddress { operation } => {
                let pointer = self
                    .b
                    .convert_u_to_ptr(word_pointer, None, address)
                    .unwrap();
                Some((
                    self.uint,
                    self.atomic_word(operation, pointer, scope, semantics, s[2]),
                    1,
                ))
            }
            Opcode::CompareExchangeAddress => {
                let pointer = self
                    .b
                    .convert_u_to_ptr(word_pointer, None, address)
                    .unwrap();
                Some((
                    self.uint,
                    self.compare_exchange_word(pointer, scope, semantics, s[2], s[3]),
                    1,
                ))
            }
            _ => unreachable!("only address accesses are emitted here"),
        }
    }

    /// Merges what the access loaded in block `inside` with zero from `header`, where the
    /// address reached no copy, and returns its words.
    fn merge_loaded(
        &mut self,
        loaded: Option<(u32, u32, u8)>,
        inside: u32,
        header: u32,
    ) -> Vec<u32> {
        match loaded {
            None => Vec::new(),
            Some((ty, value, 1)) => {
                let zero = self.constant(0);
                let result = self
                    .b
                    .phi(ty, None, [(value, inside), (zero, header)])
                    .unwrap();
                self.known_types.insert(result, self.uint);
                vec![result]
            }
            Some((vec_ty, value, words)) => {
                let zero = self.constant(0);
                let zero_vec = self.constant_composite(vec_ty, vec![zero; usize::from(words)]);
                let merged = self
                    .b
                    .phi(vec_ty, None, [(value, inside), (zero_vec, header)])
                    .unwrap();
                self.loaded_words(merged, words)
            }
        }
    }

    /// The `words` 32-bit words of `value`, a word or a vector of words.
    fn loaded_words(&mut self, value: u32, words: u8) -> Vec<u32> {
        if words == 1 {
            self.known_types.insert(value, self.uint);
            return vec![value];
        }
        (0..u32::from(words))
            .map(|index| {
                let component = self
                    .b
                    .composite_extract(self.uint, None, value, [index])
                    .unwrap();
                self.known_types.insert(component, self.uint);
                component
            })
            .collect()
    }

    /// Emits the store of the word or words in `s` after the address words to device address
    /// `address`.
    fn emit_store(&mut self, volatility: Volatility, words: u8, address: u32, s: &[u32]) {
        let DeviceAddresses {
            uvec2,
            uvec4,
            word_pointer,
            vec2_pointer,
            vec4_pointer,
            ..
        } = *self.addresses();
        if words == 1 {
            let pointer = self
                .b
                .convert_u_to_ptr(word_pointer, None, address)
                .unwrap();
            self.store_guest(pointer, s[2], Some(4), volatility);
            return;
        }
        let (vec_ty, ptr_ty) = if words == 2 {
            (uvec2, vec2_pointer)
        } else {
            (uvec4, vec4_pointer)
        };
        let pointer = self.b.convert_u_to_ptr(ptr_ty, None, address).unwrap();
        let value = self
            .b
            .composite_construct(vec_ty, None, s[2..2 + usize::from(words)].to_vec())
            .unwrap();
        self.store_guest(pointer, value, Some(u32::from(words) * 4), volatility);
    }

    /// The function translating the address of an `access`, which returns
    /// the device address or 0 where the address reaches no copy.
    fn translation(&mut self, access: Access) -> u32 {
        if let Some(id) = self.addresses().translations[access as usize] {
            return id;
        }
        let id = self.b.id();
        let read_cache = match access {
            Access::Read => Some(self.declare_read_cache()),
            Access::Write | Access::Probe => None,
        };
        if let Some(addresses) = &mut self.addresses {
            addresses.translations[access as usize] = Some(id);
            if read_cache.is_some() {
                addresses.read_cache = read_cache;
            }
        }
        id
    }

    /// Emits the functions the address accesses call. Called once, after
    /// the program's functions.
    pub(super) fn address_functions(&mut self) {
        let Some(addresses) = &self.addresses else {
            return;
        };
        let translations = addresses.translations;
        let fault = addresses.fault;
        for (access, id) in [Access::Read, Access::Write, Access::Probe]
            .into_iter()
            .zip(translations)
        {
            if let Some(id) = id {
                self.translation_function(id, access);
            }
        }
        if translations.iter().any(Option::is_some) {
            self.fault_function(fault);
        }
    }

    /// Emits the translation of an `access`, which a host's compiler may inline at every access;
    /// it is declared `DontInline` where the host asks for that.
    /// A read first returns from the invocation's cache when it holds the
    /// address's page ([`Self::read_cache_hit`]). Otherwise the tables are
    /// walked; nearly every access is to a page with a copy, so that page is
    /// translated by one run of loads and selects without branches: an
    /// absent leaf reads in place of a leaf through the GPU table directory,
    /// and its result is discarded. One branch leaves for a page without a
    /// copy. The translations are the only functions a module emits that
    /// return a 64-bit integer: [`layout::address_accesses`] counts the
    /// accesses by that.
    fn translation_function(&mut self, id: u32, access: Access) {
        let ulong = self.addresses().ulong;
        let ty = match access {
            Access::Read | Access::Probe => self.b.type_function(ulong, [self.uint, self.uint]),
            Access::Write => self
                .b
                .type_function(ulong, [self.uint, self.uint, self.uint]),
        };
        let control = if self.addresses().dont_inline_translations {
            spv::FunctionControl::DONT_INLINE
        } else {
            spv::FunctionControl::NONE
        };
        self.b.begin_function(ulong, Some(id), control, ty).unwrap();
        let low = self.b.function_parameter(self.uint).unwrap();
        let high = self.b.function_parameter(self.uint).unwrap();
        let word_mask = match access {
            Access::Read | Access::Probe => None,
            Access::Write => Some(self.b.function_parameter(self.uint).unwrap()),
        };
        let entry = self.b.id();
        self.begin(entry);
        let read_cache = match access {
            Access::Read => self.addresses().read_cache,
            Access::Write | Access::Probe => None,
        };
        if let Some(cache) = read_cache {
            let offset = self.mask(low, PAGE_OFFSET_MASK);
            self.read_cache_hit(cache, low, high, offset);
            self.try_direct_read(low, high);
        }
        let gpu_directory = self.support_address(layout::SUPPORT_GPU_DIRECTORY_OFFSET);
        let copy_directory = self.support_address(layout::SUPPORT_COPY_DIRECTORY_OFFSET);
        let status = self.support_address(layout::SUPPORT_STATUS_OFFSET);

        if self.addresses().subgroup_uniform {
            self.try_uniform_translation(
                low,
                high,
                gpu_directory,
                copy_directory,
                access,
                read_cache,
            );
        }

        let walk = self.walk(low, high, gpu_directory, copy_directory);
        let Walk {
            copy,
            copied,
            written,
            offset,
            ..
        } = walk;

        let [copied_label, uncopied_label, merge] = [(); 3].map(|()| self.b.id());
        self.b
            .selection_merge(merge, spv::SelectionControl::NONE)
            .unwrap();
        self.b
            .branch_conditional(copied, copied_label, uncopied_label, [])
            .unwrap();
        self.begin(copied_label);
        if let Access::Write = access {
            self.mark_written(written);
        }
        // The entry is the copy's device address with the DRAM flag. A
        // cache buffer's copy need not be page-aligned, but every copy is
        // aligned to `layout::COPY_ADDRESS_ALIGNMENT`, so adding the offset
        // of a naturally aligned access keeps the alignment that the
        // `Aligned` operands of its loads and stores declare.
        let page_base = self.constant_bits64(ulong, !layout::COPY_IN_DRAM);
        let page_base = self.b.bitwise_and(ulong, None, copy, page_base).unwrap();
        if let Some(cache) = read_cache {
            self.read_cache_fill(cache, low, high, page_base);
        }
        let wide_offset = self.b.u_convert(ulong, None, offset).unwrap();
        let copied_address = self.b.i_add(ulong, None, page_base, wide_offset).unwrap();
        let copied_end = self.current_label;
        self.b.branch(merge).unwrap();

        self.begin(uncopied_label);
        let (uncopied_address, uncopied_end) = self.translate_uncopied(
            &walk,
            copy_directory,
            access,
            word_mask,
            (low, high, status),
        );
        self.b.branch(merge).unwrap();

        self.begin(merge);
        let address = self
            .b
            .phi(
                ulong,
                None,
                [
                    (copied_address, copied_end),
                    (uncopied_address, uncopied_end),
                ],
            )
            .unwrap();
        self.b.ret_value(address).unwrap();
        self.b.end_function().unwrap();
    }

    /// Records the first fault in the status block: the access that sets
    /// the fault flag to its own flag stores its address.
    fn fault_function(&mut self, id: u32) {
        let DeviceAddresses {
            ulong,
            word_pointer,
            ..
        } = *self.addresses();
        let void = self.b.type_void();
        let ty = self
            .b
            .type_function(void, [self.uint, self.uint, self.uint, ulong]);
        self.b
            .begin_function(void, Some(id), spv::FunctionControl::NONE, ty)
            .unwrap();
        let fault = self.b.function_parameter(self.uint).unwrap();
        let low = self.b.function_parameter(self.uint).unwrap();
        let high = self.b.function_parameter(self.uint).unwrap();
        let status = self.b.function_parameter(ulong).unwrap();
        let entry = self.b.id();
        self.begin(entry);
        let zero = self.constant(0);
        let flag = self.table_element(status, layout::STATUS_FAULT, zero, 4);
        let flag = self.b.convert_u_to_ptr(word_pointer, None, flag).unwrap();
        let previous = self.compare_exchange_word(
            flag,
            spv::Scope::Device,
            spv::MemorySemantics::empty(),
            zero,
            fault,
        );
        let first = self.b.i_equal(self.boolean, None, previous, zero).unwrap();
        let [record, end] = [(); 2].map(|()| self.b.id());
        self.b
            .selection_merge(end, spv::SelectionControl::NONE)
            .unwrap();
        self.b.branch_conditional(first, record, end, []).unwrap();
        self.begin(record);
        for (offset, word) in layout::STATUS_FAULT_ADDRESS.into_iter().zip([low, high]) {
            let address = self.table_element(status, offset, zero, 4);
            let pointer = self
                .b
                .convert_u_to_ptr(word_pointer, None, address)
                .unwrap();
            self.store_aligned(pointer, word, 4);
        }
        self.b.branch(end).unwrap();
        self.begin(end);
        self.b.ret().unwrap();
        self.b.end_function().unwrap();
    }
}
