//! The per-invocation cache of the last two pages a program's reads translated, and the read
//! through the GPU table directory alone.
use super::*;

impl Emitter {
    /// Declares the read cache's Private variables while the program's
    /// functions are emitted, so that entry points listing every global
    /// variable list them. A key's low word starts with offset bits set,
    /// which no key has.
    pub(super) fn declare_read_cache(&mut self) -> [CacheEntry; 2] {
        let ulong = self.addresses().ulong;
        let word_pointer = self
            .b
            .type_pointer(None, spv::StorageClass::Private, self.uint);
        let address_pointer = self.b.type_pointer(None, spv::StorageClass::Private, ulong);
        let no_key = self.constant(u32::MAX);
        let zero = self.constant(0);
        let none = self.constant_bits64(ulong, 0);
        [(); 2].map(|()| {
            let [key_low, key_high, base] = [
                (word_pointer, no_key),
                (word_pointer, zero),
                (address_pointer, none),
            ]
            .map(|(ty, initializer)| {
                let id = self.b.id();
                self.b
                    .module_mut()
                    .types_global_values
                    .push(rspirv::dr::Instruction::new(
                        spv::Op::Variable,
                        Some(ty),
                        Some(id),
                        vec![
                            Operand::StorageClass(spv::StorageClass::Private),
                            Operand::IdRef(initializer),
                        ],
                    ));
                id
            });
            CacheEntry {
                key_low,
                key_high,
                base,
            }
        })
    }

    /// Returns from the read translation at the start of a page the read
    /// cache holds, and continues in a new block otherwise.
    ///
    /// The cache is exact: it holds only translations that ended at a copy,
    /// copy table entries change in command order between commands and
    /// never during an invocation, and each invocation has its own cache.
    pub(super) fn read_cache_hit(
        &mut self,
        cache: [CacheEntry; 2],
        low: u32,
        high: u32,
        offset: u32,
    ) {
        let ulong = self.addresses().ulong;
        let key_low = self.mask(low, !PAGE_OFFSET_MASK);
        let (mut hits, mut bases) = ([0u32; 2], [0u32; 2]);
        for (index, entry) in cache.into_iter().enumerate() {
            let low_key = self
                .b
                .load(self.uint, None, entry.key_low, None, [])
                .unwrap();
            let high_key = self
                .b
                .load(self.uint, None, entry.key_high, None, [])
                .unwrap();
            let low_equal = self
                .b
                .i_equal(self.boolean, None, low_key, key_low)
                .unwrap();
            let high_equal = self.b.i_equal(self.boolean, None, high_key, high).unwrap();
            hits[index] = self
                .b
                .logical_and(self.boolean, None, low_equal, high_equal)
                .unwrap();
            bases[index] = self.b.load(ulong, None, entry.base, None, []).unwrap();
        }
        let hit = self
            .b
            .logical_or(self.boolean, None, hits[0], hits[1])
            .unwrap();
        let [hit_label, walk_label] = [(); 2].map(|()| self.b.id());
        self.b
            .selection_merge(walk_label, spv::SelectionControl::NONE)
            .unwrap();
        self.b
            .branch_conditional(hit, hit_label, walk_label, [])
            .unwrap();
        self.begin(hit_label);
        let base = self
            .b
            .select(ulong, None, hits[0], bases[0], bases[1])
            .unwrap();
        let wide_offset = self.b.u_convert(ulong, None, offset).unwrap();
        let address = self.b.i_add(ulong, None, base, wide_offset).unwrap();
        self.b.ret_value(address).unwrap();
        self.begin(walk_label);
    }

    /// Translates a read in a 64 MiB leaf whose pages map in order onto one contiguous buffer
    /// with one 16-byte read of the direct directory and 32-bit bounds checks, instead of
    /// walking the four table levels.
    pub(super) fn try_direct_read(&mut self, low: u32, high: u32) {
        let ulong = self.addresses().ulong;
        let direct_directory = self.support_address(layout::SUPPORT_DIRECT_DIRECTORY_OFFSET);
        let zero64 = self.constant_bits64(ulong, 0);
        let has_direct = self
            .b
            .i_not_equal(self.boolean, None, direct_directory, zero64)
            .unwrap();
        let phys_high_limit = self.constant(1u32 << (layout::CPU_ADDRESS_BITS - 32));
        let in_phys = self
            .b
            .u_less_than(self.boolean, None, high, phys_high_limit)
            .unwrap();
        let can_direct = self
            .b
            .logical_and(self.boolean, None, has_direct, in_phys)
            .unwrap();

        let [direct_label, hit_label, miss_label] = [(); 3].map(|()| self.b.id());
        self.b
            .selection_merge(miss_label, spv::SelectionControl::NONE)
            .unwrap();
        self.b
            .branch_conditional(can_direct, direct_label, miss_label, [])
            .unwrap();
        self.begin(direct_label);

        let shift_hi = self.constant(32 - LEAF_OFFSET_BITS);
        let high_part = self
            .b
            .shift_left_logical(self.uint, None, high, shift_hi)
            .unwrap();
        let shift_lo = self.constant(LEAF_OFFSET_BITS);
        let low_part = self
            .b
            .shift_right_logical(self.uint, None, low, shift_lo)
            .unwrap();
        let dir_index = self
            .b
            .bitwise_or(self.uint, None, high_part, low_part)
            .unwrap();
        let entry_addr = self.table_element(
            direct_directory,
            0,
            dir_index,
            layout::DIRECT_DIRECTORY_ENTRY_BYTES,
        );
        let entry = self.load_readonly_vec4(entry_addr);
        let start = self
            .b
            .composite_extract(self.uint, None, entry, [2])
            .unwrap();
        let len = self
            .b
            .composite_extract(self.uint, None, entry, [3])
            .unwrap();
        let in_leaf = self.mask(low, (1u32 << LEAF_OFFSET_BITS) - 1);
        let rel = self.b.i_sub(self.uint, None, in_leaf, start).unwrap();
        let hit = self.b.u_less_than(self.boolean, None, rel, len).unwrap();

        let inner_miss = self.b.id();
        self.b
            .selection_merge(inner_miss, spv::SelectionControl::NONE)
            .unwrap();
        self.b
            .branch_conditional(hit, hit_label, inner_miss, [])
            .unwrap();
        self.begin(hit_label);
        let base_lo = self
            .b
            .composite_extract(self.uint, None, entry, [0])
            .unwrap();
        let base_hi = self
            .b
            .composite_extract(self.uint, None, entry, [1])
            .unwrap();
        let base_lo64 = self.b.u_convert(ulong, None, base_lo).unwrap();
        let base_hi64 = self.b.u_convert(ulong, None, base_hi).unwrap();
        let shift32 = self.constant(32);
        let base_hi_shifted = self
            .b
            .shift_left_logical(ulong, None, base_hi64, shift32)
            .unwrap();
        let base_bda = self
            .b
            .bitwise_or(ulong, None, base_hi_shifted, base_lo64)
            .unwrap();
        let wide_in_leaf = self.b.u_convert(ulong, None, in_leaf).unwrap();
        let address = self.b.i_add(ulong, None, base_bda, wide_in_leaf).unwrap();
        self.b.ret_value(address).unwrap();

        self.begin(inner_miss);
        self.b.branch(miss_label).unwrap();
        self.begin(miss_label);
    }

    /// Puts the page of `low`, `high`, whose copy starts at `page_base`, in
    /// the read cache's first entry, moving that entry to the second.
    pub(super) fn read_cache_fill(
        &mut self,
        cache: [CacheEntry; 2],
        low: u32,
        high: u32,
        page_base: u32,
    ) {
        let ulong = self.addresses().ulong;
        let [first, second] = cache;
        for (from, to, ty) in [
            (first.key_low, second.key_low, self.uint),
            (first.key_high, second.key_high, self.uint),
            (first.base, second.base, ulong),
        ] {
            let value = self.b.load(ty, None, from, None, []).unwrap();
            self.b.store(to, value, None, []).unwrap();
        }
        let key_low = self.mask(low, !PAGE_OFFSET_MASK);
        self.b.store(first.key_low, key_low, None, []).unwrap();
        self.b.store(first.key_high, high, None, []).unwrap();
        self.b.store(first.base, page_base, None, []).unwrap();
    }
}
