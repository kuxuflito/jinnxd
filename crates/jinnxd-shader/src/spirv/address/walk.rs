//! The walk of the GPU and copy tables from a guest GPU virtual address to its page's copy.
use super::*;

impl Emitter {
    /// The CPU page the GPU tables map the address `low`, `high` to, read
    /// without branches: an absent leaf reads in place of a leaf through
    /// `gpu_directory`, and its result is discarded.
    pub(super) fn gpu_page(&mut self, low: u32, high: u32, gpu_directory: u32) -> GpuPage {
        let ulong = self.addresses().ulong;
        let shift = self.constant(HIGH_ADDRESS_BITS);
        let beyond = self
            .b
            .shift_right_logical(self.uint, None, high, shift)
            .unwrap();
        let beyond = self.nonzero(beyond);
        let shift = self.constant(32 - LEAF_OFFSET_BITS);
        let high_part = self
            .b
            .shift_left_logical(self.uint, None, high, shift)
            .unwrap();
        let shift = self.constant(LEAF_OFFSET_BITS);
        let low_part = self
            .b
            .shift_right_logical(self.uint, None, low, shift)
            .unwrap();
        let directory_index = self
            .b
            .bitwise_or(self.uint, None, high_part, low_part)
            .unwrap();
        let directory_index = self.mask(directory_index, layout::GPU_DIRECTORY_ENTRIES as u32 - 1);
        let leaf = self.load_entry(gpu_directory, directory_index);
        let sentinel = self.constant_bits64(ulong, layout::GPU_LEAF_SPARSE);
        let leaf_present = self
            .b
            .u_greater_than(self.boolean, None, leaf, sentinel)
            .unwrap();
        let leaf_sparse = self.entry_equals(leaf, layout::GPU_LEAF_SPARSE);
        let leaf_table = self
            .b
            .select(ulong, None, leaf_present, leaf, gpu_directory)
            .unwrap();

        let shift = self.constant(layout::PAGE_BITS);
        let page = self
            .b
            .shift_right_logical(self.uint, None, low, shift)
            .unwrap();
        let page = self.mask(page, LEAF_PAGE_MASK);
        let element = self.table_element(leaf_table, 0, page, 4);
        let loaded = self.load_readonly_word(element);
        let sparse_page = self.constant(layout::GPU_PAGE_SPARSE);
        let unmapped_page = self.constant(layout::GPU_PAGE_UNMAPPED);
        let absent_page = self
            .b
            .select(self.uint, None, leaf_sparse, sparse_page, unmapped_page)
            .unwrap();
        let cpu_page = self
            .b
            .select(self.uint, None, leaf_present, loaded, absent_page)
            .unwrap();
        let page_present = self
            .b
            .u_less_than(self.boolean, None, cpu_page, sparse_page)
            .unwrap();
        let sparse = self.word_equals(cpu_page, layout::GPU_PAGE_SPARSE);

        GpuPage {
            beyond,
            directory_index,
            leaf_sparse,
            leaf_table,
            page,
            cpu_page,
            page_present,
            sparse,
        }
    }

    /// The copy table entry of the CPU page `cpu_page`, 0 when the page is
    /// not present or its copy leaf is absent, read without branches as
    /// [`Self::gpu_page`] reads.
    pub(super) fn copy_entry(
        &mut self,
        cpu_page: u32,
        page_present: u32,
        copy_directory: u32,
        gpu_directory: u32,
    ) -> u32 {
        let ulong = self.addresses().ulong;
        let shift = self.constant(layout::LEAF_PAGE_BITS);
        let copy_index = self
            .b
            .shift_right_logical(self.uint, None, cpu_page, shift)
            .unwrap();
        let copy_index = self.mask(copy_index, layout::COPY_DIRECTORY_ENTRIES as u32 - 1);
        let copy_leaf = self.load_entry(copy_directory, copy_index);
        let none = self.constant_bits64(ulong, 0);
        let copy_leaf_present = self
            .b
            .i_not_equal(self.boolean, None, copy_leaf, none)
            .unwrap();
        let copy_leaf_present = self
            .b
            .logical_and(self.boolean, None, copy_leaf_present, page_present)
            .unwrap();
        let copy_table = self
            .b
            .select(ulong, None, copy_leaf_present, copy_leaf, gpu_directory)
            .unwrap();
        let copy_page = self.mask(cpu_page, LEAF_PAGE_MASK);
        let loaded = self.load_entry(copy_table, copy_page);
        self.b
            .select(ulong, None, copy_leaf_present, loaded, none)
            .unwrap()
    }

    /// Walks the tables for the address `low`, `high`.
    pub(super) fn walk(
        &mut self,
        low: u32,
        high: u32,
        gpu_directory: u32,
        copy_directory: u32,
    ) -> Walk {
        let GpuPage {
            beyond,
            directory_index,
            leaf_sparse,
            leaf_table,
            page,
            cpu_page,
            page_present,
            sparse,
        } = self.gpu_page(low, high, gpu_directory);
        let copy = self.copy_entry(cpu_page, page_present, copy_directory, gpu_directory);
        let none = self.constant_bits64(self.addresses().ulong, 0);
        let within = self.b.logical_not(self.boolean, None, beyond).unwrap();
        let has_entry = self.b.i_not_equal(self.boolean, None, copy, none).unwrap();
        let hole = self.entry_equals(copy, layout::COPY_HOLE);
        let not_hole = self.b.logical_not(self.boolean, None, hole).unwrap();
        let copied = self
            .b
            .logical_and(self.boolean, None, within, has_entry)
            .unwrap();
        let copied = self
            .b
            .logical_and(self.boolean, None, copied, not_hole)
            .unwrap();
        let written = Written {
            gpu_directory,
            directory_index,
            leaf: leaf_table,
            page,
            copy,
        };
        let offset = self.mask(low, PAGE_OFFSET_MASK);

        Walk {
            within,
            leaf_sparse,
            sparse,
            cpu_page,
            copy,
            hole,
            copied,
            written,
            offset,
        }
    }

    /// Emits the translation of an address whose page has no copy in the
    /// current block: a hole of a mapped page goes to the pool, a sparse page
    /// reads zero, and anything else records a fault for the access, with its
    /// address words and the status block in `faulting`, except for a probe,
    /// which reads zero. Returns the translated
    /// address and the block that ends the path.
    pub(super) fn translate_uncopied(
        &mut self,
        walk: &Walk,
        copy_directory: u32,
        access: Access,
        word_mask: Option<u32>,
        faulting: (u32, u32, u32),
    ) -> (u32, u32) {
        let ulong = self.addresses().ulong;
        let none = self.constant_bits64(ulong, 0);
        let Walk {
            within,
            leaf_sparse,
            sparse,
            cpu_page,
            hole,
            written,
            offset,
            ..
        } = *walk;
        // A hole of a mapped page goes to the pool; a sparse page reads
        // zero; anything else is unmapped and faults.
        let pooled = self
            .b
            .logical_and(self.boolean, None, within, hole)
            .unwrap();
        let [pool_label, zero_or_fault_label, uncopied_merge] = [(); 3].map(|()| self.b.id());
        self.b
            .selection_merge(uncopied_merge, spv::SelectionControl::NONE)
            .unwrap();
        self.b
            .branch_conditional(pooled, pool_label, zero_or_fault_label, [])
            .unwrap();
        self.begin(pool_label);
        let (pool_address, pool_flag) =
            self.pool_page(copy_directory, cpu_page, offset, access, word_mask, written);
        let pool_end = self.current_label;
        self.b.branch(uncopied_merge).unwrap();
        self.begin(zero_or_fault_label);
        let sparse = self
            .b
            .logical_and(self.boolean, None, within, sparse)
            .unwrap();
        let leaf_sparse = self
            .b
            .logical_and(self.boolean, None, within, leaf_sparse)
            .unwrap();
        let zero_read = self
            .b
            .logical_or(self.boolean, None, sparse, leaf_sparse)
            .unwrap();
        let unmapped = self.constant(layout::STATUS_UNMAPPED);
        let zero = self.constant(0);
        let zero_or_fault_flag = self
            .b
            .select(self.uint, None, zero_read, zero, unmapped)
            .unwrap();
        self.b.branch(uncopied_merge).unwrap();
        self.begin(uncopied_merge);
        let uncopied_address = self
            .b
            .phi(
                ulong,
                None,
                [(pool_address, pool_end), (none, zero_or_fault_label)],
            )
            .unwrap();
        let flag = self
            .b
            .phi(
                self.uint,
                None,
                [
                    (pool_flag, pool_end),
                    (zero_or_fault_flag, zero_or_fault_label),
                ],
            )
            .unwrap();
        if !matches!(access, Access::Probe) {
            let fault = self.nonzero(flag);
            self.fault_when(fault, flag, faulting);
        }
        let uncopied_end = self.current_label;

        (uncopied_address, uncopied_end)
    }

    /// Records a fault with status flag `flag` for the access at `low` and
    /// `high` in `status` when `condition` holds.
    pub(super) fn fault_when(&mut self, condition: u32, flag: u32, faulting: (u32, u32, u32)) {
        let (low, high, status) = faulting;
        let [record, recorded] = [(); 2].map(|()| self.b.id());
        self.b
            .selection_merge(recorded, spv::SelectionControl::NONE)
            .unwrap();
        self.b
            .branch_conditional(condition, record, recorded, [])
            .unwrap();
        self.begin(record);
        let void = self.b.type_void();
        let fault = self.addresses().fault;
        self.b
            .function_call(void, None, fault, [flag, low, high, status])
            .unwrap();
        self.b.branch(recorded).unwrap();
        self.begin(recorded);
    }
}
