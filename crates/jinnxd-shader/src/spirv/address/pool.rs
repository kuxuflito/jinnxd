//! The pool of pages that hold the copies of pages guest DRAM holds no data for, and the
//! claiming of one by a write.
use super::*;

impl Emitter {
    /// The address of byte `offset` of the pool page that holds writes to
    /// `cpu_page`, a page guest DRAM holds no data for, or 0. A write claims
    /// a free slot when no slot holds the page and marks the word it writes,
    /// and faults the access with a full pool; a read of a page no slot
    /// holds reads zero.
    pub(super) fn pool_page(
        &mut self,
        copy_directory: u32,
        cpu_page: u32,
        offset: u32,
        access: Access,
        word_mask: Option<u32>,
        written: Written,
    ) -> (u32, u32) {
        let ulong = self.addresses().ulong;
        let pool = self.pool(copy_directory);
        let (slot, claimed) = self.find_slot(pool, cpu_page, access);
        let found = self
            .b
            .i_not_equal(self.boolean, None, slot, pool.slots)
            .unwrap();
        let [hit, miss, merge] = [(); 3].map(|()| self.b.id());
        self.b
            .selection_merge(merge, spv::SelectionControl::NONE)
            .unwrap();
        self.b.branch_conditional(found, hit, miss, []).unwrap();
        self.begin(hit);
        if let Some(word_mask) = word_mask {
            self.list_claimed(pool, claimed, slot);
            let words = self.table_element(pool.written, 0, slot, layout::POOL_WRITTEN_BYTES);
            let shift = self.constant(2);
            let word = self
                .b
                .shift_right_logical(self.uint, None, offset, shift)
                .unwrap();
            self.set_bits(words, word, word_mask, |_| ());
            self.mark_written(written);
        }
        let page = self.table_element(pool.pages, 0, slot, 1 << layout::PAGE_BITS);
        let wide_offset = self.b.u_convert(ulong, None, offset).unwrap();
        let address = self.b.i_add(ulong, None, page, wide_offset).unwrap();
        let hit_end = self.current_label;
        self.b.branch(merge).unwrap();
        self.begin(miss);
        self.b.branch(merge).unwrap();
        self.begin(merge);
        let none = self.constant_bits64(ulong, 0);
        let address = self
            .b
            .phi(ulong, None, [(address, hit_end), (none, miss)])
            .unwrap();
        // A read of a page no slot holds reads zero; a write faults.
        let flag = match access {
            Access::Read | Access::Probe => 0,
            Access::Write => layout::STATUS_POOL_FULL,
        };
        let flag = self.constant(flag);
        let zero = self.constant(0);
        let flag = self.b.select(self.uint, None, found, zero, flag).unwrap();
        (address, flag)
    }

    /// Loads the pool's address and slot bits from the copy table directory
    /// and derives the pool's layout: keys, then written words, then pages,
    /// each a run of one element per slot.
    pub(super) fn pool(&mut self, copy_directory: u32) -> Pool {
        let zero = self.constant(0);
        let address = self.table_element(copy_directory, layout::COPY_POOL_ADDRESS_OFFSET, zero, 8);
        let keys = self.load_address(address);
        let address =
            self.table_element(copy_directory, layout::COPY_POOL_SLOT_BITS_OFFSET, zero, 4);
        let bits = self.load_readonly_word(address);
        let one = self.constant(1);
        let slots = self
            .b
            .shift_left_logical(self.uint, None, one, bits)
            .unwrap();
        let written = self.table_element(keys, layout::POOL_KEYS_OFFSET, slots, 4);
        let pages = self.table_element(written, 0, slots, layout::POOL_WRITTEN_BYTES);
        let claimed = self.table_element(pages, 0, slots, 1 << layout::PAGE_BITS);
        Pool {
            keys,
            written,
            pages,
            claimed,
            slots,
            bits,
        }
    }

    /// Appends `slot` to the pool's claimed-slot list when this write has
    /// just claimed it, so the back reads the count and the list instead of
    /// every key.
    pub(super) fn list_claimed(&mut self, pool: Pool, claimed: u32, slot: u32) {
        let [append, listed] = [(); 2].map(|()| self.b.id());
        self.b
            .selection_merge(listed, spv::SelectionControl::NONE)
            .unwrap();
        self.b
            .branch_conditional(claimed, append, listed, [])
            .unwrap();
        self.begin(append);
        let word_pointer = self.addresses().word_pointer;
        let count = self
            .b
            .convert_u_to_ptr(word_pointer, None, pool.claimed)
            .unwrap();
        let one = self.constant(1);
        let index = self.atomic_word(
            ir::AtomicOperation::Add,
            count,
            spv::Scope::Device,
            spv::MemorySemantics::empty(),
            one,
        );
        let entry = self.table_element(pool.claimed, 4, index, 4);
        let entry = self.b.convert_u_to_ptr(word_pointer, None, entry).unwrap();
        self.store_aligned(entry, slot, 4);
        self.b.branch(listed).unwrap();
        self.begin(listed);
    }

    /// The pool slot that holds `cpu_page`, or the pool's slot count when
    /// none does, and whether this write claimed it. Probes from the page's
    /// hash; a write claims the first free slot, so concurrent writes to one
    /// page agree on its slot, and a read stops at a free one.
    pub(super) fn find_slot(&mut self, pool: Pool, cpu_page: u32, access: Access) -> (u32, u32) {
        let one = self.constant(1);
        let key = self.b.i_add(self.uint, None, cpu_page, one).unwrap();
        let hash = self.constant(layout::POOL_HASH);
        let hash = self.b.i_mul(self.uint, None, cpu_page, hash).unwrap();
        let width = self.constant(32);
        let shift = self.b.i_sub(self.uint, None, width, pool.bits).unwrap();
        let home_slot = self
            .b
            .shift_right_logical(self.uint, None, hash, shift)
            .unwrap();
        let zero = self.constant(0);
        let slots = pool.slots;
        let last = self.b.i_sub(self.uint, None, slots, one).unwrap();
        let before = self.current_label;
        let [header, body, continuing, merge, next_probe] = [(); 5].map(|()| self.b.id());
        self.b.branch(header).unwrap();
        self.begin(header);
        let probe = self
            .b
            .phi(self.uint, None, [(zero, before), (next_probe, continuing)])
            .unwrap();
        let remaining = self
            .b
            .u_less_than(self.boolean, None, probe, slots)
            .unwrap();
        self.b
            .loop_merge(merge, continuing, spv::LoopControl::NONE, [])
            .unwrap();
        self.b
            .branch_conditional(remaining, body, merge, [])
            .unwrap();
        self.begin(body);
        let slot = self.b.i_add(self.uint, None, home_slot, probe).unwrap();
        let slot = self.b.bitwise_and(self.uint, None, slot, last).unwrap();
        let address = self.table_element(pool.keys, 0, slot, 4);
        let pointer = self
            .b
            .convert_u_to_ptr(self.addresses().word_pointer, None, address)
            .unwrap();
        let semantics = spv::MemorySemantics::empty();
        let held = match access {
            Access::Read | Access::Probe => {
                let scope = self.constant(spv::Scope::Device as u32);
                let semantics = self.constant(semantics.bits());
                self.b
                    .atomic_load(self.uint, None, pointer, scope, semantics)
                    .unwrap()
            }
            Access::Write => {
                self.compare_exchange_word(pointer, spv::Scope::Device, semantics, zero, key)
            }
        };
        let free = self.b.i_equal(self.boolean, None, held, zero).unwrap();
        let mine = self.b.i_equal(self.boolean, None, held, key).unwrap();
        // A write that finds the slot free has just claimed it.
        let (found, stop) = match access {
            Access::Read | Access::Probe => (
                mine,
                self.b.logical_or(self.boolean, None, mine, free).unwrap(),
            ),
            Access::Write => {
                let found = self.b.logical_or(self.boolean, None, mine, free).unwrap();
                (found, found)
            }
        };
        let result = self.b.select(self.uint, None, found, slot, slots).unwrap();
        let claimed = match access {
            Access::Read | Access::Probe => self.b.constant_false(self.boolean),
            Access::Write => free,
        };
        self.b
            .branch_conditional(stop, merge, continuing, [])
            .unwrap();
        self.begin(continuing);
        self.b
            .i_add(self.uint, Some(next_probe), probe, one)
            .unwrap();
        self.b.branch(header).unwrap();
        self.begin(merge);
        let slot = self
            .b
            .phi(self.uint, None, [(slots, header), (result, body)])
            .unwrap();
        let none = self.b.constant_false(self.boolean);
        let claimed = self
            .b
            .phi(self.boolean, None, [(none, header), (claimed, body)])
            .unwrap();
        (slot, claimed)
    }

    /// Sets the bits the back reads after a write: the page's bit in the
    /// leaf's bitmap of the copy's place and the leaf's summary bit. The
    /// back reads them only once the work completes, so they are set before
    /// the access. Only an invocation that finds the page's bit clear sets
    /// the summary bit: a page bit found set was set by an invocation that
    /// sets the summary bit after it, and the back clears a leaf's page bits
    /// only together with its summary bit.
    pub(super) fn mark_written(&mut self, written: Written) {
        let Written {
            gpu_directory,
            directory_index,
            leaf,
            page,
            copy,
        } = written;
        let ulong = self.addresses().ulong;
        let flag = self.constant_bits64(ulong, layout::COPY_IN_DRAM);
        let place = self.b.bitwise_and(ulong, None, copy, flag).unwrap();
        let none = self.constant_bits64(ulong, 0);
        let in_dram = self.b.i_not_equal(self.boolean, None, place, none).unwrap();
        let dram = self.constant_bits64(ulong, layout::DRAM_WRITTEN_PAGES_OFFSET);
        let offset = self.b.select(ulong, None, in_dram, dram, none).unwrap();
        let zero = self.constant(0);
        let written = self.table_element(leaf, layout::GPU_LEAF_WRITTEN_ADDRESS_OFFSET, zero, 8);
        let written = self.load_address(written);
        let bitmap = self.b.i_add(ulong, None, written, offset).unwrap();
        self.set_bit(bitmap, page, |emitter| {
            let summary =
                emitter.table_element(gpu_directory, layout::GPU_SUMMARY_ADDRESS_OFFSET, zero, 8);
            let summary = emitter.load_address(summary);
            emitter.set_bit(summary, directory_index, |_| ());
        });
    }
}
