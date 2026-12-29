//! The translation of an address every invocation of the subgroup shares, done once for the
//! subgroup.
use super::*;

impl Emitter {
    /// Walks the read-only page tables once for the subgroup when every active invocation
    /// translates the same 4 KiB guest page, with the subgroup's first page as the walk's
    /// coordinates. Returns directly when that page has a copy, and falls through otherwise.
    pub(super) fn try_uniform_translation(
        &mut self,
        low: u32,
        high: u32,
        gpu_directory: u32,
        copy_directory: u32,
        access: Access,
        read_cache: Option<[CacheEntry; 2]>,
    ) {
        let key_low = self.mask(low, !PAGE_OFFSET_MASK);
        let subgroup = self.constant(spv::Scope::Subgroup as u32);
        let first_low = self
            .b
            .group_non_uniform_broadcast_first(self.uint, None, subgroup, key_low)
            .unwrap();
        let first_high = self
            .b
            .group_non_uniform_broadcast_first(self.uint, None, subgroup, high)
            .unwrap();
        let same_low = self
            .b
            .i_equal(self.boolean, None, key_low, first_low)
            .unwrap();
        let same_high = self
            .b
            .i_equal(self.boolean, None, high, first_high)
            .unwrap();
        let same_page = self
            .b
            .logical_and(self.boolean, None, same_low, same_high)
            .unwrap();
        // This vote does without `in_active_lanes`: extra bits of inactive lanes can only send the
        // lanes to the walk of each lane.
        let all_same = self
            .b
            .group_non_uniform_all(self.boolean, None, subgroup, same_page)
            .unwrap();
        let [uniform_label, uniform_copied, uniform_miss, fallback_label] =
            [(); 4].map(|()| self.b.id());
        self.b
            .selection_merge(fallback_label, spv::SelectionControl::NONE)
            .unwrap();
        self.b
            .branch_conditional(all_same, uniform_label, fallback_label, [])
            .unwrap();
        self.begin(uniform_label);
        let walk = self.walk(first_low, first_high, gpu_directory, copy_directory);
        self.b
            .selection_merge(uniform_miss, spv::SelectionControl::NONE)
            .unwrap();
        self.b
            .branch_conditional(walk.copied, uniform_copied, uniform_miss, [])
            .unwrap();
        self.begin(uniform_copied);
        if let Access::Write = access {
            if self.stage != Stage::Fragment {
                let elected = self
                    .b
                    .group_non_uniform_elect(self.boolean, None, subgroup)
                    .unwrap();
                let [mark_label, marked_label] = [(); 2].map(|()| self.b.id());
                self.b
                    .selection_merge(marked_label, spv::SelectionControl::NONE)
                    .unwrap();
                self.b
                    .branch_conditional(elected, mark_label, marked_label, [])
                    .unwrap();
                self.begin(mark_label);
                self.mark_written(walk.written);
                self.b.branch(marked_label).unwrap();
                self.begin(marked_label);
            } else {
                self.mark_written(walk.written);
            }
        }
        let ulong = self.addresses().ulong;
        let page_base = self.constant_bits64(ulong, !layout::COPY_IN_DRAM);
        let page_base = self
            .b
            .bitwise_and(ulong, None, walk.copy, page_base)
            .unwrap();
        if let Some(cache) = read_cache {
            self.read_cache_fill(cache, first_low, first_high, page_base);
        }
        let offset = self.mask(low, PAGE_OFFSET_MASK);
        let wide_offset = self.b.u_convert(ulong, None, offset).unwrap();
        let address = self.b.i_add(ulong, None, page_base, wide_offset).unwrap();
        self.b.ret_value(address).unwrap();
        self.begin(uniform_miss);
        self.b.branch(fallback_label).unwrap();
        self.begin(fallback_label);
    }
}
