use super::{MultiRange, interval_tree::IntervalTree};
use std::sync::Arc;

/// An item stored by the memory ranges it occupies.
pub trait MultiRangeItem {
    fn range(&self) -> MultiRange;

    fn base_address(&self) -> u64 {
        self.range().base_address()
    }
}

/// Items indexed by each mapped sub-range of their `MultiRange`, for overlap
/// queries by address or range. An item's range must not change while it is
/// in the list.
pub struct MultiRangeList<T> {
    items: IntervalTree<T>,
}

impl<T> Default for MultiRangeList<T> {
    fn default() -> Self {
        Self {
            items: IntervalTree::default(),
        }
    }
}

impl<T: MultiRangeItem> MultiRangeList<T> {
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    pub fn add(&mut self, item: Arc<T>) {
        for range in item
            .range()
            .sub_ranges()
            .filter(|range| !range.is_unmapped())
        {
            self.items
                .add(range.address, range.end_address(), item.clone());
        }
    }

    pub fn remove(&mut self, item: &Arc<T>) -> bool {
        let mut removed = 0;
        for range in item
            .range()
            .sub_ranges()
            .filter(|range| !range.is_unmapped())
        {
            removed += self.items.remove(range.address, item);
        }
        removed > 0
    }

    /// Replaces `output` with the items overlapping `range`, each once.
    pub fn find_overlaps(&self, range: &MultiRange, output: &mut Vec<Arc<T>>) {
        output.clear();
        for range in range.sub_ranges().filter(|range| !range.is_unmapped()) {
            self.items
                .overlaps(range.address, range.end_address(), output);
        }
        if output.len() > 1 {
            let mut kept = 0;
            for index in 0..output.len() {
                if !output[..kept]
                    .iter()
                    .any(|item| Arc::ptr_eq(item, &output[index]))
                {
                    output.swap(kept, index);
                    kept += 1;
                }
            }
            output.truncate(kept);
        }
    }

    /// The items whose base address is `address`, borrowed from the list.
    pub fn at_base_address(&self, address: u64) -> impl Iterator<Item = &Arc<T>> {
        self.items
            .starting_at(address)
            .filter(move |item| item.base_address() == address)
    }

    /// Every item once, in base address order.
    pub fn items(&self) -> Vec<Arc<T>> {
        self.items
            .entries()
            .into_iter()
            .filter(|(start, item)| *start == item.base_address())
            .map(|(_, item)| item)
            .collect()
    }
}
