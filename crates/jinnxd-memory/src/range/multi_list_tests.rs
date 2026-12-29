use super::{INVALID_ADDRESS, MemoryRange, MultiRange, MultiRangeItem, MultiRangeList};
use std::sync::Arc;

/// An item with its insertion number.
struct Item(MultiRange, u64);
impl MultiRangeItem for Item {
    fn range(&self) -> MultiRange {
        self.0.clone()
    }
}

struct Random(u64);
impl Random {
    fn below(&mut self, limit: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % limit
    }
    fn range(&mut self, mapped: bool) -> MultiRange {
        let ranges = (0..1 + self.below(3))
            .map(|index| {
                let size = 1 + self.below(0x400);
                if self.below(8) == 0 && !(mapped && index == 0) {
                    MemoryRange::new(INVALID_ADDRESS, size)
                } else {
                    MemoryRange::new(self.below(0x10000), size)
                }
            })
            .collect();
        MultiRange::from_ranges(ranges)
    }
}

fn sorted(mut items: Vec<Arc<Item>>) -> Vec<*const Item> {
    let mut pointers: Vec<_> = items.drain(..).map(|item| Arc::as_ptr(&item)).collect();
    pointers.sort_unstable();
    pointers
}

/// Overlap and base-address queries agree with a scan of every live item
/// while items are added and removed in random order. Overlaps come by query
/// sub-range, then by item sub-range start and insertion, each item once.
#[test]
fn queries_match_a_full_scan() {
    let mut random = Random(0x1234_5678_9abc_def1);
    let mut list = MultiRangeList::default();
    let mut live: Vec<Arc<Item>> = Vec::new();
    let mut output = Vec::new();
    for added in 0..4000 {
        if live.is_empty() || random.below(3) != 0 {
            let item = Arc::new(Item(random.range(true), added));
            list.add(item.clone());
            live.push(item);
        } else {
            let item = live.swap_remove(random.below(live.len() as u64) as usize);
            assert!(list.remove(&item));
            assert!(!list.remove(&item));
        }
        assert_eq!(sorted(list.items()), sorted(live.clone()));

        let query = random.range(false);
        list.find_overlaps(&query, &mut output);
        let mut expected: Vec<*const Item> = Vec::new();
        for other in query.sub_ranges().filter(|range| !range.is_unmapped()) {
            let mut entries: Vec<_> = live
                .iter()
                .flat_map(|item| {
                    item.0
                        .sub_ranges()
                        .filter(|range| !range.is_unmapped() && range.overlaps(other))
                        .map(move |range| (range.address, item.1, Arc::as_ptr(item)))
                })
                .collect();
            entries.sort_by_key(|&(address, added, _)| (address, added));
            for (_, _, item) in entries {
                if !expected.contains(&item) {
                    expected.push(item);
                }
            }
        }
        let found: Vec<_> = output.iter().map(Arc::as_ptr).collect();
        assert_eq!(found, expected);

        let base = live[random.below(live.len() as u64) as usize].base_address();
        let found = list.at_base_address(base).cloned().collect();
        let expected = live
            .iter()
            .filter(|item| item.base_address() == base)
            .cloned()
            .collect();
        assert_eq!(sorted(found), sorted(expected));
    }
    assert_eq!(sorted(list.items()), sorted(live));
}
