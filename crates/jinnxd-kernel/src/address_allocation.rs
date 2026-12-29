use crate::{PreparationError, process::MemoryInner};
use std::ops::Range;
impl MemoryInner {
    pub(crate) fn allocate_va(
        &mut self,
        region: Range<u64>,
        size: u64,
        alignment: u64,
    ) -> Result<Option<Range<u64>>, PreparationError> {
        let guard = 0x4000;
        if region
            .end
            .checked_sub(region.start)
            .is_none_or(|available| available <= size)
        {
            return Ok(None);
        }
        let space_size = self.memory.size();
        if self.aslr_enabled {
            let maximum = (region.end - region.start - size + guard) / alignment;
            for _ in 0..8 {
                let address = (region.start + self.address_random.inclusive(maximum) * alignment)
                    & !(alignment - 1);
                let info = self.permissions.query(address, space_size)?;
                if info.state != crate::PageState::Unmapped {
                    continue;
                }
                let Some(end) = address.checked_add(size) else {
                    return Ok(None);
                };
                if address >= region.start
                    && address >= info.range.start + guard
                    && end
                        .checked_add(guard)
                        .is_some_and(|guard_end| guard_end <= region.end.min(info.range.end))
                {
                    return Ok(Some(address..end));
                }
            }
            let offset = self.address_random.inclusive(maximum) * 0x1000;
            if let Some(start) = region
                .start
                .checked_add(offset)
                .filter(|start| *start < region.end)
                && let Some(range) = self.permissions.first_fit_aligned(
                    start..region.end,
                    size,
                    alignment,
                    guard,
                    space_size,
                )?
            {
                return Ok(Some(range));
            }
        }
        self.permissions
            .first_fit_aligned(region, size, alignment, guard, space_size)
    }
}
