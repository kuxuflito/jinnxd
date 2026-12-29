use super::ExecutionMode;
mod factory;
mod table;

pub(super) struct Entry {
    mask: u32,
    value: u32,
    excluded_mask: u32,
    excluded_value: u32,
    pub(super) name: &'static str,
    pub(super) emitter: &'static str,
    pub(super) factory: &'static str,
    mode: ExecutionMode,
    pub(super) size: u8,
}

impl Entry {
    /// Half-precision arithmetic entries, gated by `GuestFeatures` and decoded
    /// with the half format.
    pub(super) fn is_half_precision(&self) -> bool {
        matches!(self.factory, "OpCodeSimdHalf" | "OpCodeSimdHalfElem")
    }
}

pub(super) fn factory_undefined(entry: &Entry, raw: u32) -> bool {
    factory::undefined(entry, raw)
}

pub(super) fn lookup(mode: ExecutionMode, word: u32) -> Option<&'static Entry> {
    table::ENTRIES.iter().find(|entry| {
        entry.mode == mode
            && word & entry.mask == entry.value
            && (entry.excluded_mask == 0 || word & entry.excluded_mask != entry.excluded_value)
    })
}
