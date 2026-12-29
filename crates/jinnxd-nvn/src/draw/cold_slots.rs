//! The texture pool slots for which a bound handle takes the cold path: slots with an element
//! that reads as missing for a reason, and slots whose registration named a surface when a
//! placement turned it dormant. A handle change tests one bit; the cold path tells the two apart
//! and clears the bit of a slot that is neither.
use rustc_hash::FxHashMap;

const BITS: u32 = u64::BITS;

/// One bit per texture pool slot, by texture pool id.
#[derive(Default)]
pub(super) struct SlotBits {
    bits: Vec<Vec<u64>>,
}

impl SlotBits {
    pub(super) fn is_set(&self, pool: u32, slot: u32) -> bool {
        self.bits
            .get(pool as usize)
            .and_then(|bits| bits.get((slot / BITS) as usize))
            .is_some_and(|word| word & (1 << (slot % BITS)) != 0)
    }
    pub(super) fn set(&mut self, pool: u32, slot: u32) {
        let pool = pool as usize;
        if self.bits.len() <= pool {
            self.bits.resize_with(pool + 1, Vec::new);
        }
        let bits = &mut self.bits[pool];
        let word = (slot / BITS) as usize;
        if bits.len() <= word {
            bits.resize(word + 1, 0);
        }
        bits[word] |= 1 << (slot % BITS);
    }
    pub(super) fn clear(&mut self, pool: u32, slot: u32) {
        if let Some(word) = self
            .bits
            .get_mut(pool as usize)
            .and_then(|bits| bits.get_mut((slot / BITS) as usize))
        {
            *word &= !(1 << (slot % BITS));
        }
    }
    /// Clears the bits of texture pool `pool`'s slots.
    fn clear_pool(&mut self, pool: u32) {
        if let Some(bits) = self.bits.get_mut(pool as usize) {
            bits.clear();
        }
    }
}

#[derive(Default)]
pub(super) struct ColdSlots {
    bits: SlotBits,
    /// The elements that read as missing for a reason, one per array, by texture pool and slot.
    refusals: FxHashMap<(u32, u32), u32>,
}

impl ColdSlots {
    /// Whether a handle naming `slot` of texture pool `pool` takes the cold path.
    pub(super) fn is_cold(&self, pool: u32, slot: u32) -> bool {
        self.bits.is_set(pool, slot)
    }
    /// Whether a handle naming `slot` of texture pool `pool` wakes the surface the slot names.
    pub(super) fn wakes(&self, pool: u32, slot: u32) -> bool {
        self.is_cold(pool, slot) && !self.is_refused(pool, slot)
    }
    /// Whether an element of `slot` of texture pool `pool` reads as missing for a reason.
    pub(super) fn is_refused(&self, pool: u32, slot: u32) -> bool {
        self.refusals.contains_key(&(pool, slot))
    }
    /// Whether any element reads as missing for a reason.
    pub(super) fn any_refused(&self) -> bool {
        !self.refusals.is_empty()
    }
    /// A handle naming `slot` of texture pool `pool` takes the cold path.
    pub(super) fn set(&mut self, pool: u32, slot: u32) {
        self.bits.set(pool, slot);
    }
    /// A handle naming `slot` of texture pool `pool` no longer takes the cold path.
    pub(super) fn clear(&mut self, pool: u32, slot: u32) {
        self.bits.clear(pool, slot);
    }
    /// An element of `slot` of texture pool `pool` reads as missing for a reason.
    pub(super) fn add_refusal(&mut self, pool: u32, slot: u32) {
        *self.refusals.entry((pool, slot)).or_default() += 1;
        self.set(pool, slot);
    }
    /// An element of `slot` of texture pool `pool` that read as missing for a reason was
    /// written again. The slot's bit stays until a handle's cold path finds it neither refused
    /// nor naming a dormant surface.
    pub(super) fn remove_refusal(&mut self, pool: u32, slot: u32) {
        if let Some(count) = self.refusals.get_mut(&(pool, slot)) {
            *count -= 1;
            if *count == 0 {
                self.refusals.remove(&(pool, slot));
            }
        }
    }
    /// Forgets texture pool `pool`'s slots; true when one of them was refused.
    pub(super) fn remove_pool(&mut self, pool: u32) -> bool {
        self.bits.clear_pool(pool);
        let before = self.refusals.len();
        self.refusals.retain(|&(refused, _), _| refused != pool);
        self.refusals.len() != before
    }
}
