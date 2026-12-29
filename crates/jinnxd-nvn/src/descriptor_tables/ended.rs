//! Registrations whose texture ended with its memory pool.
//!
//! On the console a registered descriptor names storage by its address, so a slot the game leaves
//! alone shows the texture it next makes there with the same layout. Games rely on it: one that
//! rebuilds a texture in the same place and finds it equal (`nvnTextureCompare`) keeps the slot it
//! registered for the earlier one. The tables name host images, which end with the pool, so the
//! registrations wait here for the image that takes the place of theirs.
use crate::{
    image_table::LayoutKey,
    texture::{Description, Registration},
};
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

/// A texture pool's id and a slot in it.
type Slot = (u32, u32);

/// The registrations that wait for an image, at most one for each slot.
#[derive(Default)]
pub(crate) struct EndedRegistrations {
    by_slot: FxHashMap<Slot, Registration>,
    by_address: FxHashMap<u64, SmallVec<[Slot; 2]>>,
}
impl EndedRegistrations {
    /// Keeps the registration dropped from `slot`, which has none here: registering a slot
    /// removes it.
    pub(super) fn insert(&mut self, slot: Slot, registration: Registration) {
        self.by_slot.insert(slot, registration);
        self.by_address
            .entry(registration.texture.address)
            .or_default()
            .push(slot);
    }
    /// Forgets the registration of `slot`, if one waits.
    pub(super) fn remove(&mut self, slot: Slot) {
        let Some(registration) = self.by_slot.remove(&slot) else {
            return;
        };
        let address = registration.texture.address;
        let slots = self
            .by_address
            .get_mut(&address)
            .expect("each registration is listed at its address");
        slots.retain(|listed| *listed != slot);
        if slots.is_empty() {
            self.by_address.remove(&address);
        }
    }
    /// Forgets the registrations of texture pool `pool`, whose slots ended.
    pub(super) fn remove_pool(&mut self, pool: u32) {
        let slots: Vec<Slot> = self
            .by_slot
            .keys()
            .copied()
            .filter(|slot| slot.0 == pool)
            .collect();
        for slot in slots {
            self.remove(slot);
        }
    }
    /// The registrations that image `image` of `description` at GPU address `address` serves,
    /// naming it.
    pub(crate) fn served_by(
        &self,
        image: u32,
        address: u64,
        description: &Description,
    ) -> Vec<(Slot, Registration)> {
        let Some(slots) = self.by_address.get(&address) else {
            return Vec::new();
        };
        let layout = LayoutKey::of(description);
        slots
            .iter()
            .map(|slot| (*slot, self.by_slot[slot]))
            .filter(|(_, registration)| LayoutKey::of(&registration.texture.description) == layout)
            .map(|(slot, mut registration)| {
                registration.texture.image = image;
                (slot, registration)
            })
            .collect()
    }
}
