//! Registrations a pending submission saw before later work replaced them.
//! A slot keeps its first value. Only releasing or replacing a pool copies its other slots.
use super::{
    DescriptorChange, DescriptorPool, DescriptorTables, RegisteredSampler, RegisteredTexture,
    ResolvedViews, slot_of,
};
use crate::{image_table::LayoutKey, images::HostImages, texture::Registration};
use rustc_hash::FxHashMap;

#[derive(Default)]
pub(crate) struct DescriptorSnapshot {
    textures: FxHashMap<u32, SavedPool<RegisteredTexture>>,
    samplers: FxHashMap<u32, SavedPool<RegisteredSampler>>,
    /// The slots, or whole pools, whose registrations the last exchange changed.
    changes: Vec<(DescriptorPool, Option<u32>)>,
}

/// Whether two registrations show the same thing; a resolution is not part of it.
trait SameRegistration {
    fn same(&self, other: &Self) -> bool;
}
impl SameRegistration for RegisteredTexture {
    fn same(&self, other: &Self) -> bool {
        self.registration == other.registration
    }
}
impl SameRegistration for RegisteredSampler {
    fn same(&self, other: &Self) -> bool {
        self.state.0 == other.state.0
    }
}
fn same_entry<T: SameRegistration>(left: &Option<T>, right: &Option<T>) -> bool {
    match (left, right) {
        (Some(left), Some(right)) => left.same(right),
        (None, None) => true,
        _ => false,
    }
}

enum SavedPool<T> {
    Slots(FxHashMap<u32, Option<T>>),
    Whole(Option<Box<[Option<T>]>>),
}

impl<T> SavedPool<T> {
    fn capture(
        &mut self,
        current: Option<&[Option<T>]>,
        slot: Option<u32>,
        mut copy: impl FnMut(&T) -> T,
    ) {
        let Self::Slots(saved) = self else { return };
        if let Some(slot) = slot {
            saved
                .entry(slot)
                .or_insert_with(|| current?.get(slot as usize)?.as_ref().map(&mut copy));
        } else {
            *self = Self::Whole(current.map(|entries| {
                entries
                    .iter()
                    .enumerate()
                    .map(|(i, entry)| {
                        let i = i as u32;
                        saved
                            .remove(&i)
                            .unwrap_or_else(|| entry.as_ref().map(&mut copy))
                    })
                    .collect()
            }));
        }
    }

    /// Exchanges the saved entries that differ from the live ones of `pool`, listing each slot
    /// exchanged in `changes`, or the pool when its slots do not match one for one.
    fn exchange(
        &mut self,
        current: &mut Option<Box<[Option<T>]>>,
        pool: DescriptorPool,
        changes: &mut Vec<(DescriptorPool, Option<u32>)>,
    ) where
        T: SameRegistration,
    {
        match self {
            Self::Whole(saved) => {
                if let (Some(saved), Some(live)) = (saved.as_deref_mut(), current.as_deref_mut())
                    && saved.len() == live.len()
                {
                    for (slot, (saved, live)) in saved.iter_mut().zip(live).enumerate() {
                        exchange_entry(saved, live, (pool, slot as u32), changes);
                    }
                } else {
                    std::mem::swap(saved, current);
                    changes.push((pool, None));
                }
            }
            Self::Slots(saved) => {
                let live = current.as_mut().expect("saved slots belong to a live pool");
                for (&slot, saved) in saved {
                    exchange_entry(saved, &mut live[slot as usize], (pool, slot), changes);
                }
            }
        }
    }

    fn for_each(&mut self, mut visit: impl FnMut(&mut T)) {
        self.retain(|entry| {
            visit(entry);
            true
        });
    }
    /// Keeps the entries `keep` returns true for; the others read as missing.
    fn retain(&mut self, mut keep: impl FnMut(&mut T) -> bool) {
        let visit = |slot: &mut Option<T>| {
            slot.take_if(|entry| !keep(entry));
        };
        match self {
            Self::Whole(pool) => pool
                .iter_mut()
                .flat_map(|slots| slots.iter_mut())
                .for_each(visit),
            Self::Slots(slots) => slots.values_mut().for_each(visit),
        }
    }
}

fn exchange_entry<T: SameRegistration>(
    saved: &mut Option<T>,
    live: &mut Option<T>,
    (pool, slot): (DescriptorPool, u32),
    changes: &mut Vec<(DescriptorPool, Option<u32>)>,
) {
    if !same_entry(saved, live) {
        std::mem::swap(saved, live);
        changes.push((pool, Some(slot)));
    }
}

impl DescriptorSnapshot {
    pub(crate) fn capture(
        &mut self,
        change: &DescriptorChange,
        tables: &DescriptorTables,
        images: &mut HostImages,
    ) {
        let (pool, slot) = change.target();
        match pool {
            DescriptorPool::Textures(id) => {
                let pool = tables.textures.get(id as usize).and_then(Option::as_deref);
                self.textures
                    .entry(id)
                    .or_insert_with(|| SavedPool::Slots(FxHashMap::default()))
                    .capture(pool, slot, |texture| {
                        images.retain_name(texture.registration.texture.image);
                        RegisteredTexture {
                            registration: texture.registration,
                            resolved: ResolvedViews::default(),
                        }
                    });
            }
            DescriptorPool::Samplers(id) => {
                let pool = tables.samplers.get(id as usize).and_then(Option::as_deref);
                self.samplers
                    .entry(id)
                    .or_insert_with(|| SavedPool::Slots(FxHashMap::default()))
                    .capture(pool, slot, |sampler| *sampler);
            }
        }
    }

    /// Exchanges the saved registrations that differ from the live ones. A remap may have
    /// changed a saved registration's backing between runs, so only the live table keeps
    /// resolved views. Returns the slots, or whole pools, whose registrations changed.
    pub(crate) fn exchange(
        &mut self,
        tables: &mut DescriptorTables,
    ) -> &[(DescriptorPool, Option<u32>)] {
        self.changes.clear();
        for (&pool, saved) in &mut self.textures {
            let pool_tables = slot_of(&mut tables.textures, pool);
            saved.exchange(
                pool_tables,
                DescriptorPool::Textures(pool),
                &mut self.changes,
            );
            saved.for_each(|texture| {
                std::mem::take(&mut texture.resolved)
                    .drop_into(&mut tables.dropped_views, &mut tables.dropped_buffer_views);
            });
        }
        for (&pool, saved) in &mut self.samplers {
            let pool_tables = slot_of(&mut tables.samplers, pool);
            saved.exchange(
                pool_tables,
                DescriptorPool::Samplers(pool),
                &mut self.changes,
            );
        }
        &self.changes
    }

    /// Moves the saved registrations of the released images `released`, sorted, to the images that
    /// took their place, at the same address with the same layout, and drops the others. Adds the
    /// moved ones to `moved`: their images have yet to admit their views.
    pub(crate) fn replace_released(
        &mut self,
        released: &[u32],
        images: &mut HostImages,
        moved: &mut Vec<Registration>,
    ) {
        for saved in self.textures.values_mut() {
            saved.retain(|registered| {
                let texture = &mut registered.registration.texture;
                if released.binary_search(&texture.image).is_err() {
                    return true;
                }
                let layout = LayoutKey::of(&texture.description);
                let placed = images
                    .placed()
                    .find(|(_, address, description)| {
                        *address == texture.address && LayoutKey::of(description) == layout
                    })
                    .map(|(image, ..)| image);
                let Some(image) = placed else {
                    return false;
                };
                texture.image = image;
                images.retain_name(image);
                moved.push(registered.registration);
                true
            });
        }
    }

    /// Releases the names retained at capture. True if the last name of a dormant surface ended.
    pub(crate) fn release(mut self, images: &mut HostImages) -> bool {
        let mut ended = false;
        for saved in self.textures.values_mut() {
            saved.for_each(|texture| {
                ended |= images.release_name(texture.registration.texture.image);
            });
        }
        ended
    }
}
