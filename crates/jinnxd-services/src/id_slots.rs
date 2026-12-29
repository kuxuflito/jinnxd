//! Objects named by small ids that a service hands out.

/// Objects by id; ids run from 1, so 0 is never an id. A removed object's id
/// is free until a new object takes it.
pub(crate) struct IdSlots<T>(Vec<Option<T>>);

impl<T> Default for IdSlots<T> {
    fn default() -> Self {
        Self(Vec::new())
    }
}

impl<T> IdSlots<T> {
    /// Stores `value` under the lowest free id; `None` when no u32 id is left.
    pub(crate) fn insert(&mut self, value: T) -> Option<u32> {
        let index = self
            .0
            .iter()
            .position(Option::is_none)
            .unwrap_or(self.0.len());
        let id = u32::try_from(index + 1).ok()?;
        if index == self.0.len() {
            self.0.push(Some(value));
        } else {
            self.0[index] = Some(value);
        }
        Some(id)
    }

    pub(crate) fn get(&self, id: u32) -> Option<&T> {
        self.0.get(Self::index(id)?)?.as_ref()
    }

    pub(crate) fn get_mut(&mut self, id: u32) -> Option<&mut T> {
        self.0.get_mut(Self::index(id)?)?.as_mut()
    }

    pub(crate) fn remove(&mut self, id: u32) -> Option<T> {
        self.0.get_mut(Self::index(id)?)?.take()
    }

    /// The stored objects, in id order.
    pub(crate) fn iter_mut(&mut self) -> impl Iterator<Item = &mut T> {
        self.0.iter_mut().flatten()
    }

    fn index(id: u32) -> Option<usize> {
        usize::try_from(id.checked_sub(1)?).ok()
    }
}
