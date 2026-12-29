//! The render thread's resource tables and the cells through which other
//! threads read natives the render thread created.
use super::{Result, ids::ResourceId};
use std::sync::{Arc, Condvar, Mutex, OnceLock, Weak};

/// A table of one resource kind, indexed by id on the render thread. An entry
/// holds the strong native reference other threads upgrade from.
pub(super) struct Slab<K, T> {
    entries: Vec<Entry<T>>,
    kind: std::marker::PhantomData<fn() -> K>,
}
struct Entry<T> {
    generation: u32,
    state: State<T>,
}
enum State<T> {
    Empty,
    Live(Arc<T>),
    /// Creation failed; uses report the creation error.
    Failed(Arc<crate::Error>),
}
impl<K, T> Default for Slab<K, T> {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
            kind: std::marker::PhantomData,
        }
    }
}
impl<K, T> Slab<K, T> {
    /// Fills `id`'s entry with a creation result. An earlier generation in
    /// the entry was already deleted (the id rule at `IdAllocator`).
    pub(super) fn insert(&mut self, id: ResourceId<K>, value: Result<Arc<T>>) {
        let index = id.index();
        if index >= self.entries.len() {
            self.entries.resize_with(index + 1, || Entry {
                generation: 0,
                state: State::Empty,
            });
        }
        self.entries[index] = Entry {
            generation: id.generation(),
            state: match value {
                Ok(value) => State::Live(value),
                Err(error) => State::Failed(error),
            },
        };
    }
    /// Empties `id`'s entry, returning its native.
    pub(super) fn remove(&mut self, id: ResourceId<K>) -> Option<Arc<T>> {
        let entry = self.entries.get_mut(id.index())?;
        if entry.generation != id.generation() {
            return None;
        }
        match std::mem::replace(&mut entry.state, State::Empty) {
            State::Live(value) => Some(value),
            State::Empty | State::Failed(_) => None,
        }
    }
    /// The native of `id`; none when the resource was deleted.
    #[inline]
    pub(super) fn find(&self, id: ResourceId<K>) -> Result<Option<&Arc<T>>> {
        match self.entries.get(id.index()) {
            Some(entry) if entry.generation == id.generation() => match &entry.state {
                State::Live(value) => Ok(Some(value)),
                State::Failed(error) => Err(error.clone()),
                State::Empty => Ok(None),
            },
            _ => Ok(None),
        }
    }
    /// The native of `id`, which a command uses.
    #[inline]
    pub(super) fn get(&self, id: ResourceId<K>) -> Result<&Arc<T>> {
        self.find(id)?.ok_or_else(missing)
    }
}
#[cold]
fn missing() -> Arc<crate::Error> {
    Arc::new(crate::Error::Unsupported("GAL resource is not available"))
}

/// Readers on other threads wait for native creation, then upgrade the render
/// thread's weak reference.
pub(super) struct NativeCell<T> {
    value: OnceLock<Result<Weak<T>>>,
    wait: Mutex<()>,
    changed: Condvar,
}
impl<T> NativeCell<T> {
    pub(super) fn new() -> Arc<Self> {
        Arc::new(Self {
            value: OnceLock::new(),
            wait: Mutex::new(()),
            changed: Condvar::new(),
        })
    }
    fn complete(&self, value: Result<Weak<T>>) {
        let _wait = self.wait.lock().unwrap();
        assert!(self.value.set(value).is_ok(), "native completed twice");
        self.changed.notify_all();
    }
    /// The native once created, waiting for its creation.
    pub(super) fn get(&self) -> Result<Arc<T>> {
        if self.value.get().is_none() {
            let mut wait = self.wait.lock().unwrap();
            while self.value.get().is_none() {
                wait = self.changed.wait(wait).unwrap();
            }
        }
        Self::upgrade(self.value.get().unwrap())
    }
    /// The native for the render thread, without waiting: it cannot wait
    /// for a creation it has yet to run, so a cell still open reads as
    /// absent.
    pub(super) fn created(&self) -> Result<Arc<T>> {
        self.value
            .get()
            .map_or_else(|| Err(missing()), Self::upgrade)
    }
    fn upgrade(value: &Result<Weak<T>>) -> Result<Arc<T>> {
        value.clone().and_then(|value| {
            value
                .upgrade()
                .ok_or_else(|| Arc::new(crate::Error::Unsupported("GAL resource disposed")))
        })
    }
}

/// The obligation to complete a cell, carried by a creation command: a
/// command discarded before it runs completes the cell with an error, so no
/// reader waits forever.
pub(super) struct Creation<T>(Option<Arc<NativeCell<T>>>);
impl<T> Creation<T> {
    pub(super) fn new(cell: &Arc<NativeCell<T>>) -> Self {
        Self(Some(cell.clone()))
    }
    /// Completes the cell with `value` and returns it for the render
    /// thread's table.
    pub(super) fn complete(mut self, value: Result<Arc<T>>) -> Result<Arc<T>> {
        let cell = self.0.take().unwrap();
        cell.complete(value.as_ref().map(Arc::downgrade).map_err(Arc::clone));
        value
    }
}
impl<T> Drop for Creation<T> {
    fn drop(&mut self) {
        if let Some(cell) = self.0.take() {
            cell.complete(Err(Arc::new(crate::Error::Unsupported(
                "GAL resource creation discarded",
            ))));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gal::ids::{IdAllocator, kind};

    #[test]
    fn a_recycled_index_resolves_only_the_generation_that_holds_it() {
        let ids = IdAllocator::<kind::Sampler>::default();
        let mut slab = Slab::<kind::Sampler, u32>::default();
        let old = ids.allocate();
        slab.insert(old, Ok(Arc::new(1)));
        assert_eq!(slab.remove(old).as_deref(), Some(&1));
        ids.recycle(old);
        // A repeated release frees the index once.
        ids.recycle(old);
        let new = ids.allocate();
        assert_eq!(new.index(), old.index());
        assert_ne!(new, old);
        assert_ne!(ids.allocate().index(), old.index());
        slab.insert(new, Ok(Arc::new(2)));
        // The stale id reads as absent and cannot empty its successor.
        assert!(slab.find(old).unwrap().is_none());
        assert!(slab.get(old).is_err());
        assert!(slab.remove(old).is_none());
        assert_eq!(**slab.get(new).unwrap(), 2);
    }
}
