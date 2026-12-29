//! The objects the driver hands to Vulkan, each named by a plain index the executor allocates
//! (`Indices`). The recorder thread's table (`Objects`) holds each object at its index; using it
//! in a part stores the part's epoch in its entry. Releasing an index moves the object out
//! of its entry at once; the executor names a new object by it from the next epoch on, and the
//! object is dropped once every part up to its last use completed. No use takes a reference
//! count.

/// The executor's allocation of one table's indices: indices freed in an epoch are reused from
/// the next.
pub(super) struct Indices {
    next: u32,
    free: Vec<u32>,
    /// Indices freed in the open epoch. They return to `free` when it ends, so that within one
    /// epoch an index names one object, and words and bindings that hold the same index name
    /// the same object.
    freed: Vec<u32>,
}
impl Indices {
    /// Indices from `first` up; those below are reserved.
    pub(super) fn starting_at(first: u32) -> Self {
        Self {
            next: first,
            free: Vec::new(),
            freed: Vec::new(),
        }
    }
    pub(super) fn allocate(&mut self) -> u32 {
        self.free.pop().unwrap_or_else(|| {
            self.next += 1;
            self.next - 1
        })
    }
    pub(super) fn free(&mut self, index: u32) {
        self.freed.push(index);
    }
    /// The epoch ended: the indices freed in it can name new objects.
    pub(super) fn epoch_ended(&mut self) {
        self.free.append(&mut self.freed);
    }
}
impl Default for Indices {
    fn default() -> Self {
        Self::starting_at(0)
    }
}

/// The recorder thread's table of objects by index.
pub(super) struct Objects<T> {
    entries: Vec<Entry<T>>,
    /// Released objects not yet dropped, with the epoch of the last part that used each.
    released: Vec<(T, u64)>,
}
struct Entry<T> {
    object: Option<T>,
    /// The epoch of the last part that used the object.
    last_used: u64,
}
impl<T> Default for Objects<T> {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
            released: Vec::new(),
        }
    }
}
impl<T> Objects<T> {
    /// Places `object` at `index`, which names no object.
    pub(super) fn insert(&mut self, index: u32, object: T) {
        let index = index as usize;
        if self.entries.len() <= index {
            self.entries.resize_with(index + 1, || Entry {
                object: None,
                last_used: 0,
            });
        }
        let entry = &mut self.entries[index];
        debug_assert!(entry.object.is_none(), "an inserted index names no object");
        *entry = Entry {
            object: Some(object),
            last_used: 0,
        };
    }
    /// Places `object` at `index`, releasing the object there, if any.
    pub(super) fn replace(&mut self, index: u32, object: T) {
        if self
            .entries
            .get(index as usize)
            .is_some_and(|entry| entry.object.is_some())
        {
            self.release(index);
        }
        self.insert(index, object);
    }
    /// The object at `index`, used by part `part`.
    pub(super) fn used(&mut self, index: u32, part: u64) -> &mut T {
        let entry = &mut self.entries[index as usize];
        entry.last_used = part;
        entry
            .object
            .as_mut()
            .expect("a used object is not released")
    }
    /// The object at `index`, if it names one.
    pub(super) fn find(&self, index: u32) -> Option<&T> {
        self.entries.get(index as usize)?.object.as_ref()
    }
    pub(super) fn get(&self, index: u32) -> &T {
        self.entries[index as usize]
            .object
            .as_ref()
            .expect("a named object is not released")
    }
    pub(super) fn get_mut(&mut self, index: u32) -> &mut T {
        self.entries[index as usize]
            .object
            .as_mut()
            .expect("a named object is not released")
    }
    pub(super) fn live_mut(&mut self) -> impl Iterator<Item = &mut T> {
        self.entries
            .iter_mut()
            .filter_map(|entry| entry.object.as_mut())
    }
    /// Frees `index` and drops its object once the parts that used it completed.
    pub(super) fn release(&mut self, index: u32) {
        self.release_after(index, 0);
    }
    /// Frees `index` and drops its object once part `part` and those that used it
    /// completed.
    pub(super) fn release_after(&mut self, index: u32, part: u64) {
        let entry = &mut self.entries[index as usize];
        let object = entry
            .object
            .take()
            .expect("a released index names an object");
        self.released.push((object, entry.last_used.max(part)));
    }
    /// Drops the released objects whose last part is `completed` or older; returns whether any
    /// object was dropped.
    pub(super) fn retire(&mut self, completed: u64) -> bool {
        let before = self.released.len();
        self.released
            .retain(|(_, last_used)| *last_used > completed);
        self.released.len() != before
    }
}

impl<T> Objects<std::sync::Arc<T>> {
    /// Retains the previous backing through its last use when a shared slot grows.
    pub(super) fn replace_shared(&mut self, index: u32, object: &std::sync::Arc<T>) {
        let previous = self
            .entries
            .get(index as usize)
            .and_then(|entry| entry.object.as_ref());
        if previous.is_none_or(|previous| !std::sync::Arc::ptr_eq(previous, object)) {
            self.replace(index, object.clone());
        }
    }
}
