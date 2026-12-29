//! Resource arrays whose elements are updated independently of their bindings.
use super::ids::ResourceArrayId;

/// The descriptor indexes of the render thread's resource arrays; their
/// elements and the sets they hold are the descriptor updater's under the
/// same index. Indexes stay separate from array ids: a released array keeps
/// its index until the next submission finishes with it.
#[derive(Default)]
pub(super) struct ArrayTable {
    /// The descriptor index of each live array id.
    by_id: Vec<Option<(u32, u32)>>,
    /// Indexes given, free ones included.
    given: u32,
    free: Vec<u32>,
    /// Indexes of released arrays, freed at the next submission finish.
    released: Vec<u32>,
}
impl ArrayTable {
    /// Gives `array` a descriptor index.
    pub(super) fn create(&mut self, array: ResourceArrayId) -> u32 {
        let index = self.free.pop().unwrap_or_else(|| {
            self.given += 1;
            self.given - 1
        });
        if self.by_id.len() <= array.index() {
            self.by_id.resize(array.index() + 1, None);
        }
        self.by_id[array.index()] = Some((array.generation(), index));
        index
    }
    /// The descriptor index of `array`.
    pub(super) fn index(&self, array: ResourceArrayId) -> crate::Result<u32> {
        match self.by_id.get(array.index()).copied().flatten() {
            Some((generation, index)) if generation == array.generation() => Ok(index),
            _ => Err(crate::Error::Unsupported(
                "GAL resource array is not available",
            )),
        }
    }
    /// Releases the array's index at the next submission finish.
    pub(super) fn release(&mut self, array: ResourceArrayId) -> crate::Result<()> {
        let index = self.index(array)?;
        self.by_id[array.index()] = None;
        self.released
            .try_reserve(1)
            .map_err(|_| crate::Error::Unsupported("GAL array metadata"))?;
        self.released.push(index);
        Ok(())
    }
    /// Frees the indexes of the released arrays, after `release` releases
    /// each one's elements and set.
    pub(super) fn finish_released(
        &mut self,
        mut release: impl FnMut(u32) -> crate::Result<()>,
    ) -> crate::Result<()> {
        if self.released.is_empty() {
            return Ok(());
        }
        self.free
            .try_reserve(self.released.len())
            .map_err(|_| crate::Error::Unsupported("GAL array metadata"))?;
        for index in self.released.drain(..) {
            release(index)?;
            self.free.push(index);
        }
        Ok(())
    }
}
