//! Four reusable buffers per element type. Rented buffers are not cleared, so
//! whatever a previous execute left in them reaches the guest wherever
//! composition does not write (output pixels outside the target rectangle, row
//! padding, the other field's lines, block-linear gaps). The pool's reuse
//! order is fixed because those bytes are guest-visible and the recorded
//! executes check them.

use crate::VicError;

const MAX_BUFFERS: usize = 4;

/// Largest buffer, in elements, the pool keeps.
const MAX_BUFFER_SIZE: usize = 2048 * 2048;

/// A rented buffer. `data` is the whole backing allocation, which can be
/// longer than the requested `len` when a pooled buffer is reused; the vector
/// groups read and write that tail.
#[derive(Debug)]
pub(crate) struct Rented<T> {
    slot: Option<usize>,
    pub(crate) data: Vec<T>,
    pub(crate) len: usize,
}

impl<T> Rented<T> {
    /// The first `len` elements of the buffer.
    pub(crate) fn span(&self) -> &[T] {
        &self.data[..self.len]
    }
}

#[derive(Debug)]
struct Slot<T> {
    in_use: bool,
    buffer: Option<Vec<T>>,
}

#[derive(Debug)]
pub(crate) struct BufferPool<T> {
    slots: [Slot<T>; MAX_BUFFERS],
}

impl<T: Copy + Default> Default for BufferPool<T> {
    fn default() -> Self {
        Self {
            slots: std::array::from_fn(|_| Slot {
                in_use: false,
                buffer: None,
            }),
        }
    }
}

impl<T: Copy + Default> BufferPool<T> {
    /// Rents a buffer of at least `len` elements: the first free pooled buffer
    /// that is long enough, otherwise a new zeroed one that replaces the first
    /// free slot's buffer. Buffers above the size limit are never pooled.
    ///
    /// A rented buffer that is dropped instead of returned keeps its slot in
    /// use, so a failed execute permanently takes the slots it held.
    pub(crate) fn rent(&mut self, len: usize) -> Result<Rented<T>, VicError> {
        if pooled(len) {
            for (index, slot) in self.slots.iter_mut().enumerate() {
                if !slot.in_use && slot.buffer.as_ref().is_some_and(|b| b.len() >= len) {
                    slot.in_use = true;
                    let data = slot.buffer.take().unwrap_or_default();
                    return Ok(Rented {
                        slot: Some(index),
                        data,
                        len,
                    });
                }
            }
        }
        let data = zeroed(len)?;
        let slot = if pooled(len) {
            self.slots.iter_mut().position(|slot| !slot.in_use)
        } else {
            None
        };
        if let Some(index) = slot {
            self.slots[index] = Slot {
                in_use: true,
                buffer: None,
            };
        }
        Ok(Rented { slot, data, len })
    }

    pub(crate) fn give_back(&mut self, rented: Rented<T>) {
        if let Some(index) = rented.slot {
            self.slots[index] = Slot {
                in_use: false,
                buffer: Some(rented.data),
            };
        }
    }
}

/// Whether the pool keeps buffers of `len` elements.
pub(crate) fn pooled(len: usize) -> bool {
    len <= MAX_BUFFER_SIZE
}

/// A zeroed vector, reporting host allocation failure instead of aborting:
/// sizes come from guest registers and reach several gigabytes.
pub(crate) fn zeroed<T: Copy + Default>(len: usize) -> Result<Vec<T>, VicError> {
    let mut data = Vec::new();
    data.try_reserve_exact(len)
        .map_err(|_| VicError::OutOfMemory { elements: len })?;
    data.resize(len, T::default());
    Ok(data)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reuses_free_buffers_without_clearing() {
        let mut pool = BufferPool::<u8>::default();
        let mut first = pool.rent(16).unwrap();
        first.data.fill(7);
        pool.give_back(first);

        // A shorter request takes the same stale buffer, longer than requested.
        let again = pool.rent(8).unwrap();
        assert_eq!((again.data.len(), again.span()), (16, &[7u8; 8][..]));
        // A request while it is rented gets a new zeroed buffer in the next slot.
        let other = pool.rent(8).unwrap();
        assert_eq!(other.data, [0; 8]);
        assert_eq!((again.slot, other.slot), (Some(0), Some(1)));
        pool.give_back(again);
        pool.give_back(other);

        // A longer request replaces the first free slot's buffer.
        let long = pool.rent(32).unwrap();
        assert_eq!((long.slot, long.data.len()), (Some(0), 32));
    }

    #[test]
    fn lost_and_oversized_buffers_leave_the_pool() {
        let mut pool = BufferPool::<u8>::default();
        for _ in 0..MAX_BUFFERS {
            drop(pool.rent(4).unwrap());
        }
        // Every slot stays in use, so further buffers are not pooled.
        assert_eq!(pool.rent(4).unwrap().slot, None);

        let mut pool = BufferPool::<u8>::default();
        let huge = pool.rent(MAX_BUFFER_SIZE + 1).unwrap();
        assert_eq!(huge.slot, None);
        pool.give_back(huge);
        assert!(pool.slots.iter().all(|slot| slot.buffer.is_none()));
    }
}
