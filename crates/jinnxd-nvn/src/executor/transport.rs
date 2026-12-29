//! Bounded ownership transfer between producers and consumers, provisioned before use.
use std::{
    cell::UnsafeCell,
    mem::MaybeUninit,
    sync::atomic::{AtomicUsize, Ordering},
};

struct Slot<T> {
    sequence: AtomicUsize,
    value: UnsafeCell<MaybeUninit<Option<T>>>,
}

/// SAFETY invariant: a producer owns slot p modulo capacity after claiming position p,
/// until sequence p + 1 publishes Some(value) or a cancellation as None. The consumer then
/// owns that value until sequence p + capacity returns the empty slot. Position CAS chooses
/// one owner on each side; release/acquire sequence accesses transfer ownership.
pub(crate) struct Transport<T> {
    slots: Box<[Slot<T>]>,
    head: AtomicUsize,
    tail: AtomicUsize,
}
// SAFETY: the invariant at Transport transfers each Send value between exclusive owners.
unsafe impl<T: Send> Sync for Transport<T> {}

/// An unpublished position. Cancellation publishes an empty value so later work can pass.
pub(crate) struct Reservation<'a, T> {
    transport: &'a Transport<T>,
    position: usize,
    published: bool,
}
impl<T> Reservation<'_, T> {
    pub(crate) fn publish(mut self, value: T) {
        self.write(Some(value));
    }
    fn write(&mut self, value: Option<T>) {
        let slot = &self.transport.slots[self.position & (self.transport.slots.len() - 1)];
        // SAFETY: the reservation owns the unpublished position (Transport invariant).
        unsafe { (*slot.value.get()).write(value) };
        slot.sequence
            .store(self.position.wrapping_add(1), Ordering::Release);
        self.published = true;
    }
}
impl<T> Drop for Reservation<'_, T> {
    fn drop(&mut self) {
        if !self.published {
            self.write(None);
        }
    }
}

impl<T> Transport<T> {
    pub(crate) fn new(capacity: usize) -> Self {
        assert!(capacity.is_power_of_two() && capacity > 1);
        Self {
            slots: (0..capacity)
                .map(|sequence| Slot {
                    sequence: AtomicUsize::new(sequence),
                    value: UnsafeCell::new(MaybeUninit::uninit()),
                })
                .collect(),
            head: AtomicUsize::new(0),
            tail: AtomicUsize::new(0),
        }
    }
    pub(crate) fn push(&self, value: T) -> Result<(), T> {
        match self.reserve() {
            Some(reservation) => {
                reservation.publish(value);
                Ok(())
            }
            None => Err(value),
        }
    }
    pub(crate) fn reserve(&self) -> Option<Reservation<'_, T>> {
        let mut position = self.head.load(Ordering::Relaxed);
        loop {
            let slot = &self.slots[position & (self.slots.len() - 1)];
            let sequence = slot.sequence.load(Ordering::Acquire);
            let difference = sequence.wrapping_sub(position) as isize;
            if difference == 0 {
                match self.head.compare_exchange_weak(
                    position,
                    position.wrapping_add(1),
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => {
                        return Some(Reservation {
                            transport: self,
                            position,
                            published: false,
                        });
                    }
                    Err(current) => position = current,
                }
            } else if difference < 0 {
                return None;
            } else {
                position = self.head.load(Ordering::Relaxed);
            }
        }
    }
    pub(crate) fn pop(&self) -> Option<T> {
        let mut position = self.tail.load(Ordering::Relaxed);
        loop {
            let slot = &self.slots[position & (self.slots.len() - 1)];
            let sequence = slot.sequence.load(Ordering::Acquire);
            let difference = sequence.wrapping_sub(position.wrapping_add(1)) as isize;
            if difference == 0 {
                match self.tail.compare_exchange_weak(
                    position,
                    position.wrapping_add(1),
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => {
                        // SAFETY: this consumer claimed the initialized slot (Transport invariant).
                        let value = unsafe { (*slot.value.get()).assume_init_read() };
                        slot.sequence
                            .store(position.wrapping_add(self.slots.len()), Ordering::Release);
                        if let Some(value) = value {
                            return Some(value);
                        }
                        position = self.tail.load(Ordering::Relaxed);
                    }
                    Err(current) => position = current,
                }
            } else if difference < 0 {
                return None;
            } else {
                position = self.tail.load(Ordering::Relaxed);
            }
        }
    }
}
impl<T> Drop for Transport<T> {
    fn drop(&mut self) {
        while self.pop().is_some() {}
    }
}
