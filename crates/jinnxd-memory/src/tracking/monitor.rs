use std::sync::{Condvar, Mutex};

#[derive(Default)]
struct Owner {
    thread: Option<std::thread::ThreadId>,
    depth: usize,
    /// Contended entries, including notified callers reacquiring the mutex.
    waiters: usize,
}

/// Serializes recursive metadata operations without lending mutable data to callbacks.
#[derive(Default)]
pub struct Monitor {
    owner: Mutex<Owner>,
    changed: Condvar,
}

impl Monitor {
    pub fn enter(&self) -> Guard<'_> {
        self.acquire();
        Guard {
            monitor: self,
            _thread: std::marker::PhantomData,
        }
    }

    /// Enters on the current thread; each call is paired with one `release` on that thread.
    pub(super) fn acquire(&self) {
        let current = std::thread::current().id();
        let mut owner = self.owner.lock().unwrap();
        if owner.thread.is_some_and(|thread| thread != current) {
            owner.waiters += 1;
            while owner.thread.is_some_and(|thread| thread != current) {
                owner = self.changed.wait(owner).unwrap();
            }
            owner.waiters -= 1;
        }
        owner.thread = Some(current);
        owner.depth += 1;
    }

    /// Leaves one entry of the current thread, which owns the monitor.
    pub(super) fn release(&self) {
        let mut owner = self.owner.lock().unwrap();
        owner.depth -= 1;
        if owner.depth == 0 {
            owner.thread = None;
            if owner.waiters != 0 {
                self.changed.notify_one();
            }
        }
    }

    /// Enters only when no other thread owns the monitor.
    pub(super) fn try_enter(&self) -> Option<Guard<'_>> {
        let current = std::thread::current().id();
        let mut owner = self.owner.lock().unwrap();
        if owner.thread.is_some_and(|thread| thread != current) {
            return None;
        }
        owner.thread = Some(current);
        owner.depth += 1;
        Some(Guard {
            monitor: self,
            _thread: std::marker::PhantomData,
        })
    }
}

pub struct Guard<'a> {
    monitor: &'a Monitor,
    _thread: std::marker::PhantomData<std::rc::Rc<()>>,
}

impl Drop for Guard<'_> {
    fn drop(&mut self) {
        self.monitor.release();
    }
}
