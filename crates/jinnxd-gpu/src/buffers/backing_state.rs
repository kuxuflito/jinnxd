//! Use counters that choose host or device memory for a buffer.
//! Recent flushes delay a return to device-only memory; counter evaluations
//! can decrement the signed countdown below zero.

/// When backing changes are enabled, new buffers without bases start in
/// device memory above this size, and flushed buffers prefer mapped device memory.
pub(crate) const DEVICE_LOCAL_SIZE_THRESHOLD: u64 = 256 * 1024;
const SET_COUNT_THRESHOLD: i32 = 100;
const WRITE_COUNT_THRESHOLD: i32 = 50;
const FLUSH_COUNT_THRESHOLD: i32 = 5;
const DEVICE_LOCAL_FORCE_EXPIRY: i32 = 100;

use jinnxd_vulkan::gal::BufferAccess;
use std::sync::atomic::{AtomicI32, Ordering};

/// Backing choices in ascending priority when states merge.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum BackingType {
    Host,
    Device,
    DeviceWithFlush,
}

/// Storage access of a buffer use.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum StorageAccess {
    /// Not a storage binding: vertex, index, uniform, copy, indirect,
    /// transform feedback, internal and texture-array uses.
    #[default]
    None,
    Read,
    /// Write or atomic.
    Write,
}

/// Whether a buffer use is in the fragment stage, and its storage access.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct BufferStage {
    pub fragment: bool,
    pub storage: StorageAccess,
}
impl BufferStage {
    pub(crate) const VERTEX_BUFFER: Self = Self {
        fragment: false,
        storage: StorageAccess::None,
    };
    pub(crate) const INDEX_BUFFER: Self = Self {
        fragment: false,
        storage: StorageAccess::None,
    };
    /// A storage buffer or buffer texture binding in a shader stage.
    pub(crate) fn storage(fragment: bool, write: bool) -> Self {
        Self {
            fragment,
            storage: if write {
                StorageAccess::Write
            } else {
                StorageAccess::Read
            },
        }
    }
}

/// An approximate use counter or backing choice shared by the GPU owner and
/// CPU-access flush callbacks. Updates do not synchronize buffer contents;
/// separate loads and stores can lose a concurrent counter update.
#[derive(Default)]
struct Field(AtomicI32);
impl Field {
    fn new(value: i32) -> Self {
        Self(AtomicI32::new(value))
    }
    fn get(&self) -> i32 {
        self.0.load(Ordering::Relaxed)
    }
    fn set(&self, value: i32) {
        self.0.store(value, Ordering::Relaxed)
    }
}

impl BackingType {
    fn of(field: &Field) -> Self {
        match field.get() {
            0 => Self::Host,
            1 => Self::Device,
            _ => Self::DeviceWithFlush,
        }
    }
}

pub(crate) struct BufferBackingState {
    size: u64,
    can_swap: bool,
    active: Field,
    desired: Field,
    set_count: Field,
    write_count: Field,
    flush_count: Field,
    flush_temp: Field,
    last_flush_write: Field,
    device_local_force_count: Field,
}
impl BufferBackingState {
    /// `can_swap` is false on unified memory, where every buffer stays in host
    /// memory. `bases` are the buffers a merge replaces.
    pub(super) fn new(
        size: u64,
        can_swap: bool,
        first_use: BufferStage,
        bases: &[&BufferBackingState],
    ) -> Self {
        let mut state = Self {
            size,
            can_swap,
            active: Field::new(BackingType::Host as i32),
            desired: Field::new(BackingType::Host as i32),
            set_count: Field::default(),
            write_count: Field::default(),
            flush_count: Field::default(),
            flush_temp: Field::default(),
            last_flush_write: Field::default(),
            device_local_force_count: Field::default(),
        };
        if state.can_swap {
            if size > DEVICE_LOCAL_SIZE_THRESHOLD && bases.is_empty() {
                state.set_desired(BackingType::Device);
            }
            if first_use.storage != StorageAccess::None && first_use.fragment {
                // Fragment storage starts in device memory; writes refresh
                // the device-memory preference countdown.
                state.set_desired(BackingType::Device);
                if first_use.storage != StorageAccess::Read {
                    state
                        .device_local_force_count
                        .set(DEVICE_LOCAL_FORCE_EXPIRY);
                }
            }
            for base in bases {
                state.combine(base);
            }
        }
        state
    }
    fn combine(&mut self, old: &BufferBackingState) {
        let add = |field: &Field, old: &Field| field.set(field.get().wrapping_add(old.get()));
        add(&self.set_count, &old.set_count);
        add(&self.write_count, &old.write_count);
        add(&self.flush_count, &old.flush_count);
        add(&self.flush_temp, &old.flush_temp);
        self.last_flush_write.set(-1);
        self.device_local_force_count.set(
            self.device_local_force_count
                .get()
                .max(old.device_local_force_count.get()),
        );
        self.can_swap &= old.can_swap;
        self.set_desired(self.desired().max(old.desired()));
    }
    fn desired(&self) -> BackingType {
        BackingType::of(&self.desired)
    }
    fn set_desired(&self, desired: BackingType) {
        self.desired.set(desired as i32);
    }
    fn active(&self) -> BackingType {
        BackingType::of(&self.active)
    }
    /// Activates the desired backing type and returns its allocation flags.
    pub(super) fn switch_access(&self, sparse_compatible: bool) -> BufferAccess {
        let active = self.desired();
        self.active.set(active as i32);
        let memory = match active {
            BackingType::Host => BufferAccess::HOST_MEMORY,
            BackingType::Device => BufferAccess::DEVICE_MEMORY,
            BackingType::DeviceWithFlush => BufferAccess::DEVICE_MEMORY_MAPPED,
        };
        if sparse_compatible {
            memory | BufferAccess::SPARSE_COMPATIBLE
        } else {
            memory
        }
    }

    pub(super) fn should_change_backing(&self) -> bool {
        self.desired() != self.active()
    }

    pub(super) fn is_device_local(&self) -> bool {
        self.active() != BackingType::Host
    }
    /// Data was uploaded to the buffer.
    pub(super) fn record_set(&self) {
        self.set_count.set(self.set_count.get().wrapping_add(1));
        self.consider_use_counts();
    }
    /// Data was flushed from the buffer. Flushes between two changes of the
    /// write count count once; this does not evaluate the counters.
    pub(super) fn record_flush(&self) {
        let write_count = self.write_count.get();
        if self.last_flush_write.get() != write_count {
            self.last_flush_write.set(write_count);
            self.flush_count.set(self.flush_count.get().wrapping_add(1));
        }
    }
    /// Records storage use and reports whether the desired backing differs
    /// from the active one.
    pub(super) fn should_change_backing_for(&self, use_: BufferStage) -> bool {
        if !self.can_swap {
            return false;
        }
        if use_.storage != StorageAccess::None {
            if use_.storage != StorageAccess::Read {
                self.write_count.set(self.write_count.get().wrapping_add(1));
                if use_.fragment {
                    // Refresh the device-memory preference for fragment writes.
                    self.set_desired(self.desired().max(BackingType::Device));
                    self.device_local_force_count.set(DEVICE_LOCAL_FORCE_EXPIRY);
                }
            }
            self.consider_use_counts();
        }
        self.should_change_backing()
    }
    fn consider_use_counts(&self) {
        let (write_count, set_count, flush_count) = (
            self.write_count.get(),
            self.set_count.get(),
            self.flush_count.get(),
        );
        if !self.can_swap
            || !(write_count >= WRITE_COUNT_THRESHOLD
                || set_count >= SET_COUNT_THRESHOLD
                || flush_count >= FLUSH_COUNT_THRESHOLD)
        {
            return;
        }
        let forced = self.device_local_force_count.get() > 0 && {
            let count = self.device_local_force_count.get() - 1;
            self.device_local_force_count.set(count);
            count != 0
        };
        if forced {
            // A use demanded device memory; the desired type was set then.
        } else if flush_count > 0 || {
            let temp = self.flush_temp.get();
            self.flush_temp.set(temp.wrapping_sub(1));
            temp > 0
        } {
            // Flushed buffers prefer host-visible memory: mapped device memory
            // when large, host memory when small.
            self.set_desired(if self.size > DEVICE_LOCAL_SIZE_THRESHOLD {
                BackingType::DeviceWithFlush
            } else {
                BackingType::Host
            });
        } else if write_count >= WRITE_COUNT_THRESHOLD {
            self.set_desired(BackingType::Device);
        } else if set_count > SET_COUNT_THRESHOLD {
            self.set_desired(BackingType::Host);
        }
        // Retain the host-visible preference for later counter evaluations.
        if flush_count > 0 {
            self.flush_temp.set(1000);
        }
        self.last_flush_write.set(-1);
        self.flush_count.set(0);
        self.write_count.set(0);
        self.set_count.set(0);
    }
}
