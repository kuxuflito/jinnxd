//! Guest memory pools and the guest buffers that map through them.
use super::voice::Errors;

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct MemoryPool {
    pub address: u64,
    pub size: u64,
    /// Set when the current commands reference the pool, which an Update
    /// then cannot detach.
    pub used: bool,
}

impl MemoryPool {
    pub(super) fn contains(&self, address: u64, size: u64) -> bool {
        self.address <= address
            && address.wrapping_add(size) <= self.address.wrapping_add(self.size)
    }
}

/// A guest buffer and the pool it was attached through.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Address {
    /// The guest address and size as the guest declared them.
    pub cpu: u64,
    pub size: u64,
    pool: Option<usize>,
    forced: bool,
}
impl Address {
    /// No guest buffer; references read as address zero.
    pub const EMPTY: Self = Self {
        cpu: 0,
        size: 0,
        pool: None,
        forced: false,
    };

    pub fn attach(
        &mut self,
        cpu: u64,
        size: u64,
        pools: &[MemoryPool],
        force: bool,
        errors: &mut Errors,
    ) -> bool {
        *self = Self {
            cpu,
            size,
            pool: None,
            forced: false,
        };
        if cpu != 0 {
            self.pool = pools.iter().position(|pool| pool.contains(cpu, size));
            if self.pool.is_some() {
                return true;
            }
        }
        self.forced = force;
        errors.record();
        force
    }
    /// The buffer's address, marking its pool used.
    pub fn reference(&self, pools: &mut [MemoryPool]) -> u64 {
        if let Some(index) = self.pool
            && pools[index].address != 0
        {
            pools[index].used = true;
        }
        self.resolve(pools)
    }
    /// The buffer's address without marking its pool used: zero when an
    /// attached pool was detached or no longer contains the buffer.
    pub fn resolve(&self, pools: &[MemoryPool]) -> u64 {
        if let Some(index) = self.pool {
            let pool = &pools[index];
            if pool.address != 0 {
                return if pool.contains(self.cpu, self.size) {
                    self.cpu
                } else {
                    0
                };
            }
        }
        if self.forced { self.cpu } else { 0 }
    }
}
