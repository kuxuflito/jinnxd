use jinnxd_content::GuestTarget;

/// The guest target one kernel instance serves and the core identities it
/// admits.
#[derive(Clone, Copy, Debug)]
pub struct GuestPlatform {
    target: GuestTarget,
    cores: usize,
}

impl GuestPlatform {
    pub const fn for_target(target: GuestTarget) -> Self {
        Self {
            target,
            cores: match target {
                GuestTarget::Nx1 => 4,
                GuestTarget::Nx2 => 6,
            },
        }
    }

    pub(crate) const fn target(self) -> GuestTarget {
        self.target
    }

    pub(crate) const fn core_count(self) -> usize {
        self.cores
    }

    pub(crate) const fn core_mask(self) -> u64 {
        (1 << self.cores) - 1
    }

    pub(crate) fn contains(self, core: i32) -> bool {
        (0..self.cores as i32).contains(&core)
    }

    /// The guest system counter's rate (`CNTFRQ_EL0`) in ticks per second.
    /// The Switch 2 counter runs at 31.25 MHz, and its SDK converts ticks
    /// with that rate.
    pub const fn counter_frequency(self) -> u64 {
        match self.target {
            GuestTarget::Nx1 => 19_200_000,
            GuestTarget::Nx2 => 31_250_000,
        }
    }

    /// Counter ticks in `ns` nanoseconds, rounded down.
    pub fn nanoseconds_to_ticks(self, ns: u64) -> u64 {
        (u128::from(ns) * u128::from(self.counter_frequency()) / NANOSECONDS_PER_SECOND) as u64
    }
}

const NANOSECONDS_PER_SECOND: u128 = 1_000_000_000;

pub(crate) const MAX_CPU_CORES: usize = GuestPlatform::for_target(GuestTarget::Nx2).cores;
