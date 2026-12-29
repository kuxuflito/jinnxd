use crate::{MemoryRegionConfig, ProcessError};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemorySize {
    GiB4,
    GiB6,
    GiB8,
    GiB12,
}
impl MemorySize {
    pub fn bytes(self) -> u64 {
        (match self {
            Self::GiB4 => 4,
            Self::GiB6 => 6,
            Self::GiB8 => 8,
            Self::GiB12 => 12,
        }) << 30
    }
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MemoryArrangement {
    #[default]
    GiB4,
    GiB4AppletDev,
    GiB4SystemDev,
    GiB6,
    GiB6AppletDev,
    GiB8,
    GiB12,
    /// The Switch 2 arrangement: 12 GiB with graphics server memory above it.
    Nx2,
}
impl MemoryArrangement {
    /// The value SPL `GetConfig` item 10 (memory arrangement) reports. The
    /// Switch values follow the secure monitor's numbering; 12 GiB, which no
    /// Switch model has, takes the next one. The Switch 2 value is an
    /// assumption.
    pub fn configuration_value(self) -> u64 {
        match self {
            Self::GiB4 => 0,
            Self::GiB4AppletDev => 1,
            Self::GiB4SystemDev => 2,
            Self::GiB6 => 3,
            Self::GiB6AppletDev => 4,
            Self::GiB8 => 5,
            Self::GiB12 => 6,
            Self::Nx2 => 7,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KernelMemoryConfiguration {
    pub size: MemorySize,
    pub arrangement: MemoryArrangement,
}
impl Default for KernelMemoryConfiguration {
    fn default() -> Self {
        Self {
            size: MemorySize::GiB4,
            arrangement: MemoryArrangement::GiB4,
        }
    }
}
impl KernelMemoryConfiguration {
    /// The configuration a launch of `target` runs with. Every Switch 2
    /// launch uses the Switch 2 arrangement; Switch 1 launches keep the
    /// configured one.
    pub fn for_target(self, target: jinnxd_content::GuestTarget) -> Self {
        match target {
            jinnxd_content::GuestTarget::Nx2 => Self {
                size: MemorySize::GiB12,
                arrangement: MemoryArrangement::Nx2,
            },
            jinnxd_content::GuestTarget::Nx1 => self,
        }
    }
    /// The DRAM the pools partition: the memory size, plus the graphics
    /// server memory of the Switch 2 arrangement.
    pub(crate) fn dram_bytes(self) -> u64 {
        const GRAPHICS_SERVER_MEMORY: u64 = 2 << 30;
        match self.arrangement {
            MemoryArrangement::Nx2 => self.size.bytes() + GRAPHICS_SERVER_MEMORY,
            _ => self.size.bytes(),
        }
    }
    /// The Switch 2 remote memory pool, which backs the graphics server's
    /// GPU-only regions. It lies above the DRAM the other pools partition and
    /// takes host memory only for the pages written.
    pub(crate) fn remote_region(self) -> Option<MemoryRegionConfig> {
        const REMOTE_POOL: u64 = 16 << 30;
        match self.arrangement {
            MemoryArrangement::Nx2 => Some(MemoryRegionConfig {
                address: 0x80000000 + self.dram_bytes(),
                size: REMOTE_POOL,
            }),
            _ => None,
        }
    }
    pub fn regions(self) -> Result<[MemoryRegionConfig; 4], ProcessError> {
        let mib = 1u64 << 20;
        let application = match self.arrangement {
            MemoryArrangement::GiB4
            | MemoryArrangement::GiB4SystemDev
            | MemoryArrangement::GiB6AppletDev => 3285 * mib,
            MemoryArrangement::GiB4AppletDev => 2048 * mib,
            MemoryArrangement::GiB6 => 4916 * mib,
            MemoryArrangement::GiB8 => 6964 * mib,
            MemoryArrangement::GiB12 => 11060 * mib,
            MemoryArrangement::Nx2 => 9809 * mib,
        };
        let applet = match self.arrangement {
            MemoryArrangement::GiB4 => 507 * mib,
            MemoryArrangement::GiB4AppletDev => 1554 * mib,
            MemoryArrangement::GiB4SystemDev => 448 * mib,
            MemoryArrangement::GiB6 => 562 * mib,
            MemoryArrangement::GiB6AppletDev => 2193 * mib,
            MemoryArrangement::GiB8 | MemoryArrangement::GiB12 | MemoryArrangement::Nx2 => {
                562 * mib
            }
        };
        let nonsecure = (0x2238 + 0x710 + 0x80) * 0x1000u64;
        let application_start = (0x80000000u64 + self.dram_bytes())
            .checked_sub(application)
            .ok_or(ProcessError::InvalidConfig)?;
        let applet_start = application_start
            .checked_sub(applet)
            .ok_or(ProcessError::InvalidConfig)?;
        let nonsecure_start = applet_start
            .checked_sub(nonsecure)
            .ok_or(ProcessError::InvalidConfig)?;
        let system_start = 0x80000000 + 0x60000 + 0x85000 + 0xa21000;
        let system_size = nonsecure_start
            .checked_sub(system_start)
            .ok_or(ProcessError::InvalidConfig)?;
        Ok([
            MemoryRegionConfig {
                address: application_start,
                size: application,
            },
            MemoryRegionConfig {
                address: applet_start,
                size: applet,
            },
            MemoryRegionConfig {
                address: system_start,
                size: system_size,
            },
            MemoryRegionConfig {
                address: nonsecure_start,
                size: nonsecure,
            },
        ])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn configured_regions_partition_dram_above_slab_end() {
        for (size, arrangement, application, applet) in [
            (MemorySize::GiB4, MemoryArrangement::GiB4, 3285, 507),
            (
                MemorySize::GiB4,
                MemoryArrangement::GiB4AppletDev,
                2048,
                1554,
            ),
            (
                MemorySize::GiB4,
                MemoryArrangement::GiB4SystemDev,
                3285,
                448,
            ),
            (MemorySize::GiB6, MemoryArrangement::GiB6, 4916, 562),
            (
                MemorySize::GiB6,
                MemoryArrangement::GiB6AppletDev,
                3285,
                2193,
            ),
            (MemorySize::GiB8, MemoryArrangement::GiB8, 6964, 562),
            (MemorySize::GiB12, MemoryArrangement::GiB12, 11060, 562),
            (MemorySize::GiB12, MemoryArrangement::Nx2, 9809, 562),
        ] {
            let configuration = KernelMemoryConfiguration { size, arrangement };
            let regions = configuration.regions().unwrap();
            assert_eq!(regions[0].size, application << 20);
            assert_eq!(regions[1].size, applet << 20);
            assert_eq!(regions[2].address, 0x80b06000);
            assert_eq!(regions[3].size, 0x29c8000);
            assert_eq!(regions[2].address + regions[2].size, regions[3].address);
            assert_eq!(regions[3].address + regions[3].size, regions[1].address);
            assert_eq!(regions[1].address + regions[1].size, regions[0].address);
            assert_eq!(
                regions[0].address + regions[0].size,
                0x80000000 + configuration.dram_bytes()
            );
        }
    }
}
