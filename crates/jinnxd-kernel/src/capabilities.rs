use crate::KernelError;

/// Parsed user capability masks. Mapping descriptors validate their inputs, but
/// mapping them is not implemented: they succeed without mapping anything.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Capabilities {
    pub svc_mask: [u8; 24],
    pub irq_mask: [u8; 128],
    pub allowed_cpu_cores: u64,
    pub allowed_priorities: u64,
    pub debugging_flags: u32,
    /// The handle-table descriptor field as extracted with `>> 26`, which drops the
    /// requested entry count; zero means 1024 entries. This matches the recorded
    /// runs.
    pub handle_table_size: u32,
    pub kernel_release_version: u32,
    pub application_type: u32,
    pub(crate) mapping_required: bool,
}

/// A kernel version, ordered by major and then minor. Kernel releases number
/// it as the SDK version with 4 added to the major.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct KernelVersion {
    major: u32,
    minor: u32,
}

impl KernelVersion {
    /// The oldest version the kernel creates processes for.
    const REQUIRED: Self = Self { major: 3, minor: 0 };
    /// The newest version the kernel creates processes for: SDK 22.2. SDK 23
    /// kernels add an address space layout and a shadow stack region, which
    /// jinnxd does not provide.
    const SUPPORTED: Self = Self {
        major: 26,
        minor: 2,
    };
    const MAJOR_SHIFT: u32 = 19;
    const MINOR_SHIFT: u32 = 15;
    const MINOR_MASK: u32 = 0xf;

    /// Reads the version fields of a kernel version capability word.
    fn from_capability(word: u32) -> Self {
        Self {
            major: word >> Self::MAJOR_SHIFT,
            minor: (word >> Self::MINOR_SHIFT) & Self::MINOR_MASK,
        }
    }

    /// Whether the kernel creates processes that declare this version.
    pub(crate) fn is_supported(self) -> bool {
        (Self::REQUIRED..=Self::SUPPORTED).contains(&self)
    }
}

impl Capabilities {
    /// The version the process declares it was built for; zero when its
    /// capabilities omit it.
    pub(crate) fn intended_kernel_version(&self) -> KernelVersion {
        KernelVersion::from_capability(self.kernel_release_version)
    }
    pub fn permits_svc(&self, id: u32) -> bool {
        id < 192 && self.svc_mask[id as usize / 8] & (1 << (id % 8)) != 0
    }
    pub fn permits_core(&self, core: u32) -> bool {
        core < 64 && self.allowed_cpu_cores & (1 << core) != 0
    }
    pub fn permits_priority(&self, priority: u32) -> bool {
        priority < 64 && self.allowed_priorities & (1 << priority) != 0
    }
}

fn type_of(word: u32) -> u32 {
    (word.wrapping_add(1) & !word).wrapping_sub(1)
}

fn interval_mask(min: u32, max: u32) -> u64 {
    if max - min == 63 {
        u64::MAX
    } else {
        ((1u64 << (max - min + 1)) - 1) << min
    }
}

pub(crate) fn decode(
    bytes: &[u8],
    platform: crate::GuestPlatform,
) -> Result<Capabilities, KernelError> {
    let mut result = Capabilities {
        svc_mask: [0; 24],
        irq_mask: [0; 128],
        allowed_cpu_cores: 0,
        allowed_priorities: 0,
        debugging_flags: 0,
        handle_table_size: 0,
        kernel_release_version: 0,
        application_type: 0,
        mapping_required: false,
    };
    let mut words = bytes
        .chunks_exact(4)
        .map(|word| u32::from_le_bytes(word.try_into().unwrap()));
    let mut assigned = 0u32;
    let mut svc_slots = 0u32;
    while let Some(word) = words.next() {
        let kind = type_of(word);
        if kind == 0x3f {
            let second = words.next().ok_or(KernelError::InvalidCombination)?;
            if type_of(second) != 0x3f {
                return Err(KernelError::InvalidCombination);
            }
            if second & 0x78000000 != 0 {
                return Err(KernelError::MaximumExceeded);
            }
            if second & 0x07ffff80 == 0 {
                return Err(KernelError::InvalidSize);
            }
            let address = (u64::from(word) << 5) & 0xffffff000;
            let size = (u64::from(second) << 5) & 0xfffff000;
            if (address + size - 1) >> 36 != 0 {
                return Err(KernelError::InvalidAddress);
            }
            result.mapping_required = true;
            continue;
        }
        if kind == 0 {
            return Err(KernelError::InvalidCapability);
        }
        if kind == u32::MAX {
            continue;
        }
        // Each type owns the bit at the bit length of `kind + 2`, one above its
        // trailing-ones count; the types in 0x1e008 may appear only once. The
        // off-by-one shift leaves debug flags out of the once-only set, so a
        // repeated debug-flags descriptor is accepted and the last value wins.
        // This matches the recorded runs.
        let property_mask = 1u32.wrapping_shl(32 - kind.wrapping_add(2).leading_zeros());
        if assigned & property_mask & 0x1e008 != 0 {
            return Err(KernelError::InvalidCombination);
        }
        assigned |= property_mask;
        match kind {
            0x7 => {
                if result.allowed_cpu_cores != 0 || result.allowed_priorities != 0 {
                    return Err(KernelError::InvalidCapability);
                }
                let low_core = (word >> 16) & 0xff;
                let high_core = word >> 24;
                let high_priority = (word >> 4) & 0x3f;
                let low_priority = (word >> 10) & 0x3f;
                if low_core > high_core || low_priority > high_priority {
                    return Err(KernelError::InvalidCombination);
                }
                if !platform.contains(high_core as i32) {
                    return Err(KernelError::InvalidCpuCore);
                }
                result.allowed_cpu_cores = interval_mask(low_core, high_core);
                result.allowed_priorities = interval_mask(low_priority, high_priority);
            }
            0xf => {
                let slot = word >> 29;
                if svc_slots & (1 << slot) != 0 {
                    return Err(KernelError::InvalidCombination);
                }
                svc_slots |= 1 << slot;
                let mask = (word >> 5) & 0xffffff;
                for index in 0..24 {
                    if mask & (1 << index) != 0 {
                        let svc = slot * 24 + index;
                        result.svc_mask[svc as usize / 8] |= 1 << (svc % 8);
                    }
                }
            }
            0x7f | 0x3ff => result.mapping_required = true,
            0x7ff => {
                for irq in [(word >> 12) & 0x3ff, (word >> 22) & 0x3ff] {
                    if irq != 0x3ff {
                        result.irq_mask[irq as usize / 8] |= 1 << (irq % 8);
                    }
                }
            }
            0x1fff => {
                let value = word >> 14;
                if value > 7 {
                    return Err(KernelError::ReservedValue);
                }
                result.application_type = value;
            }
            0x3fff => {
                if result.kernel_release_version >> 17 != 0 || word < 0x80000 {
                    return Err(KernelError::ReservedValue);
                }
                result.kernel_release_version = word;
            }
            0x7fff => result.handle_table_size = word >> 26,
            0xffff => {
                let value = word >> 19;
                if value > 3 {
                    return Err(KernelError::ReservedValue);
                }
                result.debugging_flags = value;
            }
            _ => return Err(KernelError::InvalidCapability),
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn words(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|word| word.to_le_bytes()).collect()
    }
    #[test]
    fn core_priority_svc_and_irq_bits_have_independent_expectations() {
        let core = 7 | (63 << 4) | (2 << 16) | (3 << 24);
        let svc0 = 15 | (1 << 5);
        let svc191 = 15 | (1 << 28) | (7 << 29);
        let irq = 0x7ff | (1022 << 12) | (1023 << 22);
        let actual = decode(
            &words(&[core, svc0, svc191, irq]),
            crate::GuestPlatform::for_target(jinnxd_content::GuestTarget::Nx1),
        )
        .unwrap();
        assert_eq!(actual.allowed_cpu_cores, 12);
        assert_eq!(actual.allowed_priorities, u64::MAX);
        assert!(actual.permits_svc(0) && actual.permits_svc(191));
        assert!(!actual.permits_svc(1) && !actual.permits_svc(192));
        assert_eq!(actual.irq_mask[127], 0x40);
        assert!(!actual.permits_core(64) && !actual.permits_priority(64));
    }
    #[test]
    fn repeated_properties_preserve_recorded_encoding() {
        assert_eq!(
            decode(
                &words(&[7, 7]),
                crate::GuestPlatform::for_target(jinnxd_content::GuestTarget::Nx1)
            )
            .unwrap_err(),
            KernelError::InvalidCapability
        );
        assert_eq!(
            decode(
                &words(&[15, 15]),
                crate::GuestPlatform::for_target(jinnxd_content::GuestTarget::Nx1)
            )
            .unwrap_err(),
            KernelError::InvalidCombination
        );
        assert_eq!(
            decode(
                &words(&[0x1fff, 0x1fff]),
                crate::GuestPlatform::for_target(jinnxd_content::GuestTarget::Nx1)
            )
            .unwrap_err(),
            KernelError::InvalidCombination
        );
        let actual = decode(
            &words(&[0xffff | (1 << 19), 0xffff | (2 << 19), 0x02007fff]),
            crate::GuestPlatform::for_target(jinnxd_content::GuestTarget::Nx1),
        )
        .unwrap();
        assert_eq!(actual.debugging_flags, 2);
        assert_eq!(actual.handle_table_size, 0);
    }
    #[test]
    fn map_pair_validation_precedes_unsupported_mapping_effect() {
        assert_eq!(
            decode(
                &words(&[0x3f]),
                crate::GuestPlatform::for_target(jinnxd_content::GuestTarget::Nx1)
            )
            .unwrap_err(),
            KernelError::InvalidCombination
        );
        assert_eq!(
            decode(
                &words(&[0x3f, 0x3f]),
                crate::GuestPlatform::for_target(jinnxd_content::GuestTarget::Nx1)
            )
            .unwrap_err(),
            KernelError::InvalidSize
        );
        assert_eq!(
            decode(
                &words(&[0x3f, 0x080000bf]),
                crate::GuestPlatform::for_target(jinnxd_content::GuestTarget::Nx1)
            )
            .unwrap_err(),
            KernelError::MaximumExceeded
        );
        assert!(
            decode(
                &words(&[0x3f, 0xbf]),
                crate::GuestPlatform::for_target(jinnxd_content::GuestTarget::Nx1)
            )
            .unwrap()
            .mapping_required
        );
        assert_eq!(
            decode(
                &words(&[0]),
                crate::GuestPlatform::for_target(jinnxd_content::GuestTarget::Nx1)
            )
            .unwrap_err(),
            KernelError::InvalidCapability
        );
        assert_eq!(
            decode(
                &words(&[0x3fff]),
                crate::GuestPlatform::for_target(jinnxd_content::GuestTarget::Nx1)
            )
            .unwrap_err(),
            KernelError::ReservedValue
        );
    }
    #[test]
    fn incomplete_capability_word_is_ignored() {
        let mut raw = words(&[0xffffffff]);
        raw.extend_from_slice(&[0, 0, 0]);
        assert_eq!(
            decode(
                &raw,
                crate::GuestPlatform::for_target(jinnxd_content::GuestTarget::Nx1)
            )
            .unwrap(),
            decode(
                &[],
                crate::GuestPlatform::for_target(jinnxd_content::GuestTarget::Nx1)
            )
            .unwrap()
        );
    }
}
