use super::decode::Entry;

/// Bits of `GuestFeatures::bits`, one per extension.
const FEATURE_BITS: u8 = 0b11_1111;

/// Implemented guest extensions admitted by a process's decoder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GuestFeatures {
    rcpc: bool,
    dot_product: bool,
    lse: bool,
    half_precision: bool,
    pointer_authentication: bool,
    memory_tagging: bool,
}

impl GuestFeatures {
    pub const fn nx1() -> Self {
        Self {
            rcpc: false,
            dot_product: false,
            lse: false,
            half_precision: false,
            pointer_authentication: false,
            memory_tagging: false,
        }
    }

    pub const fn nx2() -> Self {
        Self {
            rcpc: true,
            dot_product: true,
            lse: true,
            half_precision: true,
            pointer_authentication: true,
            memory_tagging: true,
        }
    }

    /// Whether this host can execute a process with these features. NX2
    /// execution requires AVX2 from the host CPU and operating system.
    pub fn host_supported(self) -> bool {
        self == Self::nx1() || std::is_x86_feature_detected!("avx2")
    }

    pub(crate) const fn bits(self) -> u8 {
        self.rcpc as u8
            | ((self.dot_product as u8) << 1)
            | ((self.lse as u8) << 2)
            | ((self.half_precision as u8) << 3)
            | ((self.pointer_authentication as u8) << 4)
            | ((self.memory_tagging as u8) << 5)
    }

    pub(crate) fn from_bits(bits: u8) -> Option<Self> {
        (bits & !FEATURE_BITS == 0).then_some(Self {
            rcpc: bits & 1 != 0,
            dot_product: bits & 2 != 0,
            lse: bits & 4 != 0,
            half_precision: bits & 8 != 0,
            pointer_authentication: bits & 16 != 0,
            memory_tagging: bits & 32 != 0,
        })
    }

    pub(crate) const fn fpcr_mask(self) -> u32 {
        crate::a64::FPCR_MASK
            | if self.half_precision {
                super::floating::half::FLUSH
            } else {
                0
            }
    }

    pub(super) fn permits(self, entry: &Entry) -> bool {
        if entry.factory == "OpCodePointerAuth" {
            return self.pointer_authentication;
        }
        if entry.factory == "OpCodeMemoryTag" {
            return self.memory_tagging;
        }
        if entry.is_half_precision() {
            return self.half_precision;
        }
        if entry.factory == "OpCodeAtomicRmw" {
            return self.lse;
        }
        match entry.name {
            "Ldapr" => self.rcpc,
            "Sdot" | "Udot" => self.dot_product,
            _ => true,
        }
    }
}
