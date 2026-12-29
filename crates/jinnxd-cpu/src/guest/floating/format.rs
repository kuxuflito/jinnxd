#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Format {
    Half,
    Single,
    Double,
}
impl Format {
    pub(crate) const fn bits(self) -> usize {
        match self {
            Self::Half => 16,
            Self::Single => 32,
            Self::Double => 64,
        }
    }
    pub(crate) const fn fraction(self) -> u32 {
        match self {
            Self::Half => 10,
            Self::Single => 23,
            Self::Double => 52,
        }
    }
    pub(crate) const fn bias(self) -> i32 {
        match self {
            Self::Half => 15,
            Self::Single => 127,
            Self::Double => 1023,
        }
    }
    pub(crate) const fn sign(self) -> u64 {
        1 << (self.bits() - 1)
    }
    pub(crate) const fn fraction_mask(self) -> u64 {
        (1 << self.fraction()) - 1
    }
    pub(crate) const fn exponent(self) -> u64 {
        match self {
            Self::Half => 0x7c00,
            Self::Single => 0x7f800000,
            Self::Double => 0x7ff0000000000000,
        }
    }
    pub(crate) const fn quiet(self) -> u64 {
        1 << (self.fraction() - 1)
    }
}
