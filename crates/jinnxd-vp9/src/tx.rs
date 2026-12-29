//! Transform block sizes and types.

/// Transform block size. Ordered: larger sizes compare greater.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub(crate) enum TxSize {
    Tx4x4 = 0,
    Tx8x8 = 1,
    Tx16x16 = 2,
    Tx32x32 = 3,
}

impl TxSize {
    /// Number of transform sizes (`TX_SIZES`).
    const COUNT: usize = 4;

    /// All sizes in ascending order.
    pub(crate) const ALL: [TxSize; TxSize::COUNT] = [
        TxSize::Tx4x4,
        TxSize::Tx8x8,
        TxSize::Tx16x16,
        TxSize::Tx32x32,
    ];
}

/// 2-D transform type: the vertical (column) pass is named first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub(crate) enum TxType {
    /// DCT in both directions.
    DctDct = 0,
    /// ADST vertically, DCT horizontally.
    AdstDct = 1,
    /// DCT vertically, ADST horizontally.
    DctAdst = 2,
    /// ADST in both directions.
    AdstAdst = 3,
}
