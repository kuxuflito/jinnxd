//! Hardware and system values for device-information queries, selected by API family.
//! Storage-class replies below come from the Switch GPU.

/// The device-information items the 53.311 and 53.312 drivers compute at run time, with their
/// values. Surveyed releases compute these items from device fields whose offsets and expressions
/// vary by release. The fields come from `NvRmGpuDeviceGetInfo`, `NvRmGpuAddressSpaceGetInfo` and
/// constants the driver stores, which the 7.3.2 and 8.2.0 drivers' device setup stores alike. The
/// values were measured with the 8.2.0 driver on the emulated GPU; item 59 complements a device
/// byte that both drivers only clear. The 7.3.2 driver reads items 23, 24, 43 and 55 from other
/// words of those replies. Run over Odyssey 1.3.0's device on the emulated GPU, it answered
/// 23 = 2, 24 = 256, 43 = 262144, 55 = 128, 56 = 32, 58 = 0x10000, 59 = 1 and 61 to 65 as below;
/// for 45 the reader answered only that the value is computed, from state outside the device
/// bytes. In 52.32, 53.5, 53.105 and 53.209, item 59 complements device bytes +0x1a61, +0x1a61,
/// +0x1b21 and +0x1b31 respectively. Device initialization clears those bytes, so the same answer
/// applies. Items 45, 56 and 61 to 65
/// match the literals. Items 23, 24, 43, 55 and 58 use inferred values from the shared reply paths.
pub(super) const COMPUTED_ITEMS_53: &[(u32, u32)] = &ITEMS_53;
const ITEMS_53: [(u32, u32); 13] = [
    (23, 2),
    (24, 256),
    (43, 262144),
    (45, 2048),
    (55, 128),
    (56, 32),
    (KIND_ALIGNMENT_ITEM, KIND_ALIGNMENT),
    (59, 1),
    (61, 16384),
    (62, 134217728),
    (63, 2048),
    (64, 16384),
    (65, 16384),
];

/// GA10F device properties used by the API 231 driver. Item 58 takes the
/// larger of 64 KiB and the device's page size, which is 4 or 64 KiB.
pub(super) const COMPUTED_ITEMS_231: &[(u32, u32)] = &[
    (23, 4),
    (24, 192),
    (43, 0x40000),
    (45, 2048),
    (55, 96),
    (56, 32),
    (KIND_ALIGNMENT_ITEM, KIND_ALIGNMENT),
    (61, 32768),
    (62, 134217728),
    (63, 16384),
    (64, 32768),
    (65, 32768),
    (98, 32),
    // Item 125 maps the chip id at device +0xb8: 0x703 and 0x705 to 1, 0x806 to 2, 0x807 to
    // 4, 0x808 to 8, 0x809 to 16 and, from 22.2.8, 0xa04 to 32. The emulated GA10F reports
    // 0x808.
    (125, 8),
    (135, 1),
    (153, 2),
];

/// The device-information items the 55.15 driver (20.5.22) computes at run time, with their
/// values: the 53.311 and 53.312 items with the same values, and item 98. Each was traced to
/// its source in the driver's device setup and its linked NvRm GPU library: 45, 56 and 61 to 65
/// are literals of the image, 55 and 98 words of the chip record (the same in both chips' records),
/// 24 the product of 23 and 55, and 59 the complement of a device byte init clears. Items 23, 43
/// and 58 come from system replies not traced to a constant; on Breath of the Wild's device on
/// the emulated GPU the words behind 23, 55 and 58 read 2, 128 and 0x10000, and the byte behind
/// 59 read 0. G uses this table too; equality is inferred from the shared chip records.
///
/// In 55.8 and 55.12, item 58 reads device word +0xcc (55.15: +0xc8) from the same address-space
/// reply word. Item 59 XORs byte +0x1b35 with 1 (55.15: tests byte +0x1b1d for zero). Device init
/// clears that byte. The values of 23, 24, 43 and 58 are inferred from the shared reply sources.
/// Item 24 multiplies the words for items 23 and 55 (+0xb4 and +0xac). Item 43 reads +0x20 and
/// shifts left by 10. Items 45 and 56 read +0x3c and +0x44. Items 61 to 65 read +0x28, +0x40,
/// +0x2c, +0x30 and +0x34, respectively. Item 98 reads +0xbc.
pub(super) const COMPUTED_ITEMS_55: &[(u32, u32)] = &{
    let mut items = [(0, 0); ITEMS_53.len() + 1];
    let mut index = 0;
    while index < ITEMS_53.len() {
        items[index] = ITEMS_53[index];
        index += 1;
    }
    items[ITEMS_53.len()] = (98, 32);
    items
};

/// The device-information item that answers the alignment of storage in a compressible kind.
pub(super) const KIND_ALIGNMENT_ITEM: u32 = 58;
/// The alignment of storage in a compressible kind, item 58's value and the address space's
/// big-page size.
const KIND_ALIGNMENT: u32 = 0x10000;

/// The GPU clock used by counter reports.
#[derive(Clone, Copy)]
pub(crate) enum TimestampClock {
    /// GM20B counts 384 ticks per 625 nanoseconds.
    Gm20b,
    /// GA10F counts nanoseconds.
    Ga10f,
}

impl TimestampClock {
    /// The timestamp conversion in the chip's device-information record.
    const fn ratio(self) -> (u64, u64) {
        match self {
            Self::Gm20b => (625, 384),
            Self::Ga10f => (1, 1),
        }
    }

    pub(crate) const fn ticks_per_second(self) -> u64 {
        let (numerator, denominator) = self.ratio();
        1_000_000_000 * denominator / numerator
    }

    pub(crate) fn nanoseconds(self, ticks: u64) -> u64 {
        let (numerator, denominator) = self.ratio();
        (ticks / denominator)
            .wrapping_mul(numerator)
            .wrapping_add(ticks % denominator * numerator / denominator)
    }
}

/// The generic block-linear storage class, which stores bytes as the GPU writes them.
pub(crate) const GENERIC_STORAGE_CLASS: u8 = 0xfe;

/// Replies observed on the emulated path to the storage-class request 7.3.2's driver sends,
/// for requests with samples and request flags zero. Whether `NvRmGpuDeviceChooseKind`, and so
/// these replies, belong to the system or ship with the game's driver is open. A request with the
/// compressible bit can return the generic class even for four-byte formats; texel size does
/// not select the column. Rows are inclusive format-index ranges, each with its plain and
/// compressible reply.
pub(super) const OBSERVED_REPLIES: &[(usize, usize, Option<u8>, Option<u8>)] = &[
    (1, 9, GENERIC, GENERIC),
    (10, 12, GENERIC, Some(0xdb)),
    (13, 16, GENERIC, GENERIC),
    (17, 21, GENERIC, Some(0xdb)),
    (22, 24, GENERIC, Some(0xe9)),
    (37, 40, GENERIC, Some(0xdb)),
    (41, 45, GENERIC, Some(0xe9)),
    (46, 48, GENERIC, Some(0xf5)),
    (50, 50, None, Some(0x07)),
    (52, 52, None, Some(0x86)),
    (53, 53, None, Some(0x51)),
    (54, 54, None, Some(0xce)),
    (56, 56, GENERIC, Some(0xdb)),
    (57, 57, GENERIC, GENERIC),
    (59, 60, GENERIC, GENERIC),
    (61, 63, GENERIC, Some(0xdb)),
    (66, 68, GENERIC, GENERIC),
    (70, 80, GENERIC, GENERIC),
    (121, 148, GENERIC, GENERIC),
    (152, 152, GENERIC, GENERIC),
];
const GENERIC: Option<u8> = Some(GENERIC_STORAGE_CLASS);
