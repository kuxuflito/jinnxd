//! The configuration structure the guest places in memory for each execute.
//! Every structure keeps its raw 64-bit words; the accessors decode the fields
//! composition reads.

/// Bits `lsb..lsb + length` of `word`; `lsb` counts across the structure and is
/// reduced modulo 64 to a position in the word.
const fn bits(word: u64, lsb: u32, length: u32) -> u64 {
    (word >> (lsb & 63)) & (u64::MAX >> (64 - length))
}

const fn field(word: u64, lsb: u32, length: u32) -> i32 {
    bits(word, lsb, length) as i32
}

const fn flag(word: u64, lsb: u32) -> bool {
    bits(word, lsb, 1) != 0
}

/// Sign-extended field.
const fn signed(word: u64, lsb: u32, length: u32) -> i32 {
    let shift = lsb & 63;
    (((word << (64 - (shift + length))) as i64) >> (64 - length)) as i32
}

fn words<const N: usize>(bytes: &[u8]) -> [u64; N] {
    std::array::from_fn(|index| {
        u64::from_le_bytes(
            bytes[index * 8..index * 8 + 8]
                .try_into()
                .expect("eight bytes"),
        )
    })
}

macro_rules! accessors {
    ($($name:ident: $kind:ident($word:literal, $lsb:literal $(, $len:literal)?) -> $ty:ty;)*) => {
        $(
            pub(crate) fn $name(&self) -> $ty {
                accessors!(@get $kind, self.0[$word], $lsb $(, $len)?)
            }
        )*
    };
    (@get field, $word:expr, $lsb:literal, $len:literal) => { field($word, $lsb, $len) };
    (@get signed, $word:expr, $lsb:literal, $len:literal) => { signed($word, $lsb, $len) };
    (@get flag, $word:expr, $lsb:literal) => { flag($word, $lsb) };
}

/// One surface's plane addresses, as register values in 256-byte units.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PlaneOffsets {
    pub luma: u32,
    pub chroma_u: u32,
    pub chroma_v: u32,
}

impl PlaneOffsets {
    pub(crate) fn plane(&self, plane: usize) -> u32 {
        match plane {
            0 => self.luma,
            1 => self.chroma_u,
            _ => self.chroma_v,
        }
    }
}

/// Byte address of a 256-byte-unit register offset.
pub(crate) fn extend_offset(offset: u32) -> u64 {
    u64::from(offset) << 8
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct OutputConfig([u64; 2]);

impl OutputConfig {
    accessors! {
        target_rect_left: field(1, 64, 14) -> i32;
        target_rect_right: field(1, 80, 14) -> i32;
        target_rect_top: field(1, 96, 14) -> i32;
        target_rect_bottom: field(1, 112, 14) -> i32;
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct OutputSurfaceConfig([u64; 2]);

impl OutputSurfaceConfig {
    accessors! {
        out_blk_kind: field(0, 11, 4) -> i32;
        out_blk_height: field(0, 15, 4) -> i32;
        out_surface_width: field(0, 32, 14) -> i32;
        out_surface_height: field(0, 46, 14) -> i32;
        out_luma_width: field(1, 64, 14) -> i32;
        out_luma_height: field(1, 78, 14) -> i32;
        out_chroma_width: field(1, 96, 14) -> i32;
        out_chroma_height: field(1, 110, 14) -> i32;
    }

    /// Raw 7-bit format; see [`PixelFormat::from_raw`].
    pub(crate) fn out_pixel_format(&self) -> u8 {
        bits(self.0[0], 0, 7) as u8
    }
}

/// A 3x4 color matrix with 20-bit signed coefficients.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct MatrixStruct([u64; 4]);

impl MatrixStruct {
    accessors! {
        matrix_coeff00: signed(0, 0, 20) -> i32;
        matrix_coeff10: signed(0, 20, 20) -> i32;
        matrix_coeff20: signed(0, 40, 20) -> i32;
        matrix_r_shift: field(0, 60, 4) -> i32;
        matrix_coeff01: signed(1, 64, 20) -> i32;
        matrix_coeff11: signed(1, 84, 20) -> i32;
        matrix_coeff21: signed(1, 104, 20) -> i32;
        matrix_enable: flag(1, 127) -> bool;
        matrix_coeff02: signed(2, 128, 20) -> i32;
        matrix_coeff12: signed(2, 148, 20) -> i32;
        matrix_coeff22: signed(2, 168, 20) -> i32;
        matrix_coeff03: signed(3, 192, 20) -> i32;
        matrix_coeff13: signed(3, 212, 20) -> i32;
        matrix_coeff23: signed(3, 232, 20) -> i32;
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SlotConfig([u64; 8]);

impl SlotConfig {
    accessors! {
        slot_enable: flag(0, 0) -> bool;
        is_even: flag(0, 6) -> bool;
        chroma_even: flag(0, 7) -> bool;
        prev_field_enable: flag(0, 9) -> bool;
        next_field_enable: flag(0, 10) -> bool;
        soft_clamp_low: field(2, 128, 10) -> i32;
        soft_clamp_high: field(2, 138, 10) -> i32;
    }

    pub(crate) fn frame_format(&self) -> FrameFormat {
        FrameFormat(bits(self.0[0], 16, 4) as u8)
    }

    /// Raw 4-bit mode; see [`DeinterlaceMode::from_raw`].
    pub(crate) fn deinterlace_mode(&self) -> u8 {
        bits(self.0[1], 104, 4) as u8
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SlotSurfaceConfig([u64; 2]);

impl SlotSurfaceConfig {
    accessors! {
        slot_blk_kind: field(0, 11, 4) -> i32;
        slot_blk_height: field(0, 15, 4) -> i32;
        slot_luma_width: field(1, 64, 14) -> i32;
        slot_luma_height: field(1, 78, 14) -> i32;
        slot_chroma_width: field(1, 96, 14) -> i32;
        slot_chroma_height: field(1, 110, 14) -> i32;
    }

    /// Raw 7-bit format; see [`PixelFormat::from_raw`].
    pub(crate) fn slot_pixel_format(&self) -> u8 {
        bits(self.0[0], 0, 7) as u8
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SlotStruct {
    pub(crate) slot_config: SlotConfig,
    pub(crate) slot_surface_config: SlotSurfaceConfig,
    pub(crate) color_matrix_struct: MatrixStruct,
}

impl SlotStruct {
    pub(crate) const SIZE: usize = 176;

    /// Composition does not read the luma key (bytes 80..96), gamut
    /// matrix (128..160) and blending (160..176) structures.
    fn from_bytes(bytes: &[u8]) -> Self {
        Self {
            slot_config: SlotConfig(words(&bytes[0..64])),
            slot_surface_config: SlotSurfaceConfig(words(&bytes[64..80])),
            color_matrix_struct: MatrixStruct(words(&bytes[96..128])),
        }
    }
}

/// The structure at `SetConfigStructOffset`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ConfigStruct {
    pub(crate) output_config: OutputConfig,
    pub(crate) output_surface_config: OutputSurfaceConfig,
    pub(crate) slot_struct: [SlotStruct; 8],
}

impl ConfigStruct {
    pub const SIZE: usize = 1552;
    /// Byte offset of the first of the eight slot structures.
    pub(crate) const SLOTS: usize = 144;

    /// Composition does not read the pipe configuration (bytes 0..16),
    /// output color matrix (48..80) and clear rectangles (80..144).
    pub fn from_bytes(bytes: &[u8; Self::SIZE]) -> Self {
        Self {
            output_config: OutputConfig(words(&bytes[16..32])),
            output_surface_config: OutputSurfaceConfig(words(&bytes[32..48])),
            slot_struct: std::array::from_fn(|i| {
                SlotStruct::from_bytes(
                    &bytes[Self::SLOTS + i * SlotStruct::SIZE..][..SlotStruct::SIZE],
                )
            }),
        }
    }
}

/// Raw 4-bit frame format. Values 14 and 15
/// are neither field nor interlaced.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct FrameFormat(u8);

impl FrameFormat {
    /// One field of a frame, read into every other line of a full-height buffer.
    pub(crate) fn is_field(self) -> bool {
        matches!(self.0, 3 | 4 | 8..=13)
    }

    pub(crate) fn is_interlaced(self) -> bool {
        matches!(self.0, 1 | 2 | 6 | 7)
    }

    pub(crate) fn is_interlaced_bottom_first(self) -> bool {
        matches!(self.0, 2 | 7)
    }

    pub(crate) fn is_top_field(self, is_luma: bool) -> bool {
        match self.0 {
            3 | 8 => true,
            10 | 12 => is_luma,
            11 | 13 => !is_luma,
            _ => false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DeinterlaceMode {
    Weave,
    BobField,
    Bob,
    NewBob,
    Disi1,
    WeaveLumaBobFieldChroma,
}

impl DeinterlaceMode {
    pub(crate) fn from_raw(raw: u8) -> Option<Self> {
        Some(match raw {
            0 => Self::Weave,
            1 => Self::BobField,
            2 => Self::Bob,
            3 => Self::NewBob,
            4 => Self::Disi1,
            5 => Self::WeaveLumaBobFieldChroma,
            _ => return None,
        })
    }
}

/// VIC pixel formats, with their raw 7-bit values. Composition reads
/// only `Y8___V8U8_N420` and writes only that, `A8B8G8R8`, `X8B8G8R8` and
/// `A8R8G8B8`.
#[expect(
    non_camel_case_types,
    reason = "variant names are the VIC pixel format names, printed by the unsupported-format logs"
)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum PixelFormat {
    A8,
    L8,
    A4L4,
    L4A4,
    R8,
    A8L8,
    L8A8,
    R8G8,
    G8R8,
    B5G6R5,
    R5G6B5,
    B6G5R5,
    R5G5B6,
    A1B5G5R5,
    A1R5G5B5,
    B5G5R5A1,
    R5G5B5A1,
    A5B5G5R1,
    A5R1G5B5,
    B5G5R1A5,
    R1G5B5A5,
    X1B5G5R5,
    X1R5G5B5,
    B5G5R5X1,
    R5G5B5X1,
    A4B4G4R4,
    A4R4G4B4,
    B4G4R4A4,
    R4G4B4A4,
    B8_G8_R8,
    R8_G8_B8,
    A8B8G8R8,
    A8R8G8B8,
    B8G8R8A8,
    R8G8B8A8,
    X8B8G8R8,
    X8R8G8B8,
    B8G8R8X8,
    R8G8B8X8,
    A2B10G10R10,
    A2R10G10B10,
    B10G10R10A2,
    R10G10B10A2,
    A4P4,
    P4A4,
    P8A845,
    A8P8,
    P8,
    P1,
    U8V8,
    V8U8,
    A8Y8U8V8,
    V8U8Y8A8,
    Y8_U8_V8,
    Y8_V8_U8,
    U8_V8_Y8,
    V8_U8_Y8,
    Y8_U8__Y8_V8,
    Y8_V8__Y8_U8,
    U8_Y8__V8_Y8,
    V8_Y8__U8_Y8,
    Y8___U8V8_N444,
    Y8___V8U8_N444,
    Y8___U8V8_N422,
    Y8___V8U8_N422,
    Y8___U8V8_N422R,
    Y8___V8U8_N422R,
    Y8___U8V8_N420,
    Y8___V8U8_N420,
    Y8___U8___V8_N444,
    Y8___U8___V8_N422,
    Y8___U8___V8_N422R,
    Y8___U8___V8_N420,
    U8,
    V8,
}

impl PixelFormat {
    const ALL: [Self; 75] = {
        use PixelFormat::*;
        [
            A8,
            L8,
            A4L4,
            L4A4,
            R8,
            A8L8,
            L8A8,
            R8G8,
            G8R8,
            B5G6R5,
            R5G6B5,
            B6G5R5,
            R5G5B6,
            A1B5G5R5,
            A1R5G5B5,
            B5G5R5A1,
            R5G5B5A1,
            A5B5G5R1,
            A5R1G5B5,
            B5G5R1A5,
            R1G5B5A5,
            X1B5G5R5,
            X1R5G5B5,
            B5G5R5X1,
            R5G5B5X1,
            A4B4G4R4,
            A4R4G4B4,
            B4G4R4A4,
            R4G4B4A4,
            B8_G8_R8,
            R8_G8_B8,
            A8B8G8R8,
            A8R8G8B8,
            B8G8R8A8,
            R8G8B8A8,
            X8B8G8R8,
            X8R8G8B8,
            B8G8R8X8,
            R8G8B8X8,
            A2B10G10R10,
            A2R10G10B10,
            B10G10R10A2,
            R10G10B10A2,
            A4P4,
            P4A4,
            P8A845,
            A8P8,
            P8,
            P1,
            U8V8,
            V8U8,
            A8Y8U8V8,
            V8U8Y8A8,
            Y8_U8_V8,
            Y8_V8_U8,
            U8_V8_Y8,
            V8_U8_Y8,
            Y8_U8__Y8_V8,
            Y8_V8__Y8_U8,
            U8_Y8__V8_Y8,
            V8_Y8__U8_Y8,
            Y8___U8V8_N444,
            Y8___V8U8_N444,
            Y8___U8V8_N422,
            Y8___V8U8_N422,
            Y8___U8V8_N422R,
            Y8___V8U8_N422R,
            Y8___U8V8_N420,
            Y8___V8U8_N420,
            Y8___U8___V8_N444,
            Y8___U8___V8_N422,
            Y8___U8___V8_N422R,
            Y8___U8___V8_N420,
            U8,
            V8,
        ]
    };

    pub(crate) fn from_raw(raw: u8) -> Option<Self> {
        Self::ALL.get(usize::from(raw)).copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_fields_across_words() {
        let mut bytes = [0u8; ConfigStruct::SIZE];
        let mut put = |offset: usize, value: u64| {
            bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
        };
        // Output target rectangle (word 3) and slot 2's matrix and surface.
        put(24, 5 | 9 << 16 | 7 << 32 | 3 << 48);
        let slot = ConfigStruct::SLOTS + 2 * SlotStruct::SIZE;
        put(slot, 1 | 11 << 16);
        put(slot + 8, 6 << 40);
        put(slot + 64, 68 | 3 << 15);
        put(slot + 96, 0xFFFFF | 9 << 60);
        put(slot + 104, 0x80000 << 20 | 1 << 63);
        let config = ConfigStruct::from_bytes(&bytes);

        let output = config.output_config;
        assert_eq!(
            [
                output.target_rect_left(),
                output.target_rect_right(),
                output.target_rect_top(),
                output.target_rect_bottom()
            ],
            [5, 9, 7, 3]
        );
        let slot = &config.slot_struct[2];
        assert!(slot.slot_config.slot_enable());
        assert_eq!(
            slot.slot_config.frame_format(),
            FrameFormat(11) // BottomFieldChromaTop
        );
        assert_eq!(slot.slot_config.deinterlace_mode(), 6);
        assert_eq!(
            PixelFormat::from_raw(slot.slot_surface_config.slot_pixel_format()),
            Some(PixelFormat::Y8___V8U8_N420)
        );
        assert_eq!(slot.slot_surface_config.slot_blk_height(), 3);
        let matrix = slot.color_matrix_struct;
        assert_eq!(matrix.matrix_coeff00(), -1);
        assert_eq!(matrix.matrix_r_shift(), 9);
        assert_eq!(matrix.matrix_coeff11(), -0x80000);
        assert!(matrix.matrix_enable());
        assert!(!config.slot_struct[1].slot_config.slot_enable());
    }
}
