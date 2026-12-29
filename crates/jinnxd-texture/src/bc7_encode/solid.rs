//! BC7 blocks whose texels all hold one colour, encoded without a search:
//! mode 5 with every colour index at [`COLOR_INDEX`], the colour endpoints of
//! each colour channel from [`ENDPOINTS`], and both alpha-channel endpoints at
//! the alpha value, which mode 5 stores in eight bits. Every texel decodes to
//! the source colour exactly.

/// The mode field of mode 5: six bits, the last one set.
const MODE_FIELD: u128 = 1 << 5;
/// The bits of the mode and rotation fields, after which the endpoints start.
const HEADER_BITS: u32 = 8;
/// The bits of a colour endpoint code of mode 5.
const COLOR_BITS: u32 = 7;
/// The bits of an alpha-channel endpoint of mode 5.
const ALPHA_BITS: u32 = 8;
/// The colour index of every texel. The anchor texel stores it in one bit,
/// which holds it because its top bit is clear.
const COLOR_INDEX: u128 = 1;
/// The weight, out of 64, that [`COLOR_INDEX`] gives the second endpoint.
const COLOR_WEIGHT: u32 = 21;

/// The two 7-bit endpoint codes of each 8-bit colour value: of the code pairs
/// that decode to the value at [`COLOR_WEIGHT`], the pair whose expanded
/// endpoints lie closest together, the first in code order on a tie. Every
/// value has such a pair, so the table decodes every value exactly.
const ENDPOINTS: [[u8; 2]; 256] = endpoints();

/// The 8-bit endpoint value of a 7-bit code.
const fn expand(code: u32) -> u32 {
    (code << 1) | (code >> 6)
}

const fn endpoints() -> [[u8; 2]; 256] {
    let mut table = [[0u8; 2]; 256];
    let mut spread = [u32::MAX; 256];
    let mut first = 0;
    while first < 1 << COLOR_BITS {
        let mut second = 0;
        while second < 1 << COLOR_BITS {
            let (low, high) = (expand(first), expand(second));
            let value = (((64 - COLOR_WEIGHT) * low + COLOR_WEIGHT * high + 32) >> 6) as usize;
            if low.abs_diff(high) < spread[value] {
                spread[value] = low.abs_diff(high);
                table[value] = [first as u8, second as u8];
            }
            second += 1;
        }
        first += 1;
    }
    let mut value = 0;
    while value < 256 {
        assert!(
            spread[value] != u32::MAX,
            "an 8-bit value without endpoints"
        );
        value += 1;
    }
    table
}

/// Encodes a block whose texels are all `color`.
pub(super) fn encode(color: u32) -> [u8; 16] {
    let [red, green, blue, alpha] = color.to_le_bytes();
    let mut block = MODE_FIELD;
    let mut offset = HEADER_BITS;
    for value in [red, green, blue] {
        for code in ENDPOINTS[usize::from(value)] {
            block |= u128::from(code) << offset;
            offset += COLOR_BITS;
        }
    }
    for _ in 0..2 {
        block |= u128::from(alpha) << offset;
        offset += ALPHA_BITS;
    }
    block |= COLOR_INDEX << offset;
    offset += 1;
    for _ in 1..16 {
        block |= COLOR_INDEX << offset;
        offset += 2;
    }
    // The alpha-channel indices that follow stay 0.
    block.to_le_bytes()
}
