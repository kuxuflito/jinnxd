//! Armv8.5 memory tagging with every allocation tag 0, as the references run
//! Switch 2 programs: tag checks never fail, so the tag forms reduce to their
//! address arithmetic and data stores.
use super::Semantics;
use crate::a64::{Instruction, LoadStore, TAG_GRANULE};

/// ADD (immediate), 64-bit; Rd and Rn name SP as register 31.
const ADD_IMMEDIATE: u32 = 0x9100_0000;
/// SUB (immediate), 64-bit.
const SUB_IMMEDIATE: u32 = 0xd100_0000;
/// The immediate is shifted left by 12.
const SHIFT_12: u32 = 1 << 22;
/// ORR Xd, Xn, #1: N = 1 with immr = imms = 0.
const ORR_ONE: u32 = 0xb240_0000;
/// Mode field of the STG family: 2 is the signed-offset form without writeback.
const SIGNED_OFFSET: u32 = 2;

pub(super) fn semantics(name: &str, word: u32) -> Option<Semantics> {
    let rd = word & 31;
    let rn = (word >> 5) & 31;
    Some(match name {
        // LDG inserts the address's tag, 0, into a pointer whose tag is 0.
        "Ldg" => Semantics::Noop,
        // STG and ST2G store tags only; their sole effect is the writeback.
        "Stg" | "St2g" if (word >> 10) & 3 == SIGNED_OFFSET => Semantics::Noop,
        "Stg" | "St2g" => {
            let offset = i64::from((word << 11) as i32 >> 23) * TAG_GRANULE;
            add(rn, rn, offset)?
        }
        "Stgp" | "Stzg" | "Stz2g" => Semantics::Memory(LoadStore::decode_tag(word).ok()?),
        // IRG with a zero tag copies Xn|SP to Xd|SP.
        "Irg" => add(rd, rn, 0)?,
        // GMI adds the tag of Xn, 0, to the exclusion mask in Xm.
        "Gmi" if rd == 31 => Semantics::Noop,
        "Gmi" => integer(ORR_ONE | (((word >> 16) & 31) << 5) | rd)?,
        "Addg" | "Subg" => {
            let offset = i64::from((word >> 16) & 63) * TAG_GRANULE;
            add(rd, rn, if name == "Addg" { offset } else { -offset })?
        }
        _ => return None,
    })
}

/// Xd|SP = Xn|SP + offset, for an offset within ±4096.
fn add(rd: u32, rn: u32, offset: i64) -> Option<Semantics> {
    let opcode = if offset < 0 {
        SUB_IMMEDIATE
    } else {
        ADD_IMMEDIATE
    };
    let magnitude = u32::try_from(offset.unsigned_abs()).ok()?;
    let immediate = if magnitude < 4096 {
        magnitude << 10
    } else if magnitude == 4096 {
        SHIFT_12 | (1 << 10)
    } else {
        return None;
    };
    integer(opcode | immediate | (rn << 5) | rd)
}

fn integer(word: u32) -> Option<Semantics> {
    Instruction::decode_raw(word).ok().map(Semantics::A64)
}
