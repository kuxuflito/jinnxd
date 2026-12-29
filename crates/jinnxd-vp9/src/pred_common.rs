//! Contexts of the reference frame symbols. Each takes the above and left
//! neighbors available for prediction.

use crate::common::Vp9Common;
use crate::constants::{GOLDEN_FRAME, LAST_FRAME};
use crate::decoder::{Res, at};
use crate::mode_info::ModeInfo;

type Edges<'a> = (Option<&'a ModeInfo>, Option<&'a ModeInfo>);

/// Context of the single/compound prediction choice.
pub(crate) fn reference_mode_context(cm: &Vp9Common, (above, left): Edges) -> usize {
    let fixed = cm.comp_fixed_ref;
    match (above, left) {
        (Some(a), Some(l)) => {
            if !a.has_second_ref() && !l.has_second_ref() {
                ((a.ref_frame[0] == fixed) ^ (l.ref_frame[0] == fixed)) as usize
            } else if !a.has_second_ref() {
                2 + (a.ref_frame[0] == fixed || !a.is_inter_block()) as usize
            } else if !l.has_second_ref() {
                2 + (l.ref_frame[0] == fixed || !l.is_inter_block()) as usize
            } else {
                4
            }
        }
        (Some(edge), None) | (None, Some(edge)) => {
            if !edge.has_second_ref() {
                (edge.ref_frame[0] == fixed) as usize
            } else {
                3
            }
        }
        (None, None) => 1,
    }
}

/// Context of the compound prediction's variable reference.
pub(crate) fn comp_ref_context(cm: &Vp9Common, (above, left): Edges) -> Res<usize> {
    let fix_ref_idx = at(&cm.ref_frame_sign_bias, cm.comp_fixed_ref)?;
    let var_ref_idx = (fix_ref_idx == 0) as usize;
    let var1 = cm.comp_var_ref[1];
    let context = match (above, left) {
        (Some(a), Some(l)) => {
            let (above_intra, left_intra) = (!a.is_inter_block(), !l.is_inter_block());
            if above_intra && left_intra {
                2
            } else if above_intra || left_intra {
                let edge = if above_intra { l } else { a };
                if !edge.has_second_ref() {
                    1 + 2 * (edge.ref_frame[0] != var1) as usize
                } else {
                    1 + 2 * (edge.ref_frame[var_ref_idx] != var1) as usize
                }
            } else {
                let (l_sg, a_sg) = (!l.has_second_ref(), !a.has_second_ref());
                let vrfa = if a_sg {
                    a.ref_frame[0]
                } else {
                    a.ref_frame[var_ref_idx]
                };
                let vrfl = if l_sg {
                    l.ref_frame[0]
                } else {
                    l.ref_frame[var_ref_idx]
                };
                let var0 = cm.comp_var_ref[0];
                let fixed = cm.comp_fixed_ref;
                if vrfa == vrfl && var1 == vrfa {
                    0
                } else if l_sg && a_sg {
                    if (vrfa == fixed && vrfl == var0) || (vrfl == fixed && vrfa == var0) {
                        4
                    } else if vrfa == vrfl {
                        3
                    } else {
                        1
                    }
                } else if l_sg || a_sg {
                    let vrfc = if l_sg { vrfa } else { vrfl };
                    let rfs = if a_sg { vrfa } else { vrfl };
                    if vrfc == var1 && rfs != var1 {
                        1
                    } else if rfs == var1 && vrfc != var1 {
                        2
                    } else {
                        4
                    }
                } else if vrfa == vrfl {
                    4
                } else {
                    2
                }
            }
        }
        (Some(edge), None) | (None, Some(edge)) => {
            if !edge.is_inter_block() {
                2
            } else if edge.has_second_ref() {
                4 * (edge.ref_frame[var_ref_idx] != var1) as usize
            } else {
                3 * (edge.ref_frame[0] != var1) as usize
            }
        }
        (None, None) => 2,
    };
    Ok(context)
}

fn either(m: &ModeInfo, frame: i8) -> bool {
    m.ref_frame[0] == frame || m.ref_frame[1] == frame
}

/// Context of the first single reference bit (last frame or not).
pub(crate) fn single_ref_p1_context((above, left): Edges) -> usize {
    match (above, left) {
        (Some(a), Some(l)) => {
            let (above_intra, left_intra) = (!a.is_inter_block(), !l.is_inter_block());
            if above_intra && left_intra {
                2
            } else if above_intra || left_intra {
                let edge = if above_intra { l } else { a };
                if !edge.has_second_ref() {
                    4 * (edge.ref_frame[0] == LAST_FRAME) as usize
                } else {
                    1 + either(edge, LAST_FRAME) as usize
                }
            } else {
                let (a2, l2) = (a.has_second_ref(), l.has_second_ref());
                let (above0, left0) = (a.ref_frame[0], l.ref_frame[0]);
                if a2 && l2 {
                    1 + (either(a, LAST_FRAME) || either(l, LAST_FRAME)) as usize
                } else if a2 || l2 {
                    let rfs = if !a2 { above0 } else { left0 };
                    let comp = if a2 { a } else { l };
                    if rfs == LAST_FRAME {
                        3 + either(comp, LAST_FRAME) as usize
                    } else {
                        either(comp, LAST_FRAME) as usize
                    }
                } else {
                    2 * (above0 == LAST_FRAME) as usize + 2 * (left0 == LAST_FRAME) as usize
                }
            }
        }
        (Some(edge), None) | (None, Some(edge)) => {
            if !edge.is_inter_block() {
                2
            } else if !edge.has_second_ref() {
                4 * (edge.ref_frame[0] == LAST_FRAME) as usize
            } else {
                1 + either(edge, LAST_FRAME) as usize
            }
        }
        (None, None) => 2,
    }
}

/// Context of the second single reference bit (golden or altref).
pub(crate) fn single_ref_p2_context((above, left): Edges) -> usize {
    match (above, left) {
        (Some(a), Some(l)) => {
            let (above_intra, left_intra) = (!a.is_inter_block(), !l.is_inter_block());
            if above_intra && left_intra {
                2
            } else if above_intra || left_intra {
                let edge = if above_intra { l } else { a };
                if !edge.has_second_ref() {
                    if edge.ref_frame[0] == LAST_FRAME {
                        3
                    } else {
                        4 * (edge.ref_frame[0] == GOLDEN_FRAME) as usize
                    }
                } else {
                    1 + 2 * either(edge, GOLDEN_FRAME) as usize
                }
            } else {
                let (a2, l2) = (a.has_second_ref(), l.has_second_ref());
                let (above0, above1) = (a.ref_frame[0], a.ref_frame[1]);
                let (left0, left1) = (l.ref_frame[0], l.ref_frame[1]);
                if a2 && l2 {
                    if above0 == left0 && above1 == left1 {
                        3 * (either(a, GOLDEN_FRAME) || either(l, GOLDEN_FRAME)) as usize
                    } else {
                        2
                    }
                } else if a2 || l2 {
                    let rfs = if !a2 { above0 } else { left0 };
                    let comp = either(if a2 { a } else { l }, GOLDEN_FRAME);
                    if rfs == GOLDEN_FRAME {
                        3 + comp as usize
                    } else if rfs == crate::constants::ALTREF_FRAME {
                        comp as usize
                    } else {
                        1 + 2 * comp as usize
                    }
                } else if above0 == LAST_FRAME && left0 == LAST_FRAME {
                    3
                } else if above0 == LAST_FRAME || left0 == LAST_FRAME {
                    let edge0 = if above0 == LAST_FRAME { left0 } else { above0 };
                    4 * (edge0 == GOLDEN_FRAME) as usize
                } else {
                    2 * (above0 == GOLDEN_FRAME) as usize + 2 * (left0 == GOLDEN_FRAME) as usize
                }
            }
        }
        (Some(edge), None) | (None, Some(edge)) => {
            if !edge.is_inter_block() || (edge.ref_frame[0] == LAST_FRAME && !edge.has_second_ref())
            {
                2
            } else if !edge.has_second_ref() {
                4 * (edge.ref_frame[0] == GOLDEN_FRAME) as usize
            } else {
                3 * either(edge, GOLDEN_FRAME) as usize
            }
        }
        (None, None) => 2,
    }
}
