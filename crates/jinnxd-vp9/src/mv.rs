//! Motion vectors, their 32-bit scaled form, the colocated vectors of a block
//! and their symbol counts.

use crate::constants::{CLASS0_BITS, CLASS0_SIZE, MV_LOW, MV_UPP};
use crate::luts::LOG_IN_BASE_2;
use crate::types::MvJointType;
use crate::video::Vp9BackwardUpdates;

/// Motion vector in 1/8 pel units.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct Mv {
    pub row: i16,
    pub col: i16,
}

/// Motion vector after reference scaling, in 1/16 pel units.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct Mv32 {
    pub row: i32,
    pub col: i32,
}

/// Motion vectors and reference frames of one mode-info unit, kept for the
/// next frame's motion vector prediction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct MvRef {
    pub(crate) mv: [Mv; 2],
    pub(crate) ref_frame: [i8; 2],
}

/// Distance beyond the frame edge a reference vector may point, in 1/8 pel.
const BORDER: i32 = 16 << 3;

impl Mv {
    pub(crate) const fn new(row: i16, col: i16) -> Self {
        Self { row, col }
    }

    fn joint(self) -> MvJointType {
        match (self.row == 0, self.col == 0) {
            (true, true) => MvJointType::Zero,
            (true, false) => MvJointType::Hnzvz,
            (false, true) => MvJointType::Hzvnz,
            (false, false) => MvJointType::Hnzvnz,
        }
    }

    pub(crate) fn clamp(&mut self, min_col: i32, max_col: i32, min_row: i32, max_row: i32) {
        self.col = (self.col as i32).min(max_col).max(min_col) as i16;
        self.row = (self.row as i32).min(max_row).max(min_row) as i16;
    }

    /// Clamps a reference vector to the block's distance from the frame edges
    /// plus the border.
    pub(crate) fn clamp_ref(
        &mut self,
        to_left_edge: i32,
        to_right_edge: i32,
        to_top_edge: i32,
        to_bottom_edge: i32,
    ) {
        self.clamp(
            to_left_edge - BORDER,
            to_right_edge + BORDER,
            to_top_edge - BORDER,
            to_bottom_edge + BORDER,
        );
    }

    pub(crate) fn is_valid(self) -> bool {
        let valid = |v: i16| (v as i32) > MV_LOW && (v as i32) < MV_UPP;
        valid(self.row) && valid(self.col)
    }

    /// Counts the symbols that code this vector as a difference.
    pub(crate) fn inc(self, counts: &mut Vp9BackwardUpdates) {
        let joint = self.joint();
        inc(&mut counts.joints[joint as usize]);
        if joint.is_vertical() {
            inc_component(self.row as i32, counts, 0);
        }
        if joint.is_horizontal() {
            inc_component(self.col as i32, counts, 1);
        }
    }
}

/// Counts are guest-visible `u32`s; they wrap on overflow.
pub(crate) fn inc(count: &mut u32) {
    *count = count.wrapping_add(1);
}

fn class_base(class: usize) -> i32 {
    if class != 0 {
        CLASS0_SIZE << (class + 2)
    } else {
        0
    }
}

/// Magnitude class of `z` (magnitude - 1) and the offset within the class.
fn class_of(z: i32) -> (usize, i32) {
    let class = if z >= CLASS0_SIZE * 4096 {
        10
    } else {
        LOG_IN_BASE_2[(z >> 3) as usize] as usize
    };
    (class, z - class_base(class))
}

fn inc_component(v: i32, counts: &mut Vp9BackwardUpdates, comp: usize) {
    debug_assert_ne!(v, 0);
    let sign = (v < 0) as usize;
    inc(&mut counts.sign[comp][sign]);
    let (class, offset) = class_of(v.abs() - 1);
    inc(&mut counts.classes[comp][class]);

    let integer = (offset >> 3) as usize;
    let fraction = ((offset >> 1) & 3) as usize;
    let high = (offset & 1) as usize;
    if class == 0 {
        inc(&mut counts.class0[comp][integer]);
        inc(&mut counts.class0_fp[comp][integer][fraction]);
        inc(&mut counts.class0_hp[comp][high]);
    } else {
        let bits = class + CLASS0_BITS as usize - 1;
        for i in 0..bits {
            inc(&mut counts.bits[comp][i][(integer >> i) & 1]);
        }
        inc(&mut counts.fp[comp][fraction]);
        inc(&mut counts.hp[comp][high]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mode_info::ModeInfo;
    use crate::test_fixture::{ints, records};

    fn words(values: &[u32]) -> Vec<i64> {
        values.iter().map(|&w| w as i64).collect()
    }

    #[test]
    fn vectors_and_counts_match_the_recording() {
        for record in records("mv") {
            let id = record["id"].as_str().unwrap();
            let bounds = ints(&record["clamp"]);
            let bounds: Vec<i32> = bounds.iter().map(|&b| b as i32).collect();
            let mut counts = Vp9BackwardUpdates::default();
            let expected = record["vectors"].as_array().unwrap();
            for (index, pair) in record["mvs"].as_array().unwrap().iter().enumerate() {
                let mv = Mv::new(
                    pair[0].as_i64().unwrap() as i16,
                    pair[1].as_i64().unwrap() as i16,
                );
                if let Some(expected) = expected.get(index) {
                    let mut clamped = mv;
                    clamped.clamp(bounds[0], bounds[1], bounds[2], bounds[3]);
                    let pair = |m: Mv| vec![m.row as i64, m.col as i64];
                    assert_eq!(
                        mv.joint() as i64,
                        expected["joint"].as_i64().unwrap(),
                        "{id} {index}"
                    );
                    assert_eq!(
                        mv.is_valid(),
                        expected["valid"].as_bool().unwrap(),
                        "{id} {index}"
                    );
                    assert_eq!(pair(clamped), ints(&expected["clamped"]), "{id} {index}");
                }
                mv.inc(&mut counts);
            }

            let c = &record["counts"];
            assert_eq!(words(&counts.joints), ints(&c["joints"]), "{id}");
            assert_eq!(words(counts.sign.as_flattened()), ints(&c["sign"]), "{id}");
            assert_eq!(
                words(counts.classes.as_flattened()),
                ints(&c["classes"]),
                "{id}"
            );
            assert_eq!(
                words(counts.class0.as_flattened()),
                ints(&c["class0"]),
                "{id}"
            );
            assert_eq!(
                words(counts.bits.as_flattened().as_flattened()),
                ints(&c["bits"]),
                "{id}"
            );
            assert_eq!(
                words(counts.class0_fp.as_flattened().as_flattened()),
                ints(&c["class0_fp"]),
                "{id}"
            );
            assert_eq!(words(counts.fp.as_flattened()), ints(&c["fp"]), "{id}");
            assert_eq!(
                words(counts.class0_hp.as_flattened()),
                ints(&c["class0_hp"]),
                "{id}"
            );
            assert_eq!(words(counts.hp.as_flattened()), ints(&c["hp"]), "{id}");

            let bmi = ints(&record["bmi"]);
            let mut mi = ModeInfo::default();
            for (i, block) in mi.bmi.iter_mut().enumerate() {
                for (j, mv) in block.mv.iter_mut().enumerate() {
                    *mv = Mv::new(bmi[i * 4 + j * 2] as i16, bmi[i * 4 + j * 2 + 1] as i16);
                }
            }
            let mut pred = Vec::new();
            for idx in 0..2 {
                let q4 = mi.mv_pred_q4(idx);
                pred.extend([q4.row as i64, q4.col as i64]);
                for (b0, b1) in [(0, 1), (0, 2), (1, 3), (2, 3)] {
                    let q2 = mi.mv_pred_q2(idx, b0, b1);
                    pred.extend([q2.row as i64, q2.col as i64]);
                }
            }
            assert_eq!(pred, ints(&record["pred"]), "{id}");
        }
    }
}
