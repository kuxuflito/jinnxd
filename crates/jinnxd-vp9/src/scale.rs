//! Reference frame scaling. The inter reconstruction selects the convolution
//! for each prediction.

use crate::constants::{SUBPEL_BITS, SUBPEL_MASK};
use crate::mv::{Mv, Mv32};

const REF_SCALE_SHIFT: i32 = 14;
const REF_NO_SCALE: i32 = 1 << REF_SCALE_SHIFT;
const REF_INVALID_SCALE: i32 = -1;

/// Fixed-point ratio of a reference frame's size to the current frame's.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ScaleFactors {
    x_scale_fp: i32,
    y_scale_fp: i32,
    /// Source step per output pixel in 1/16 pel units.
    pub(crate) x_step_q4: i32,
    pub(crate) y_step_q4: i32,
}

impl ScaleFactors {
    fn scaled_x(&self, val: i32) -> i32 {
        ((val as i64 * self.x_scale_fp as i64) >> REF_SCALE_SHIFT) as i32
    }

    fn scaled_y(&self, val: i32) -> i32 {
        ((val as i64 * self.y_scale_fp as i64) >> REF_SCALE_SHIFT) as i32
    }

    pub(crate) fn scale_value_x(&self, val: i32) -> i32 {
        if self.is_scaled() {
            self.scaled_x(val)
        } else {
            val
        }
    }

    pub(crate) fn scale_value_y(&self, val: i32) -> i32 {
        if self.is_scaled() {
            self.scaled_y(val)
        } else {
            val
        }
    }

    /// `mv` scaled to the reference, offset by the subpixel phase of the block
    /// position `x`, `y`.
    pub(crate) fn scale_mv(&self, mv: Mv, x: i32, y: i32) -> Mv32 {
        let x_off_q4 = self.scaled_x(x << SUBPEL_BITS) & SUBPEL_MASK;
        let y_off_q4 = self.scaled_y(y << SUBPEL_BITS) & SUBPEL_MASK;
        Mv32 {
            row: self.scaled_y(mv.row as i32) + y_off_q4,
            col: self.scaled_x(mv.col as i32) + x_off_q4,
        }
    }

    pub(crate) fn is_valid_scale(&self) -> bool {
        self.x_scale_fp != REF_INVALID_SCALE && self.y_scale_fp != REF_INVALID_SCALE
    }

    pub(crate) fn is_scaled(&self) -> bool {
        self.is_valid_scale()
            && (self.x_scale_fp != REF_NO_SCALE || self.y_scale_fp != REF_NO_SCALE)
    }

    /// A reference may be at most twice as large or sixteen times smaller.
    pub(crate) fn valid_ref_frame_size(
        ref_width: i32,
        ref_height: i32,
        this_width: i32,
        this_height: i32,
    ) -> bool {
        2 * this_width >= ref_width
            && 2 * this_height >= ref_height
            && this_width <= 16 * ref_width
            && this_height <= 16 * ref_height
    }

    /// Sets the factors for a `other_w` x `other_h` reference of a
    /// `this_w` x `this_h` frame. Invalid sizes keep the previous steps.
    pub(crate) fn setup_for_frame(&mut self, other_w: i32, other_h: i32, this_w: i32, this_h: i32) {
        if !Self::valid_ref_frame_size(other_w, other_h, this_w, this_h) {
            self.x_scale_fp = REF_INVALID_SCALE;
            self.y_scale_fp = REF_INVALID_SCALE;
            return;
        }

        self.x_scale_fp = (other_w << REF_SCALE_SHIFT) / this_w;
        self.y_scale_fp = (other_h << REF_SCALE_SHIFT) / this_h;
        self.x_step_q4 = self.scaled_x(16);
        self.y_step_q4 = self.scaled_y(16);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_fixture::{ints, records};

    #[test]
    fn scale_factors_match_the_recording() {
        for record in records("scale") {
            let id = record["id"].as_str().unwrap();
            let size: Vec<i32> = ints(&record["size"]).iter().map(|&v| v as i32).collect();
            let mv: Vec<i32> = ints(&record["mv"]).iter().map(|&v| v as i32).collect();
            let mut sf = ScaleFactors::default();
            sf.setup_for_frame(size[0], size[1], size[2], size[3]);
            let actual = [sf.x_scale_fp, sf.y_scale_fp, sf.x_step_q4, sf.y_step_q4];
            let expected = ["x_scale_fp", "y_scale_fp", "x_step_q4", "y_step_q4"]
                .map(|k| record[k].as_i64().unwrap() as i32);
            assert_eq!(actual, expected, "{id}");
            assert_eq!(
                sf.is_valid_scale(),
                record["valid"].as_bool().unwrap(),
                "{id}"
            );
            assert_eq!(sf.is_scaled(), record["scaled"].as_bool().unwrap(), "{id}");
            let values: Vec<i32> = ints(&record["values"]).iter().map(|&v| v as i32).collect();
            let xs: Vec<i64> = values.iter().map(|&v| sf.scale_value_x(v) as i64).collect();
            let ys: Vec<i64> = values.iter().map(|&v| sf.scale_value_y(v) as i64).collect();
            assert_eq!(xs, ints(&record["scaled_x"]), "{id}");
            assert_eq!(ys, ints(&record["scaled_y"]), "{id}");
            let scaled = sf.scale_mv(Mv::new(mv[0] as i16, mv[1] as i16), mv[2], mv[3]);
            assert_eq!(
                vec![scaled.row as i64, scaled.col as i64],
                ints(&record["scaled_mv"]),
                "{id}"
            );
        }
    }
}
