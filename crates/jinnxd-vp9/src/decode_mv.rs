//! Mode information: segment, skip, transform size, prediction modes,
//! reference frames and motion vectors of each block.

use crate::common::{MacroBlockD, Vp9Common};
use crate::constants::{
    ALTREF_FRAME, CLASS0_SIZE, GOLDEN_FRAME, INTRA_FRAME, LAST_FRAME, MAX_MV_REF_CANDIDATES,
    NONE_FRAME, SWITCHABLE, SWITCHABLE_FILTERS,
};
use crate::decode_frame::{FrameState, Tile};
use crate::decoder::{Res, Stop, at, internal};
use crate::dsp::reader::Reader;
use crate::luts::{
    COUNTER_TO_CONTEXT, INTER_MODE_TREE, INTRA_MODE_TREE, MAX_TX_SIZE_LOOKUP, MODE2_COUNTER,
    MV_CLASS_TREE, MV_FP_TREE, MV_JOINT_TREE, MV_REF_BLOCKS, SEGMENT_TREE, SIZE_GROUP_LOOKUP,
    SWITCHABLE_INTERP_TREE, TX_MODE_TO_BIGGEST_TX_SIZE,
};
use crate::mode_info::ModeInfo;
use crate::mv::{Mv, MvRef, inc};
use crate::pred_common;
use crate::types::{BlockSize, CodecErr, MvJointType, Position, PredictionMode, SegLvlFeature};
use crate::video::Vp9BackwardUpdates;

/// `TxMode::Select` as the guest's raw transform mode.
const TX_MODE_SELECT: i32 = 4;
// The guest's raw reference modes.
const SINGLE_REFERENCE: i32 = 0;
const COMPOUND_REFERENCE: i32 = 1;
const REFERENCE_MODE_SELECT: i32 = 2;

fn read_intra_mode(r: &mut Reader, probs: &[u8]) -> PredictionMode {
    PredictionMode::from_index(r.read_tree(&INTRA_MODE_TREE, probs) as usize).unwrap_or_default()
}

fn neighbors<'m>(
    xd: &MacroBlockD,
    mip: &'m crate::worker::Buffer<'_, ModeInfo>,
) -> (Option<&'m ModeInfo>, Option<&'m ModeInfo>) {
    (xd.above_mi.map(|i| &mip[i]), xd.left_mi.map(|i| &mip[i]))
}

/// Reads the mode information of the block at `xd.mi` and records its
/// vectors for the next frame.
pub(crate) fn read_mode_info(
    fs: &mut FrameState,
    tile: &mut Tile,
    counts: &mut Vp9BackwardUpdates,
    mi_row: i32,
    mi_col: i32,
    x_mis: i32,
    y_mis: i32,
) -> Res<()> {
    let index = tile.xd.mi;
    let mut mi = fs.cm.mip[index];
    let mut block = Block {
        fs,
        xd: &mut tile.xd,
        r: &mut tile.reader,
        counts,
        mi_row,
        mi_col,
    };
    if block.fs.cm.frame_is_intra_only() {
        let result = block.read_intra_frame_mode_info(&mut mi, x_mis, y_mis);
        fs.cm.mip[index] = mi;
        return result;
    }

    let result = block.read_inter_frame_mode_info(&mut mi, x_mis, y_mis);
    fs.cm.mip[index] = mi;
    result?;
    let cm = &mut fs.cm;
    let vectors = MvRef {
        mv: mi.mv,
        ref_frame: mi.ref_frame,
    };
    for h in 0..y_mis {
        let unit = ((mi_row + h) * cm.mi_cols + mi_col) as usize;
        cm.cur_frame_mvs[unit..][..x_mis as usize].fill(vectors);
    }
    Ok(())
}

/// The block being read and the state it reads from.
struct Block<'a, 'b, 'r> {
    fs: &'a mut FrameState<'b>,
    xd: &'a mut MacroBlockD,
    r: &'a mut Reader<'r>,
    counts: &'a mut Vp9BackwardUpdates,
    mi_row: i32,
    mi_col: i32,
}

/// Whether both components are small enough for high precision. A -32768
/// component has no 16-bit magnitude and is a fault; this follows the
/// recorded decodes, and what the hardware does with such a colocated vector
/// is unknown.
fn use_hp(mv: Mv) -> Res<bool> {
    const THRESH: i32 = 64;
    let abs = |v: i16| {
        if v == i16::MIN {
            Err(Stop::Fault("absolute value of a -32768 vector component"))
        } else {
            Ok((v as i32).abs())
        }
    };
    Ok(abs(mv.row)? < THRESH && abs(mv.col)? < THRESH)
}

fn lower_precision(mv: &mut Mv, allow_hp: bool) -> Res<()> {
    if !(allow_hp && use_hp(*mv)?) {
        if mv.row & 1 != 0 {
            mv.row += if mv.row > 0 { -1 } else { 1 };
        }
        if mv.col & 1 != 0 {
            mv.col += if mv.col > 0 { -1 } else { 1 };
        }
    }
    Ok(())
}

/// The vector of a neighbor's reference `which`, negated when that reference
/// and `this_ref_frame` lie in different directions.
fn scale_mv(
    candidate: &ModeInfo,
    which: usize,
    this_ref_frame: i8,
    sign_bias: &[i8; 4],
) -> Res<Mv> {
    let mut mv = candidate.mv[which];
    if at(sign_bias, candidate.ref_frame[which])? != at(sign_bias, this_ref_frame)? {
        mv.row = mv.row.wrapping_neg();
        mv.col = mv.col.wrapping_neg();
    }
    Ok(mv)
}

/// Appends `mv` to the candidate list; true when the search is complete.
fn add_ref_list_eb(mv: Mv, count: &mut usize, list: &mut [Mv; 2], early_break: bool) -> bool {
    if *count != 0 {
        if mv != list[0] {
            list[*count] = mv;
            *count += 1;
            return true;
        }
    } else {
        list[0] = mv;
        *count = 1;
        if early_break {
            return true;
        }
    }
    false
}

impl Block<'_, '_, '_> {
    fn cm(&self) -> &Vp9Common<'_> {
        &self.fs.cm
    }

    fn edges(&self) -> (Option<&ModeInfo>, Option<&ModeInfo>) {
        neighbors(self.xd, &self.fs.cm.mip)
    }

    fn mi_offset(&self) -> usize {
        (self.mi_row * self.cm().mi_cols + self.mi_col) as usize
    }

    /// The mode info `position` units away from the block; a unit no block has
    /// covered is a fault.
    fn candidate(&self, position: Position) -> Res<ModeInfo> {
        let offset = position.col as isize + position.row as isize * self.xd.mi_stride as isize;
        let unit = (self.xd.mi as isize + offset) as usize;
        match self.fs.cm.mi_grid_base.get(unit).copied().flatten() {
            Some(index) => Ok(self.fs.cm.mip[index]),
            None => Err(Stop::Fault("candidate block without mode info")),
        }
    }

    fn is_inside(&self, position: Position) -> bool {
        self.xd
            .tile
            .is_inside(self.mi_col, self.mi_row, self.cm().mi_rows, position)
    }

    fn read_intra_mode_y(&mut self, size_group: usize) -> PredictionMode {
        let mode = read_intra_mode(self.r, &self.fs.fc.y_mode_prob[size_group]);
        inc(&mut self.counts.y_mode[size_group][mode as usize]);
        mode
    }

    fn read_intra_mode_uv(&mut self, y_mode: PredictionMode) -> PredictionMode {
        let mode = read_intra_mode(self.r, &self.fs.fc.uv_mode_prob[y_mode as usize]);
        inc(&mut self.counts.uv_mode[y_mode as usize][mode as usize]);
        mode
    }

    fn read_inter_mode(&mut self, ctx: u8) -> Res<PredictionMode> {
        let probs = at(&self.fs.fc.inter_mode_prob, ctx)?;
        let mode = self.r.read_tree(&INTER_MODE_TREE, &probs) as usize;
        inc(&mut self.counts.inter_mode[ctx as usize][mode]);
        Ok(
            PredictionMode::from_index(PredictionMode::NearestMv as usize + mode)
                .unwrap_or_default(),
        )
    }

    fn read_selected_tx_size(&mut self, mi: &ModeInfo, max_tx_size: u8) -> Res<u8> {
        let ctx = self.xd.tx_size_context(&self.fs.cm.mip, mi);
        let fc = self.fs.fc;
        let probs: &[u8] = match max_tx_size {
            1 => &fc.tx8x8_prob[ctx],
            2 => &fc.tx16x16_prob[ctx],
            3 => &fc.tx32x32_prob[ctx],
            _ => return Err(Stop::Fault("transform size selection for a 4x4 block")),
        };
        let mut tx_size = self.r.read(probs[0]) as u8;
        if tx_size != 0 && max_tx_size >= 2 {
            tx_size += self.r.read(probs[1]) as u8;
            if tx_size != 1 && max_tx_size >= 3 {
                tx_size += self.r.read(probs[2]) as u8;
            }
        }
        let counts: &mut [u32] = match max_tx_size {
            1 => &mut self.counts.tx8x8[ctx],
            2 => &mut self.counts.tx16x16[ctx],
            _ => &mut self.counts.tx32x32[ctx],
        };
        inc(&mut counts[tx_size as usize]);
        Ok(tx_size)
    }

    fn read_tx_size(&mut self, mi: &ModeInfo, allow_select: bool) -> Res<u8> {
        let bsize = mi.sb_type;
        let max_tx_size = MAX_TX_SIZE_LOOKUP[bsize as usize];
        if allow_select && self.fs.tx_mode == TX_MODE_SELECT && bsize >= BlockSize::Block8x8 {
            return self.read_selected_tx_size(mi, max_tx_size);
        }
        Ok(max_tx_size.min(at(&TX_MODE_TO_BIGGEST_TX_SIZE, self.fs.tx_mode)?))
    }

    fn set_segment_id(&mut self, x_mis: i32, y_mis: i32, segment_id: i32) {
        let offset = self.mi_offset();
        let cols = self.cm().mi_cols as usize;
        let map = self.fs.cm.current_frame_seg_map_mut();
        for y in 0..y_mis as usize {
            map[offset + y * cols..][..x_mis as usize].fill(segment_id as u8);
        }
    }

    fn copy_segment_id(&mut self, x_mis: i32, y_mis: i32) {
        let offset = self.mi_offset();
        let cm = &mut self.fs.cm;
        let cols = cm.mi_cols as usize;
        if cm.seg_map_idx == cm.prev_seg_map_idx {
            return;
        }
        let [first, second] = &mut cm.seg_map_array;
        let (current, last) = if cm.seg_map_idx == 0 {
            (first, &*second)
        } else {
            (second, &*first)
        };
        for y in 0..y_mis as usize {
            let unit = offset + y * cols;
            current[unit..][..x_mis as usize].copy_from_slice(&last[unit..][..x_mis as usize]);
        }
    }

    fn read_segment_id(&mut self) -> i32 {
        self.r.read_tree(&SEGMENT_TREE, &self.fs.fc.seg_tree_prob)
    }

    fn read_intra_segment_id(&mut self, x_mis: i32, y_mis: i32) -> i32 {
        let seg = self.cm().seg;
        if !seg.enabled {
            return 0;
        }
        if !seg.update_map {
            self.copy_segment_id(x_mis, y_mis);
            return 0;
        }
        let segment_id = self.read_segment_id();
        self.set_segment_id(x_mis, y_mis, segment_id);
        segment_id
    }

    fn read_inter_segment_id(&mut self, mi: &mut ModeInfo, x_mis: i32, y_mis: i32) -> i32 {
        let seg = self.cm().seg;
        if !seg.enabled {
            return 0;
        }
        let offset = self.mi_offset();
        let cols = self.cm().mi_cols as usize;
        let last = self.cm().last_frame_seg_map();
        let mut predicted = i32::MAX;
        for y in 0..y_mis as usize {
            for x in 0..x_mis as usize {
                predicted = predicted.min(last[offset + y * cols + x] as i32);
            }
        }

        if !seg.update_map {
            self.copy_segment_id(x_mis, y_mis);
            return predicted;
        }
        let segment_id = if seg.temporal_update {
            let ctx = self.xd.pred_context_seg_id(&self.fs.cm.mip);
            mi.seg_id_predicted = self.r.read(self.fs.fc.seg_pred_prob[ctx]) as i8;
            if mi.seg_id_predicted != 0 {
                predicted
            } else {
                self.read_segment_id()
            }
        } else {
            self.read_segment_id()
        };
        self.set_segment_id(x_mis, y_mis, segment_id);
        segment_id
    }

    fn read_skip(&mut self, segment_id: i8) -> i8 {
        if self
            .cm()
            .seg
            .is_feature_active(segment_id as usize, SegLvlFeature::Skip)
        {
            return 1;
        }
        let ctx = self.xd.skip_context(&self.fs.cm.mip);
        let skip = self.r.read(self.fs.fc.skip_prob[ctx]);
        inc(&mut self.counts.skip[ctx][skip as usize]);
        skip as i8
    }

    fn read_intra_frame_mode_info(&mut self, mi: &mut ModeInfo, x_mis: i32, y_mis: i32) -> Res<()> {
        mi.segment_id = self.read_intra_segment_id(x_mis, y_mis) as i8;
        mi.skip = self.read_skip(mi.segment_id);
        mi.tx_size = self.read_tx_size(mi, true)?;
        mi.ref_frame = [INTRA_FRAME, NONE_FRAME];

        let fc = self.fs.fc;
        let (above, left) = {
            let (a, l) = self.edges();
            (a.copied(), l.copied())
        };
        // Probabilities of a 4x4 block's mode from the modes above and left.
        let probs = |mi: &ModeInfo, block: usize| -> &[u8; 9] {
            let above_mode = if block < 2 {
                match above {
                    Some(a) if !a.is_inter_block() => a.y_mode(block + 2),
                    _ => PredictionMode::DcPred,
                }
            } else {
                mi.bmi[block - 2].mode
            };
            let left_mode = if block.is_multiple_of(2) {
                match left {
                    Some(l) if !l.is_inter_block() => l.y_mode(block + 1),
                    _ => PredictionMode::DcPred,
                }
            } else {
                mi.bmi[block - 1].mode
            };
            &fc.kf_y_mode_prob[above_mode as usize][left_mode as usize]
        };
        match mi.sb_type {
            BlockSize::Block4x4 => {
                for i in 0..4 {
                    mi.bmi[i].mode = read_intra_mode(self.r, probs(mi, i));
                }
                mi.mode = mi.bmi[3].mode;
            }
            BlockSize::Block4x8 => {
                let mode = read_intra_mode(self.r, probs(mi, 0));
                mi.bmi[0].mode = mode;
                mi.bmi[2].mode = mode;
                let mode = read_intra_mode(self.r, probs(mi, 1));
                mi.bmi[1].mode = mode;
                mi.bmi[3].mode = mode;
                mi.mode = mode;
            }
            BlockSize::Block8x4 => {
                let mode = read_intra_mode(self.r, probs(mi, 0));
                mi.bmi[0].mode = mode;
                mi.bmi[1].mode = mode;
                let mode = read_intra_mode(self.r, probs(mi, 2));
                mi.bmi[2].mode = mode;
                mi.bmi[3].mode = mode;
                mi.mode = mode;
            }
            _ => mi.mode = read_intra_mode(self.r, probs(mi, 0)),
        }
        mi.uv_mode = read_intra_mode(self.r, &fc.kf_uv_mode_prob[mi.mode as usize]);
        Ok(())
    }

    fn read_inter_frame_mode_info(&mut self, mi: &mut ModeInfo, x_mis: i32, y_mis: i32) -> Res<()> {
        mi.segment_id = self.read_inter_segment_id(mi, x_mis, y_mis) as i8;
        mi.skip = self.read_skip(mi.segment_id);
        let inter_block = self.read_is_inter_block(mi.segment_id);
        mi.tx_size = self.read_tx_size(mi, mi.skip == 0 || !inter_block)?;
        if inter_block {
            self.read_inter_block_mode_info(mi)
        } else {
            self.read_intra_block_mode_info(mi);
            Ok(())
        }
    }

    fn read_is_inter_block(&mut self, segment_id: i8) -> bool {
        let seg = &self.cm().seg;
        if seg.is_feature_active(segment_id as usize, SegLvlFeature::RefFrame) {
            return seg.feature_data(segment_id as usize, SegLvlFeature::RefFrame)
                != INTRA_FRAME as i16;
        }
        let ctx = self.xd.intra_inter_context(&self.fs.cm.mip);
        let is_inter = self.r.read(self.fs.fc.intra_inter_prob[ctx]);
        inc(&mut self.counts.intra_inter[ctx][is_inter as usize]);
        is_inter != 0
    }

    fn read_intra_block_mode_info(&mut self, mi: &mut ModeInfo) {
        match mi.sb_type {
            BlockSize::Block4x4 => {
                for i in 0..4 {
                    mi.bmi[i].mode = self.read_intra_mode_y(0);
                }
                mi.mode = mi.bmi[3].mode;
            }
            BlockSize::Block4x8 => {
                let mode = self.read_intra_mode_y(0);
                mi.bmi[0].mode = mode;
                mi.bmi[2].mode = mode;
                let mode = self.read_intra_mode_y(0);
                mi.bmi[1].mode = mode;
                mi.bmi[3].mode = mode;
                mi.mode = mode;
            }
            BlockSize::Block8x4 => {
                let mode = self.read_intra_mode_y(0);
                mi.bmi[0].mode = mode;
                mi.bmi[1].mode = mode;
                let mode = self.read_intra_mode_y(0);
                mi.bmi[2].mode = mode;
                mi.bmi[3].mode = mode;
                mi.mode = mode;
            }
            bsize => mi.mode = self.read_intra_mode_y(SIZE_GROUP_LOOKUP[bsize as usize] as usize),
        }
        mi.uv_mode = self.read_intra_mode_uv(mi.mode);
        // Lets the interpolation filter context treat intra neighbors alike.
        mi.interp_filter = SWITCHABLE_FILTERS;
        mi.ref_frame = [INTRA_FRAME, NONE_FRAME];
    }

    fn read_ref_frames(&mut self, segment_id: i8, ref_frame: &mut [i8; 2]) -> Res<()> {
        let seg = self.cm().seg;
        if seg.is_feature_active(segment_id as usize, SegLvlFeature::RefFrame) {
            ref_frame[0] = seg.feature_data(segment_id as usize, SegLvlFeature::RefFrame) as i8;
            ref_frame[1] = NONE_FRAME;
            return Ok(());
        }

        let mode = if self.fs.reference_mode == REFERENCE_MODE_SELECT {
            let ctx = pred_common::reference_mode_context(self.cm(), self.edges());
            let mode = self.r.read(self.fs.fc.comp_inter_prob[ctx]);
            inc(&mut self.counts.comp_inter[ctx][mode as usize]);
            mode
        } else {
            self.fs.reference_mode
        };

        if mode == COMPOUND_REFERENCE {
            let cm = self.cm();
            let idx = at(&cm.ref_frame_sign_bias, cm.comp_fixed_ref)?;
            let ctx = pred_common::comp_ref_context(cm, self.edges())?;
            let bit = self.r.read(self.fs.fc.comp_ref_prob[ctx]);
            inc(&mut self.counts.comp_ref[ctx][bit as usize]);
            let cm = self.cm();
            let fixed = cm.comp_fixed_ref;
            let var = cm.comp_var_ref[bit as usize];
            match idx {
                0 => *ref_frame = [fixed, var],
                1 => *ref_frame = [var, fixed],
                _ => return Err(Stop::Fault("compound reference sign bias outside 0 and 1")),
            }
        } else if mode == SINGLE_REFERENCE {
            let ctx0 = pred_common::single_ref_p1_context(self.edges());
            let bit0 = self.r.read(self.fs.fc.single_ref_prob[ctx0][0]);
            inc(&mut self.counts.single_ref[ctx0][0][bit0 as usize]);
            ref_frame[0] = if bit0 != 0 {
                let ctx1 = pred_common::single_ref_p2_context(self.edges());
                let bit1 = self.r.read(self.fs.fc.single_ref_prob[ctx1][1]);
                inc(&mut self.counts.single_ref[ctx1][1][bit1 as usize]);
                if bit1 != 0 {
                    ALTREF_FRAME
                } else {
                    GOLDEN_FRAME
                }
            } else {
                LAST_FRAME
            };
            ref_frame[1] = NONE_FRAME;
        }
        // A guest reference mode other than single or compound leaves the
        // references unset.
        Ok(())
    }

    fn read_switchable_interp_filter(&mut self) -> u8 {
        let ctx = self.xd.pred_context_switchable_interp(&self.fs.cm.mip);
        let filter = self.r.read_tree(
            &SWITCHABLE_INTERP_TREE,
            &self.fs.fc.switchable_interp_prob[ctx],
        );
        inc(&mut self.counts.switchable_interp[ctx][filter as usize]);
        filter as u8
    }

    fn read_component(&mut self, comp: usize, use_hp: bool) -> i32 {
        let fc = self.fs.fc;
        let r = &mut *self.r;
        let sign = r.read(fc.sign[comp]) != 0;
        let class = r.read_tree(&MV_CLASS_TREE, &fc.classes[comp]);
        let class0 = class == 0;
        let (d, mut mag) = if class0 {
            (r.read(fc.class0[comp][0]), 0)
        } else {
            let mut d = 0;
            for i in 0..class {
                d |= r.read(fc.bits[comp][i as usize]) << i;
            }
            (d, CLASS0_SIZE << (class + 2))
        };
        let fr = if class0 {
            r.read_tree(&MV_FP_TREE, &fc.class0_fp[comp][d as usize])
        } else {
            r.read_tree(&MV_FP_TREE, &fc.fp[comp])
        };
        let hp = if use_hp {
            r.read(if class0 {
                fc.class0_hp[comp]
            } else {
                fc.hp[comp]
            })
        } else {
            1
        };
        mag += ((d << 3) | (fr << 1) | hp) + 1;
        if sign { -mag } else { mag }
    }

    /// Reads a new vector as a difference from `reference`.
    fn read_mv(&mut self, reference: Mv, allow_hp: bool) -> Res<Mv> {
        let joint = match self.r.read_tree(&MV_JOINT_TREE, &self.fs.fc.joints) {
            0 => MvJointType::Zero,
            1 => MvJointType::Hnzvz,
            2 => MvJointType::Hzvnz,
            _ => MvJointType::Hnzvnz,
        };
        let use_hp = allow_hp && use_hp(reference)?;
        let mut diff = Mv::default();
        if joint.is_vertical() {
            diff.row = self.read_component(0, use_hp) as i16;
        }
        if joint.is_horizontal() {
            diff.col = self.read_component(1, use_hp) as i16;
        }
        diff.inc(self.counts);
        Ok(Mv::new(
            reference.row.wrapping_add(diff.row),
            reference.col.wrapping_add(diff.col),
        ))
    }

    /// The block's vectors for `mode`; false when a new vector is out of range
    /// or the mode is not an inter mode.
    fn assign(
        &mut self,
        mode: PredictionMode,
        mv: &mut [Mv; 2],
        ref_mv: &[Mv; 2],
        near_nearest: &[Mv; 2],
        is_compound: bool,
        allow_hp: bool,
    ) -> Res<bool> {
        match mode {
            PredictionMode::NewMv => {
                let mut valid = true;
                for i in 0..1 + is_compound as usize {
                    mv[i] = self.read_mv(ref_mv[i], allow_hp)?;
                    valid = valid && mv[i].is_valid();
                }
                Ok(valid)
            }
            PredictionMode::NearMv | PredictionMode::NearestMv => {
                *mv = *near_nearest;
                Ok(true)
            }
            PredictionMode::ZeroMv => {
                *mv = [Mv::default(); 2];
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    /// Searches the neighbors and the previous frame for vectors of
    /// `ref_frame`. Returns the number of candidates.
    fn find_refs(
        &self,
        mode: PredictionMode,
        ref_frame: i8,
        search: &[Position; 8],
        list: &mut [Mv; 2],
        block: i32,
        is_sub8x8: bool,
    ) -> Res<usize> {
        let cm = self.cm();
        let sign_bias = &cm.ref_frame_sign_bias;
        let prev = if cm.use_prev_frame_mvs {
            Some(cm.prev_frame_mvs[self.mi_offset()])
        } else {
            None
        };
        // Nearest and new vectors need only the first candidate.
        let early_break = mode != PredictionMode::NearMv;
        *list = [Mv::default(); MAX_MV_REF_CANDIDATES];
        let mut count = 0;
        let mut different_ref_found = false;

        let found = 'search: {
            let mut first = 0;
            if is_sub8x8 {
                for &position in &search[..2] {
                    if self.is_inside(position) {
                        let candidate = self.candidate(position)?;
                        different_ref_found = true;
                        let which = if candidate.ref_frame[0] == ref_frame {
                            Some(0)
                        } else if candidate.ref_frame[1] == ref_frame {
                            Some(1)
                        } else {
                            None
                        };
                        if let Some(which) = which {
                            let mv = candidate.sub_block_mv(which, position.col, block);
                            if add_ref_list_eb(mv, &mut count, list, early_break) {
                                break 'search true;
                            }
                        }
                    }
                }
                first = 2;
            }

            for &position in &search[first..] {
                if self.is_inside(position) {
                    let candidate = self.candidate(position)?;
                    different_ref_found = true;
                    let mv = if candidate.ref_frame[0] == ref_frame {
                        Some(candidate.mv[0])
                    } else if candidate.ref_frame[1] == ref_frame {
                        Some(candidate.mv[1])
                    } else {
                        None
                    };
                    if let Some(mv) = mv
                        && add_ref_list_eb(mv, &mut count, list, early_break)
                    {
                        break 'search true;
                    }
                }
            }

            if let Some(prev) = prev {
                let mv = if prev.ref_frame[0] == ref_frame {
                    Some(prev.mv[0])
                } else if prev.ref_frame[1] == ref_frame {
                    Some(prev.mv[1])
                } else {
                    None
                };
                if let Some(mv) = mv
                    && add_ref_list_eb(mv, &mut count, list, early_break)
                {
                    break 'search true;
                }
            }

            // Vectors of other references, with the sign of their direction.
            if different_ref_found {
                for &position in search {
                    if self.is_inside(position) {
                        let candidate = self.candidate(position)?;
                        if candidate.is_inter_block() {
                            if candidate.ref_frame[0] != ref_frame {
                                let mv = scale_mv(&candidate, 0, ref_frame, sign_bias)?;
                                if add_ref_list_eb(mv, &mut count, list, early_break) {
                                    break 'search true;
                                }
                            }
                            if candidate.has_second_ref()
                                && candidate.ref_frame[1] != ref_frame
                                && candidate.mv[1] != candidate.mv[0]
                            {
                                let mv = scale_mv(&candidate, 1, ref_frame, sign_bias)?;
                                if add_ref_list_eb(mv, &mut count, list, early_break) {
                                    break 'search true;
                                }
                            }
                        }
                    }
                }
            }

            if let Some(prev) = prev {
                let flip = |frame: i8, mut mv: Mv| -> Res<Mv> {
                    if at(sign_bias, frame)? != at(sign_bias, ref_frame)? {
                        mv.row = mv.row.wrapping_neg();
                        mv.col = mv.col.wrapping_neg();
                    }
                    Ok(mv)
                };
                if prev.ref_frame[0] != ref_frame && prev.ref_frame[0] > INTRA_FRAME {
                    let mv = flip(prev.ref_frame[0], prev.mv[0])?;
                    if add_ref_list_eb(mv, &mut count, list, early_break) {
                        break 'search true;
                    }
                }
                if prev.ref_frame[1] > INTRA_FRAME
                    && prev.ref_frame[1] != ref_frame
                    && prev.mv[1] != prev.mv[0]
                {
                    let mv = flip(prev.ref_frame[1], prev.mv[1])?;
                    if add_ref_list_eb(mv, &mut count, list, early_break) {
                        break 'search true;
                    }
                }
            }
            false
        };

        if !found {
            count = if mode == PredictionMode::NearMv {
                MAX_MV_REF_CANDIDATES
            } else {
                1
            };
        }
        for mv in &mut list[..count] {
            self.xd.clamp_mv_ref(mv);
        }
        Ok(count)
    }

    /// The reference vector of sub-8x8 block `block`.
    fn append_sub8x8_for_idx(
        &self,
        mi: &ModeInfo,
        search: &[Position; 8],
        b_mode: PredictionMode,
        block: usize,
        refr: usize,
    ) -> Res<Mv> {
        let mut list = [Mv::default(); 2];
        let count = self.find_refs(
            b_mode,
            mi.ref_frame[refr],
            search,
            &mut list,
            block as i32,
            true,
        )?;
        let bmi = &mi.bmi;
        let best = match block {
            0 => list[count - 1],
            1 | 2 => {
                if b_mode == PredictionMode::NearestMv {
                    bmi[0].mv[refr]
                } else {
                    list[..count]
                        .iter()
                        .copied()
                        .find(|&mv| mv != bmi[0].mv[refr])
                        .unwrap_or_default()
                }
            }
            _ => {
                if b_mode == PredictionMode::NearestMv {
                    bmi[2].mv[refr]
                } else {
                    [bmi[1].mv[refr], bmi[0].mv[refr], list[0], list[1]]
                        .into_iter()
                        .find(|&mv| mv != bmi[2].mv[refr])
                        .unwrap_or_default()
                }
            }
        };
        Ok(best)
    }

    fn mode_context(&self, search: &[Position; 8]) -> Res<u8> {
        let mut counter = 0;
        for &position in &search[..2] {
            if self.is_inside(position) {
                counter += MODE2_COUNTER[self.candidate(position)?.mode as usize];
            }
        }
        Ok(COUNTER_TO_CONTEXT[counter as usize] as u8)
    }

    fn read_inter_block_mode_info(&mut self, mi: &mut ModeInfo) -> Res<()> {
        let bsize = mi.sb_type;
        let allow_hp = self.cm().allow_high_precision_mv;
        let mut best_ref_mvs = [Mv::default(); 2];
        let search = &MV_REF_BLOCKS[bsize as usize];

        self.read_ref_frames(mi.segment_id, &mut mi.ref_frame)?;
        let is_compound = mi.has_second_ref();
        let inter_mode_ctx = self.mode_context(search)?;

        if self
            .cm()
            .seg
            .is_feature_active(mi.segment_id as usize, SegLvlFeature::Skip)
        {
            mi.mode = PredictionMode::ZeroMv;
            if bsize < BlockSize::Block8x8 {
                return internal(
                    CodecErr::UnsupBitstream,
                    "Invalid usage of segement feature on small blocks",
                );
            }
        } else {
            mi.mode = if bsize >= BlockSize::Block8x8 {
                self.read_inter_mode(inter_mode_ctx)?
            } else {
                // Sub-8x8 blocks search the nearest vector as their reference;
                // the last sub-block's mode replaces this below.
                PredictionMode::NearestMv
            };
            if mi.mode != PredictionMode::ZeroMv {
                let mut list = [Mv::default(); 2];
                let refs = 1 + is_compound as usize;
                for (best, frame) in best_ref_mvs.iter_mut().zip(mi.ref_frame).take(refs) {
                    let count = self.find_refs(mi.mode, frame, search, &mut list, -1, false)?;
                    for mv in &mut list[..count] {
                        lower_precision(mv, allow_hp)?;
                        *best = *mv;
                    }
                }
            }
        }

        mi.interp_filter = if self.cm().interp_filter == SWITCHABLE {
            self.read_switchable_interp_filter()
        } else {
            self.cm().interp_filter
        };

        if bsize < BlockSize::Block8x8 {
            let num_4x4_w = 1 << self.xd.bmode_blocks_wl;
            let num_4x4_h = 1 << self.xd.bmode_blocks_hl;
            let mut b_mode = PredictionMode::DcPred;
            // The second entry stays this marker unless the block is compound.
            let mut best_sub8x8 = [Mv::default(), Mv::new(i16::MIN, i16::MIN)];
            for idy in (0..2).step_by(num_4x4_h) {
                for idx in (0..2).step_by(num_4x4_w) {
                    let j = idy * 2 + idx;
                    b_mode = self.read_inter_mode(inter_mode_ctx)?;
                    if matches!(b_mode, PredictionMode::NearestMv | PredictionMode::NearMv) {
                        let refs = 1 + is_compound as usize;
                        for (refr, best) in best_sub8x8.iter_mut().enumerate().take(refs) {
                            *best = self.append_sub8x8_for_idx(mi, search, b_mode, j, refr)?;
                        }
                    }
                    let mut mv = mi.bmi[j].mv;
                    let valid = self.assign(
                        b_mode,
                        &mut mv,
                        &best_ref_mvs,
                        &best_sub8x8,
                        is_compound,
                        allow_hp,
                    )?;
                    mi.bmi[j].mv = mv;
                    if !valid {
                        self.xd.corrupted = true;
                        break;
                    }
                    if num_4x4_h == 2 {
                        mi.bmi[j + 2] = mi.bmi[j];
                    }
                    if num_4x4_w == 2 {
                        mi.bmi[j + 1] = mi.bmi[j];
                    }
                }
            }
            mi.mode = b_mode;
            mi.mv = mi.bmi[3].mv;
        } else {
            let mut mv = mi.mv;
            let valid = self.assign(
                mi.mode,
                &mut mv,
                &best_ref_mvs,
                &best_ref_mvs,
                is_compound,
                allow_hp,
            )?;
            mi.mv = mv;
            self.xd.corrupted |= !valid;
        }
        Ok(())
    }
}
