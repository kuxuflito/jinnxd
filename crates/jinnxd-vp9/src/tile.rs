//! Tile bounds.

use crate::constants::MI_BLOCK_SIZE_LOG2;
use crate::types::Position;

/// Mode-info rows and columns covered by one tile; ends are exclusive.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct TileInfo {
    pub(crate) mi_row_start: i32,
    pub(crate) mi_row_end: i32,
    pub(crate) mi_col_start: i32,
    pub(crate) mi_col_end: i32,
}

/// `mi_count` rounded up to whole 64x64 superblocks.
pub(crate) fn mi_cols_aligned_to_sb(mi_count: i32) -> i32 {
    let mask = (1 << MI_BLOCK_SIZE_LOG2) - 1;
    (mi_count + mask) & !mask
}

/// First mode-info unit of tile `index` when `mis` units are split into
/// `1 << log2` tiles of whole superblocks. `log2` comes from the guest, so the
/// arithmetic wraps and shift counts are taken modulo 32 rather than panicking.
fn tile_offset(index: i32, mis: i32, log2: i32) -> i32 {
    let sb_cols = mi_cols_aligned_to_sb(mis) >> MI_BLOCK_SIZE_LOG2;
    let offset = index.wrapping_mul(sb_cols).wrapping_shr(log2 as u32) << MI_BLOCK_SIZE_LOG2;
    offset.min(mis)
}

impl TileInfo {
    pub(crate) fn set_row(&mut self, row: i32, mi_rows: i32, log2_tile_rows: i32) {
        self.mi_row_start = tile_offset(row, mi_rows, log2_tile_rows);
        self.mi_row_end = tile_offset(row.wrapping_add(1), mi_rows, log2_tile_rows);
    }

    pub(crate) fn set_col(&mut self, col: i32, mi_cols: i32, log2_tile_cols: i32) {
        self.mi_col_start = tile_offset(col, mi_cols, log2_tile_cols);
        self.mi_col_end = tile_offset(col.wrapping_add(1), mi_cols, log2_tile_cols);
    }

    /// Whether the unit at `position` relative to (`mi_row`, `mi_col`) lies in
    /// the frame rows and this tile's columns.
    pub(crate) fn is_inside(
        &self,
        mi_col: i32,
        mi_row: i32,
        mi_rows: i32,
        position: Position,
    ) -> bool {
        !(mi_row + position.row < 0
            || mi_col + position.col < self.mi_col_start
            || mi_row + position.row >= mi_rows
            || mi_col + position.col >= self.mi_col_end)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_fixture::{ints, records};

    #[test]
    fn tile_bounds_match_the_recording() {
        for record in records("tile") {
            let id = record["id"].as_str().unwrap();
            let get = |k: &str| record[k].as_i64().unwrap() as i32;
            let (mi_rows, mi_cols) = (get("mi_rows"), get("mi_cols"));
            let mut tile = TileInfo::default();
            let mut rows = Vec::new();
            for row in 0..1 << get("log2_rows") {
                tile.set_row(row, mi_rows, get("log2_rows"));
                rows.extend([tile.mi_row_start as i64, tile.mi_row_end as i64]);
            }
            let mut cols = Vec::new();
            for col in 0..1 << get("log2_cols") {
                tile.set_col(col, mi_cols, get("log2_cols"));
                cols.extend([tile.mi_col_start as i64, tile.mi_col_end as i64]);
            }
            let flat = |key: &str| {
                record[key]
                    .as_array()
                    .unwrap()
                    .iter()
                    .flat_map(ints)
                    .collect::<Vec<_>>()
            };
            assert_eq!(rows, flat("rows"), "{id}");
            assert_eq!(cols, flat("cols"), "{id}");
            assert_eq!(mi_cols_aligned_to_sb(mi_cols), get("aligned_cols"), "{id}");
        }
    }
}
