//! Rectangles of tiles that one sparse image bind can name.
use std::ops::Range;

/// The place of one tile: its layer, level, and row and column of tiles.
#[derive(Clone, Copy)]
pub(super) struct TilePosition {
    pub(super) layer: u32,
    pub(super) level: u32,
    pub(super) row: u32,
    pub(super) column: u32,
}
/// Tiles of one layer and level, in rows and columns of tiles.
#[derive(Clone)]
pub(super) struct Rectangle {
    pub(super) layer: u32,
    pub(super) level: u32,
    pub(super) rows: Range<u32>,
    pub(super) columns: Range<u32>,
}
impl Rectangle {
    pub(super) fn tile(position: TilePosition) -> Self {
        Self {
            layer: position.layer,
            level: position.level,
            rows: position.row..position.row + 1,
            columns: position.column..position.column + 1,
        }
    }
    pub(super) fn tile_count(&self) -> u32 {
        self.rows.len() as u32 * self.columns.len() as u32
    }
}

/// Rectangles that cover a set of tiles, with the lists that build them.
#[derive(Default)]
pub(super) struct Cover {
    pub(super) rectangles: Vec<Rectangle>,
    /// Rectangles that end at the row above and at the current row, as
    /// indices into `rectangles`, in column order.
    above: Vec<usize>,
    current: Vec<usize>,
}
impl Cover {
    /// Replaces `rectangles` with rectangles that cover `tiles` exactly,
    /// each tile once. `tiles` comes in order of layer, level, row and
    /// column, with no tile twice. Consecutive tiles of a row form one run;
    /// a run below one of the same columns extends that rectangle by a row.
    pub(super) fn cover(&mut self, tiles: impl IntoIterator<Item = TilePosition>) {
        let Self {
            rectangles,
            above,
            current,
        } = self;
        rectangles.clear();
        above.clear();
        current.clear();
        // The first rectangle of `above` that no run of the current row
        // passed.
        let mut next_above = 0;
        let mut row = None;
        let mut tiles = tiles.into_iter().peekable();
        while let Some(first) = tiles.next() {
            let mut end = first.column + 1;
            while tiles
                .next_if(|tile| {
                    (tile.layer, tile.level, tile.row, tile.column)
                        == (first.layer, first.level, first.row, end)
                })
                .is_some()
            {
                end += 1;
            }
            let this_row = (first.layer, first.level, first.row);
            if row != Some(this_row) {
                let below = row == Some((first.layer, first.level, first.row.wrapping_sub(1)));
                std::mem::swap(above, current);
                current.clear();
                if !below {
                    above.clear();
                }
                next_above = 0;
                row = Some(this_row);
            }
            let columns = first.column..end;
            while above
                .get(next_above)
                .is_some_and(|&index| rectangles[index].columns.start < columns.start)
            {
                next_above += 1;
            }
            match above.get(next_above) {
                Some(&index) if rectangles[index].columns == columns => {
                    rectangles[index].rows.end += 1;
                    current.push(index);
                    next_above += 1;
                }
                _ => {
                    current.push(rectangles.len());
                    rectangles.push(Rectangle {
                        layer: first.layer,
                        level: first.level,
                        rows: first.row..first.row + 1,
                        columns,
                    });
                }
            }
        }
    }
}
