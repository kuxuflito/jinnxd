//! The output frame's samples as the decoder writes them: the whole
//! allocation for a serial decode, or one tile worker's columns.

use crate::dsp::block::BlockMut;
use std::marker::PhantomData;

/// Where one plane's rows lie in the frame allocation and how many rows tile
/// workers own.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PlaneLayout {
    pub(crate) origin: usize,
    pub(crate) stride: usize,
    pub(crate) rows: usize,
    /// Horizontal subsampling shift of the plane (0 for luma, 1 for chroma).
    pub(crate) shift: u32,
}

/// The decoder's access to the output samples.
pub(crate) enum FramePixels<'a> {
    Whole(&'a mut [u8]),
    Tile(TilePixels<'a>),
}

/// One tile worker's samples: for each plane, rows `0..rows` of the columns of
/// the worker's tiles. Workers of one frame own disjoint samples.
///
/// Invariant: every byte this view reaches is inside the allocation it was
/// split from, which stays exclusively borrowed for `'a`, and no other view of
/// that split reaches it.
pub(crate) struct TilePixels<'a> {
    base: *mut u8,
    planes: [PlaneLayout; 3],
    /// The worker's tile columns in 8-pixel units.
    columns: &'a [(usize, usize)],
    /// The frame's width in 8-pixel units.
    mi_cols: usize,
    _borrow: PhantomData<&'a mut [u8]>,
}

// SAFETY: a view only reaches samples no other view reaches (see the type's
// invariant), so moving it to a worker thread is moving an exclusive borrow.
unsafe impl Send for TilePixels<'_> {}

impl<'a> FramePixels<'a> {
    /// Splits `data` into one view per entry of `workers`, each a list of
    /// disjoint tile column ranges in 8-pixel units of a frame `mi_cols`
    /// units wide. Panics if the planes' owned rows overlap, wrap into the
    /// next row or leave `data`, or if two ranges overlap.
    pub(crate) fn split_tiles(
        data: &'a mut [u8],
        planes: [PlaneLayout; 3],
        mi_cols: usize,
        workers: &'a [Vec<(usize, usize)>],
    ) -> impl Iterator<Item = FramePixels<'a>> {
        let all = || workers.iter().flatten();
        for (i, a) in all().enumerate() {
            assert!(a.0 < a.1, "empty tile column range");
            assert!(
                all().skip(i + 1).all(|b| a.1 <= b.0 || b.1 <= a.0),
                "overlapping tile columns"
            );
        }
        let width = all()
            .map(|range| owned_end(range.1, mi_cols))
            .max()
            .unwrap_or(0)
            * 8;
        let extent = |plane: &PlaneLayout| {
            let width = width >> plane.shift;
            assert!(width <= plane.stride, "tile columns wrap into the next row");
            let end = plane
                .rows
                .checked_sub(1)
                .map(|rows| plane.origin + rows * plane.stride + width);
            plane.origin..end.unwrap_or(plane.origin)
        };
        for (i, plane) in planes.iter().enumerate() {
            let a = extent(plane);
            assert!(a.end <= data.len(), "plane outside the frame allocation");
            for other in &planes[i + 1..] {
                let b = extent(other);
                assert!(a.end <= b.start || b.end <= a.start, "overlapping planes");
            }
        }
        let base = data.as_mut_ptr();
        workers.iter().map(move |columns| {
            FramePixels::Tile(TilePixels {
                base,
                planes,
                columns,
                mi_cols,
                _borrow: PhantomData,
            })
        })
    }

    pub(crate) fn len(&self) -> usize {
        match self {
            FramePixels::Whole(data) => data.len(),
            FramePixels::Tile(_) => panic!("a tile view has no whole-frame length"),
        }
    }

    pub(crate) fn as_slice(&self) -> &[u8] {
        match self {
            FramePixels::Whole(data) => data,
            FramePixels::Tile(_) => panic!("a tile view has no whole-frame slice"),
        }
    }

    pub(crate) fn as_mut_slice(&mut self) -> &mut [u8] {
        match self {
            FramePixels::Whole(data) => data,
            FramePixels::Tile(_) => panic!("a tile view has no whole-frame slice"),
        }
    }

    /// The `width` × `height` rectangle at `origin` with rows `stride` apart,
    /// or `None` if it is not inside the frame, or for a tile view, not
    /// inside the worker's samples.
    pub(crate) fn block_mut(
        &mut self,
        origin: usize,
        stride: usize,
        width: usize,
        height: usize,
    ) -> Option<BlockMut<'_>> {
        match self {
            FramePixels::Whole(data) => {
                let end = height.checked_sub(1).map_or(Some(0), |rows| {
                    rows.checked_mul(stride)?
                        .checked_add(origin)?
                        .checked_add(width)
                })?;
                (end <= data.len()).then(|| BlockMut::new(data, origin, stride, width, height))
            }
            FramePixels::Tile(tile) => {
                tile.owns(origin, stride, width, height).then(|| {
                    // SAFETY: `owns` places every row of the rectangle inside
                    // the worker's samples, which the view reaches
                    // exclusively; `&mut self` keeps the rectangle the view's
                    // only borrow. An empty rectangle's origin need not lie in
                    // the allocation, hence `wrapping_add`.
                    unsafe {
                        BlockMut::from_raw(tile.base.wrapping_add(origin), stride, width, height)
                    }
                })
            }
        }
    }

    /// The `len` samples at `index`.
    pub(crate) fn row(&self, index: usize, len: usize) -> &[u8] {
        match self {
            FramePixels::Whole(data) => &data[index..index + len],
            FramePixels::Tile(_) if len == 0 => &[],
            FramePixels::Tile(tile) => {
                let stride = tile.plane(index).map_or(0, |plane| plane.stride);
                assert!(
                    tile.owns(index, stride, len, 1),
                    "samples outside the tile's samples"
                );
                // SAFETY: `owns` places the samples inside the worker's
                // samples; `&self` excludes writes through this view while
                // the slice lives.
                unsafe { std::slice::from_raw_parts(tile.base.add(index), len) }
            }
        }
    }

    pub(crate) fn get(&self, index: usize) -> u8 {
        self.row(index, 1)[0]
    }

    /// Copies the `out.len()` samples of the column at `index`, rows `stride`
    /// apart, into `out`.
    pub(crate) fn column(&self, index: usize, stride: usize, out: &mut [u8]) {
        match self {
            FramePixels::Whole(data) => {
                for (i, sample) in out.iter_mut().enumerate() {
                    *sample = data[index + i * stride];
                }
            }
            FramePixels::Tile(tile) => {
                assert!(
                    tile.owns(index, stride, 1, out.len()),
                    "samples outside the tile's samples"
                );
                for (i, sample) in out.iter_mut().enumerate() {
                    // SAFETY: `owns` places every row of the column inside the
                    // worker's samples; `&self` excludes writes through this
                    // view during the read.
                    *sample = unsafe { *tile.base.add(index + i * stride) };
                }
            }
        }
    }
}

impl TilePixels<'_> {
    /// The plane whose owned rows start last at or before `index`.
    fn plane(&self, index: usize) -> Option<&PlaneLayout> {
        self.planes.iter().rev().find(|plane| index >= plane.origin)
    }

    /// Whether the rectangle lies in the worker's samples of one plane.
    fn owns(&self, origin: usize, stride: usize, width: usize, height: usize) -> bool {
        if width == 0 || height == 0 {
            return true;
        }
        let Some(plane) = self.plane(origin).filter(|plane| plane.stride == stride) else {
            return false;
        };
        let offset = origin - plane.origin;
        let (y, x) = (offset / stride, offset % stride);
        y + height <= plane.rows
            && self.columns.iter().any(|&(start, end)| {
                (start * 8) >> plane.shift <= x
                    && x + width <= (owned_end(end, self.mi_cols) * 8) >> plane.shift
            })
    }
}

/// End of a tile column's samples in 8-pixel units. The last column extends
/// to a multiple of four units: at a frame edge with at most four units left,
/// partition decoding excludes a whole 64-pixel block, so terminal prediction
/// writes round up to 32 pixels.
fn owned_end(end: usize, mi_cols: usize) -> usize {
    if end == mi_cols {
        end.div_ceil(4) * 4
    } else {
        end
    }
}
