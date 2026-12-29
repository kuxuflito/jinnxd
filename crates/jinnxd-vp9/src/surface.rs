//! Decoded 4:2:0 frames, as the NVDEC-facing decoder creates them.

/// Pixels of border around each plane; motion vectors may point into it.
const BORDER: usize = 32;

/// An 8-bit 4:2:0 frame in one allocation: the Y plane, then U and V, each
/// with a border. Plane slices start at the first visible pixel and run to the
/// end of the plane's allocation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Surface {
    pub width: i32,
    pub height: i32,
    pub aligned_width: i32,
    pub aligned_height: i32,
    pub stride: i32,
    pub uv_width: i32,
    pub uv_height: i32,
    uv_aligned_width: i32,
    uv_aligned_height: i32,
    pub uv_stride: i32,
    data: Vec<u8>,
    y_offset: usize,
    u_offset: usize,
    v_offset: usize,
    /// End of the Y plane and of the U plane within `data`.
    y_end: usize,
    u_end: usize,
}

impl Surface {
    /// Allocates a zeroed frame: pixels the decoder never writes, such as the
    /// borders, read as 0.
    pub fn new(width: i32, height: i32) -> Self {
        let aligned_width = (width + 7) & !7;
        let aligned_height = (height + 7) & !7;
        let border = BORDER as i32;
        let y_stride = (aligned_width + 2 * border + 31) & !31;
        let y_plane_size = ((aligned_height + 2 * border) * y_stride) as usize;
        let uv_width = aligned_width >> 1;
        let uv_height = aligned_height >> 1;
        let uv_stride = y_stride >> 1;
        let uv_border = border >> 1;
        let uv_plane_size = ((uv_height + 2 * uv_border) * uv_stride) as usize;
        let uv_start = (uv_border * uv_stride + uv_border) as usize;

        Self {
            width,
            height,
            aligned_width,
            aligned_height,
            stride: y_stride,
            uv_width: (width + 1) >> 1,
            uv_height: (height + 1) >> 1,
            uv_aligned_width: uv_width,
            uv_aligned_height: uv_height,
            uv_stride,
            data: vec![0; y_plane_size + 2 * uv_plane_size],
            y_offset: BORDER * y_stride as usize + BORDER,
            u_offset: y_plane_size + uv_start,
            v_offset: y_plane_size + uv_plane_size + uv_start,
            y_end: y_plane_size,
            u_end: y_plane_size + uv_plane_size,
        }
    }

    pub fn y_plane(&self) -> &[u8] {
        &self.data[self.y_offset..self.y_end]
    }

    pub fn u_plane(&self) -> &[u8] {
        &self.data[self.u_offset..self.u_end]
    }

    pub fn v_plane(&self) -> &[u8] {
        &self.data[self.v_offset..]
    }

    /// The Y, U and V planes for writing.
    pub fn planes_mut(&mut self) -> [&mut [u8]; 3] {
        let (y, uv) = self.data.split_at_mut(self.y_end);
        let (u, v) = uv.split_at_mut(self.u_end - self.y_end);
        [
            &mut y[self.y_offset..],
            &mut u[self.u_offset - self.y_end..],
            &mut v[self.v_offset - self.u_end..],
        ]
    }

    /// Whole allocation and the offsets of the three plane origins in it, for
    /// predictions that read into the border before a plane's first pixel.
    pub fn raw(&self) -> (&[u8], [usize; 3]) {
        (&self.data, [self.y_offset, self.u_offset, self.v_offset])
    }

    pub(crate) fn raw_mut(&mut self) -> (&mut [u8], [usize; 3]) {
        (
            &mut self.data,
            [self.y_offset, self.u_offset, self.v_offset],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_fixture::{ints, records};

    #[test]
    fn geometry_matches_the_recording() {
        for record in records("surface") {
            let id = record["id"].as_str().unwrap();
            let size = ints(&record["size"]);
            let surface = Surface::new(size[0] as i32, size[1] as i32);
            let s = &surface;
            let dims = |v: &[i32]| v.iter().map(|&x| x as i64).collect::<Vec<_>>();
            assert_eq!(
                dims(&[s.aligned_width, s.aligned_height]),
                ints(&record["aligned"]),
                "{id}"
            );
            assert_eq!(s.stride as i64, record["stride"].as_i64().unwrap(), "{id}");
            let uv = [
                s.uv_width,
                s.uv_height,
                s.uv_aligned_width,
                s.uv_aligned_height,
                s.uv_stride,
            ];
            assert_eq!(dims(&uv), ints(&record["uv"]), "{id}");
            let (_, origins) = s.raw();
            let planes = [s.y_plane().len(), s.u_plane().len(), s.v_plane().len()];
            let layout: Vec<i64> = origins
                .iter()
                .zip(planes)
                .flat_map(|(&o, l)| [o as i64, l as i64])
                .collect();
            assert_eq!(layout, ints(&record["planes"]), "{id}");
        }
    }
}
