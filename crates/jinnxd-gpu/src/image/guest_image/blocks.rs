use jinnxd_texture::{MipLayout, TexelRegion};

pub(super) fn intersection(a: TexelRegion, b: TexelRegion) -> Option<TexelRegion> {
    if (a.level, a.layer) != (b.level, b.layer) {
        return None;
    }
    let offset = std::array::from_fn(|i| a.offset[i].max(b.offset[i]));
    let extent = std::array::from_fn(|i| {
        (a.offset[i] + a.extent[i])
            .min(b.offset[i] + b.extent[i])
            .saturating_sub(offset[i])
    });
    (!extent.contains(&0)).then_some(TexelRegion {
        offset,
        extent,
        ..a
    })
}

/// Whether boxes `a` of level `ma` and `b` of level `mb`, of one extent, order their bytes alike
/// in Z: always when both are one slice at Z 0, otherwise only in levels of one slab shape, at
/// the same slice within their GOB blocks.
pub(super) fn same_slab_order(
    (a, ma): (&TexelRegion, &MipLayout),
    (b, mb): (&TexelRegion, &MipLayout),
) -> bool {
    let flat = |r: &TexelRegion| (r.offset[2], r.extent[2]) == (0, 1);
    (flat(a) && flat(b))
        || (ma.gob_blocks_z == mb.gob_blocks_z
            && a.offset[2] % ma.gob_blocks_z == b.offset[2] % mb.gob_blocks_z
            && ma.row_of_gobs == mb.row_of_gobs
            && ma.slice_of_gobs == mb.slice_of_gobs)
}
