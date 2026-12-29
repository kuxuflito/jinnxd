//! Focus moves shared by the frontend's lists.

/// How a list treats a move past its ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Ends {
    /// Up on the first row focuses the last, Down on the last focuses the first.
    Wrap,
    Clamp,
}

/// The row `delta` rows from `index` in a list of `count` rows.
pub(crate) fn step(index: usize, count: usize, delta: isize, ends: Ends) -> usize {
    if count == 0 {
        return 0;
    }
    match ends {
        Ends::Clamp => index.saturating_add_signed(delta).min(count - 1),
        Ends::Wrap => (index as isize + delta).rem_euclid(count as isize) as usize,
    }
}
