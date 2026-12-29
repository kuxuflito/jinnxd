//! Fallible storage for renderer state. Configuration and Update allocate
//! with these; generation and execution only use the capacity they reserved.
use super::RenderFault;

/// `length` copies of `initial`.
pub(super) fn allocate<T: Clone>(length: usize, initial: T) -> Result<Vec<T>, RenderFault> {
    let mut values = reserve(length)?;
    values.resize(length, initial);
    Ok(values)
}

/// `length` values made by `value`, for types that are not `Clone`.
pub(super) fn allocate_with<T>(
    length: usize,
    value: impl FnMut() -> T,
) -> Result<Vec<T>, RenderFault> {
    let mut values = reserve(length)?;
    values.resize_with(length, value);
    Ok(values)
}

/// Empty storage with room for `capacity` values.
pub(super) fn reserve<T>(capacity: usize) -> Result<Vec<T>, RenderFault> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(capacity)
        .map_err(RenderFault::Allocation)?;
    Ok(values)
}

/// Grows `values` to hold `total` values, keeping its contents.
pub(super) fn reserve_total<T>(values: &mut Vec<T>, total: usize) -> Result<(), RenderFault> {
    values
        .try_reserve_exact(total.saturating_sub(values.len()))
        .map_err(RenderFault::Allocation)
}

/// Appends without preallocated room only when a graph exceeds the reserved estimate.
pub(super) fn push<T>(values: &mut Vec<T>, value: T) -> Result<(), RenderFault> {
    values.try_reserve(1).map_err(RenderFault::Allocation)?;
    values.push(value);
    Ok(())
}
