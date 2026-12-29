use super::{NcaError, NcaLimits};

/// Admission for retained section state and temporary work during construction.
/// One instance follows both backing sections and all their decoded bucket tables.
pub(super) struct WorkingBudget {
    limit: usize,
    used: usize,
}
impl WorkingBudget {
    pub(super) fn new(limits: NcaLimits, used: usize) -> Result<Self, NcaError> {
        if used > limits.max_working_bytes {
            return Err(NcaError::ResourceLimit);
        }
        Ok(Self {
            limit: limits.max_working_bytes,
            used,
        })
    }
    pub(super) fn reserve(&mut self, retained: usize, temporary: usize) -> Result<(), NcaError> {
        let used = self
            .used
            .checked_add(retained)
            .ok_or(NcaError::ResourceLimit)?;
        if used.checked_add(temporary).ok_or(NcaError::ResourceLimit)? > self.limit {
            return Err(NcaError::ResourceLimit);
        }
        self.used = used;
        Ok(())
    }
    pub(super) fn remaining(&self) -> usize {
        self.limit - self.used
    }
}
