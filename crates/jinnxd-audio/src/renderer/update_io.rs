use super::RenderFault;

/// Input storage and its segment boundaries retained before Update. Reads observe
/// current bytes without translating guest addresses or reacquiring mappings.
pub trait UpdateInput {
    fn size(&self) -> usize;
    fn is_contiguous(&self, offset: usize, size: usize) -> bool;
    fn read(&self, offset: usize, output: &mut [u8]) -> Result<(), RenderFault>;
}

/// A retained writable view. Writes and clear take effect immediately within
/// that view; the service owns any staged view's later commit and disposal.
pub trait UpdateOutput {
    fn size(&self) -> usize;
    fn read(&self, offset: usize, output: &mut [u8]) -> Result<(), RenderFault>;
    fn write(&mut self, offset: usize, input: &[u8]) -> Result<(), RenderFault>;
    fn clear(&mut self) -> Result<(), RenderFault>;
}

pub(super) struct SliceInput<'a>(pub &'a [u8]);
impl UpdateInput for SliceInput<'_> {
    fn size(&self) -> usize {
        self.0.len()
    }
    fn is_contiguous(&self, offset: usize, size: usize) -> bool {
        offset
            .checked_add(size)
            .is_some_and(|end| end <= self.0.len())
    }
    fn read(&self, offset: usize, output: &mut [u8]) -> Result<(), RenderFault> {
        let end = offset
            .checked_add(output.len())
            .ok_or(RenderFault::InputRange)?;
        output.copy_from_slice(self.0.get(offset..end).ok_or(RenderFault::InputRange)?);
        Ok(())
    }
}

pub(super) struct SliceOutput<'a>(pub &'a mut [u8]);
impl UpdateOutput for SliceOutput<'_> {
    fn size(&self) -> usize {
        self.0.len()
    }
    fn read(&self, offset: usize, output: &mut [u8]) -> Result<(), RenderFault> {
        let end = offset
            .checked_add(output.len())
            .ok_or(RenderFault::OutputRange)?;
        output.copy_from_slice(self.0.get(offset..end).ok_or(RenderFault::OutputRange)?);
        Ok(())
    }
    fn write(&mut self, offset: usize, input: &[u8]) -> Result<(), RenderFault> {
        let end = offset
            .checked_add(input.len())
            .ok_or(RenderFault::OutputRange)?;
        self.0
            .get_mut(offset..end)
            .ok_or(RenderFault::OutputRange)?
            .copy_from_slice(input);
        Ok(())
    }
    fn clear(&mut self) -> Result<(), RenderFault> {
        self.0.fill(0);
        Ok(())
    }
}
