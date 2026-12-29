use jinnxd_audio::renderer::{RenderFault, UpdateInput, UpdateOutput};
use jinnxd_ipc::ServiceFault;
use jinnxd_kernel::service_host::{ReceivingReadOnlySequence, ReceivingWritableRegion};
use std::cell::RefCell;

/// The service fault of the last failed view access during one Update. The
/// renderer core only learns that the access failed; `service_fault` restores
/// the view's fault in place of the core's error.
#[derive(Default)]
pub(super) struct ViewFaults(RefCell<Option<ServiceFault>>);
impl ViewFaults {
    pub(super) fn record(&self, error: ServiceFault) -> RenderFault {
        *self.0.borrow_mut() = Some(error);
        RenderFault::BufferAccess(Box::new(ViewAccessFailed))
    }
    pub(super) fn service_fault(&self, error: RenderFault) -> ServiceFault {
        match error {
            RenderFault::BufferAccess(error) => {
                self.0.take().unwrap_or(ServiceFault::Native(error))
            }
            error => ServiceFault::Native(Box::new(error)),
        }
    }
}

#[derive(Debug)]
struct ViewAccessFailed;
impl std::fmt::Display for ViewAccessFailed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("renderer buffer view access failed")
    }
}
impl std::error::Error for ViewAccessFailed {}

pub(super) struct Input<'a> {
    sequence: ReceivingReadOnlySequence,
    faults: &'a ViewFaults,
}
impl<'a> Input<'a> {
    pub(super) fn new(sequence: ReceivingReadOnlySequence, faults: &'a ViewFaults) -> Self {
        Self { sequence, faults }
    }
}
impl UpdateInput for Input<'_> {
    fn size(&self) -> usize {
        self.sequence.size()
    }
    fn is_contiguous(&self, offset: usize, size: usize) -> bool {
        self.sequence.is_contiguous(offset, size)
    }
    fn read(&self, offset: usize, output: &mut [u8]) -> Result<(), RenderFault> {
        self.sequence
            .read(offset, output)
            .map_err(|error| self.faults.record(error))
    }
}

pub(super) struct Output<'a> {
    region: &'a mut ReceivingWritableRegion,
    faults: &'a ViewFaults,
}
impl<'a> Output<'a> {
    pub(super) fn new(region: &'a mut ReceivingWritableRegion, faults: &'a ViewFaults) -> Self {
        Self { region, faults }
    }
}
impl UpdateOutput for Output<'_> {
    fn size(&self) -> usize {
        self.region.size()
    }
    fn read(&self, offset: usize, output: &mut [u8]) -> Result<(), RenderFault> {
        self.region
            .read(offset, output)
            .map_err(|error| self.faults.record(error))
    }
    fn write(&mut self, offset: usize, input: &[u8]) -> Result<(), RenderFault> {
        self.region
            .write(offset, input)
            .map_err(|error| self.faults.record(error))
    }
    fn clear(&mut self) -> Result<(), RenderFault> {
        self.region
            .clear()
            .map_err(|error| self.faults.record(error))
    }
}

pub(super) fn checked_size(size: u64) -> Result<usize, ServiceFault> {
    i32::try_from(size)
        .map(|size| size as usize)
        .map_err(|error| ServiceFault::Native(Box::new(error)))
}
