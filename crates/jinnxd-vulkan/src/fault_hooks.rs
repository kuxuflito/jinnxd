//! Fault-injection hooks called from product paths. Without the
//! `fault-injection` feature they do nothing.

/// Fails a trusted program's planning when a test armed the fault.
#[cfg(feature = "fault-injection")]
pub(crate) fn trusted_program() -> crate::Result<()> {
    crate::fault::check(crate::fault::FaultPoint::TrustedProgram)
}
#[cfg(not(feature = "fault-injection"))]
pub(crate) fn trusted_program() -> crate::Result<()> {
    Ok(())
}
/// Whether every channel stays on the graphics queue, as fault-injection
/// builds keep it: their gated render submissions go straight to the graphics
/// queue, outside the queue timelines, and the fault module submits each
/// ungated render submission without the cross-queue wait its resource uses
/// raised.
pub(crate) fn single_queue() -> bool {
    cfg!(feature = "fault-injection")
}
/// Whether the device requires timeline semaphores, as fault-injection builds
/// do.
pub(crate) fn timeline_semaphore() -> bool {
    cfg!(feature = "fault-injection")
}
/// Fails the ASTC conversion scratch's growth when a test armed the fault.
#[cfg(feature = "fault-injection")]
pub(crate) fn astc_scratch() -> crate::Result<()> {
    crate::fault::check(crate::fault::FaultPoint::AstcScratch)
}
#[cfg(not(feature = "fault-injection"))]
pub(crate) fn astc_scratch() -> crate::Result<()> {
    Ok(())
}
/// Fails an ASTC conversion on the CPU when a test armed the fault.
#[cfg(feature = "fault-injection")]
pub(crate) fn astc_cpu_conversion() -> crate::Result<()> {
    crate::fault::check(crate::fault::FaultPoint::AstcCpuConversion)
}
#[cfg(not(feature = "fault-injection"))]
pub(crate) fn astc_cpu_conversion() -> crate::Result<()> {
    Ok(())
}
/// Holds a program's native creation at a test's build gate while the
/// returned guard lives.
#[cfg(feature = "fault-injection")]
pub(crate) fn program_build() -> Option<crate::fault::BuildArrival> {
    crate::fault::program_build_arrive()
}
#[cfg(not(feature = "fault-injection"))]
pub(crate) fn program_build() -> Option<BuildArrival> {
    None
}
#[cfg(not(feature = "fault-injection"))]
pub(crate) enum BuildArrival {}

#[cfg(feature = "fault-injection")]
pub(crate) fn compute_translation(
    layout: &crate::compute::ComputeLayout,
) -> Option<crate::fault::BuildArrival> {
    crate::fault::compute_translation_arrive(layout)
}
#[cfg(not(feature = "fault-injection"))]
pub(crate) fn compute_translation(_: &crate::compute::ComputeLayout) -> Option<BuildArrival> {
    None
}
