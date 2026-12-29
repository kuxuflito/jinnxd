//! The applet that stands in for every applet without an implementation.
use super::super::library::engine::{AppletIo, LibraryApplet};
use jinnxd_ipc::ServiceFault;

/// Returns one normal storage holding `u64 0`, completes and returns focus, so
/// a game waiting for the applet to finish continues.
pub(crate) struct DummyApplet;
impl LibraryApplet for DummyApplet {
    fn start(&mut self, io: &mut AppletIo<'_>) -> Result<u32, ServiceFault> {
        io.push_normal(0u64.to_le_bytes().to_vec());
        io.complete();
        io.return_focus();
        Ok(0)
    }
}
