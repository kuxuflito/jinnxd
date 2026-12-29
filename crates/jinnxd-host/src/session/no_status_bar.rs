//! Without the UI documents a game window has no status bar: the bar
//! cannot be opened, and the window's calls on it never run.
use super::{Mailbox, Options, Presenter, Result};
use crate::GuestRuntime;
use jinnxd_vulkan::{Device, Overlay};
use std::{sync::Arc, time::Instant};

pub(super) enum WindowStatusBar {}
impl WindowStatusBar {
    pub(super) fn open(_: &Options, _: &GuestRuntime, _: &Arc<Device>) -> Option<Self> {
        None
    }
    pub(super) fn follow(
        &mut self,
        _: bool,
        _: &mut Presenter<'_>,
        _: &Mailbox,
    ) -> Result<Option<Instant>> {
        match *self {}
    }
    pub(super) fn overlay(&mut self, _: [u32; 2], _: bool) -> Result<Option<&mut dyn Overlay>> {
        match *self {}
    }
    pub(super) fn presented(&mut self) {
        match *self {}
    }
    pub(super) fn outdated(&self, _: [u32; 2]) -> bool {
        match *self {}
    }
}
