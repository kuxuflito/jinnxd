use crate::ApplicationHooks;
use jinnxd_common::input::*;
use std::sync::Arc;

pub(crate) struct InputOwner {
    pub hid: Arc<jinnxd_services::hid::HidState>,
    pub control: crate::SessionControl,
    pub hooks: Option<Arc<dyn ApplicationHooks>>,
}
impl InputSink for InputOwner {
    fn configure(
        &self,
        assignments: &[ControllerAssignment],
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        InputSink::configure(&*self.hid, assignments)
    }
    fn joy_hold(&self) -> u64 {
        self.hid.joy_hold()
    }
    fn accepts_handheld(&self) -> bool {
        self.hid.accepts_handheld()
    }
    /// At rest while the guest is paused: it can't stop its own vibration.
    fn vibration(&self, player: u32) -> [Vibration; 2] {
        if self.control.is_paused() {
            [Vibration::NEUTRAL; 2]
        } else {
            self.hid.vibration(player)
        }
    }
    fn sample(
        &self,
        keyboard: Option<KeyboardSample>,
        mouse: MouseSample,
        touch: &[&[TouchPoint]],
        controllers: &[ControllerSample],
        motion: &[MotionSample],
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        InputSink::sample(&*self.hid, keyboard, mouse, touch, controllers, motion)?;
        if let Some(hooks) = &self.hooks {
            hooks.update_input(controllers);
        }
        Ok(())
    }
}
