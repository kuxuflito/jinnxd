//! Library applet implementations and the applet each `AppletId` creates.
use super::library::{AppletId, engine::LibraryApplet};
use jinnxd_ipc::ServiceFault;

mod cabinet;
pub(crate) mod common;
mod controller;
mod error;
mod keyboard;
mod other;
#[cfg(test)]
mod tests;
mod user_select;
mod web;

/// The applet for `id`: its implementation, else the dummy applet with a
/// warning.
pub(crate) fn create(id: AppletId) -> Result<Box<dyn LibraryApplet>, ServiceFault> {
    Ok(match id {
        AppletId::CONTROLLER => Box::<controller::ControllerApplet>::default(),
        AppletId::ERROR => Box::<error::ErrorApplet>::default(),
        AppletId::PLAYER_SELECT => Box::new(user_select::UserSelectApplet),
        AppletId::SOFTWARE_KEYBOARD => Box::new(keyboard::SoftwareKeyboard::new()),
        AppletId::LIB_APPLET_WEB | AppletId::LIB_APPLET_SHOP | AppletId::LIB_APPLET_OFF => {
            Box::<web::WebApplet>::default()
        }
        AppletId::CABINET => Box::<cabinet::CabinetApplet>::default(),
        _ => {
            log::warn!(target: "Application", "Create: Applet {id} not implemented!");
            Box::new(other::DummyApplet)
        }
    })
}
