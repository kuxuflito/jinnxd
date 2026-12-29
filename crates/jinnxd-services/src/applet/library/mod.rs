//! Library applet creator, accessor and self accessor.
mod accessor;
mod creator;
pub(crate) mod engine;
mod self_accessor;
#[cfg(test)]
mod tests;

pub use accessor::LibraryAppletAccessor;
pub use creator::LibraryAppletCreator;
pub use self_accessor::LibraryAppletSelfAccessor;

/// The bit Ocarina of Time on the Switch 2 sets on the library applet
/// identifier it asks for.
const SWITCH_2_APPLET_BIT: i32 = 0x0100_0000;

/// The library applet a guest asks for. Unknown values remain representable,
/// as the guest's raw `i32` is taken without validation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AppletId(pub i32);
impl AppletId {
    pub const APPLICATION: Self = Self(0x01);
    pub const OVERLAY_DISPLAY: Self = Self(0x02);
    pub const QLAUNCH: Self = Self(0x03);
    pub const STARTER: Self = Self(0x04);
    pub const AUTH: Self = Self(0x0a);
    pub const CABINET: Self = Self(0x0b);
    pub const CONTROLLER: Self = Self(0x0c);
    pub const DATA_ERASE: Self = Self(0x0d);
    pub const ERROR: Self = Self(0x0e);
    pub const NET_CONNECT: Self = Self(0x0f);
    pub const PLAYER_SELECT: Self = Self(0x10);
    pub const SOFTWARE_KEYBOARD: Self = Self(0x11);
    pub const MII_EDIT: Self = Self(0x12);
    pub const LIB_APPLET_WEB: Self = Self(0x13);
    pub const LIB_APPLET_SHOP: Self = Self(0x14);
    pub const PHOTO_VIEWER: Self = Self(0x15);
    pub const SETTINGS: Self = Self(0x16);
    pub const LIB_APPLET_OFF: Self = Self(0x17);
    pub const LIB_APPLET_WHITELISTED: Self = Self(0x18);
    pub const LIB_APPLET_AUTH: Self = Self(0x19);
    pub const MY_PAGE: Self = Self(0x1a);

    /// The applet a creator request names. Ocarina of Time on the Switch 2
    /// sets bit 24 on the identifier (0x0100000C for the controller applet)
    /// and keeps the Switch identifier in the low byte, the only form
    /// observed.
    fn requested(raw: i32) -> Self {
        Self(if raw & !0xff == SWITCH_2_APPLET_BIT {
            raw & 0xff
        } else {
            raw
        })
    }

    fn name(self) -> Option<&'static str> {
        Some(match self.0 {
            0x01 => "Application",
            0x02 => "OverlayDisplay",
            0x03 => "QLaunch",
            0x04 => "Starter",
            0x0a => "Auth",
            0x0b => "Cabinet",
            0x0c => "Controller",
            0x0d => "DataErase",
            0x0e => "Error",
            0x0f => "NetConnect",
            0x10 => "PlayerSelect",
            0x11 => "SoftwareKeyboard",
            0x12 => "MiiEdit",
            0x13 => "LibAppletWeb",
            0x14 => "LibAppletShop",
            0x15 => "PhotoViewer",
            0x16 => "Settings",
            0x17 => "LibAppletOff",
            0x18 => "LibAppletWhitelisted",
            0x19 => "LibAppletAuth",
            0x1a => "MyPage",
            _ => return None,
        })
    }
}
/// Formats as the applet's name, or the number when undefined.
impl std::fmt::Display for AppletId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.name() {
            Some(name) => f.write_str(name),
            None => write!(f, "{}", self.0),
        }
    }
}
