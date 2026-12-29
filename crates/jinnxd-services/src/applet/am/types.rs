//! AM wire enumerations used by the proxies and the shared applet state.

/// `nn::am::AppletMessage`, written as an `s32` by `ReceiveMessage`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum AppletMessage {
    None = 0,
    Exit = 4,
    ApplicationExited = 6,
    FocusStateChanged = 15,
    Resume = 16,
    DetectShortPressingHomeButton = 20,
    DetectLongPressingHomeButton = 21,
    DetectShortPressingPowerButton = 22,
    DetectMiddlePressingPowerButton = 23,
    DetectLongPressingPowerButton = 24,
    RequestToPrepareSleep = 25,
    FinishedSleepSequence = 26,
    SleepRequiredByHighTemperature = 27,
    SleepRequiredByLowBattery = 28,
    AutoPowerDown = 29,
    OperationModeChanged = 30,
    PerformanceModeChanged = 31,
    DetectReceivingCecSystemStandby = 32,
    SdCardRemoved = 33,
    LaunchApplicationRequested = 50,
    RequestToDisplay = 51,
    ShowApplicationLogo = 55,
    HideApplicationLogo = 56,
    ForceHideApplicationLogo = 57,
    FloatingApplicationDetected = 60,
    DetectShortPressingCaptureButton = 90,
    AlbumScreenShotTaken = 92,
    AlbumRecordingSaved = 93,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum FocusState {
    InFocus = 1,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum OperationMode {
    Handheld = 0,
    Docked = 1,
}

/// `SaveCurrentScreenshot` accepts album report options up to 3. The comparison
/// is signed, so negative options pass.
pub const ALBUM_REPORT_OPTION_MAX: i32 = 3;
/// `SetWirelessPriorityMode` accepts values up to 2, compared signed.
pub const WIRELESS_PRIORITY_MODE_MAX: i32 = 2;

/// Bytes `GetLaunchReason` writes: one more than the 4-byte launch reason
/// structure, all zero. Guests read the structure from the start of the raw
/// data, so the trailing zero byte is not part of any field.
pub const APPLET_PROCESS_LAUNCH_REASON_SIZE: usize = 5;
