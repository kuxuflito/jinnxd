//! AM result codes (module 128).
const fn am(description: u32) -> u32 {
    (description << 9) | 128
}
pub const NOT_AVAILABLE: u32 = am(2);
pub const NO_MESSAGES: u32 = am(3);
pub const APPLET_LAUNCH_FAILED: u32 = am(35);
pub const TITLE_ID_NOT_FOUND: u32 = am(37);
pub const OBJECT_INVALID: u32 = am(500);
pub const STORAGE_IN_USE: u32 = am(502);
pub const OUT_OF_BOUNDS: u32 = am(503);
pub const BUFFER_NOT_ACQUIRED: u32 = am(504);
pub const BUFFER_ALREADY_ACQUIRED: u32 = am(505);
pub const INVALID_PARAMETERS: u32 = am(506);
pub const OPENED_AS_WRONG_TYPE: u32 = am(511);
pub const UNBALANCED_FATAL_SECTION: u32 = am(512);
pub const NULL_OBJECT: u32 = am(518);
pub const MEMORY_ALLOCATION_FAILED: u32 = am(600);
pub const STACK_POOL_EXHAUSTED: u32 = am(712);
pub const DEBUG_MODE_NOT_ENABLED: u32 = am(974);
pub const DEV_FUNCTION_NOT_ENABLED: u32 = am(980);
pub const NOT_IMPLEMENTED: u32 = am(998);
pub const STUBBED: u32 = am(999);
