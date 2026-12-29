//! Result values returned by the service framework and the service manager.

/// A result's error code text: `2MMM-DDDD` (module and description).
pub fn error_code(result: u32) -> String {
    format!(
        "{:04}-{:04}",
        2000 + (result & 0x1ff),
        (result >> 9) & 0x1fff
    )
}
pub mod sf {
    pub const NOT_SUPPORTED: u32 = 10 | (1 << 9);
    pub const INVALID_HEADER_SIZE: u32 = 10 | (202 << 9);
    pub const INVALID_IN_HEADER: u32 = 10 | (211 << 9);
    pub const UNKNOWN_COMMAND: u32 = 10 | (221 << 9);
    pub const INVALID_IN_OBJECTS_COUNT: u32 = 10 | (235 << 9);
    pub const INVALID_OUT_OBJECTS_COUNT: u32 = 10 | (236 << 9);
    pub const INVALID_IN_OBJECT: u32 = 10 | (239 << 9);
    pub const TARGET_NOT_FOUND: u32 = 10 | (261 << 9);
    pub const OUT_OF_DOMAIN_ENTRIES: u32 = 10 | (301 << 9);
    pub const REQUEST_DEFERRED: u32 = 10 | (812 << 9);
    pub fn context_changed(result: u32) -> bool {
        result & 511 == 10 && (800..900).contains(&(result >> 9))
    }
}
pub mod hipc {
    pub const OUT_OF_SESSION_MEMORY: u32 = 11 | (102 << 9);
    pub const OUT_OF_SESSIONS: u32 = 11 | (131 << 9);
    pub const POINTER_BUFFER_TOO_SMALL: u32 = 11 | (141 << 9);
    pub const OUT_OF_DOMAINS: u32 = 11 | (200 << 9);
    pub const INVALID_REQUEST_SIZE: u32 = 11 | (402 << 9);
    pub const UNKNOWN_COMMAND_TYPE: u32 = 11 | (403 << 9);
    pub const INVALID_CMIF_REQUEST: u32 = 11 | (420 << 9);
    pub const TARGET_NOT_DOMAIN: u32 = 11 | (491 << 9);
    pub const DOMAIN_OBJECT_NOT_FOUND: u32 = 11 | (492 << 9);
}
pub mod sm {
    pub const INVALID_CLIENT: u32 = 21 | (2 << 9);
    pub const ALREADY_REGISTERED: u32 = 21 | (4 << 9);
    pub const INVALID_NAME: u32 = 21 | (6 << 9);
    pub const NOT_REGISTERED: u32 = 21 | (7 << 9);
}

/// A result's text: its known name, otherwise `2MMM-DDDD` (module and
/// description).
pub fn horizon_text(result: u32) -> String {
    super::result_names::result_text(result)
}

#[cfg(test)]
mod tests {
    #[test]
    fn horizon_result_text_preserves_named_and_unknown_results() {
        assert_eq!(
            super::horizon_text(super::sf::INVALID_IN_HEADER),
            "InvalidCmifInHeader"
        );
        assert_eq!(super::horizon_text(u32::MAX), "2511-8191");
    }
}
