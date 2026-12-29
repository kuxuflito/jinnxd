//! Headless application operations and session-owned diagnostic consumers.
pub mod capture;
pub mod debugger;
pub mod game_tools;
pub mod logging;
pub mod operations;
#[cfg(feature = "saves")]
pub mod saves;
pub mod startup;

#[cfg(test)]
#[path = "../tests/support/mod.rs"]
mod test_support;
