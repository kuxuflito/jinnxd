//! Account state and application-owned resources.
mod account;
pub mod aoc;
pub(crate) mod chat;
pub mod empty;
pub mod fonts;
pub mod friends;
mod manager;
pub mod mii;
pub mod ngc;
mod ngct;
pub mod ns;
mod parental;
pub mod pdm;
mod profiles;
mod registrations;
pub(crate) mod streamplay;
pub use registrations::hle_factories;
pub(crate) mod wire;
pub use ngct::NgctService;
pub use parental::{ParentalFactory, ParentalService};
pub mod arp;
mod misc;
pub use account::{
    AccountAccess, AccountService, AccountStore, StoredOpenedUsers, UserId, UserProfile,
};
pub use misc::{
    CloudSaveService, NotificationApplicationService, NotificationSystemService, TelemetryService,
};
#[cfg(test)]
pub(crate) mod tests;
