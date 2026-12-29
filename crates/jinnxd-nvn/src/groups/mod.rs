//! The command groups: each module owns its command buffer entries, how they record and how
//! the executor runs them. A new entry of a group touches only that group's module.
pub(crate) mod binds;
pub(crate) mod calls;
pub(crate) mod compute;
pub(crate) mod draws;
pub(crate) mod queries;
pub(crate) mod shading_rate;
pub(crate) mod state;
pub(crate) mod sync;
pub(crate) mod targets;
pub(crate) mod transfers;
pub(crate) mod transform_feedback;

use crate::entries::Entry;

/// Every group's entries.
pub(crate) const GROUPS: &[&[(&str, Entry)]] = &[
    binds::ENTRIES,
    binds::COMBINED_TEXTURES,
    binds::SEPARATE_TEXTURES,
    binds::SEPARATE_SAMPLERS,
    calls::ENTRIES,
    compute::ENTRIES,
    draws::ENTRIES,
    queries::ENTRIES,
    shading_rate::ENTRIES,
    state::ENTRIES,
    sync::ENTRIES,
    targets::ENTRIES,
    transfers::ENTRIES,
    transform_feedback::ENTRIES,
];
