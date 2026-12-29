use crate::{Object, ObjectId};
use serde::{Deserialize, Serialize};
use std::{fmt, str::FromStr};

/// A server profile's save or the game's shared device save.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SaveOwner {
    Profile(ObjectId),
    Device,
}

impl FromStr for SaveOwner {
    type Err = crate::ParseObjectId;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "device" => Ok(Self::Device),
            profile => profile.parse().map(Self::Profile),
        }
    }
}

impl fmt::Display for SaveOwner {
    fn fmt(&self, output: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Profile(profile) => profile.fmt(output),
            Self::Device => output.write_str("device"),
        }
    }
}

/// A retained archive and the revision it was based on.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SaveRevision {
    pub id: ObjectId,
    pub parent: Option<ObjectId>,
    pub snapshot: Object,
    /// The revision advanced the head when it was first published.
    pub committed: bool,
}

/// The current revision and all retained snapshots, including conflicts.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SaveHistory {
    pub current: Option<ObjectId>,
    pub revisions: Vec<SaveRevision>,
}

/// The save identities an approved client may synchronize.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SaveAccess {
    pub profile: Option<ObjectId>,
    pub device_saves: bool,
}
