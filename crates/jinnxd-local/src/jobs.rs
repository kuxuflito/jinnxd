use crate::{CacheTarget, ObjectId};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct PreparationJob {
    pub release: ObjectId,
    pub target: CacheTarget,
}

impl PreparationJob {
    pub fn id(&self) -> Result<ObjectId, serde_json::Error> {
        Ok(ObjectId::digest(&serde_json::to_vec(self)?))
    }
}

/// A worker's authority to prepare one release for one target.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct PreparationClaim {
    pub job: PreparationJob,
    pub credential: ObjectId,
}
