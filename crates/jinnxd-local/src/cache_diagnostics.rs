use crate::ObjectId;
use serde::{Deserialize, Serialize};

/// Cache activity from one client play session, grouped by compatible target.
#[derive(Clone, Debug, Eq, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CacheDiagnostics {
    pub session: ObjectId,
    pub cpu: Option<CpuCacheDiagnostics>,
    pub shaders: Option<ShaderCacheDiagnostics>,
}

#[derive(Clone, Debug, Eq, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CpuCacheDiagnostics {
    pub target: ObjectId,
    pub restored: u64,
    pub stale: u64,
    pub demand_misses: u64,
    pub demand_compiles: u64,
    pub demand_acquisition_ns: u64,
    pub startup_compiles: u64,
    pub lookahead_compiles: u64,
    pub tier_promotions: u64,
}

#[derive(Clone, Debug, Eq, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ShaderCacheDiagnostics {
    pub binary_target: ObjectId,
    pub translation_target: ObjectId,
    pub translation_hits: u64,
    pub translation_misses: u64,
    pub binary_reads: u64,
    pub binary_misses: u64,
    pub binary_rejections: u64,
    pub static_lookups: Option<StaticShaderLookups>,
}

#[derive(Clone, Debug, Eq, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct StaticShaderLookups {
    pub served: u64,
    /// Compute lookups that clients counting only vertex and fragment
    /// programs reported apart; clients that prepare compute programs count
    /// them with the other lookups and report zero. Kept so that stored
    /// reports and both older and newer peers read every report.
    #[serde(default)]
    pub compute: u64,
    pub other_stages: u64,
    pub not_prepared: u64,
    pub state: u64,
    pub resources: u64,
}

#[cfg(test)]
mod tests {
    use super::StaticShaderLookups;

    #[test]
    fn static_lookups_read_with_and_without_compute() {
        let without: StaticShaderLookups = serde_json::from_str(
            r#"{"served":4,"other_stages":1,"not_prepared":2,"state":0,"resources":0}"#,
        )
        .unwrap();
        assert_eq!((without.served, without.compute), (4, 0));
        let with: StaticShaderLookups = serde_json::from_str(
            r#"{"served":4,"compute":3,"other_stages":1,"not_prepared":2,"state":0,"resources":0}"#,
        )
        .unwrap();
        assert_eq!(with.compute, 3);
    }
}
