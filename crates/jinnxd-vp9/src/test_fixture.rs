//! Records of `tests/fixtures/vp9-base.jsonl`, recorded from a reference implementation.

use serde_json::Value;
use std::sync::OnceLock;

/// Every fixture record of `kind`, in recording order.
pub(crate) fn records(kind: &str) -> impl Iterator<Item = &'static Value> {
    static RECORDS: OnceLock<Vec<Value>> = OnceLock::new();
    let all = RECORDS.get_or_init(|| {
        include_str!("../../../tests/fixtures/vp9-base.jsonl")
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    });
    all.iter().filter(move |record| record["kind"] == kind)
}

pub(crate) fn ints(value: &Value) -> Vec<i64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap())
        .collect()
}
