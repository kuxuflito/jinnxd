use super::constant::policy;
use crate::{BindingAllocator, ResourceRegistry, Stage, ir::Operation};
use serde_json::Value as Json;

pub fn check_resources(stage: Stage, operations: &[&Operation], record: &Json) {
    let mut allocator = BindingAllocator::new(policy());
    let mut registry = ResourceRegistry::new(stage, false, false);
    registry
        .register_constant_buffers(&mut allocator, operations.iter().copied())
        .unwrap();
    let descriptors: Vec<_> = registry.constant_buffer_descriptors().iter().map(|descriptor| serde_json::json!({
        "set": descriptor.binding.set, "binding": descriptor.binding.binding, "slot": descriptor.slot,
        "constant_buffer_slot": descriptor.constant_buffer_slot, "constant_buffer_offset": descriptor.constant_buffer_offset, "write": descriptor.write })).collect();
    assert_eq!(
        serde_json::to_value(descriptors).unwrap(),
        record["descriptors"]
    );
    // A zero limit records each new allocation through the allocator's diagnostics.
    let mut limits = policy();
    limits.constant_buffers.per_stage = 0;
    let mut allocator = BindingAllocator::new(limits);
    ResourceRegistry::new(stage, false, false)
        .register_constant_buffers(&mut allocator, operations.iter().copied())
        .unwrap();
    assert_eq!(
        allocator
            .warnings()
            .iter()
            .map(|warning| warning.index)
            .collect::<Vec<_>>(),
        record["bindings"]
            .as_array()
            .unwrap()
            .iter()
            .map(|binding| binding["slot"].as_u64().unwrap() as u32)
            .collect::<Vec<_>>()
    );
}
