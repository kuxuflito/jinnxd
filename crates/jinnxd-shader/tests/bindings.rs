use crate::{Binding, BindingAllocator, BindingLimits, BindingPolicy, Stage};

fn policy() -> BindingPolicy {
    BindingPolicy {
        constant_buffers: BindingLimits {
            set: 0,
            per_stage: 18,
        },
        storage_buffers: BindingLimits {
            set: 1,
            per_stage: 16,
        },
        textures: BindingLimits {
            set: 2,
            per_stage: 32,
        },
        images: BindingLimits {
            set: 3,
            per_stage: 8,
        },
        extra_set_base: 4,
        extra_sets: 2,
    }
}

#[test]
fn stable_buffer_slots_and_reserved_conversion_bindings() {
    let mut allocation = BindingAllocator::new(policy());
    assert_eq!(
        allocation.constant_buffer(Stage::Vertex, 3, false).unwrap(),
        Binding { set: 0, binding: 4 }
    );
    assert_eq!(
        allocation
            .constant_buffer(Stage::Fragment, 3, false)
            .unwrap(),
        Binding {
            set: 0,
            binding: 22
        }
    );
    assert_eq!(
        allocation
            .storage_buffer(Stage::Geometry, 2, true, true)
            .unwrap(),
        Binding {
            set: 1,
            binding: 41
        }
    );
    assert_eq!(
        allocation
            .constant_buffer(Stage::TessellationControl, 0, true)
            .unwrap(),
        Binding {
            set: 0,
            binding: 56
        }
    );
    assert_eq!(
        allocation
            .constant_buffer(Stage::TessellationEvaluation, 0, false)
            .unwrap(),
        Binding {
            set: 0,
            binding: 73
        }
    );
    assert_eq!(
        allocation
            .storage_buffer(Stage::Compute, 0, false, false)
            .unwrap(),
        Binding { set: 1, binding: 0 }
    );
}

#[test]
fn static_texture_and_array_lanes_share_binding_counters() {
    let mut allocation = BindingAllocator::new(policy());
    assert_eq!(
        allocation.texture(Stage::Vertex, 1, false, false).unwrap(),
        Binding { set: 2, binding: 0 }
    );
    assert_eq!(
        allocation.texture(Stage::Vertex, 1, true, false).unwrap(),
        Binding {
            set: 2,
            binding: 33
        }
    );
    assert_eq!(
        allocation
            .texture(Stage::Fragment, 1, false, false)
            .unwrap(),
        Binding {
            set: 2,
            binding: 64
        }
    );
    assert_eq!(
        allocation
            .texture(Stage::Geometry, 4, false, false)
            .unwrap(),
        Binding {
            set: 2,
            binding: 320
        }
    );
    assert_eq!(
        allocation
            .texture(Stage::Fragment, 7, false, false)
            .unwrap(),
        Binding {
            set: 2,
            binding: 321
        }
    );
    assert_eq!(
        allocation.image(Stage::Fragment, 1, true).unwrap(),
        Binding {
            set: 3,
            binding: 24
        }
    );
    assert_eq!(
        allocation.image(Stage::Vertex, 2, false).unwrap(),
        Binding {
            set: 3,
            binding: 80
        }
    );
    assert_eq!(allocation.extra_set(), Some(4));
    assert_eq!(allocation.extra_set(), Some(5));
    assert_eq!(allocation.extra_set(), None);
}
