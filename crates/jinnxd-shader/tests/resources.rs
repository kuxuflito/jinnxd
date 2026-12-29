use crate::{
    BankReads, Binding, BindingAllocator, BindingLimits, BindingPolicy, BufferDescriptor,
    CaptureError, MemoryAllocation, ResourceCapture, ResourceError, ResourceRegistry, Stage,
    TextureKey, TextureOperation, TextureRequest, TextureShape, TextureState, TransformFeedback,
};
use rspirv::spirv::{Dim, ImageFormat};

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
fn observation(key: TextureKey) -> ResourceCapture {
    ResourceCapture::capture(
        0,
        false,
        &[None; 18],
        0,
        0,
        &[(
            key,
            TextureState {
                dimension: Dim::Dim2D,
                array: false,
                multisample: false,
                shadow: false,
                format: ImageFormat::R32ui,
                normalized_coordinates: true,
            },
        )],
        TransformFeedback::Disabled,
    )
    .unwrap()
}
fn request(key: TextureKey, operation: TextureOperation, dimension: Dim) -> TextureRequest {
    TextureRequest {
        key,
        operation,
        shape: Some(TextureShape {
            dimension,
            array: false,
            multisample: false,
            shadow: false,
        }),
        format: ImageFormat::Unknown,
        array_length: 1,
        separate: false,
        integer_coordinates: false,
        queries_coordinate_normalization: true,
        coherent: false,
        comparison: false,
    }
}

#[test]
fn required_registration_capture_precedes_binding_allocation() {
    let key = TextureKey {
        constant_buffer_slot: -1,
        handle: 12,
    };
    let missing = ResourceCapture::capture(
        0,
        false,
        &[None; 18],
        0,
        0,
        &[],
        TransformFeedback::Disabled,
    )
    .unwrap();
    let mut allocator = BindingAllocator::new(policy());
    let mut registry = ResourceRegistry::new(Stage::Fragment, false, false);
    assert_eq!(
        registry.texture(
            &missing,
            &mut allocator,
            request(key, TextureOperation::Sample, Dim::Dim2D)
        ),
        Err(ResourceError::Capture(CaptureError::MissingTexture(key)))
    );
    let binding = registry
        .texture(
            &observation(key),
            &mut allocator,
            request(key, TextureOperation::Sample, Dim::Dim2D),
        )
        .unwrap();
    assert_eq!(
        binding,
        Binding {
            set: 2,
            binding: 64
        }
    );
}

#[test]
fn image_access_requirements_merge_without_rebinding() {
    let key = TextureKey {
        constant_buffer_slot: -1,
        handle: 0,
    };
    let capture = observation(key);
    let mut allocator = BindingAllocator::new(policy());
    let mut registry = ResourceRegistry::new(Stage::Compute, false, false);
    let mut add = |operation| {
        registry
            .texture(
                &capture,
                &mut allocator,
                TextureRequest {
                    format: ImageFormat::R32ui,
                    ..request(key, operation, Dim::Dim2D)
                },
            )
            .unwrap()
    };
    let load = add(TextureOperation::ImageLoad);
    assert_eq!(load, add(TextureOperation::ImageStore));
    assert_eq!(load, add(TextureOperation::ImageAtomic));
    let descriptors = registry.image_descriptors(true);
    assert_eq!(descriptors.len(), 1);
    let descriptor = descriptors[0];
    assert_eq!(descriptor.binding, load);
    assert!(descriptor.usage.image_load);
    assert!(descriptor.usage.image_store);
    assert!(descriptor.usage.image_atomic);
    assert!(descriptor.usage.resolution_scale_unsupported);

    let mut registry = ResourceRegistry::new(Stage::Compute, false, false);
    registry
        .texture(
            &capture,
            &mut allocator,
            request(key, TextureOperation::Sample, Dim::Dim2D),
        )
        .unwrap();
    let sampled = registry.texture_descriptors(true)[0];
    assert!(!sampled.usage.image_load);
    assert!(!sampled.usage.image_store);
    assert!(!sampled.usage.image_atomic);
}

#[test]
fn storage_capacity_and_used_buffers_match_guest_metadata() {
    let mut allocator = BindingAllocator::new(policy());
    let mut registry = ResourceRegistry::new(Stage::Compute, false, false);
    registry.constant_buffer(&mut allocator, 7).unwrap();
    registry.read_constant(&mut allocator, 3, Some(0)).unwrap();
    assert_eq!(
        registry.constant_buffer_descriptors(),
        [BufferDescriptor {
            binding: Binding { set: 0, binding: 4 },
            slot: 3,
            constant_buffer_slot: 0,
            constant_buffer_offset: 0,
            write: false,
            reads: BankReads {
                known_extent: 4,
                computed: false,
            },
        }]
    );
    for index in 0..16 {
        assert_eq!(
            registry
                .storage_buffer(&mut allocator, 2, index * 16, false)
                .unwrap(),
            Some(Binding {
                set: 1,
                binding: index as u32
            })
        );
    }
    assert_eq!(
        registry
            .storage_buffer(&mut allocator, 2, 256, true)
            .unwrap(),
        None
    );
    assert_eq!(
        registry
            .storage_buffer(&mut allocator, 2, 32, true)
            .unwrap(),
        Some(Binding { set: 1, binding: 2 })
    );
    let descriptors = registry.storage_buffer_descriptors();
    assert_eq!(descriptors.len(), 16);
    assert!(descriptors[2].write);
    assert!(!descriptors[1].write);
    assert_eq!(descriptors[2].constant_buffer_slot, 2);
    assert_eq!(descriptors[2].constant_buffer_offset, 32);
    assert_eq!(
        registry.constant_buffer(&mut allocator, 18),
        Err(ResourceError::InvalidConstantBuffer(18))
    );
}

#[test]
fn memory_usage_keeps_fallback_sizes_and_definition_lifetimes() {
    let mut registry = ResourceRegistry::new(Stage::Compute, false, false);
    assert_eq!(registry.local_memory(0, true), Some(0));
    assert_eq!(registry.local_memory(10, true), Some(1));
    assert_eq!(registry.local_memory(0, false), None);
    assert_eq!(
        registry.local_memories(),
        &[
            MemoryAllocation { id: 0, words: 32 },
            MemoryAllocation { id: 1, words: 3 }
        ]
    );
}
