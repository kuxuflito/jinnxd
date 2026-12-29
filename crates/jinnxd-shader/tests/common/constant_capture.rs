use jinnxd_shader::{BindingLimits, BindingPolicy, ResourceCapture, TransformFeedback};

pub fn resources(mask: u32) -> ResourceCapture {
    ResourceCapture::capture(
        mask,
        false,
        &[None; 18],
        0,
        0,
        &[],
        TransformFeedback::Disabled,
    )
    .unwrap()
}

pub fn policy() -> BindingPolicy {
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

pub fn memory(slot: u8, word: u32) -> u32 {
    0x80ff_7f01 ^ (u32::from(slot) << 24) ^ word.wrapping_mul(0x1020_4081)
}
