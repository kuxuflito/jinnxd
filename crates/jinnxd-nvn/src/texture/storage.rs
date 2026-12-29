//! Texture storage classes, from the bound build's storage-class request
//! (`storage_class::StorageClassRequest`). The host treats device compression as enabled; an absent
//! reply remains unsupported.
use super::{BLOCK_LINEAR_ALIGNMENT, Description, Driver, TARGET_BUFFER, formats, guest};
use crate::{
    device, entries,
    release::{
        BoundRelease,
        family::TextureStorage,
        storage_class::{StorageClassRequest, StorageKinds},
    },
    unsupported::unsupported,
};
use jinnxd_cpu::guest::{HostCall, HostCallFailed};

const CLASS_BASE: u32 = 0x100;
const DEVICE_TYPED_STORAGE: u32 = 1 << 16;
const DISPLAY: u32 = 1;

fn public_class(
    call: &HostCall<'_>,
    driver: &Driver,
    builder: u64,
    description: &Description,
    request: &StorageClassRequest,
    kind: u8,
) -> guest::Result<u32> {
    if request.kind == StorageKinds::Ampere {
        if description.target != TARGET_BUFFER
            && description.flags & request.pitch_flags == 0
            && device::builder_device_flags(call, driver, builder + u64::from(super::DEVICE))?
                & DEVICE_TYPED_STORAGE
                != 0
        {
            return Ok(0x300 | u32::from(kind));
        }
        if kind == request.pitch_class {
            return Ok(CLASS_BASE);
        }
    }
    Ok(CLASS_BASE | u32::from(kind))
}

/// The bound release's storage-class request and the alignment of compressible storage, the
/// device's answer to item 58.
#[derive(Clone, Copy)]
pub(super) struct Rules<'a> {
    pub(super) layout: TextureStorage,
    release: &'a BoundRelease,
}
/// The storage rules of `release`.
pub(super) fn rules(release: &BoundRelease) -> Rules<'_> {
    Rules {
        layout: release.build.texture_storage,
        release,
    }
}

#[cold]
pub(super) fn missing(call: &mut HostCall<'_>, what: impl Into<String>) -> HostCallFailed {
    call.fail(unsupported(entries::name(call.data() as usize), what))
}
#[cold]
pub(super) fn missing_layout(call: &mut HostCall<'_>, description: &Description) -> HostCallFailed {
    missing(call, format!("texture storage layout ({description:?})"))
}

/// Whether `description` takes pitch storage, whose class needs no request.
fn pitch_storage(request: &StorageClassRequest, description: &Description) -> bool {
    description.target == TARGET_BUFFER || description.flags & request.pitch_flags != 0
}

pub(super) fn class(
    call: &mut HostCall<'_>,
    request: &StorageClassRequest,
    description: &Description,
) -> guest::Result<u8> {
    if pitch_storage(request, description) {
        return Ok(request.pitch_class);
    }
    let multisample_target = matches!(
        description.target,
        super::TARGET_2D_MULTISAMPLE | super::TARGET_2D_MULTISAMPLE_ARRAY
    );
    let word = request
        .sample_words
        .get(description.samples as usize)
        .copied()
        .unwrap_or(request.sample_word_fallback)
        .filter(|_| !multisample_target || description.samples != 0)
        .ok_or_else(|| missing(call, "multisampled texture storage class"))?;
    if description.flags & request.unread_flags != 0 {
        return Err(missing(
            call,
            "texture storage class with flags whose replies are not read",
        ));
    }
    if description.target > TARGET_BUFFER {
        return Err(missing(call, "texture storage class for this target"));
    }
    request
        .reply(description.format, description.flags, word)
        .ok_or_else(|| missing(call, "unobserved texture storage class request"))
}
/// A texture's storage class and its storage size, rounded as the class requires.
pub(super) fn class_and_size(
    call: &mut HostCall<'_>,
    rules: Rules<'_>,
    description: &Description,
) -> guest::Result<(u8, u64)> {
    let class = class(call, rules.layout.request, description)?;
    let size = super::storage_size(description).ok_or_else(|| missing_layout(call, description))?;
    Ok((class, aligned_size(call, rules, class, size)?))
}

pub(super) fn builder_class(call: &mut HostCall<'_>) -> guest::Result {
    let driver = Driver::enter(call);
    let builder = guest::argument(call, 0);
    let description = super::read_description(call, builder, driver.release().family.gob)?;
    let storage = driver.release().build.texture_storage;
    if pitch_storage(storage.request, &description) && !storage.request.builder_pitch_class_read {
        return Err(missing(
            call,
            "the builder's pitch and buffer storage class",
        ));
    }
    let class = class(call, storage.request, &description)?;
    let public = public_class(call, driver, builder, &description, storage.request, class)?;
    guest::set_result(call, u64::from(public));
    Ok(())
}

pub(super) fn write_class(
    call: &HostCall<'_>,
    driver: &Driver,
    (builder, texture): (u64, u64),
    storage: TextureStorage,
    description: &Description,
    class: u8,
) -> guest::Result {
    let address = texture + storage.class_offset;
    match storage.request.kind {
        StorageKinds::Maxwell => guest::write(call, address, &[class]),
        StorageKinds::Ampere => {
            let public = public_class(call, driver, builder, description, storage.request, class)?;
            guest::write_u32(call, address, public)
        }
    }
}

pub(super) fn texture_class(call: &mut HostCall<'_>) -> guest::Result {
    let driver = Driver::enter(call);
    let storage = driver.release().build.texture_storage;
    super::with_texture(call, |_| ())?;
    let texture = guest::argument(call, 0);
    let address = texture + storage.class_offset;
    let public = match storage.request.kind {
        StorageKinds::Maxwell => {
            let [class] = guest::read_array(call, address)?;
            CLASS_BASE | u32::from(class)
        }
        StorageKinds::Ampere => guest::read_u32(call, address)?,
    };
    guest::set_result(call, u64::from(public));
    Ok(())
}

fn aligned_size(
    call: &mut HostCall<'_>,
    rules: Rules<'_>,
    class: u8,
    size: u64,
) -> guest::Result<u64> {
    if rules.layout.request.kind.plain(class) {
        return Ok(size);
    }
    let alignment = rules.release.kind_alignment;
    size.checked_add(alignment - 1)
        .map(|size| size & !(alignment - 1))
        .ok_or_else(|| missing(call, "texture storage size overflow"))
}

pub(super) fn alignment(
    call: &mut HostCall<'_>,
    rules: Rules<'_>,
    description: &Description,
) -> guest::Result<u64> {
    let request = rules.layout.request;
    let pitch_alignment = request
        .alignments
        .iter()
        .find_map(|&(flag, alignment)| (description.flags & flag != 0).then_some(alignment));
    if request.kind == StorageKinds::Maxwell
        && let Some(alignment) = pitch_alignment
    {
        return Ok(alignment);
    }
    let mut alignment = pitch_alignment.unwrap_or(1);
    if description.target == TARGET_BUFFER {
        let block = formats::block(description.format)
            .ok_or_else(|| missing(call, "buffer texture storage alignment for this format"))?;
        let buffer_alignment = match block.bytes {
            12 => request.twelve_byte_buffer_alignment,
            bytes => u64::from(bytes),
        };
        if request.kind == StorageKinds::Maxwell {
            return Ok(buffer_alignment);
        }
        alignment = alignment.max(buffer_alignment);
    }
    if request.kind == StorageKinds::Ampere && description.flags & DISPLAY != 0 {
        let display_alignment = rules
            .release
            .query_device_information(176)
            .map_err(|error| call.fail(error))?;
        alignment = alignment.max(u64::from(display_alignment));
    }
    if !request.kind.plain(class(call, request, description)?) {
        alignment = alignment.max(rules.release.kind_alignment);
    }
    Ok(if alignment == 1 {
        BLOCK_LINEAR_ALIGNMENT
    } else {
        alignment
    })
}
