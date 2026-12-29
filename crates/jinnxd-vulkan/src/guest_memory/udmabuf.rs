//! Guest DRAM pages as dma-bufs: udmabuf makes a dma-buf of memfd ranges,
//! and Vulkan imports the dma-buf as device memory over the same pages.
use crate::{Device, Error, Result};
use ash::vk;
use std::{
    ops::Range,
    os::fd::{AsRawFd, BorrowedFd, FromRawFd, IntoRawFd, OwnedFd},
};

/// The udmabuf device node.
const DEVICE: &str = "/dev/udmabuf";

/// `struct udmabuf_create_list` of `linux/udmabuf.h`, with its items after
/// it.
#[repr(C)]
struct CreateList {
    flags: u32,
    count: u32,
    items: [CreateItem; super::GUEST_IMPORT_MAX_RANGES],
}

/// `struct udmabuf_create_item` of `linux/udmabuf.h`.
#[repr(C)]
#[derive(Clone, Copy)]
struct CreateItem {
    memfd: u32,
    _pad: u32,
    offset: u64,
    size: u64,
}

/// `UDMABUF_FLAGS_CLOEXEC`: the returned dma-buf closes on exec.
const FLAGS_CLOEXEC: u32 = 1;

/// `UDMABUF_CREATE_LIST`: `_IOW('u', 0x43, struct udmabuf_create_list)`,
/// whose size counts the header only.
const CREATE_LIST: libc::c_ulong = (1 << 30) | (8 << 16) | ((b'u' as libc::c_ulong) << 8) | 0x43;

/// A dma-buf over the ranges of `items`, each a range of its memfd, back to
/// back; at most [`super::GUEST_IMPORT_MAX_RANGES`]. udmabuf takes a reference on
/// the pages, allocating any a memfd does not hold yet.
pub(super) fn create<'a>(
    items: impl ExactSizeIterator<Item = (BorrowedFd<'a>, Range<u64>)>,
) -> Result<OwnedFd> {
    let device = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(DEVICE)
        .map_err(Error::Udmabuf)?;
    let empty = CreateItem {
        memfd: 0,
        _pad: 0,
        offset: 0,
        size: 0,
    };
    let mut list = Box::new(CreateList {
        flags: FLAGS_CLOEXEC,
        count: items.len() as u32,
        items: [empty; super::GUEST_IMPORT_MAX_RANGES],
    });
    for (item, (memfd, range)) in list.items.iter_mut().zip(items) {
        item.memfd = u32::try_from(memfd.as_raw_fd())
            .map_err(|_| Error::Unsupported("memfd descriptor is negative"))?;
        item.offset = range.start;
        item.size = range.end - range.start;
    }
    // SAFETY: `CREATE_LIST` takes a pointer to a `struct
    // udmabuf_create_list` followed by `count` items, which `CreateList`
    // matches in layout with at least `count` items, and only reads it.
    let fd = unsafe { libc::ioctl(device.as_raw_fd(), CREATE_LIST, &*list) };
    if fd < 0 {
        return Err(Error::Udmabuf(std::io::Error::last_os_error()));
    }
    // SAFETY: A successful `UDMABUF_CREATE_LIST` returns a new descriptor
    // that nothing else owns.
    Ok(unsafe { OwnedFd::from_raw_fd(fd) })
}

/// Imports `dma_buf` with `info`, which carries the allocation size and
/// flags, choosing a host-coherent type `requirements` allow.
pub(super) fn import(
    device: &Device,
    api: &ash::khr::external_memory_fd::Device,
    dma_buf: OwnedFd,
    info: vk::MemoryAllocateInfo<'_>,
    requirements: &vk::MemoryRequirements,
) -> Result<(vk::DeviceMemory, u32)> {
    let mut properties = vk::MemoryFdPropertiesKHR::default();
    // SAFETY: The function belongs to this device's enabled extension and
    // `dma_buf` is an open dma-buf descriptor.
    unsafe {
        api.get_memory_fd_properties(
            vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT,
            dma_buf.as_raw_fd(),
            &mut properties,
        )
    }?;
    let kind = super::coherent_type(
        device,
        properties.memory_type_bits & requirements.memory_type_bits,
    )?;
    let mut import = vk::ImportMemoryFdInfoKHR::default()
        .handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT)
        .fd(dma_buf.as_raw_fd());
    let info = info.memory_type_index(kind).push_next(&mut import);
    // SAFETY: The dma-buf covers the allocation size, and its type allows
    // the chosen memory type.
    let memory = unsafe { device.raw.allocate_memory(&info, None) }?;
    // A successful import owns the descriptor.
    let _owned_by_memory: std::os::fd::RawFd = dma_buf.into_raw_fd();
    Ok((memory, kind))
}
