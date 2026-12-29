use super::{MapHandle, Maps, wire::*};
use crate::nv::IoctlBuffer;
use jinnxd_ipc::ServiceFault;
pub(super) fn ioctl(
    maps: &mut Maps,
    command: Ioctl,
    a: &mut IoctlBuffer<'_>,
) -> Result<u32, ServiceFault> {
    if command.magic() != 1 {
        return Err(fault("NV ioctl is not implemented"));
    }
    let size = match command.number() {
        1 | 3 | 14 => 8,
        4 => 32,
        5 => 24,
        9 => 12,
        _ => 0,
    };
    require_size(a, size)?;
    match command.number() {
        1 => {
            let size = u32_at(a, 0)?;
            if size == 0 {
                log::warn!(target: "ServiceNv", "Create: Invalid size 0x{size:08x}!");
                return Ok(11);
            }
            let size = size.wrapping_add(0xfff) & !0xfff;
            maps.next = maps
                .next
                .checked_add(4)
                .filter(|&id| id != 0)
                .ok_or_else(|| fault("nvmap ID overflow"))?;
            maps.handles.insert(
                maps.next,
                MapHandle {
                    size,
                    refs: 1,
                    ..MapHandle::default()
                },
            );
            put32(a, 4, maps.next)?;
            log::debug!(
                target: "ServiceNv",
                "Create: Created map {} with size 0x{size:08x}!",
                maps.next as i32
            );
            Ok(0)
        }
        3 => {
            let id = u32_at(a, 0)?;
            let Some(map) = maps.handles.get_mut(&id) else {
                invalid_handle("FromId", u32_at(a, 4)?);
                return Ok(11);
            };
            map.refs += 1;
            put32(a, 4, id)?;
            Ok(0)
        }
        4 => {
            let id = u32_at(a, 0)?;
            let align = u32_at(a, 12)?;
            let kind = u64_at(a, 16)? as u8;
            let address = u64_at(a, 24)?;
            let Some(map) = maps.handles.get_mut(&id) else {
                invalid_handle("Alloc", id);
                return Ok(11);
            };
            if align & align.wrapping_sub(1) != 0 {
                log::warn!(target: "ServiceNv", "Alloc: Invalid alignment 0x{align:08x}!");
                return Ok(11);
            }
            let align = align.max(0x1000);
            put32(a, 12, align)?;
            if !map.allocated {
                map.allocated = true;
                map.align = align;
                map.kind = kind;
                if address == 0 {
                    return Ok(6);
                }
                map.address = address;
            }
            Ok(0)
        }
        5 => {
            let id = u32_at(a, 0)?;
            let Some(map) = maps.handles.get_mut(&id) else {
                invalid_handle("Free", id);
                return Ok(11);
            };
            map.refs -= 1;
            let dead = map.refs <= 0;
            put64(a, 8, if dead { map.address } else { 0 })?;
            put32(a, 16, map.size)?;
            put32(a, 20, u32::from(!dead))?;
            if dead {
                maps.handles.remove(&id);
                log_deleted(id);
            }
            Ok(0)
        }
        9 => {
            let id = u32_at(a, 0)?;
            let Some(map) = maps.handles.get(&id) else {
                invalid_handle("Param", id);
                return Ok(11);
            };
            let value = match u32_at(a, 4)? {
                1 => map.size,
                2 => map.align,
                4 => 0x40000000,
                5 => map.kind as u32,
                6 => 0,
                _ => return Ok(11),
            };
            put32(a, 8, value)?;
            Ok(0)
        }
        14 => {
            let id = u32_at(a, 4)?;
            if !maps.handles.contains_key(&id) {
                invalid_handle("GetId", id);
                return Ok(11);
            }
            put32(a, 0, id)?;
            Ok(0)
        }
        2 | 6 | 7 | 8 | 10 | 12 | 13 | 15 | 16 | 17 => Ok(2),
        _ => Err(fault("NV ioctl is not implemented")),
    }
}
fn invalid_handle(caller: &str, handle: u32) {
    log::warn!(target: "ServiceNv", "{caller}: Invalid handle 0x{handle:08x}!");
}
/// Logs removal of a map after its last reference is released.
pub(super) fn log_deleted(handle: u32) {
    log::debug!(target: "ServiceNv", "DecrementMapRefCount: Deleted map {}!", handle as i32);
}
