//! `nvhost-tsg-gpu`: a Switch 2 task scheduling group, the channels the GPU
//! schedules together. Its ioctls follow the nvgpu TSG UAPI (magic `T`).
use super::{Kind, NvDriver, wire::*};
use crate::nv::IoctlBuffer;
use jinnxd_ipc::ServiceFault;

/// A group validates the channels bound to it; nothing reads the binding.
pub(super) struct TaskSchedulingGroup;

/// `BIND_CHANNEL_EX {s32 channel, u32 subcontext, u8 reserved[16]}`.
struct BindChannelEx {
    channel: i32,
}
impl BindChannelEx {
    const SIZE: usize = 24;
    fn decode(a: &IoctlBuffer<'_>) -> Result<Self, ServiceFault> {
        require_size(a, Self::SIZE)?;
        Ok(Self {
            channel: u32_at(a, 0)? as i32,
        })
    }
}

impl TaskSchedulingGroup {
    /// Serves an ioctl on the group's descriptor `fd`, which `owner` opened.
    pub(super) fn ioctl(
        &mut self,
        driver: &NvDriver,
        command: Ioctl,
        a: &mut IoctlBuffer<'_>,
        variant: u32,
        fd: i32,
        owner: u64,
    ) -> Result<u32, ServiceFault> {
        if command.magic() != 0x54 || variant != 1 {
            return Err(fault("NV ioctl is not implemented"));
        }
        match command.number() {
            11 => {
                let request = BindChannelEx::decode(a)?;
                check_channel(driver, request.channel, fd, owner)
            }
            // `UNBIND_CHANNEL {s32 channel}`.
            2 => {
                require_size(a, 4)?;
                check_channel(driver, u32_at(a, 0)? as i32, fd, owner)
            }
            // A u32 (1024 in Mario Kart World) whose meaning is
            // undocumented; nothing reads it and the reply keeps it.
            8 => {
                require_size(a, 4)?;
                crate::stub!(class "ServiceNv", "Tsg8", "value" = u32_at(a, 0)?);
                Ok(0)
            }
            _ => Err(fault("NV ioctl is not implemented")),
        }
    }
}

/// Checks that `channel` is a channel descriptor of `owner`: the result of
/// a failed lookup, or 0. The group's own device, `group`, is locked while
/// this runs, so its descriptor is rejected before any device lock is taken.
fn check_channel(
    driver: &NvDriver,
    channel: i32,
    group: i32,
    owner: u64,
) -> Result<u32, ServiceFault> {
    if channel == group {
        return Err(fault("invalid channel for NV TSG binding"));
    }
    let device = match driver.lookup(channel, owner) {
        Ok(device) => device,
        Err(result) => return Ok(result),
    };
    if !matches!(*device.kind.lock().unwrap(), Kind::Channel(_)) {
        return Err(fault("invalid channel for NV TSG binding"));
    }
    Ok(0)
}

#[cfg(test)]
mod tests {
    use crate::audio_receiver_fixture::{Receiver, session};
    use crate::nv::{NvDriver, NvService};
    use jinnxd_ipc::DispatchOutcome;
    use jinnxd_memory::GuestMemory;

    /// Binding a group to its own descriptor fails instead of locking the
    /// group's device twice.
    #[test]
    fn binding_a_group_to_itself_fails_instead_of_deadlocking() {
        let mut r = Receiver::new();
        let (runtime, _queue) = jinnxd_gpu::GpuRuntime::new();
        let driver = NvDriver::new(runtime, &r.server);
        let mut s = session(NvService::for_process(
            driver,
            r.process.id,
            r.memory.clone(),
        ));
        let path = b"/dev/nvhost-tsg-gpu";
        let address = r.heap + 0x1000;
        r.memory.write(address, path).unwrap();
        let reply = r.call(&mut s, 0, &[], &[], &[(address, path.len() as u64)], &[]);
        let fd = i32::from_le_bytes(reply.data[..4].try_into().unwrap());
        assert!(fd > 0);

        let mut args = [0u8; 24];
        args[..4].copy_from_slice(&fd.to_le_bytes());
        let address = r.heap + 0x2000;
        r.memory.write(address, &args).unwrap();
        let bind_channel_ex = 0xc000_0000 | (24 << 16) | (0x54 << 8) | 11u32;
        let data = [fd.to_le_bytes(), bind_channel_ex.to_le_bytes()].concat();
        let buffer = [(address, args.len() as u64)];
        let outcome = r.dispatch(&mut s, 1, &data, &[], &buffer, &buffer);
        assert!(matches!(outcome, DispatchOutcome::Fault(_)));
    }
}
