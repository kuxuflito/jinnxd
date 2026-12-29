use super::{Event, NvDriver, control_gpu::GpuModel, wire::*};
use jinnxd_kernel::service_host::HostedServer;
use std::sync::Weak;

/// Most syncpoint increments a Switch 2 submission may ask the driver to
/// append; a larger value fails with BadValue.
const MAXIMUM_APPENDED_INCREMENTS: u32 = 1024;
/// The channel event Switch 2 NVN queries with the three Switch ones and
/// waits on with its syncpoint events; nothing signals it.
const SWITCH2_EVENT: u32 = 7;
use crate::nv::IoctlBuffer;
use jinnxd_gpu::{ChannelId, SyncpointError};
use jinnxd_ipc::ServiceFault;
use jinnxd_kernel::RetainedProcessMemory;
pub(super) struct Channel {
    pub id: ChannelId,
    syncpoint: u32,
    events: Vec<Event>,
    closed: bool,
    timeout: u32,
    submit_timeout: u32,
    timeslice: u32,
    host_context: Option<u64>,
    /// The GPU of the session that opened the channel.
    model: GpuModel,
}
impl Channel {
    pub fn new(
        driver: &NvDriver,
        server: &Weak<HostedServer>,
        memory: RetainedProcessMemory,
        owner: u64,
        path: &str,
        model: GpuModel,
    ) -> Result<Self, ServiceFault> {
        let gpu = path == "/dev/nvhost-gpu";
        // A Switch 2 program writes a command buffer after it submits it and
        // gates it with a semaphore acquire, so its entries are read as they
        // run.
        let fetch = match model {
            GpuModel::Ga10f => jinnxd_gpu::EntryFetch::Dispatch,
            _ => jinnxd_gpu::EntryFetch::Submission,
        };
        let id = driver
            .runtime
            .open_channel(memory.clone(), fetch)
            .map_err(|e| ServiceFault::Native(Box::new(e)))?;
        let syncpoint = match driver.runtime.channel_syncpoint(id) {
            Ok(point) => point,
            Err(error) => {
                let _ = driver.runtime.close_channel(id);
                return Err(ServiceFault::Native(Box::new(error)));
            }
        };
        // The runtime opens the channel on syncpoint 0 when none is free.
        if syncpoint == 0 {
            log_syncpoint_exhausted();
        }
        if let Err(error) = driver.update_min(syncpoint) {
            let _ = driver.runtime.close_channel(id);
            return Err(error);
        }
        let host = match super::server(server) {
            Ok(host) => host,
            Err(error) => {
                let _ = driver.runtime.close_channel(id);
                return Err(error);
            }
        };
        let count = match (gpu, model) {
            (false, _) => 0,
            (true, GpuModel::Gm20b) => 3,
            (true, GpuModel::Ga10f) => 4,
        };
        let mut events = Vec::with_capacity(count);
        for _ in 0..count {
            match Event::new(&host) {
                Ok(event) => events.push(event),
                Err(error) => {
                    for event in &mut events {
                        let _ = event.close(&host);
                    }
                    let _ = driver.runtime.close_channel(id);
                    return Err(error);
                }
            }
        }
        let host_context = if let Some(endpoint) = &driver.host1x {
            match endpoint.open(path, memory, owner) {
                Ok(context) => Some(context),
                Err(error) => {
                    for event in &mut events {
                        let _ = event.close(&host);
                    }
                    let _ = driver.runtime.close_channel(id);
                    return Err(error);
                }
            }
        } else {
            None
        };
        Ok(Self {
            id,
            syncpoint,
            events,
            closed: false,
            timeout: 3000,
            submit_timeout: 0,
            timeslice: 0,
            host_context,
            model,
        })
    }
    pub fn query_event(&self, id: u32) -> Result<Option<u32>, ServiceFault> {
        if self.events.is_empty() {
            return Err(fault("NV query event is not implemented"));
        }
        // Events 1 to 3 come first; the Switch 2 event follows them.
        let index = match id {
            1..=3 => id - 1,
            SWITCH2_EVENT if matches!(self.model, GpuModel::Ga10f) => 3,
            _ => return Ok(None),
        };
        Ok(self
            .events
            .get(index as usize)
            .map(|e| e.handle)
            .filter(|&h| h != 0))
    }
    pub(super) fn close(
        &mut self,
        driver: &NvDriver,
        server: &Weak<HostedServer>,
    ) -> Result<(), ServiceFault> {
        if self.closed {
            return Ok(());
        }
        if let Some(context) = self.host_context.take() {
            driver.host1x.as_ref().unwrap().close(context)?;
        }
        if let Some(host) = server.upgrade() {
            for event in &mut self.events {
                event.close(&host)?;
            }
        }
        // Syncpoint zero is released without refreshing its minimum.
        if self.syncpoint != 0 {
            driver.update_min(self.syncpoint)?;
        }
        driver
            .runtime
            .close_channel(self.id)
            .map_err(|e| ServiceFault::Native(Box::new(e)))?;
        self.closed = true;
        Ok(())
    }
    pub fn ioctl(
        &mut self,
        driver: &NvDriver,
        command: Ioctl,
        a: &mut IoctlBuffer<'_>,
        inline: &IoctlBuffer<'_>,
        variant: u32,
    ) -> Result<u32, ServiceFault> {
        let size = match (command.magic(), command.number()) {
            (0, 2 | 3) => 8,
            (0, 7) | (0x48, 1 | 3 | 13 | 29 | 32) => 4,
            (0x48, 8 | 12 | 27) => 24,
            (0x48, 9 | 11) => 16,
            (0x48, 24 | 26) => 32,
            (0x47, 20) | (0x48, 31) => 8,
            _ => 0,
        };
        require_size(a, size)?;
        if variant == 11 {
            if self.events.is_empty() {
                return Err(fault("NV ioctl is not implemented"));
            }
            // This command takes every entry in the inline buffer
            // and ignores the header's entry count.
            if command.magic() == 0x48 && command.number() == 0x1b {
                return self.submit(driver, a, inline, 0, inline.len() / 8);
            }
            return Err(fault("NV ioctl is not implemented"));
        }
        if variant != 1 {
            return Err(fault("NV ioctl is not implemented"));
        }
        if command.magic() == 0 && matches!(command.number(), 1 | 9 | 10) {
            let context = self
                .host_context
                .ok_or_else(|| fault("Host1x context is unavailable"))?;
            return driver
                .host1x
                .as_ref()
                .unwrap()
                .ioctl(driver, context, command.0, a);
        }
        match (command.magic(), command.number()) {
            (0, 2) => {
                let parameter = u32_at(a, 0)?;
                if parameter >= 16 {
                    return Ok(11);
                }
                let mut points = driver.module_syncpoints.lock().unwrap();
                let point = &mut points[parameter as usize];
                if *point == 0 {
                    *point = match driver.runtime.syncpoints().allocate(false) {
                        Ok(id) => id,
                        // Keep zero and retry on the next request.
                        Err(SyncpointError::Exhausted) => {
                            log_syncpoint_exhausted();
                            0
                        }
                        Err(error) => return Err(ServiceFault::Native(Box::new(error))),
                    };
                }
                let point = *point;
                put32(a, 4, point)?;
                Ok(if point == 0 { 5 } else { 0 })
            }
            (0, 3) => {
                let _ = u32_at(a, 0)?;
                put32(a, 4, 0)?;
                crate::stub!(class "ServiceNv", "GetWaitBase");
                Ok(0)
            }
            // A Switch 2 channel ioctl with one u32, sent at creation when
            // the interface versions allow it; its meaning is undocumented
            // and nothing reads it.
            (0x48, 32) if matches!(self.model, GpuModel::Ga10f) => {
                crate::stub!(class "ServiceNv", "Channel32", "value" = u32_at(a, 0)?);
                Ok(0)
            }
            // A Switch 2 channel ioctl with two u32s, which nn::gpu derives
            // from its channel options and sends when the interface versions
            // allow it; it reads only the result. Its meaning is
            // undocumented, and the reference implementations accept it.
            (0x48, 31) if matches!(self.model, GpuModel::Ga10f) => {
                crate::stub!(
                    class "ServiceNv",
                    "Channel31",
                    "first" = u32_at(a, 0)?,
                    "second" = u32_at(a, 4)?
                );
                Ok(0)
            }
            (0, 7) => {
                self.submit_timeout = u32_at(a, 0)?;
                crate::stub!(class "ServiceNv", "SetSubmitTimeout");
                Ok(0)
            }
            (0x48, 1) => {
                let _ = u32_at(a, 0)?;
                crate::stub!(class "ServiceNv", "SetNvMapFd");
                Ok(0)
            }
            (0x48, 3) => {
                self.timeout = u32_at(a, 0)?;
                crate::stub!(class "ServiceNv", "SetTimeout");
                Ok(0)
            }
            (0x48, 8) => {
                let (mut header, count) = read_gpfifo_header(a)?;
                self.submit(
                    driver,
                    &mut IoctlBuffer::from_bytes(&mut header),
                    a,
                    24,
                    count,
                )
            }
            (0x48, 9) => {
                crate::stub!(class "ServiceNv", "AllocObjCtx");
                Ok(0)
            }
            (0x48, 11) => {
                crate::stub!(class "ServiceNv", "ZcullBind");
                Ok(0)
            }
            (0x48, 12) => {
                crate::stub!(class "ServiceNv", "SetErrorNotifier");
                Ok(0)
            }
            (0x47, 20) => {
                crate::stub!(class "ServiceNv", "SetUserData");
                Ok(0)
            }
            (0x48, 13) => {
                self.timeslice = match u32_at(a, 0)? {
                    50 => 1300,
                    100 => 2600,
                    150 => 5200,
                    _ => return Ok(11),
                };
                crate::stub!(class "ServiceNv", "SetPriority");
                Ok(0)
            }
            (0x48, 24) | (0x48, 26) => {
                put32(a, 12, self.syncpoint)?;
                let value = driver.update_min(self.syncpoint)?;
                put32(a, 16, value)?;
                crate::stub!(
                    class "ServiceNv",
                    if command.number() == 24 {
                        "AllocGpfifoEx"
                    } else {
                        "AllocGpfifoEx2"
                    }
                );
                Ok(0)
            }
            (0x48, 29) => {
                let value = u32_at(a, 0)?;
                if !(1000..=50000).contains(&value) {
                    return Ok(11);
                }
                self.timeslice = value;
                crate::stub!(class "ServiceNv", "SetTimeslice");
                Ok(0)
            }
            _ => Err(fault("NV ioctl is not implemented")),
        }
    }
    /// Submits every 8-byte GPFIFO entry in `entries`; trailing bytes short of
    /// an entry are ignored.
    fn submit(
        &self,
        driver: &NvDriver,
        a: &mut IoctlBuffer<'_>,
        entries: &IoctlBuffer<'_>,
        offset: usize,
        count: usize,
    ) -> Result<u32, ServiceFault> {
        let flags = u32_at(a, 12)?;
        let point = u32_at(a, 16)?;
        let value = u32_at(a, 20)?;
        if flags & 1 != 0 && flags & 0x100 != 0 {
            return Ok(11);
        }
        let mut before = Vec::new();
        let mut after = Vec::new();
        if flags & 1 != 0 && !driver.syncpoint_expired(point, value)? {
            before.extend_from_slice(&[0x2001001c, value, 0x2001001d, (point << 8) | 0x10]);
        }
        let increment = if flags & 2 != 0 { 2u32 } else { 0 }.wrapping_add(if flags & 0x100 != 0 {
            value
        } else {
            0
        });
        if flags & 2 != 0 {
            if flags & 0x10 == 0 {
                after.extend_from_slice(&[0x2001001e, 0]);
            }
            after.extend_from_slice(&[
                0x2001001c,
                0,
                0x2001001d,
                (self.syncpoint << 8) | 1,
                0x2001001d,
                (self.syncpoint << 8) | 1,
            ]);
        }
        // A Switch 2 GPU has no syncpoint methods for the program to
        // increment the channel's syncpoint by the value it reserves, so the
        // driver appends the increments after the entries.
        if flags & 0x100 != 0 && matches!(self.model, GpuModel::Ga10f) {
            if value > MAXIMUM_APPENDED_INCREMENTS {
                return Ok(11);
            }
            if flags & 0x10 == 0 {
                after.extend_from_slice(&[0x2001001e, 0]);
            }
            after.extend_from_slice(&[0x2001001c, 0]);
            for _ in 0..value {
                after.extend_from_slice(&[0x2001001d, (self.syncpoint << 8) | 1]);
            }
        }
        // The increment count is signed; a
        // negative count reserves nothing and yields fence 0.
        let negative = (increment as i32) < 0;
        // Write the fence before reading the entries, so an
        // inline entry that aliases bytes 16..24 reads the fence. The runtime
        // reserves the increments only once it accepts the submission, so a
        // refused submission reserves nothing and the fence written first is
        // the predicted maximum. All guest nvdrv requests share one serialized
        // Nv owner, including Host1x Submit. Channel points are not client-managed,
        // so CPU increments cannot change their maximum between these steps.
        let predicted = if negative {
            0
        } else {
            driver
                .runtime
                .syncpoints()
                .max_value(self.syncpoint)
                .map_err(|error| ServiceFault::Native(Box::new(error)))?
                .wrapping_add(increment)
        };
        put32(a, 16, self.syncpoint)?;
        put32(a, 20, predicted)?;
        let reserved = driver
            .runtime
            .submit_gpfifo_with_host_words(
                self.id,
                &before,
                (0..count).map(|index| u64_at(entries, offset + index * 8).map_err(SubmitError)),
                &after,
                if negative { 0 } else { increment },
            )
            .map_err(|error: SubmitError| error.0);
        let reserved = match reserved {
            Ok(reserved) => reserved,
            Err(error) => {
                // A refused submission reports no fence: restore the guest's
                // bytes, which a direct argument view has already changed.
                put32(a, 16, point)?;
                put32(a, 20, value)?;
                return Err(error);
            }
        };
        if !negative && reserved != predicted {
            // Defensive copyout for external callers driving the runtime
            // concurrently: report the accepted maximum. An aliasing entry
            // already read the prediction; this does not provide concurrent
            // alias parity beyond the serialized guest Nv owner.
            put32(a, 20, reserved)?;
        }
        put32(a, 12, 0)?;
        Ok(0)
    }
}
// The non-inline command selects its live entry array from one captured header.
fn read_gpfifo_header(
    arguments: &(impl super::buffer::Bytes + ?Sized),
) -> Result<([u8; 24], usize), ServiceFault> {
    let mut header = [0; 24];
    arguments.read(0, &mut header)?;
    let count = u32_at(&header, 8)? as i32;
    if count < 0 {
        return Err(fault("negative NV GPFIFO entry count"));
    }
    let count = count as usize;
    require_size(arguments, header.len() + count * 8)?;
    Ok((header, count))
}

/// Reports that every syncpoint is assigned.
fn log_syncpoint_exhausted() {
    log::error!(target: "ServiceNv", "AllocateSyncpoint: Cannot allocate a new syncpoint!");
}

struct SubmitError(ServiceFault);
impl From<jinnxd_gpu::ChannelError> for SubmitError {
    fn from(error: jinnxd_gpu::ChannelError) -> Self {
        Self(ServiceFault::Native(Box::new(error)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nv::buffer::Bytes;
    use std::cell::Cell;

    struct ChangingHeader {
        count: Cell<u32>,
        reads: Cell<usize>,
    }
    impl Bytes for ChangingHeader {
        fn len(&self) -> usize {
            32
        }
        fn read(&self, offset: usize, output: &mut [u8]) -> Result<(), ServiceFault> {
            let mut bytes = [0; 32];
            bytes[8..12].copy_from_slice(&self.count.replace(0).to_le_bytes());
            self.reads.set(self.reads.get() + 1);
            bytes.read(offset, output)
        }
        fn write(&mut self, _: usize, _: &[u8]) -> Result<(), ServiceFault> {
            panic!("header admission must not write its source")
        }
    }

    #[test]
    fn non_inline_entry_count_comes_from_the_captured_header() {
        let source = ChangingHeader {
            count: Cell::new(1),
            reads: Cell::new(0),
        };
        let (header, count) = read_gpfifo_header(&source).unwrap();
        assert_eq!(count, 1);
        assert_eq!(u32_at(&header, 8).unwrap(), 1);
        assert_eq!(source.count.get(), 0);
        assert_eq!(source.reads.get(), 1);
    }
}
