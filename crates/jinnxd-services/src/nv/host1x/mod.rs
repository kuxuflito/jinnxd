//! Host1x media execution reached through the NV channel ioctls.
use crate::nv::IoctlBuffer;
mod memory;
mod nvdec;
mod processor;
use super::{Host1xEndpoint, NvDriver, wire::*};
use jinnxd_gpu::GpuRuntime;
use jinnxd_ipc::ServiceFault;
use jinnxd_kernel::RetainedProcessMemory;
use memory::DeviceMemory;
use processor::Engine;
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
};

struct Process {
    engine: Arc<Engine>,
    free: Mutex<BTreeMap<u64, u64>>,
}
impl Process {
    /// Finds the first fit from the lowest free range and logs allocator traces.
    fn allocate(&self, size: u64) -> Option<u64> {
        const START: u64 = 0x1000;
        let mut free = self.free.lock().unwrap();
        allocator_trace!(
            "GetFreeAddress",
            "Searching for a free address @ 0x{START:X} of size 0x{size:X}."
        );
        let floor = free
            .range(..=START)
            .next_back()
            .map_or(0, |(&start, _)| start);
        allocator_trace!(
            "GetFreeAddress",
            "Target address set to floor of 0x{START:X}; resulted in 0x{floor:X}."
        );
        if floor == 0 {
            let ceiling = free.range(START..).next().map_or(0, |(&start, _)| start);
            allocator_trace!(
                "GetFreeAddress",
                "Target address was invalid, set to ceiling of 0x{START:X}; resulted in 0x{ceiling:X}"
            );
        }
        let mut address = START;
        let mut found = None;
        let mut ranges = free.iter().map(|(&start, &end)| (start, end)).peekable();
        while let Some((start, end)) = ranges.next() {
            if address < start {
                address = start;
                allocator_trace!(
                    "GetFreeAddress",
                    "Reset and aligned address to {address:X}."
                );
            }
            if start.checked_add(size).is_some_and(|last| last <= end) {
                allocator_trace!(
                    "GetFreeAddress",
                    "Found a suitable free address range from 0x{start:X} to 0x{end:X} for 0x{start:X}."
                );
                found = Some((start, end));
                break;
            }
            allocator_trace!(
                "GetFreeAddress",
                "Address requirements exceeded the available space in the target range."
            );
            match ranges.peek() {
                Some((next, _)) => allocator_trace!(
                    "GetFreeAddress",
                    "Moved search to successor range starting at 0x{next:X}."
                ),
                None => allocator_trace!(
                    "GetFreeAddress",
                    "Exiting loop, a full pass has already been completed w/ no suitable free address range."
                ),
            }
        }
        let Some((start, end)) = found else {
            allocator_trace!(
                "GetFreeAddress",
                "No suitable address range found; returning: 0x0."
            );
            return None;
        };
        let last = start.checked_add(size)?;
        // Reject a range whose exclusive end equals 2^32.
        if last > u32::MAX as u64 {
            return None;
        }
        allocator_trace!(
            "AllocateRange",
            "Allocating range from 0x{start:X} to 0x{last:X}."
        );
        free.remove(&start);
        if last < end {
            allocator_trace!(
                "AllocateRange",
                "Created smaller address range from 0x{last:X} to 0x{end:X}."
            );
            free.insert(last, end);
        }
        Some(start)
    }
}
struct Channel {
    process: Arc<Process>,
    memory: RetainedProcessMemory,
    decoder_context: u64,
}
struct Registry {
    next: u64,
    processes: BTreeMap<u64, Arc<Process>>,
    channels: BTreeMap<u64, Channel>,
}
/// A driver-owned process registry. Closing a channel trims its decoder
/// context; the shared SMMU, VIC pools and queues live until the driver exits.
pub struct Host1x {
    runtime: GpuRuntime,
    registry: Mutex<Registry>,
}
impl Host1x {
    pub fn new(runtime: GpuRuntime) -> Self {
        Self {
            runtime,
            registry: Mutex::new(Registry {
                next: 0,
                processes: BTreeMap::new(),
                channels: BTreeMap::new(),
            }),
        }
    }
    pub fn context_count(&self) -> usize {
        self.registry.lock().unwrap().channels.len()
    }
}
impl Host1xEndpoint for Host1x {
    fn shutdown(&self) -> Result<(), ServiceFault> {
        let (channels, processes) = {
            let mut registry = self.registry.lock().unwrap();
            (
                std::mem::take(&mut registry.channels),
                std::mem::take(&mut registry.processes),
            )
        };
        // Release the registry guard before joining CPU device queues.
        drop(channels);
        drop(processes);
        Ok(())
    }
    fn open(
        &self,
        _path: &str,
        memory: RetainedProcessMemory,
        owner: u64,
    ) -> Result<u64, ServiceFault> {
        let mut registry = self.registry.lock().unwrap();
        let process = if let Some(process) = registry.processes.get(&owner) {
            process.clone()
        } else {
            let process = Arc::new(Process {
                engine: Arc::new(Engine::new(
                    DeviceMemory::new(memory.clone()),
                    self.runtime.syncpoints().clone(),
                )?),
                free: Mutex::new(BTreeMap::from([(4096, 1 << 40)])),
            });
            registry.processes.insert(owner, process.clone());
            process
        };
        let decoder_context = process.engine.create();
        registry.next += 1;
        let id = registry.next;
        registry.channels.insert(
            id,
            Channel {
                process,
                memory,
                decoder_context,
            },
        );
        Ok(id)
    }
    fn close(&self, id: u64) -> Result<(), ServiceFault> {
        let channel = { self.registry.lock().unwrap().channels.remove(&id) };
        if let Some(channel) = channel {
            channel.process.engine.destroy(channel.decoder_context);
        }
        Ok(())
    }
    fn ioctl(
        &self,
        driver: &NvDriver,
        id: u64,
        command: u32,
        arguments: &mut IoctlBuffer<'_>,
    ) -> Result<u32, ServiceFault> {
        let registry = self.registry.lock().unwrap();
        let channel = registry
            .channels
            .get(&id)
            .ok_or_else(|| fault("unknown Host1x channel"))?;
        let process = channel.process.clone();
        let memory = channel.memory.clone();
        let context = channel.decoder_context;
        drop(registry);
        match command & 255 {
            1 => {
                require_size(arguments, 16)?;
                let count = |offset| -> Result<usize, ServiceFault> {
                    let count = u32_at(arguments, offset)? as i32;
                    if count < 0 {
                        Err(fault("negative Host1x submit count"))
                    } else {
                        Ok(count as usize)
                    }
                };
                let (buffers, relocs, increments, fences) =
                    (count(0)?, count(4)?, count(8)?, count(12)?);
                let buffer_start = 16;
                let increment_start = buffer_start
                    + buffers
                        .checked_mul(12)
                        .ok_or_else(|| fault("Host1x submit size overflow"))?
                    + relocs
                        .checked_mul(20)
                        .ok_or_else(|| fault("Host1x submit size overflow"))?;
                let fence_start = increment_start
                    + increments
                        .checked_mul(20)
                        .ok_or_else(|| fault("Host1x submit size overflow"))?;
                require_size(
                    arguments,
                    fence_start
                        + fences
                            .checked_mul(4)
                            .ok_or_else(|| fault("Host1x submit size overflow"))?,
                )?;
                for index in 0..increments {
                    let point = u32_at(arguments, increment_start + index * 20)?;
                    let count = u32_at(arguments, increment_start + index * 20 + 4)?;
                    // Reject a missing fence before reserving its increment.
                    if index >= fences {
                        return Err(fault("Host1x fence array is shorter than increments"));
                    }
                    let value = driver
                        .runtime
                        .syncpoints()
                        .reserve(point, count)
                        .map_err(|e| ServiceFault::Native(Box::new(e)))?;
                    put32(arguments, fence_start + index * 4, value)?;
                }
                for index in 0..buffers {
                    let offset = buffer_start + index * 12;
                    let map = driver
                        .map_handle(u32_at(arguments, offset)?)
                        .ok_or_else(|| fault("invalid Host1x command-buffer map"))?;
                    let address = map
                        .address
                        .wrapping_add(u32_at(arguments, offset + 4)? as u64);
                    let size = (u32_at(arguments, offset + 8)? as i32).wrapping_mul(4);
                    if size < 0 {
                        return Err(fault("negative Host1x command-buffer size"));
                    }
                    let mut bytes = Vec::new();
                    bytes
                        .try_reserve_exact(size as usize)
                        .map_err(|e| ServiceFault::Native(Box::new(e)))?;
                    bytes.resize(size as usize, 0);
                    memory
                        .device_view()
                        .read_untracked(address, &mut bytes)
                        .map_err(|e| ServiceFault::Native(Box::new(e)))?;
                    process.engine.submit(
                        context,
                        bytes
                            .chunks_exact(4)
                            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
                            .collect(),
                    )?;
                }
                Ok(0)
            }
            number @ (9 | 10) => {
                require_size(arguments, 12)?;
                let count = u32_at(arguments, 0)? as i32;
                if count < 0 {
                    return Err(fault("negative Host1x mapping count"));
                }
                require_size(arguments, 12 + count as usize * 8)?;
                for index in 0..count as usize {
                    let offset = 12 + index * 8;
                    let handle = u32_at(arguments, offset)?;
                    let mut maps = driver.maps.lock().unwrap();
                    let Some(map) = maps.handles.get_mut(&handle) else {
                        log::warn!(
                            target: "ServiceNv",
                            "{}: Invalid handle 0x{handle:08x}!",
                            if number == 9 {
                                "MapCommandBuffer"
                            } else {
                                "UnmapCommandBuffer"
                            }
                        );
                        return Ok(11);
                    };
                    // Unmap is a stub; DMA addresses remain global to
                    // nvmap handles and mappings survive channel close.
                    if number == 9 {
                        if map.dma_address == 0 {
                            map.dma_address = if let Some(address) =
                                process.allocate(map.size as u64)
                            {
                                process
                                    .engine
                                    .memory
                                    .map(map.address, address, map.size as u64);
                                address
                            } else {
                                u64::MAX
                            };
                        }
                        put32(arguments, offset + 4, map.dma_address as u32)?;
                    }
                }
                Ok(0)
            }
            _ => Err(fault("Host1x ioctl is not implemented")),
        }
    }
}
