//! GPU address spaces the Switch 2 graphics server creates for an
//! application. The server maps the application's GPU memory into them, and
//! an `nvhost-as-gpu` device attaches to one with `InitializeEx`.
use super::{NvDriver, wire::fault};
use jinnxd_gpu::{ChannelId, GpuAddressSpace, GpuArchitecture, MapError, MappingKind};
use jinnxd_ipc::ServiceFault;
use jinnxd_kernel::RetainedProcessMemory;
use std::sync::{Arc, Mutex};

/// A server address space and the process it belongs to.
pub(super) struct ServerSpace {
    owner: u64,
    space: Arc<Mutex<GpuAddressSpace>>,
    /// Channels that `BindChannel` bound to the space; their submissions
    /// reach its mappings.
    channels: Vec<ChannelId>,
}

/// The syncpoint value at which a channel's work admitted so far has run.
#[derive(Clone, Copy)]
pub(crate) struct Fence {
    pub(crate) syncpoint: u32,
    pub(crate) threshold: u32,
}

fn map_error(error: MapError) -> ServiceFault {
    ServiceFault::Native(Box::new(error))
}

impl NvDriver {
    /// Creates an address space over `owner`'s memory and returns its id;
    /// `None` when no id is left.
    pub(crate) fn create_server_space(
        &self,
        owner: u64,
        memory: &RetainedProcessMemory,
    ) -> Option<u32> {
        self.server_spaces.lock().unwrap().insert(ServerSpace {
            owner,
            space: self
                .runtime
                .create_address_space(memory, GpuArchitecture::Ampere),
            channels: Vec::new(),
        })
    }

    /// `owner`'s server address space `id`.
    pub(crate) fn server_space(
        &self,
        owner: u64,
        id: u32,
    ) -> Result<Arc<Mutex<GpuAddressSpace>>, ServiceFault> {
        let spaces = self.server_spaces.lock().unwrap();
        spaces
            .get(id)
            .filter(|entry| entry.owner == owner)
            .map(|entry| entry.space.clone())
            .ok_or_else(|| fault("no such server GPU address space"))
    }

    /// Records that `channel` is now bound to `space`, and to no other
    /// server address space.
    pub(super) fn bind_server_channel(
        &self,
        space: &Arc<Mutex<GpuAddressSpace>>,
        channel: ChannelId,
    ) {
        let mut spaces = self.server_spaces.lock().unwrap();
        for entry in spaces.iter_mut() {
            entry.channels.retain(|&bound| bound != channel);
            if Arc::ptr_eq(&entry.space, space) {
                entry.channels.push(channel);
            }
        }
    }

    /// The fences of the open channels bound to `owner`'s server address
    /// spaces `ids`: once each is reached, the work those channels had
    /// submitted when this was called has run.
    pub(crate) fn server_space_fences(
        &self,
        owner: u64,
        ids: &[u32],
    ) -> Result<Vec<Fence>, ServiceFault> {
        let channels: Vec<ChannelId> = {
            let spaces = self.server_spaces.lock().unwrap();
            let mut channels = Vec::new();
            for &id in ids {
                let entry = spaces
                    .get(id)
                    .filter(|entry| entry.owner == owner)
                    .ok_or_else(|| fault("no such server GPU address space"))?;
                channels.extend(&entry.channels);
            }
            channels
        };
        let mut fences = Vec::with_capacity(channels.len());
        for channel in channels {
            // A closed channel runs nothing more.
            let Ok(syncpoint) = self.runtime.channel_syncpoint(channel) else {
                continue;
            };
            if fences
                .iter()
                .any(|fence: &Fence| fence.syncpoint == syncpoint)
            {
                continue;
            }
            let threshold = self
                .runtime
                .syncpoints()
                .max_value(syncpoint)
                .map_err(|error| ServiceFault::Native(Box::new(error)))?;
            fences.push(Fence {
                syncpoint,
                threshold,
            });
        }
        Ok(fences)
    }

    /// Maps `size` bytes of `owner`'s memory at `cpu` to `gpu` in server
    /// address space `id`.
    pub(crate) fn map_server_space(
        &self,
        owner: u64,
        id: u32,
        gpu: u64,
        cpu: u64,
        size: u64,
        kind: MappingKind,
    ) -> Result<(), ServiceFault> {
        let space = self.server_space(owner, id)?;
        self.runtime
            .map_address_space(&space, gpu, cpu, size, kind)
            .map_err(|error| ServiceFault::Native(Box::new(error)))
    }

    /// Unmaps `size` bytes at `gpu` from `owner`'s server address space
    /// `id`. Pages inside a sparse reservation become sparse again.
    pub(crate) fn unmap_server_space(
        &self,
        owner: u64,
        id: u32,
        gpu: u64,
        size: u64,
    ) -> Result<(), ServiceFault> {
        let space = self.server_space(owner, id)?;
        self.runtime
            .unmap_address_space(&space, gpu, size)
            .map_err(|error| ServiceFault::Native(Box::new(error)))
    }

    /// Reserves `size` unmapped bytes at `gpu` in `owner`'s server address
    /// space `id` as sparse pages, whose blocks `backer` gives memory on
    /// their first GPU write.
    pub(crate) fn reserve_server_space(
        &self,
        owner: u64,
        id: u32,
        gpu: u64,
        size: u64,
        backer: Arc<dyn jinnxd_gpu::SparseBacker>,
    ) -> Result<(), ServiceFault> {
        let space = self.server_space(owner, id)?;
        let mut space = space.lock().unwrap();
        space
            .reserve_backed_sparse(gpu, size, backer)
            .map_err(map_error)
    }

    /// Ends write backing in the sparse region at `gpu` of `owner`'s server
    /// address space `id`, and returns its backed blocks, still mapped.
    pub(crate) fn end_server_space_backing(
        &self,
        owner: u64,
        id: u32,
        gpu: u64,
    ) -> Result<Vec<jinnxd_gpu::BackedBlock>, ServiceFault> {
        let space = self.server_space(owner, id)?;
        let blocks = space.lock().unwrap().end_sparse_backing(gpu);
        Ok(blocks)
    }

    /// Ends the sparse reservation of `size` bytes at `gpu` in `owner`'s
    /// server address space `id`; its pages become unmapped.
    pub(crate) fn release_server_space(
        &self,
        owner: u64,
        id: u32,
        gpu: u64,
        size: u64,
    ) -> Result<(), ServiceFault> {
        let space = self.server_space(owner, id)?;
        self.runtime
            .release_sparse_address_space(&space, gpu, size)
            .map_err(|error| ServiceFault::Native(Box::new(error)))
    }
}
