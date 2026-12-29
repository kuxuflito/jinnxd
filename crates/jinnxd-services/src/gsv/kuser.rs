//! The kernel-user worker session (GPU session command 22), which registers
//! the application's GPU memory, maps it into server address spaces and
//! reserves sparse and remote-memory regions there.
//!
//! Mapping, kind changes and region creation publish their page-table
//! change before they reply and complete their job at once. Unmapping,
//! destroying memory or a region and sparse map requests remove access: the
//! worker's own records change at once, and the page-table change waits in
//! [`Removals`] for the fences of the channels bound to the affected spaces,
//! so the work admitted before the request runs with the mappings it was
//! submitted against. Their job completes after that change, when the guest
//! may reuse the memory. A request that maps or reserves pages a waiting
//! removal covers takes them over first.
use super::{
    GsvError,
    gpu::{GpuClient, USER_PARTITION},
    protocol::{
        self, CreateGpuMemory, CreateSparseRegion, DestroyGpuMemory, DestroySparseRegion,
        ExecuteSparseMapRequests, NormalMapGpuMemory4K, NormalModifyMemoryKind4K,
        NormalUnmapGpuMemory4K, Request, SparseMapRequest,
    },
    removals::{self, Action, Removals},
    tipc,
};
use crate::{application::wire, id_slots::IdSlots};
use jinnxd_gpu::{BackedBlock, MappingKind, SparseBacker};
use jinnxd_ipc::{
    BufferArgument, BufferTransport, CommandSpec, Protocol, RequestContext, Service, ServiceFault,
    ServiceReply,
};
use jinnxd_kernel::RetainedProcessMemory;
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
};

/// GPU memory ranges and mappings are whole 4 KiB pages.
const GPU_PAGE: u64 = 0x1000;

/// The `CreateSparseRegion` flag of a sparse region, whose pages commit no
/// memory until a sparse map request backs them. nn::gpu sets it for
/// texture arrays and texture pools. A region without it is GPU-only memory
/// the graphics server backs with the application's remote memory.
const SPARSE_REGION: u32 = 0x200;

/// `nn::gpuk::impl::kuser::KUserWorkerSession`. A GPU session has one.
pub(super) struct KUserWorker {
    client: Arc<GpuClient>,
    state: Mutex<WorkerState>,
    removals: Removals,
}

#[derive(Default)]
struct WorkerState {
    /// GPU memory by handle.
    memories: IdSlots<GpuMemory>,
    /// Mappings by server address space and first GPU address. They never
    /// overlap; one memory may back several, at any GPU address.
    mappings: BTreeMap<(u32, u64), Mapping>,
    /// Regions by server address space and first GPU address.
    regions: BTreeMap<(u32, u64), Region>,
}

/// A page range of the application's memory the GPU may access.
struct GpuMemory {
    address: u64,
    size: u64,
}

/// A GPU range a GPU memory or a region's remote memory backs; it starts
/// at its key.
#[derive(Clone, Copy)]
struct Mapping {
    end: u64,
    /// The GPU memory handle; `None` for a region's remote memory.
    memory: Option<u32>,
    /// The CPU address of the first page.
    cpu: u64,
}

/// A `CreateSparseRegion` region; it starts at its key.
#[derive(Clone, Copy)]
struct Region {
    end: u64,
    backing: RegionBacking,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RegionBacking {
    /// Sparse pages, which sparse map requests back with GPU memory.
    Sparse,
    /// Remote memory mapped at this CPU address over the whole region.
    Remote { cpu: u64 },
}

/// Gives a sparse region's blocks the application's remote memory on their
/// first GPU write, as the graphics server does.
struct RemoteBlocks(RetainedProcessMemory);

impl SparseBacker for RemoteBlocks {
    fn back(&self, size: u64) -> Option<u64> {
        self.0.allocate_remote(size).ok()
    }
    fn release(&self, cpu: u64, size: u64) {
        if let Err(error) = self.0.free_remote(cpu, size) {
            log::warn!(target: "ServiceNv", "Freeing an unused sparse block failed: {error}");
        }
    }
}

/// The size of the inclusive page range `first..=last`.
fn page_range(first: u64, last: u64) -> Result<u64, GsvError> {
    last.checked_sub(first)
        .and_then(|span| span.checked_add(1))
        .filter(|size| (first | size).is_multiple_of(GPU_PAGE))
        .ok_or(GsvError::InvalidGpuMemory {
            address: first,
            last,
        })
}

/// The start and end of the inclusive page range `first..=last`, which
/// must lie in the user partition.
fn user_range(first: u64, last: u64) -> Result<(u64, u64), GsvError> {
    let size = page_range(first, last)?;
    if first < USER_PARTITION.0 || last > USER_PARTITION.1 {
        return Err(GsvError::MappingOutsidePartition {
            address: first,
            last,
        });
    }
    Ok((first, first + size))
}

impl WorkerState {
    /// The mappings of `space` that overlap `start..end`, in address order.
    fn overlapping(
        &self,
        space: u32,
        start: u64,
        end: u64,
    ) -> impl Iterator<Item = (u64, Mapping)> + '_ {
        let before = self
            .mappings
            .range((space, 0)..=(space, start))
            .next_back()
            .filter(|(_, mapping)| mapping.end > start);
        let after = self
            .mappings
            .range((space, start.saturating_add(1))..(space, end));
        before
            .into_iter()
            .chain(after)
            .map(|(&(_, from), &mapping)| (from, mapping))
    }

    /// Removes `start..end` from the mappings of `space`, keeping the parts
    /// outside it, and returns the removed ranges.
    fn carve(&mut self, space: u32, start: u64, end: u64) -> Vec<(u64, u64)> {
        let overlaps: Vec<_> = self.overlapping(space, start, end).collect();
        let mut removed = Vec::with_capacity(overlaps.len());
        for (from, mapping) in overlaps {
            self.mappings.remove(&(space, from));
            if from < start {
                let left = Mapping {
                    end: start,
                    ..mapping
                };
                self.mappings.insert((space, from), left);
            }
            if mapping.end > end {
                let right = Mapping {
                    cpu: mapping.cpu + (end - from),
                    ..mapping
                };
                self.mappings.insert((space, end), right);
            }
            removed.push((from.max(start), mapping.end.min(end)));
        }
        removed
    }

    /// The region of `space` that holds all of `start..end`, and its start.
    fn region_holding(&self, space: u32, start: u64, end: u64) -> Option<(u64, Region)> {
        self.regions
            .range((space, 0)..=(space, start))
            .next_back()
            .filter(|(_, region)| end <= region.end)
            .map(|(&(_, from), &region)| (from, region))
    }

    /// What `start..end` of `space` shows once its mappings are removed:
    /// sparse pages or nothing, or, in a GPU-only region, the region's own
    /// remote memory, which the worker records as a mapping again.
    fn removal(&mut self, space: u32, start: u64, end: u64) -> Action {
        match self.region_holding(space, start, end) {
            Some((from, region)) => match region.backing {
                RegionBacking::Sparse => Action::Unmap { space, start, end },
                RegionBacking::Remote { cpu } => {
                    let cpu = cpu + (start - from);
                    self.mappings.insert(
                        (space, start),
                        Mapping {
                            end,
                            memory: None,
                            cpu,
                        },
                    );
                    Action::Map {
                        space,
                        start,
                        end,
                        cpu,
                        kind: MappingKind::PITCH,
                    }
                }
            },
            None => Action::Unmap { space, start, end },
        }
    }

    /// Whether a region of `space` overlaps `start..end`.
    fn overlaps_region(&self, space: u32, start: u64, end: u64) -> bool {
        self.regions
            .range((space, 0)..(space, end))
            .next_back()
            .is_some_and(|(_, region)| region.end > start)
    }

    /// The CPU address of `size` bytes at `offset` in GPU memory `handle`.
    fn backing(&self, handle: u32, offset: u64, size: u64) -> Result<u64, GsvError> {
        let memory = self
            .memories
            .get(handle)
            .ok_or(GsvError::InvalidGpuMemoryHandle(handle))?;
        if offset
            .checked_add(size)
            .is_none_or(|end| end > memory.size || !offset.is_multiple_of(GPU_PAGE))
        {
            return Err(GsvError::MappingOutsideMemory {
                handle,
                offset,
                size,
            });
        }
        Ok(memory.address + offset)
    }
}

impl KUserWorker {
    pub(super) fn new(client: Arc<GpuClient>) -> Self {
        Self {
            removals: Removals::new(client.clone()),
            client,
            state: Mutex::default(),
        }
    }

    fn handle(&self, c: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        self.removals.take_failure()?;
        Ok(match c.command_id {
            101 => self.create(protocol::decode(c)?)?,
            102 => {
                let request: DestroyGpuMemory = protocol::decode(c)?;
                let (spaces, actions) = self.destroy(request.memory)?;
                self.remove_after_gpu(c, request.job, &spaces, actions)?;
                ServiceReply::default()
            }
            211 => {
                let request: NormalMapGpuMemory4K = protocol::decode(c)?;
                self.map(&request)?;
                self.complete(c, request.job)?;
                wire::data(u32::from(request.kind).to_le_bytes())
            }
            212 => {
                let request: NormalModifyMemoryKind4K = protocol::decode(c)?;
                self.modify_kind(&request)?;
                self.complete(c, request.job)?;
                wire::data(u32::from(request.kind).to_le_bytes())
            }
            213 => {
                let request: NormalUnmapGpuMemory4K = protocol::decode(c)?;
                let actions = self.unmap(&request)?;
                self.remove_after_gpu(c, request.job, &[request.space], actions)?;
                ServiceReply::default()
            }
            214 => {
                let request: CreateSparseRegion = protocol::decode(c)?;
                self.create_region(&request)?;
                self.complete(c, request.job)?;
                ServiceReply::default()
            }
            215 => {
                let request: DestroySparseRegion = protocol::decode(c)?;
                let actions = self.destroy_region(&request)?;
                self.remove_after_gpu(c, request.job, &[request.space], actions)?;
                ServiceReply::default()
            }
            216 => {
                let request: ExecuteSparseMapRequests = protocol::decode(c)?;
                // The actions are applied even when mapping failed part of
                // the way, so the blocks the request released are freed.
                let (count, actions) = self.sparse_map(c, &request)?;
                self.remove_after_gpu(c, request.job, &[request.space], actions)?;
                wire::data(count?.to_le_bytes())
            }
            _ => unreachable!(),
        })
    }

    /// Signals the job's event: the operation is complete when it replies.
    fn complete(&self, c: &RequestContext<'_>, job: u32) -> Result<(), ServiceFault> {
        self.client.events.get(c, job)?.signal();
        Ok(())
    }

    /// Queues `actions` and the job's event behind the earlier removals;
    /// they apply, and the event signals, once every channel bound to
    /// `spaces` has run the work it had submitted, which reaches the
    /// syncpoint value reserved for it.
    fn remove_after_gpu(
        &self,
        c: &RequestContext<'_>,
        job: u32,
        spaces: &[u32],
        actions: Vec<Action>,
    ) -> Result<(), ServiceFault> {
        let client = &self.client;
        let event = client.events.get(c, job)?.writable();
        let fences = client.nv.server_space_fences(client.process.id, spaces)?;
        self.removals.push(actions, &fences, event)
    }

    /// `CreateGpuMemory`: registers application memory that SVC 0x80 made
    /// GPU-sharable. The reply is the memory's handle.
    fn create(&self, request: CreateGpuMemory) -> Result<ServiceReply, ServiceFault> {
        let address = request.first;
        let size = page_range(address, request.last)?;
        self.require_sharable(address, size)?;
        let handle = self
            .state
            .lock()
            .unwrap()
            .memories
            .insert(GpuMemory { address, size })
            .ok_or(GsvError::IdsExhausted)?;
        Ok(wire::data(handle.to_le_bytes()))
    }

    fn require_sharable(&self, address: u64, size: u64) -> Result<(), ServiceFault> {
        if self
            .client
            .process
            .memory
            .is_gpu_sharable(address, size)
            .map_err(|error| ServiceFault::Native(Box::new(error)))?
        {
            Ok(())
        } else {
            Err(GsvError::NotGpuSharable { address, size }.into())
        }
    }

    /// `DestroyGpuMemory`: frees the handle, so no later request can map the
    /// memory, and removes every mapping it backs. Returns the spaces they
    /// were in and the removal's actions.
    fn destroy(&self, handle: u32) -> Result<(Vec<u32>, Vec<Action>), ServiceFault> {
        let mut state = self.state.lock().unwrap();
        state
            .memories
            .remove(handle)
            .ok_or(GsvError::InvalidGpuMemoryHandle(handle))?;
        let backed: Vec<_> = state
            .mappings
            .iter()
            .filter(|(_, mapping)| mapping.memory == Some(handle))
            .map(|(&key, mapping)| (key, mapping.end))
            .collect();
        let mut spaces = Vec::new();
        let mut actions = Vec::with_capacity(backed.len());
        for ((space, gpu), end) in backed {
            state.mappings.remove(&(space, gpu));
            actions.push(state.removal(space, gpu, end));
            if !spaces.contains(&space) {
                spaces.push(space);
            }
        }
        Ok((spaces, actions))
    }

    /// `NormalMapGpuMemory4K`: maps part of a GPU memory into unmapped
    /// pages of a server address space's user partition, outside a sparse
    /// region or inside one.
    fn map(&self, request: &NormalMapGpuMemory4K) -> Result<(), ServiceFault> {
        let (start, end) = user_range(request.first, request.last)?;
        let mut state = self.state.lock().unwrap();
        let cpu = state.backing(request.memory, request.offset, end - start)?;
        self.require_sharable(cpu, end - start)?;
        if state
            .overlapping(request.space, start, end)
            .next()
            .is_some()
        {
            return Err(GsvError::MappingOverlaps {
                address: start,
                last: request.last,
            }
            .into());
        }
        self.removals.take_over(request.space, start, end)?;
        let client = &self.client;
        client.nv.map_server_space(
            client.process.id,
            request.space,
            start,
            cpu,
            end - start,
            MappingKind(request.kind),
        )?;
        state.mappings.insert(
            (request.space, start),
            Mapping {
                end,
                memory: Some(request.memory),
                cpu,
            },
        );
        Ok(())
    }

    /// `NormalModifyMemoryKind4K`: gives mapped pages the wanted kind. The
    /// kind changes only how the GPU interprets the pages, so jinnxd applies
    /// every wanted kind and never the fallback.
    fn modify_kind(&self, request: &NormalModifyMemoryKind4K) -> Result<(), ServiceFault> {
        let (start, end) = user_range(request.first, request.last)?;
        let state = self.state.lock().unwrap();
        let pieces: Vec<_> = state.overlapping(request.space, start, end).collect();
        let mut covered = start;
        for &(from, mapping) in &pieces {
            if from > covered {
                break;
            }
            covered = mapping.end;
        }
        if covered < end {
            return Err(GsvError::NotMapped {
                address: start,
                last: request.last,
            }
            .into());
        }
        self.removals.take_over(request.space, start, end)?;
        let client = &self.client;
        for (from, mapping) in pieces {
            let first = from.max(start);
            client.nv.map_server_space(
                client.process.id,
                request.space,
                first,
                mapping.cpu + (first - from),
                mapping.end.min(end) - first,
                MappingKind(request.kind),
            )?;
        }
        Ok(())
    }

    /// `NormalUnmapGpuMemory4K`: removes this worker's mappings in the range
    /// and returns the removal's actions; pages inside a sparse region become
    /// sparse again.
    fn unmap(&self, request: &NormalUnmapGpuMemory4K) -> Result<Vec<Action>, ServiceFault> {
        let (start, end) = user_range(request.first, request.last)?;
        let mut state = self.state.lock().unwrap();
        let space = request.space;
        Ok(state
            .carve(space, start, end)
            .into_iter()
            .map(|(start, end)| Action::Unmap { space, start, end })
            .collect())
    }

    /// `CreateSparseRegion`: reserves unmapped pages of the user partition
    /// as a sparse region or, without the sparse flag, maps remote memory
    /// over them.
    fn create_region(&self, request: &CreateSparseRegion) -> Result<(), ServiceFault> {
        let (start, end) = user_range(request.first, request.last)?;
        let space = request.space;
        let mut state = self.state.lock().unwrap();
        if state.overlapping(space, start, end).next().is_some()
            || state.overlaps_region(space, start, end)
        {
            return Err(GsvError::MappingOverlaps {
                address: start,
                last: request.last,
            }
            .into());
        }
        self.removals.take_over(space, start, end)?;
        let client = &self.client;
        let backing = if request.flags & SPARSE_REGION != 0 {
            let backer = Arc::new(RemoteBlocks(client.process.memory.clone()));
            client
                .nv
                .reserve_server_space(client.process.id, space, start, end - start, backer)?;
            RegionBacking::Sparse
        } else {
            let cpu = self.map_remote(space, start, end)?;
            state.mappings.insert(
                (space, start),
                Mapping {
                    end,
                    memory: None,
                    cpu,
                },
            );
            RegionBacking::Remote { cpu }
        };
        state
            .regions
            .insert((space, start), Region { end, backing });
        Ok(())
    }

    /// Ends write backing in the sparse region at `start` of `space` and
    /// returns its backed blocks.
    fn end_backing(&self, space: u32, start: u64) -> Result<Vec<BackedBlock>, ServiceFault> {
        let client = &self.client;
        client
            .nv
            .end_server_space_backing(client.process.id, space, start)
    }

    /// Allocates remote memory for `start..end` of `space` and maps it there.
    /// Returns its CPU address.
    fn map_remote(&self, space: u32, start: u64, end: u64) -> Result<u64, ServiceFault> {
        let client = &self.client;
        let memory = &client.process.memory;
        let cpu = memory
            .allocate_remote(end - start)
            .map_err(|error| ServiceFault::Native(Box::new(error)))?;
        let mapped = client.nv.map_server_space(
            client.process.id,
            space,
            start,
            cpu,
            end - start,
            MappingKind::PITCH,
        );
        if let Err(error) = mapped {
            memory
                .free_remote(cpu, end - start)
                .map_err(|error| ServiceFault::Native(Box::new(error)))?;
            return Err(error);
        }
        Ok(cpu)
    }

    /// `DestroySparseRegion`: ends the region and returns the removal's
    /// actions: the end of the sparse reservation, or the unmapping of the
    /// pages and the release of a GPU-only region's remote memory. Work
    /// admitted before keeps the physical pages it resolved until it releases
    /// them.
    fn destroy_region(&self, request: &DestroySparseRegion) -> Result<Vec<Action>, ServiceFault> {
        let start = request.first;
        let end = start + page_range(start, request.last)?;
        let space = request.space;
        let mut state = self.state.lock().unwrap();
        let Some(&region) = state
            .regions
            .get(&(space, start))
            .filter(|region| region.end == end)
        else {
            return Err(GsvError::InvalidSparseRegion {
                address: start,
                last: request.last,
            }
            .into());
        };
        state.regions.remove(&(space, start));
        let pieces = state.carve(space, start, end);
        Ok(match region.backing {
            RegionBacking::Sparse => {
                let blocks = self.end_backing(space, start)?;
                std::iter::once(Action::Release { space, start, end })
                    .chain(blocks.into_iter().map(|block| Action::FreeRemote {
                        cpu: block.cpu,
                        size: block.size,
                    }))
                    .collect()
            }
            RegionBacking::Remote { cpu } => pieces
                .into_iter()
                .map(|(start, end)| Action::Unmap { space, start, end })
                .chain([Action::FreeRemote {
                    cpu,
                    size: end - start,
                }])
                .collect(),
        })
    }

    /// `ExecuteSparseMapRequests`: maps GPU memory into a region, or removes
    /// such a mapping, request by request. In a sparse region a removed
    /// range becomes sparse again; in a GPU-only region it shows the
    /// region's own remote memory again. Every request is validated before
    /// any is applied. A map over sparse pages that no waiting removal
    /// changes applies at once; a map that replaces a mapping, or follows a
    /// waiting change of its pages, joins the removal, so admitted work
    /// keeps the mapping it was submitted against. The removal's actions are
    /// returned. The reply is the number of requests, and the receive buffer
    /// gets the kind applied to each.
    fn sparse_map(
        &self,
        c: &mut RequestContext<'_>,
        request: &ExecuteSparseMapRequests,
    ) -> Result<(Result<u64, ServiceFault>, Vec<Action>), ServiceFault> {
        let input = c.input_buffer(0);
        let output = c.output_buffer(0);
        let size = SparseMapRequest::SIZE as u64;
        if request.request_size != size || !input.size.is_multiple_of(size) {
            return Err(GsvError::InvalidSparseMapRequests {
                request_size: request.request_size,
                bytes: input.size,
            }
            .into());
        }
        let count = input.size / size;
        if output.size < count {
            return Err(GsvError::InvalidSparseMapRequests {
                request_size: request.request_size,
                bytes: input.size,
            }
            .into());
        }
        let mut bytes = vec![0; input.size as usize];
        c.host
            .read(input.address, &mut bytes)
            .map_err(ServiceFault::Host)?;
        let requests: Vec<_> = SparseMapRequest::decode_all(&bytes).collect();
        let space = request.space;
        let mut state = self.state.lock().unwrap();
        let mut backings = Vec::with_capacity(requests.len());
        for tile in &requests {
            let last = tile.gpu.wrapping_add(tile.size).wrapping_sub(1);
            let end = tile.gpu + page_range(tile.gpu, last)?;
            if state.region_holding(space, tile.gpu, end).is_none() {
                return Err(GsvError::InvalidSparseRegion {
                    address: tile.gpu,
                    last,
                }
                .into());
            }
            if tile.memory == 0 {
                backings.push(None);
                continue;
            }
            if tile.no_write {
                return Err(GsvError::ReadOnlySparseMapping { address: tile.gpu }.into());
            }
            let cpu = state.backing(tile.memory, tile.offset, tile.size)?;
            self.require_sharable(cpu, tile.size)?;
            backings.push(Some(cpu));
        }
        let client = &self.client;
        let mut actions = Vec::new();
        // The game maps its own tiles now: the blocks GPU writes backed go,
        // after the work admitted before, and the region's pages are sparse.
        let mut ended = None;
        for tile in &requests {
            let Some((start, region)) = state.region_holding(space, tile.gpu, tile.gpu + 1) else {
                continue;
            };
            if region.backing != RegionBacking::Sparse || ended == Some(start) {
                continue;
            }
            ended = Some(start);
            for block in self.end_backing(space, start)? {
                let end = block.address + block.size;
                actions.extend([
                    Action::Unmap {
                        space,
                        start: block.address,
                        end,
                    },
                    Action::FreeRemote {
                        cpu: block.cpu,
                        size: block.size,
                    },
                ]);
            }
        }
        let mapped = (|| {
            for (tile, backing) in requests.iter().zip(backings) {
                let end = tile.gpu + tile.size;
                let replaced = !state.carve(space, tile.gpu, end).is_empty();
                let Some(cpu) = backing else {
                    actions.push(state.removal(space, tile.gpu, end));
                    continue;
                };
                let map = Action::Map {
                    space,
                    start: tile.gpu,
                    end,
                    cpu,
                    kind: MappingKind(tile.kind),
                };
                if replaced
                    || removals::overlaps(&actions, space, tile.gpu, end)
                    || self.removals.covers(space, tile.gpu, end)
                {
                    actions.push(map);
                } else {
                    map.apply(client)?;
                }
                state.mappings.insert(
                    (space, tile.gpu),
                    Mapping {
                        end,
                        memory: Some(tile.memory),
                        cpu,
                    },
                );
            }
            Ok(())
        })();
        drop(state);
        let result = mapped.and_then(|()| {
            let kinds: Vec<u8> = requests.iter().map(|tile| tile.kind).collect();
            c.host
                .write(output.address, &kinds)
                .map_err(ServiceFault::Host)
        });
        Ok((result.map(|()| count), actions))
    }
}

impl Service for KUserWorker {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        match id {
            101 => tipc(protocol, CreateGpuMemory::SIZE, 0),
            102 => tipc(protocol, DestroyGpuMemory::SIZE, 0),
            211 => tipc(protocol, NormalMapGpuMemory4K::SIZE, 0),
            212 => tipc(protocol, NormalModifyMemoryKind4K::SIZE, 0),
            213 => tipc(protocol, NormalUnmapGpuMemory4K::SIZE, 0),
            214 => tipc(protocol, CreateSparseRegion::SIZE, 0),
            215 => tipc(protocol, DestroySparseRegion::SIZE, 0),
            216 => tipc(protocol, ExecuteSparseMapRequests::SIZE, 0).map(|spec| CommandSpec {
                buffers: [true, false]
                    .map(|input| BufferArgument {
                        input,
                        transport: BufferTransport::MapAlias { mode: 0 },
                    })
                    .into(),
                ..spec
            }),
            _ => None,
        }
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        self.handle(c).unwrap_or_else(crate::fault_reply)
    }
}
