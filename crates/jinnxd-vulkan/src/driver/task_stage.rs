//! Task draws whose task program runs as compute (`jinnxd_shader::TaskStage::Compute`), so that
//! no draw needs the host's task stage. Before the draw, its task workgroups run as a dispatch
//! outside rendering. Each workgroup stores its payload, then its mesh launch record, into the
//! draw's range of the payload arena:
//!
//! ```text
//! [payload slot 0 .. payload slot n-1][launch record 0 .. launch record n-1]
//! ```
//!
//! where `n` is the draw's room: its group count for a direct draw, `INDIRECT_TASK_GROUPS` for
//! one whose count the GPU reads; a workgroup past the room stores nothing. The executor runs
//! task programs as compute only on a device with multiple indirect draws and indirect draw
//! counts. The pushed block
//! names the range in `jinnxd_shader::blocks::TASK_PAYLOADS_ENTRY` and the room in
//! `task_groups`. The mesh program then draws without a task stage, one indirect draw per
//! launch record, and loads the payload slot of its draw index.
//!
//! The dispatch reads the conditional rendering predicate of the draw: where one gates the draw,
//! a scope on the same word, which nothing rewrites before the draw reads it, covers the
//! dispatch. A skipped dispatch leaves its records unwritten, and the draw that would read them
//! is skipped with it.
//!
//! The dispatch stands for the task stage of the draw: the run's writes and the attachment
//! writes later draws may read are ordered before it as before a rendering instance. Once a task
//! program runs as compute, the game's barriers wait for the compute stage's writes as for the
//! graphics stages', and its primitive-ordering barriers hold back the compute stage too. After
//! the dispatch, a barrier orders its compute shader writes before the draw's indirect command
//! reads and mesh/fragment shader accesses without flushing render-target attachment caches.
use super::{DriverRange, Parts, Recorder};
use crate::{
    Error, Result,
    gal::BufferAccess,
    graphics::{DrawCommand, MemoryAllocationDomain, NativeBuffer, ShaderProgram},
};
use ash::vk;
use jinnxd_shader::{
    Stage,
    blocks::{PushedBlock, TASK_PAYLOADS_ENTRY},
};
use std::{collections::VecDeque, sync::Arc};

/// The task workgroups a task draw whose count the GPU reads has room for.
pub const INDIRECT_TASK_GROUPS: u32 = 1024;
/// The bytes of one arena chunk; a draw that needs more takes a chunk of its own size.
const CHUNK_BYTES: u64 = 32 << 20;
/// Full completed chunks kept for reuse before older completed chunks are released.
const MAX_RETAINED_CHUNKS: usize = 4;
/// The alignment of a draw's range in the arena.
const RANGE_ALIGNMENT: u64 = 64;
const RECORD_BYTES: u64 = size_of::<vk::DrawMeshTasksIndirectCommandEXT>() as u64;

/// A chunk of device-local memory: its buffer and the device address of its first byte.
struct Chunk {
    buffer: Arc<NativeBuffer>,
    address: u64,
}
impl Chunk {
    fn size(&self) -> u64 {
        self.buffer.size()
    }
}

/// The arena of the draws' payloads and launch records: the chunk being filled, and full
/// chunks in the order they can be reused once the parts that used them completed.
#[derive(Default)]
pub(super) struct TaskPayloads {
    current: Option<(Chunk, u64)>,
    full: VecDeque<(u64, Chunk)>,
    /// A task program ran as compute: the game's barriers order the compute stage as graphics
    /// work.
    dispatched: bool,
}
impl TaskPayloads {
    /// The stages beside the graphics stages that the game's barriers order as graphics work:
    /// the task programs run as compute, whose writes the barriers wait for and whose reads the
    /// primitive-ordering barriers hold back.
    pub(super) fn ordered_stages(&self) -> vk::PipelineStageFlags {
        if self.dispatched {
            vk::PipelineStageFlags::COMPUTE_SHADER
        } else {
            vk::PipelineStageFlags::empty()
        }
    }
    /// A range of `size` bytes for a draw of part `epoch`: the chunk's buffer, the range's
    /// offset in it, its device address and whether the chunk was just installed and needs
    /// zeroing before any launch record is read.
    fn reserve(
        &mut self,
        domain: &MemoryAllocationDomain,
        parts: &Parts,
        (epoch, size): (u64, u64),
    ) -> Result<(Arc<NativeBuffer>, u64, u64, bool)> {
        let size = size.next_multiple_of(RANGE_ALIGNMENT);
        let fits = self
            .current
            .as_ref()
            .is_some_and(|(chunk, used)| used + size <= chunk.size());
        let fresh = !fits;
        if fresh {
            self.next_chunk(domain, parts, (epoch, size))?;
        }
        let (chunk, used) = self.current.as_mut().expect("a chunk is current");
        let offset = *used;
        *used += size;
        Ok((chunk.buffer.clone(), offset, chunk.address + offset, fresh))
    }
    #[cold]
    fn next_chunk(
        &mut self,
        domain: &MemoryAllocationDomain,
        parts: &Parts,
        (epoch, size): (u64, u64),
    ) -> Result<()> {
        let completed = parts.completed();
        let reusable = self
            .full
            .front()
            .is_some_and(|(chunk_epoch, chunk)| *chunk_epoch <= completed && chunk.size() >= size);
        let chunk = if reusable {
            self.full.pop_front().expect("the oldest chunk completed").1
        } else {
            let buffer = domain.allocate_gal_buffer(
                CHUNK_BYTES.max(size.next_power_of_two()),
                BufferAccess::ADDRESSED_DEVICE_MEMORY,
            )?;
            let address = buffer.inner.device_address()?;
            Chunk { buffer, address }
        };
        while self.full.len() > MAX_RETAINED_CHUNKS
            && self
                .full
                .front()
                .is_some_and(|(chunk_epoch, _)| *chunk_epoch <= completed)
        {
            self.full.pop_front();
        }
        if let Some((full, _)) = self.current.replace((chunk, 0)) {
            self.full.push_back((epoch, full));
        }
        Ok(())
    }
}

/// How many mesh draws follow a task dispatch.
#[derive(Clone, Copy)]
enum MeshDraws {
    /// One per task workgroup of a direct draw.
    Direct(u32),
    /// As many as the count word the dispatch read, at most `INDIRECT_TASK_GROUPS`.
    Counted { buffer: vk::Buffer, offset: u64 },
}

/// The mesh draws of a task draw whose task program ran as compute: one indirect draw per
/// launch record in `buffer` from `records`, whose mesh workgroups load their payloads from
/// `payloads`.
pub(super) struct TaskMeshDraw {
    buffer: vk::Buffer,
    records: u64,
    payloads: u64,
    draws: MeshDraws,
}

impl Recorder {
    /// Runs the task program `task` of a draw that launches `launch` as a dispatch, outside
    /// rendering, and returns the mesh draws that follow it, or none for a zero-group draw.
    pub(super) fn run_task_program(
        &mut self,
        task: &Arc<ShaderProgram>,
        launch: &DrawCommand<DriverRange>,
    ) -> Result<Option<TaskMeshDraw>> {
        let (room, indirect_range) = match *launch {
            DrawCommand::MeshTasks { groups: 0 } => return Ok(None),
            DrawCommand::MeshTasks { groups } => (groups, None),
            DrawCommand::MeshTasksIndirect { commands } => (INDIRECT_TASK_GROUPS, Some(commands)),
            _ => {
                return Err(Error::Unsupported(
                    "a task program run as compute for a draw without task workgroups",
                ));
            }
        };
        let payload_bytes = task
            .guest_metadata(Stage::Compute)
            .map_or(0, |metadata| u64::from(metadata.task_payload_words) * 4);
        let size = u64::from(room) * (payload_bytes + RECORD_BYTES);
        self.end_rendering_without_buffer_writes()?;
        let command = self.command()?;
        let (draws, indirect) = match indirect_range {
            Some(commands) => {
                let buffer = self.use_buffer(commands.buffer).inner.handle;
                let offset = commands.offset;
                (
                    MeshDraws::Counted { buffer, offset },
                    Some((buffer, offset)),
                )
            }
            None => (MeshDraws::Direct(room), None),
        };
        self.end_writes_for_task_dispatch(command);
        let (chunk, offset, payloads, fresh) =
            self.task_payloads
                .reserve(&self.domain, &self.submitter.parts, (self.epoch, size))?;
        let buffer = chunk.inner.handle;
        if fresh {
            // Zero newly allocated or recycled chunks so unwritten launch records (e.g. from a
            // workgroup that exits without emitting mesh tasks or a skipped indirect dispatch)
            // always read zero instead of launching garbage mesh workgroup counts.
            // SAFETY: Outside rendering; `chunk` has `TRANSFER_DST` usage and a 4-byte-aligned
            // size, and the barrier below orders the clear before the task dispatch and mesh draw.
            unsafe {
                self.device
                    .raw
                    .cmd_fill_buffer(command, buffer, 0, chunk.size(), 0);
            }
            self.barrier_between(
                command,
                (
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_WRITE,
                ),
                (
                    vk::PipelineStageFlags::COMPUTE_SHADER
                        | vk::PipelineStageFlags::DRAW_INDIRECT
                        | vk::PipelineStageFlags::MESH_SHADER_EXT,
                    vk::AccessFlags::INDIRECT_COMMAND_READ
                        | vk::AccessFlags::SHADER_READ
                        | vk::AccessFlags::SHADER_WRITE,
                ),
            );
        }
        // SAFETY: The part records outside rendering; the program is kept with it. Binding the
        // compute stage leaves the graphics stages and the dynamic state the draw keeps.
        unsafe { task.bind(command) };
        self.bind_task_stage_bindings(command, task)?;
        let mut pushed = self.blocks.pushed[super::blocks::GRAPHICS_POINT];
        pushed.stage[TASK_PAYLOADS_ENTRY] = payloads;
        pushed.task_groups = room;
        self.push_pushed(command, vk::PipelineBindPoint::COMPUTE, task, pushed);
        let predicate = self
            .reports
            .as_ref()
            .and_then(super::reports::Reports::predicate);
        // SAFETY: Outside rendering with no scope open, as rendering ended; the predicate word's
        // write is ordered before it as before the draw's scope. The bound program, its
        // descriptors and the launch records are kept with the part, and the arena keeps its
        // chunks.
        unsafe {
            if let Some(predicate) = predicate {
                predicate.begin_scope(&self.device, command);
            }
            match indirect {
                Some((records, record)) => self
                    .device
                    .raw
                    .cmd_dispatch_indirect(command, records, record),
                None => self.device.raw.cmd_dispatch(command, room, 1, 1),
            }
            if predicate.is_some() {
                crate::graphics::ConditionPredicate::end_scope(&self.device, command);
            }
            self.device.unbind_compute_shader(command);
        }
        // Order the task dispatch's payload and launch-record writes before the indirect mesh
        // draw and mesh/fragment shader reads without flushing render-target attachment caches
        // (`COLOR_ATTACHMENT_*` / `DEPTH_STENCIL_ATTACHMENT_*`). `end_writes_for_task_dispatch`
        // already called `run.graphics_recorded()`, so later transfers, dispatches, and part ends
        // wait on `ALL_COMMANDS`, and `task_payloads.dispatched` includes `COMPUTE_SHADER` in
        // every game barrier.
        self.barrier_between(
            command,
            (
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::AccessFlags::SHADER_WRITE,
            ),
            (
                vk::PipelineStageFlags::DRAW_INDIRECT
                    | vk::PipelineStageFlags::MESH_SHADER_EXT
                    | vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::AccessFlags::INDIRECT_COMMAND_READ
                    | vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::UNIFORM_READ,
            ),
        );
        if task.writes_images() {
            self.rates.source_may_change();
        }
        if task.writes_buffers() {
            self.mesh_counts.draw_writes_buffers();
        }
        self.task_payloads.dispatched = true;
        self.keep_program(task);
        if self
            .kept()
            .buffers
            .last()
            .is_none_or(|buffer| !Arc::ptr_eq(buffer, &chunk))
        {
            self.keep_buffer(&chunk);
        }
        Ok(Some(TaskMeshDraw {
            buffer,
            records: offset + u64::from(room) * payload_bytes,
            payloads,
            draws,
        }))
    }

    /// Pushes the graphics pushed block with the address of `draw`'s payloads.
    pub(super) fn push_task_mesh_block(
        &mut self,
        command: vk::CommandBuffer,
        program: &ShaderProgram,
        draw: &TaskMeshDraw,
    ) {
        let mut pushed: PushedBlock = self.blocks.pushed[super::blocks::GRAPHICS_POINT];
        pushed.stage[TASK_PAYLOADS_ENTRY] = draw.payloads;
        self.push_pushed(command, vk::PipelineBindPoint::GRAPHICS, program, pushed);
    }

    /// Records the mesh draws of `draw`.
    ///
    /// # Safety
    /// The part's rendering instance is open with the mesh-only program and state bound, behind
    /// the barrier from the dispatch that wrote the launch records.
    pub(super) unsafe fn record_task_mesh_draw(
        &self,
        command: vk::CommandBuffer,
        draw: &TaskMeshDraw,
    ) {
        let mesh = self
            .device
            .mesh_shader
            .as_ref()
            .expect("mesh programs are created only with VK_EXT_mesh_shader");
        let stride = RECORD_BYTES as u32;
        // SAFETY: The caller's contract; the arena keeps the records' chunk and the table the
        // count's buffer until the part completes.
        unsafe {
            match draw.draws {
                MeshDraws::Direct(groups) => mesh.cmd_draw_mesh_tasks_indirect(
                    command,
                    draw.buffer,
                    draw.records,
                    groups,
                    stride,
                ),
                MeshDraws::Counted { buffer, offset } => mesh.cmd_draw_mesh_tasks_indirect_count(
                    command,
                    draw.buffer,
                    draw.records,
                    buffer,
                    offset,
                    INDIRECT_TASK_GROUPS,
                    stride,
                ),
            }
        }
    }
}
