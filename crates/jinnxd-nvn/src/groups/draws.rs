//! Draw commands.
use crate::{
    draw::{CountedIndirect, Draw, Indices},
    entries::{self, Entry},
    executor::{DrawCommand, Executor},
    record::{Command, Dispatch, Recorded, Run},
};
use jinnxd_gpu::{HostDriverContext, HostDriverError};

const MESH_TASKS: &str = "nvnCommandBufferDrawMeshTasks";
const MESH_TASKS_INDIRECT: &str = "nvnCommandBufferDrawMeshTasksIndirect";
const ARRAYS: &str = "nvnCommandBufferDrawArrays";
const ARRAYS_INSTANCED: &str = "nvnCommandBufferDrawArraysInstanced";
const ELEMENTS: &str = "nvnCommandBufferDrawElements";
const ELEMENTS_BASE_VERTEX: &str = "nvnCommandBufferDrawElementsBaseVertex";
const ELEMENTS_INSTANCED: &str = "nvnCommandBufferDrawElementsInstanced";
const ELEMENTS_INDIRECT: &str = "nvnCommandBufferDrawElementsIndirect";
const ARRAYS_INDIRECT: &str = "nvnCommandBufferDrawArraysIndirect";

pub(crate) const SWITCH2_ENTRIES: &[(&str, Entry)] = &[(
    MESH_TASKS_INDIRECT,
    Entry::Record(
        &Recorded::plain(Run::Gated(Dispatch::Direct(DrawCommand::MeshTasksIndirect))).taking(1, 0),
    ),
)];

pub(crate) const ENTRIES: &[(&str, Entry)] = &[
    (
        MESH_TASKS,
        Entry::Record(
            &Recorded::plain(Run::Gated(Dispatch::Direct(DrawCommand::MeshTasks))).taking(2, 0),
        ),
    ),
    (
        ARRAYS,
        Entry::Record(
            &Recorded::plain(Run::Gated(Dispatch::Direct(DrawCommand::Arrays))).taking(3, 0),
        ),
    ),
    (
        ARRAYS_INSTANCED,
        Entry::Record(
            &Recorded::plain(Run::Gated(Dispatch::Direct(DrawCommand::ArraysInstanced)))
                .taking(5, 0),
        ),
    ),
    (
        ARRAYS_INDIRECT,
        Entry::Record(
            &Recorded::plain(Run::Gated(Dispatch::Call(draw_arrays_indirect))).taking(2, 0),
        ),
    ),
    (
        ELEMENTS,
        Entry::Record(
            &Recorded::plain(Run::Gated(Dispatch::Direct(DrawCommand::Elements))).taking(4, 0),
        ),
    ),
    (
        ELEMENTS_BASE_VERTEX,
        Entry::Record(
            &Recorded::plain(Run::Gated(Dispatch::Direct(
                DrawCommand::ElementsBaseVertex,
            )))
            .taking(5, 0),
        ),
    ),
    (
        ELEMENTS_INSTANCED,
        Entry::Record(
            &Recorded::plain(Run::Gated(Dispatch::Direct(DrawCommand::ElementsInstanced)))
                .taking(7, 0),
        ),
    ),
    (
        "nvnCommandBufferMultiDrawArraysIndirectCount",
        Entry::Record(
            &Recorded::plain(Run::Gated(Dispatch::Call(multi_draw_arrays_indirect_count)))
                .taking(5, 0),
        ),
    ),
    (
        "nvnCommandBufferMultiDrawElementsIndirectCount",
        Entry::Record(
            &Recorded::plain(Run::Gated(Dispatch::Call(
                multi_draw_elements_indirect_count,
            )))
            .taking(7, 0),
        ),
    ),
    (
        ELEMENTS_INDIRECT,
        Entry::Record(
            &Recorded::plain(Run::Gated(Dispatch::Direct(DrawCommand::ElementsIndirect)))
                .taking(4, 0),
        ),
    ),
];

/// `nvnCommandBufferDrawMeshTasks(cmd, first, count)`.
#[inline(always)]
pub(crate) fn draw_mesh_tasks(
    executor: &mut Executor,
    command: &Command,
    _: &[u8],
    context: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    let [first, count] = command.arguments();
    if count as u32 == 0 || !executor.draws.render_allowed(context)? {
        return Ok(());
    }
    let groups = executor
        .draws
        .mesh_tasks(first as u32, count as u32, MESH_TASKS)?;
    // Mesh output topology comes from the program. NVN triangles select the native
    // triangle list for the unused input-assembly state.
    draw_allowed(executor, MESH_TASKS, 4, groups, context)
}

#[inline(always)]
pub(crate) fn draw_mesh_tasks_indirect(
    executor: &mut Executor,
    command: &Command,
    _: &[u8],
    context: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    if !executor.draws.render_allowed(context)? {
        return Ok(());
    }
    let draw =
        executor
            .draws
            .mesh_tasks_indirect(command.argument(0), MESH_TASKS_INDIRECT, context)?;
    draw_allowed(executor, MESH_TASKS_INDIRECT, 4, draw, context)
}

/// `nvnCommandBufferDrawArraysIndirect(cmd, mode, indirect)`.
fn draw_arrays_indirect(
    executor: &mut Executor,
    command: &Command,
    _: &[u8],
    context: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    let [mode, address] = command.arguments();
    draw_indirect(executor, ARRAYS_INDIRECT, mode, None, address, context)
}

/// `nvnCommandBufferDrawElementsIndirect(cmd, mode, type, indexBuffer, indirect)`.
#[inline(always)]
pub(crate) fn draw_elements_indirect(
    executor: &mut Executor,
    command: &Command,
    _: &[u8],
    context: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    let [mode, kind, indices, address] = command.arguments();
    draw_indirect(
        executor,
        ELEMENTS_INDIRECT,
        mode,
        Some(Indices {
            kind,
            address: indices,
        }),
        address,
        context,
    )
}

fn multi_draw_arrays_indirect_count(
    executor: &mut Executor,
    command: &Command,
    _: &[u8],
    context: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    let [mode, commands, count, maximum, stride] = command.arguments();
    let counted = CountedIndirect {
        commands,
        count,
        maximum: maximum as u32,
        stride: stride as i32,
    };
    draw_counted_indirect(executor, command, mode, None, counted, context)
}

fn multi_draw_elements_indirect_count(
    executor: &mut Executor,
    command: &Command,
    _: &[u8],
    context: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    let [mode, kind, indices, commands, count, maximum, stride] = command.arguments();
    let counted = CountedIndirect {
        commands,
        count,
        maximum: maximum as u32,
        stride: stride as i32,
    };
    draw_counted_indirect(
        executor,
        command,
        mode,
        Some(Indices {
            kind,
            address: indices,
        }),
        counted,
        context,
    )
}

fn draw_counted_indirect(
    executor: &mut Executor,
    command: &Command,
    mode: u64,
    indices: Option<Indices>,
    counted: CountedIndirect,
    context: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    if counted.maximum as i32 <= 0 || !executor.draws.render_allowed(context)? {
        return Ok(());
    }
    let entry = entries::name(usize::from(command.entry()));
    let arguments = executor
        .draws
        .counted_indirect_draw(counted, indices, entry, context)?;
    draw_allowed(executor, entry, mode, arguments, context)
}

#[inline]
fn draw_indirect(
    executor: &mut Executor,
    entry: &'static str,
    mode: u64,
    indices: Option<Indices>,
    address: u64,
    context: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    if !executor.draws.render_allowed(context)? {
        return Ok(());
    }
    let arguments = executor
        .draws
        .indirect_draw(address, indices, entry, context)?;
    draw_allowed(executor, entry, mode, arguments, context)
}

/// `nvnCommandBufferDrawArrays(cmd, mode, first, count)`.
#[inline(always)]
pub(crate) fn draw_arrays(
    executor: &mut Executor,
    command: &Command,
    _: &[u8],
    context: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    let [mode, first, count] = command.arguments();
    draw(executor, ARRAYS, mode, direct(first, count, 0, 1), context)
}
/// `nvnCommandBufferDrawArraysInstanced(cmd, mode, first, count, baseInstance, instances)`.
#[inline(always)]
pub(crate) fn draw_arrays_instanced(
    executor: &mut Executor,
    command: &Command,
    _: &[u8],
    context: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    let [mode, first, count, base_instance, instances] = command.arguments();
    let draw_args = direct(first, count, base_instance, instances);
    draw(executor, ARRAYS_INSTANCED, mode, draw_args, context)
}
/// `nvnCommandBufferDrawElements(cmd, mode, type, count, indexBuffer)`.
#[inline(always)]
pub(crate) fn draw_elements(
    executor: &mut Executor,
    command: &Command,
    _: &[u8],
    context: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    let [mode, kind, count, indices] = command.arguments();
    let draw_args = indexed(
        Indices {
            kind,
            address: indices,
        },
        count,
        0,
        0,
        1,
    );
    draw(executor, ELEMENTS, mode, draw_args, context)
}
/// `nvnCommandBufferDrawElementsBaseVertex(cmd, mode, type, count, indexBuffer, baseVertex)`.
#[inline(always)]
pub(crate) fn draw_elements_base_vertex(
    executor: &mut Executor,
    command: &Command,
    _: &[u8],
    context: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    let [mode, kind, count, indices, base_vertex] = command.arguments();
    let draw_args = indexed(
        Indices {
            kind,
            address: indices,
        },
        count,
        base_vertex,
        0,
        1,
    );
    draw(executor, ELEMENTS_BASE_VERTEX, mode, draw_args, context)
}
/// `nvnCommandBufferDrawElementsInstanced(cmd, mode, type, count, indexBuffer, baseVertex,
/// baseInstance, instances)`.
#[inline(always)]
pub(crate) fn draw_elements_instanced(
    executor: &mut Executor,
    command: &Command,
    _: &[u8],
    context: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    let [
        mode,
        kind,
        count,
        indices,
        base_vertex,
        base_instance,
        instances,
    ] = command.arguments();
    let draw_args = indexed(
        Indices {
            kind,
            address: indices,
        },
        count,
        base_vertex,
        base_instance,
        instances,
    );
    draw(executor, ELEMENTS_INSTANCED, mode, draw_args, context)
}

fn direct(first: u64, count: u64, first_instance: u64, instances: u64) -> Draw {
    Draw::Direct {
        vertices: count as u32,
        instances: instances as u32,
        first_vertex: first as u32,
        first_instance: first_instance as u32,
    }
}
fn indexed(indices: Indices, count: u64, base: u64, first_instance: u64, instances: u64) -> Draw {
    Draw::Indexed {
        indices,
        count: count as u32,
        instances: instances as u32,
        first_index: 0,
        vertex_offset: base as i32,
        first_instance: first_instance as u32,
    }
}
/// Draws with primitive `mode` for `entry`, which errors name.
#[inline]
fn draw(
    executor: &mut Executor,
    entry: &'static str,
    mode: u64,
    draw: Draw,
    context: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    if !executor.draws.render_allowed(context)? {
        return Ok(());
    }
    draw_allowed(executor, entry, mode, draw, context)
}
#[inline]
fn draw_allowed(
    executor: &mut Executor,
    entry: &'static str,
    mode: u64,
    draw: Draw,
    context: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    if let Some(image) = executor.shading_rate.sampled_image() {
        executor.draws.sample_image_alias(image, entry)?;
    }
    executor.rectangles.emit(executor.draws.recorder());
    executor.run_resolved(|executor| {
        executor
            .draws
            .draw(mode, draw, entry, &mut executor.targets, context)
    })
}
