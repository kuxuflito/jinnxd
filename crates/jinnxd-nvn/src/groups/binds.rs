//! Binding commands for programs, buffers, textures, images, samplers, vertex input state and
//! pools. Deferred binds read their arrays at submission (`Run::Deferred`).
use crate::{
    entries::Entry,
    executor::{Executor, StateCommand},
    record::{Command, CompactRole, Dispatch, Length, Object, Recorded, Run},
    release::family::HandleBinding,
    state,
};
use jinnxd_gpu::{HostDriverContext, HostDriverError};

/// `NVNbufferRange`: an address and a size.
const RANGE: u32 = 16;
/// `NVNtextureHandle` and `NVNseparate{Texture,Sampler}Handle`.
const HANDLE: u32 = 8;
/// `count`-argument items of `size` bytes.
const fn counted(count: usize, size: u32) -> Length {
    Length::Counted { count, size }
}

macro_rules! handle_entries {
    ($single:literal, $array:literal, $deferred:literal, $binding:ident, $single_role:ident, $array_role:ident) => {
        &[
            (
                $single,
                Entry::Record(
                    &Recorded::plain(Run::State(Dispatch::Direct(StateCommand::BindHandle(
                        HandleBinding::$binding,
                    ))))
                    .taking(3, 0)
                    .compacting(CompactRole::$single_role),
                ),
            ),
            (
                $array,
                Entry::Record(
                    &Recorded::with(
                        &[(4, counted(3, HANDLE))],
                        Run::State(Dispatch::Direct(StateCommand::BindHandles(
                            HandleBinding::$binding,
                        ))),
                    )
                    .taking(2, 0)
                    .compacting(CompactRole::$array_role),
                ),
            ),
            (
                $deferred,
                Entry::Record(
                    &Recorded::plain(Run::Deferred {
                        item_bytes: HANDLE,
                        execute: |executor, command, data, _| {
                            bind_handles(executor, command, data, HandleBinding::$binding)
                        },
                    })
                    .taking(4, 0),
                ),
            ),
        ]
    };
}
pub(super) const COMBINED_TEXTURES: &[(&str, Entry)] = handle_entries!(
    "nvnCommandBufferBindTexture",
    "nvnCommandBufferBindTextures",
    "nvnCommandBufferBindTexturesDeferred",
    Combined,
    None,
    None
);
pub(super) const SEPARATE_TEXTURES: &[(&str, Entry)] = handle_entries!(
    "nvnCommandBufferBindSeparateTexture",
    "nvnCommandBufferBindSeparateTextures",
    "nvnCommandBufferBindSeparateTexturesDeferred",
    SeparateTexture,
    None,
    None
);
pub(super) const SEPARATE_SAMPLERS: &[(&str, Entry)] = handle_entries!(
    "nvnCommandBufferBindSeparateSampler",
    "nvnCommandBufferBindSeparateSamplers",
    "nvnCommandBufferBindSeparateSamplersDeferred",
    SeparateSampler,
    SeparateSamplerSingle,
    SeparateSamplerMulti
);

pub(crate) const ENTRIES: &[(&str, Entry)] = &[
    (
        "nvnCommandBufferBindProgram",
        Entry::Record(
            &Recorded::with(
                &[(1, Length::Program)],
                Run::State(Dispatch::Direct(StateCommand::BindProgram)),
            )
            .taking(2, 0)
            .compacting(CompactRole::Program),
        ),
    ),
    (
        "nvnCommandBufferBindUniformBuffer",
        Entry::Record(
            &Recorded::plain(Run::State(Dispatch::Direct(
                StateCommand::BindUniformBuffer,
            )))
            .taking(4, 0)
            .compacting(CompactRole::UniformSingle),
        ),
    ),
    (
        "nvnCommandBufferBindUniformBuffers",
        Entry::Record(
            &Recorded::with(
                &[(4, counted(3, RANGE))],
                Run::State(Dispatch::Direct(StateCommand::BindUniformBuffers)),
            )
            .taking(2, 0)
            .compacting(CompactRole::UniformMulti),
        ),
    ),
    (
        "nvnCommandBufferBindUniformBuffersDeferred",
        Entry::Record(
            &Recorded::plain(Run::Deferred {
                item_bytes: RANGE,
                execute: bind_uniform_buffers,
            })
            .taking(4, 0),
        ),
    ),
    (
        "nvnCommandBufferBindStorageBuffer",
        Entry::Record(
            &Recorded::plain(Run::State(Dispatch::Direct(
                StateCommand::BindStorageBuffer,
            )))
            .taking(4, 0)
            .compacting(CompactRole::StorageSingle),
        ),
    ),
    (
        "nvnCommandBufferBindStorageBuffers",
        Entry::Record(
            &Recorded::with(
                &[(4, counted(3, RANGE))],
                Run::State(Dispatch::Direct(StateCommand::BindStorageBuffers)),
            )
            .taking(2, 0)
            .compacting(CompactRole::StorageMulti),
        ),
    ),
    (
        "nvnCommandBufferBindStorageBuffersDeferred",
        Entry::Record(
            &Recorded::plain(Run::Deferred {
                item_bytes: RANGE,
                execute: bind_storage_buffers,
            })
            .taking(4, 0),
        ),
    ),
    (
        "nvnCommandBufferPushGraphicsConstants",
        Entry::Record(
            &Recorded::with(
                &[(4, Length::GraphicsPushConstants)],
                Run::State(Dispatch::Direct(StateCommand::PushGraphicsConstants)),
            )
            .taking(2, 0),
        ),
    ),
    (
        "nvnCommandBufferBindImage",
        Entry::Record(
            &Recorded::plain(Run::State(Dispatch::Direct(StateCommand::BindHandle(
                HandleBinding::Image,
            ))))
            .taking(3, 0),
        ),
    ),
    (
        "nvnCommandBufferBindImages",
        Entry::Record(
            &Recorded::with(
                &[(4, counted(3, HANDLE))],
                Run::State(Dispatch::Direct(StateCommand::BindHandles(
                    HandleBinding::Image,
                ))),
            )
            .taking(2, 0),
        ),
    ),
    (
        "nvnCommandBufferBindImagesDeferred",
        Entry::Record(
            &Recorded::plain(Run::Deferred {
                item_bytes: HANDLE,
                execute: |executor, command, data, _| {
                    bind_handles(executor, command, data, HandleBinding::Image)
                },
            })
            .taking(4, 0),
        ),
    ),
    (
        "nvnCommandBufferBindVertexBuffer",
        Entry::Record(
            &Recorded::plain(Run::State(Dispatch::Direct(StateCommand::BindVertexBuffer)))
                .taking(3, 0)
                .compacting(CompactRole::VertexSingle),
        ),
    ),
    (
        "nvnCommandBufferBindVertexBuffers",
        Entry::Record(
            &Recorded::with(
                &[(3, counted(2, RANGE))],
                Run::State(Dispatch::Direct(StateCommand::BindVertexBuffers)),
            )
            .taking(1, 0)
            .compacting(CompactRole::VertexMulti),
        ),
    ),
    (
        "nvnCommandBufferBindVertexAttribState",
        Entry::Record(
            &Recorded::with(
                &[(2, counted(1, state::vertex_attribute::SIZE as u32))],
                Run::State(Dispatch::Direct(StateCommand::BindVertexAttribState)),
            )
            .taking(0, 0),
        ),
    ),
    (
        "nvnCommandBufferBindVertexStreamState",
        Entry::Record(
            &Recorded::with(
                &[(2, counted(1, state::vertex_stream::SIZE as u32))],
                Run::State(Dispatch::Direct(StateCommand::BindVertexStreamState)),
            )
            .taking(0, 0),
        ),
    ),
    (
        "nvnCommandBufferSetTexturePool",
        Entry::Record(
            &Recorded::resolving(
                &[(1, Object::TexturePool)],
                Run::State(Dispatch::Call(|executor, command, _, _| {
                    executor.draws.set_texture_pool(pool(command));
                    Ok(())
                })),
            )
            .taking(1, 0),
        ),
    ),
    (
        "nvnCommandBufferSetSamplerPool",
        Entry::Record(
            &Recorded::resolving(
                &[(1, Object::SamplerPool)],
                Run::State(Dispatch::Call(|executor, command, _, _| {
                    executor.draws.set_sampler_pool(pool(command));
                    Ok(())
                })),
            )
            .taking(1, 0),
        ),
    ),
];

/// The pool a `SetTexturePool` or `SetSamplerPool` command names; none for a null pool.
fn pool(command: &Command) -> Option<u32> {
    u32::try_from(command.argument(0)).ok()
}

/// Binds the program whose value the data holds to the stages the command names.
#[inline(always)]
pub(crate) fn bind_program(
    executor: &mut Executor,
    command: &Command,
    data: &[u8],
    _: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    executor
        .draws
        .bind_program(command.argument(1) as u32, data);
    Ok(())
}
#[inline(always)]
pub(crate) fn bind_uniform_buffer(
    executor: &mut Executor,
    command: &Command,
    _: &[u8],
    _: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    executor.draws.bind_buffer(command, false)
}
#[inline(always)]
pub(crate) fn bind_uniform_buffers(
    executor: &mut Executor,
    command: &Command,
    data: &[u8],
    _: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    executor.draws.bind_buffers(command, data, false)
}
#[inline(always)]
pub(crate) fn bind_storage_buffer(
    executor: &mut Executor,
    command: &Command,
    _: &[u8],
    _: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    executor.draws.bind_buffer(command, true)
}
#[inline(always)]
pub(crate) fn bind_storage_buffers(
    executor: &mut Executor,
    command: &Command,
    data: &[u8],
    _: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    executor.draws.bind_buffers(command, data, true)
}
#[inline(always)]
pub(crate) fn bind_vertex_buffer(
    executor: &mut Executor,
    command: &Command,
    _: &[u8],
    _: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    executor.draws.bind_vertex_buffer(command)
}
#[inline(always)]
pub(crate) fn bind_vertex_buffers(
    executor: &mut Executor,
    command: &Command,
    data: &[u8],
    _: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    executor.draws.bind_vertex_buffers(command, data)
}
#[inline(always)]
pub(crate) fn bind_vertex_attributes(
    executor: &mut Executor,
    command: &Command,
    data: &[u8],
    _: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    executor.draws.bind_attributes(command, data)
}
#[inline(always)]
pub(crate) fn bind_vertex_streams(
    executor: &mut Executor,
    command: &Command,
    data: &[u8],
    _: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    executor.draws.bind_streams(command, data)
}
/// Binds one texture, sampler or image handle.
#[inline(always)]
pub(crate) fn bind_handle(
    executor: &mut Executor,
    command: &Command,
    binding: HandleBinding,
) -> Result<(), HostDriverError> {
    executor.draws.bind_handle(command, binding)
}
/// Binds consecutive texture, sampler or image handles from the command's array.
#[inline(always)]
pub(crate) fn bind_handles(
    executor: &mut Executor,
    command: &Command,
    data: &[u8],
    binding: HandleBinding,
) -> Result<(), HostDriverError> {
    executor.draws.bind_handles(command, data, binding)
}
#[inline(always)]
pub(crate) fn push_graphics(
    executor: &mut Executor,
    command: &Command,
    data: &[u8],
    _: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    executor.draws.push_graphics(command, data)
}
