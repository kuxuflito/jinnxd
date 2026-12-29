//! Fixed-function state commands: the state objects a command buffer binds, and the stencil,
//! blend, depth, rasterization and primitive restart values it sets.
use crate::{
    draw::Stencil,
    entries::Entry,
    executor::{Executor, StateCommand, floats},
    record::{Charge, Command, CompactRole, Dispatch, Length, NO_EFFECT, Recorded, Run},
    state,
    unsupported::unsupported,
};
use jinnxd_gpu::{HostDriverContext, HostDriverError};
use jinnxd_vulkan::driver::DriverComparison;

/// The command memory of one method word.
const METHOD_WORD_BYTES: u64 = 4;

pub(crate) const SWITCH2_ENTRIES: &[(&str, Entry)] = &[
    // The mode parameterizes conservative rasterization, which the enable refuses, so it has
    // no effect while rasterization stays standard.
    ("nvnCommandBufferSetConservativeRasterMode", Entry::NOTHING),
];

pub(crate) const ENTRIES: &[(&str, Entry)] = &[
    (
        "nvnCommandBufferBindBlendState",
        Entry::Record(
            &Recorded::with(
                &[(1, Length::Fixed(state::blend::SIZE as u32))],
                Run::State(Dispatch::Direct(StateCommand::BindBlendState)),
            )
            .compacting(CompactRole::BlendTarget)
            .taking(0, 0),
        ),
    ),
    (
        "nvnCommandBufferBindChannelMaskState",
        Entry::Record(
            &Recorded::with(
                &[(1, Length::Fixed(state::channel_mask::SIZE as u32))],
                Run::State(Dispatch::Direct(StateCommand::BindChannelMaskState)),
            )
            .compacting(CompactRole::SingleSlot)
            .taking(0, 0),
        ),
    ),
    (
        "nvnCommandBufferBindColorState",
        Entry::Record(
            &Recorded::with(
                &[(1, Length::Fixed(state::color::SIZE as u32))],
                Run::State(Dispatch::Direct(StateCommand::BindColorState)),
            )
            .compacting(CompactRole::SingleSlot)
            .taking(0, 0),
        ),
    ),
    (
        "nvnCommandBufferBindDepthStencilState",
        Entry::Record(
            &Recorded::with(
                &[(1, Length::Fixed(state::depth_stencil::SIZE as u32))],
                Run::State(Dispatch::Direct(StateCommand::BindDepthStencilState)),
            )
            .compacting(CompactRole::SingleSlot)
            .taking(0, 0),
        ),
    ),
    (
        "nvnCommandBufferBindMultisampleState",
        Entry::Record(
            &Recorded::with(
                &[(1, Length::Fixed(state::multisample::SIZE as u32))],
                Run::State(Dispatch::Direct(StateCommand::BindMultisampleState)),
            )
            .compacting(CompactRole::SingleSlot)
            .taking(0, 0),
        ),
    ),
    (
        "nvnCommandBufferBindPolygonState",
        Entry::Record(
            &Recorded::with(
                &[(1, Length::Fixed(state::polygon::SIZE as u32))],
                Run::State(Dispatch::Direct(StateCommand::BindPolygonState)),
            )
            .compacting(CompactRole::SingleSlot)
            .taking(0, 0),
        ),
    ),
    (
        "nvnCommandBufferSetBlendColor",
        Entry::Record(
            &Recorded::with(
                &[(1, Length::Fixed(16))],
                Run::State(Dispatch::Direct(StateCommand::SetBlendColor)),
            )
            .compacting(CompactRole::SingleSlot)
            .taking(0, 0),
        ),
    ),
    (
        "nvnCommandBufferSetStencilRef",
        Entry::Record(
            &Recorded::plain(Run::State(Dispatch::Direct(StateCommand::SetStencil(
                Stencil::Reference,
            ))))
            .compacting(CompactRole::StencilFaces)
            .taking(2, 0),
        ),
    ),
    (
        "nvnCommandBufferSetStencilMask",
        Entry::Record(
            &Recorded::plain(Run::State(Dispatch::Direct(StateCommand::SetStencil(
                Stencil::WriteMask,
            ))))
            .compacting(CompactRole::StencilFaces)
            .taking(2, 0),
        ),
    ),
    (
        "nvnCommandBufferSetStencilValueMask",
        Entry::Record(
            &Recorded::plain(Run::State(Dispatch::Direct(StateCommand::SetStencil(
                Stencil::CompareMask,
            ))))
            .compacting(CompactRole::StencilFaces)
            .taking(2, 0),
        ),
    ),
    (
        "nvnCommandBufferSetAlphaRef",
        Entry::Record(
            &Recorded::plain(Run::State(Dispatch::Call(|executor, command, _, _| {
                executor.draws.set_alpha_test_value(command.float(0));
                Ok(())
            })))
            .taking(0, 1),
        ),
    ),
    (
        "nvnCommandBufferSetDepthBounds",
        Entry::Record(&Recorded::plain(Run::State(Dispatch::Call(set_depth_bounds))).taking(1, 2)),
    ),
    (
        "nvnCommandBufferSetPolygonOffsetClamp",
        Entry::Record(
            &Recorded::plain(Run::State(Dispatch::Direct(
                StateCommand::SetPolygonOffsetClamp,
            )))
            .taking(0, 3),
        ),
    ),
    (
        "nvnCommandBufferSetPatchSize",
        Entry::Record(
            &Recorded::plain(Run::State(Dispatch::Call(|executor, command, _, _| {
                executor.draws.set_patch_size(command.argument(0) as u32);
                Ok(())
            })))
            .taking(1, 0),
        ),
    ),
    (
        "nvnCommandBufferSetLineWidth",
        Entry::Record(
            &Recorded::plain(Run::State(Dispatch::Call(|executor, command, _, _| {
                executor.draws.recorder().set_line_width(command.float(0));
                Ok(())
            })))
            .taking(0, 1),
        ),
    ),
    (
        "nvnCommandBufferSetPointSize",
        Entry::Record(
            &Recorded::plain(Run::State(Dispatch::Call(|executor, command, _, _| {
                executor.draws.set_point_size(command.float(0));
                Ok(())
            })))
            .taking(0, 1),
        ),
    ),
    (
        "nvnCommandBufferSetDepthClamp",
        Entry::Record(
            &Recorded::plain(Run::State(Dispatch::Direct(StateCommand::SetDepthClamp)))
                .taking(1, 0),
        ),
    ),
    (
        "nvnCommandBufferSetRenderEnable",
        Entry::Record(
            &Recorded::plain(Run::State(Dispatch::Direct(StateCommand::SetRenderEnable)))
                .taking(1, 0),
        ),
    ),
    (
        "nvnCommandBufferSetRenderEnableConditional",
        Entry::Record(
            &Recorded::plain(Run::State(Dispatch::Direct(
                StateCommand::SetRenderEnableConditional,
            )))
            .taking(2, 0),
        ),
    ),
    (
        "nvnCommandBufferSetSampleMask",
        Entry::Record(
            &Recorded::plain(Run::State(Dispatch::Direct(StateCommand::SetSampleMask)))
                .taking(1, 0),
        ),
    ),
    (
        "nvnCommandBufferSetRasterizerDiscard",
        Entry::Record(
            &Recorded::plain(Run::State(Dispatch::Direct(
                StateCommand::SetRasterizerDiscard,
            )))
            .taking(1, 0),
        ),
    ),
    (
        "nvnCommandBufferSetConservativeRasterEnable",
        Entry::Record(
            &Recorded::plain(Run::State(Dispatch::Call(set_conservative_raster))).taking(1, 0),
        ),
    ),
    (
        "nvnCommandBufferSetSubpixelPrecisionBias",
        Entry::Record(
            &Recorded::plain(Run::State(Dispatch::Call(set_subpixel_precision_bias))).taking(2, 0),
        ),
    ),
    (
        "nvnCommandBufferSetProvokingVertexMode",
        Entry::Record(
            &Recorded::plain(Run::State(Dispatch::Call(|executor, command, _, _| {
                executor
                    .draws
                    .set_provoking_vertex(command.argument(0) as u32)
            })))
            .taking(1, 0),
        ),
    ),
    (
        "nvnCommandBufferSetPrimitiveRestart",
        Entry::Record(
            &Recorded::plain(Run::State(Dispatch::Direct(
                StateCommand::SetPrimitiveRestart,
            )))
            .compacting(CompactRole::SingleSlot)
            .taking(2, 0),
        ),
    ),
    (
        "nvnCommandBufferSetGeometryProcessingMode",
        Entry::Record(
            &Recorded::plain(Run::State(Dispatch::Call(|executor, command, _, _| {
                executor.draws.set_geometry_mode(command.argument(0) as u32)
            })))
            .taking(1, 0),
        ),
    ),
    // The method of the Ampere compute class (C7C0) selects which SM scheduling group
    // runs compute. The host schedules both engines on its graphics queue and keeps
    // resource dependencies there.
    (
        "nvnCommandBufferSetComputeOverlapMode",
        Entry::Record(&Recorded::plain(NO_EFFECT)),
    ),
    // Color reduction in the 3D class (C797) allows the raster backend to compress
    // similar samples. Host attachments retain their full per-sample values.
    (
        "nvnCommandBufferSetColorReductionEnable",
        Entry::Record(&Recorded {
            charge: Charge::Fixed(METHOD_WORD_BYTES),
            ..Recorded::plain(NO_EFFECT)
        }),
    ),
    (
        "nvnCommandBufferSetColorReductionThresholds",
        Entry::Record(&Recorded {
            charge: Charge::Fixed(2 * METHOD_WORD_BYTES),
            ..Recorded::plain(NO_EFFECT)
        }),
    ),
    // The levels apply only to patches without a control stage, and a draw of those stops.
    (
        "nvnCommandBufferSetInnerTessellationLevels",
        Entry::Record(&Recorded {
            charge: Charge::Fixed(3 * METHOD_WORD_BYTES),
            ..Recorded::plain(NO_EFFECT)
        }),
    ),
    (
        "nvnCommandBufferSetOuterTessellationLevels",
        Entry::Record(&Recorded {
            charge: Charge::Fixed(5 * METHOD_WORD_BYTES),
            ..Recorded::plain(NO_EFFECT)
        }),
    ),
    // A hint for the hardware's stencil culling, which the host has no use for.
    (
        "nvnCommandBufferSetStencilCullCriteria",
        Entry::Record(&Recorded::plain(NO_EFFECT)),
    ),
    // The host does not allocate ZCull storage.
    ("nvnCommandBufferSaveZCullData", Entry::NOTHING),
    ("nvnCommandBufferRestoreZCullData", Entry::NOTHING),
    (
        "nvnCommandBufferSetZCullZF32CompressionEnable",
        Entry::NOTHING,
    ),
    // Binning hints for the console's tiled cache: they leave rendered results unchanged and
    // the host has no equivalent. Both releases emit one method word for the action and two
    // for the tile size.
    (
        "nvnCommandBufferSetTiledCacheAction",
        Entry::Record(&Recorded {
            charge: Charge::Command(METHOD_WORD_BYTES),
            ..Recorded::plain(NO_EFFECT)
        }),
    ),
    (
        "nvnCommandBufferSetTiledCacheTileSize",
        Entry::Record(&Recorded {
            charge: Charge::Command(2 * METHOD_WORD_BYTES),
            ..Recorded::plain(NO_EFFECT)
        }),
    ),
    // Translated programs keep local memory in their own storage.
    (
        "nvnCommandBufferSetShaderScratchMemory",
        Entry::Record(&Recorded::plain(NO_EFFECT)),
    ),
];

/// Binds the blend state object the data holds.
#[inline(always)]
pub(crate) fn bind_blend(
    executor: &mut Executor,
    _: &Command,
    data: &[u8],
    _: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    executor.draws.bind_blend(data);
    Ok(())
}
/// Binds the channel mask state object the data holds.
#[inline(always)]
pub(crate) fn bind_channel_mask(
    executor: &mut Executor,
    _: &Command,
    data: &[u8],
    _: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    executor.draws.bind_channel_mask(data);
    Ok(())
}
/// Binds the color state object the data holds.
#[inline(always)]
pub(crate) fn bind_color(
    executor: &mut Executor,
    _: &Command,
    data: &[u8],
    _: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    executor.draws.bind_color(data);
    Ok(())
}
/// Binds the depth-stencil state object the data holds.
#[inline(always)]
pub(crate) fn bind_depth_stencil(
    executor: &mut Executor,
    _: &Command,
    data: &[u8],
    _: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    executor.draws.bind_depth_stencil(data);
    Ok(())
}
/// Binds the multisample state object the data holds.
#[inline(always)]
pub(crate) fn bind_multisample(
    executor: &mut Executor,
    _: &Command,
    data: &[u8],
    _: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    executor.draws.bind_multisample(data);
    Ok(())
}
/// Binds the polygon state object the data holds.
#[inline(always)]
pub(crate) fn bind_polygon(
    executor: &mut Executor,
    _: &Command,
    data: &[u8],
    _: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    executor.draws.bind_polygon(data);
    Ok(())
}
/// `nvnCommandBufferSetBlendColor(cmd, color)`: the data holds the color's four floats.
#[inline(always)]
pub(crate) fn set_blend_color(
    executor: &mut Executor,
    _: &Command,
    data: &[u8],
    _: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    executor.draws.recorder().set_blend_constants(floats(data));
    Ok(())
}
/// `nvnCommandBufferSetStencil{Ref,Mask,ValueMask}(cmd, faces, value)`.
#[inline(always)]
pub(crate) fn set_stencil(
    executor: &mut Executor,
    command: &Command,
    stencil: Stencil,
) -> Result<(), HostDriverError> {
    let [faces, value] = command.arguments();
    executor.draws.set_stencil(stencil, faces, value);
    Ok(())
}
#[inline(always)]
pub(crate) fn set_primitive_restart(
    executor: &mut Executor,
    command: &Command,
    _: &[u8],
    _: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    executor.draws.set_primitive_restart(command);
    Ok(())
}
/// `nvnCommandBufferSetPolygonOffsetClamp(cmd, factor, units, clamp)`.
#[inline(always)]
pub(crate) fn set_polygon_offset(
    executor: &mut Executor,
    command: &Command,
    _: &[u8],
    _: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    let [factor, units, clamp] = command.floats();
    executor.draws.set_polygon_offset([units, clamp, factor]);
    Ok(())
}
#[inline(always)]
pub(crate) fn set_depth_clamp(
    executor: &mut Executor,
    command: &Command,
    _: &[u8],
    _: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    let enable = command.argument(0) as u8 != 0;
    executor.draws.recorder().set_depth_clamp(enable);
    Ok(())
}
#[inline(always)]
pub(crate) fn set_rasterizer_discard(
    executor: &mut Executor,
    command: &Command,
    _: &[u8],
    _: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    let enable = command.argument(0) as u8 != 0;
    executor.draws.recorder().set_rasterizer_discard(enable);
    Ok(())
}
#[inline(always)]
pub(crate) fn set_sample_mask(
    executor: &mut Executor,
    command: &Command,
    _: &[u8],
    _: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    executor.draws.set_sample_mask(command.argument(0) as u32);
    Ok(())
}
/// `nvnCommandBufferSetRenderEnable(cmd, enable)`: ends an evaluated render condition.
#[inline(always)]
pub(crate) fn set_render_enable(
    executor: &mut Executor,
    command: &Command,
    _: &[u8],
    _: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    executor.draws.end_render_condition()?;
    executor.draws.set_render_enable(command.argument(0) as u8);
    Ok(())
}
/// `nvnCommandBufferSetRenderEnableConditional(cmd, mode, address)`: ends an evaluated render
/// condition and sets a condition on the report at `address`.
#[inline(always)]
pub(crate) fn set_render_enable_conditional(
    executor: &mut Executor,
    command: &Command,
    _: &[u8],
    _: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    executor.draws.end_render_condition()?;
    let [mode, address] = command.arguments();
    let comparison = match mode as u32 {
        0 => DriverComparison::Equal,
        1 => DriverComparison::NotEqual,
        mode => return Err(unsupported_condition_mode(mode)),
    };
    executor.draws.set_render_condition(address, comparison);
    Ok(())
}
#[cold]
fn unsupported_condition_mode(mode: u32) -> HostDriverError {
    unsupported(
        "nvnCommandBufferSetRenderEnableConditional",
        format!("render condition mode {mode}"),
    )
}
/// `nvnCommandBufferSetDepthBounds(cmd, enable, min, max)`.
fn set_depth_bounds(
    executor: &mut Executor,
    command: &Command,
    _: &[u8],
    _: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    let enable = command.argument(0) as u8 != 0;
    let [min, max] = command.floats();
    // Vulkan requires both bounds in [0, 1] without an unrestricted depth range.
    let bounds = enable.then(|| [min.clamp(0.0, 1.0), max.clamp(0.0, 1.0)]);
    executor.draws.set_depth_bounds(bounds)
}
/// `nvnCommandBufferSetConservativeRasterEnable(cmd, enable)`: only disabled.
fn set_conservative_raster(
    _: &mut Executor,
    command: &Command,
    _: &[u8],
    _: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    match command.argument(0) as u8 {
        0 => Ok(()),
        _ => Err(unsupported(
            "nvnCommandBufferSetConservativeRasterEnable",
            "conservative rasterization",
        )),
    }
}
/// `nvnCommandBufferSetSubpixelPrecisionBias(cmd, x_bits, y_bits)`: only no bias, the
/// rasterizer's default precision. A bias adds subpixel bits to vertex snapping, which
/// Vulkan does not control.
fn set_subpixel_precision_bias(
    _: &mut Executor,
    command: &Command,
    _: &[u8],
    _: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    let [x_bits, y_bits] = command.arguments();
    match (x_bits as u32, y_bits as u32) {
        (0, 0) => Ok(()),
        _ => Err(unsupported(
            "nvnCommandBufferSetSubpixelPrecisionBias",
            "a subpixel precision bias",
        )),
    }
}
