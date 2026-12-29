//! Switch 2 admission of the Ampere 3D class (`0xc797`), with the method
//! table of NVIDIA's `clc797.h`.
//!
//! The class binds the 3D engine, which stores its registers and runs the
//! actions the Maxwell class (`0xb197`) shares with it at the same offsets
//! and field layouts. This table decides each method once: it is stored,
//! it runs an action only the Ampere class has, it is admitted for some
//! values only, or it fails. A method fails when C797 removed it, when its
//! action is one jinnxd does not perform, or when its value selects a mode
//! jinnxd does not perform. An offset C797 does not name is stored. Switch 1
//! keeps storing every method.

use crate::ThreedError;
use crate::threed_callbacks::WriteCallback;
use crate::threed_registers::{RENDER_ENABLE_OVERRIDE, render_enable_override};
use crate::threed_root_tables::LOAD_ROOT_TABLE;
use std::fmt;

/// Why a C797 method fails.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Rejection {
    /// A Maxwell 3D method that C797 removed.
    Removed,
    /// An action jinnxd does not perform.
    Unsupported,
    /// A value that selects a mode jinnxd does not perform.
    UnsupportedValue,
    /// A root table load at an unaligned offset or past its table.
    RootTableOffset,
}

/// A C797 method that the 3D engine does not admit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AmpereMethodError {
    pub(crate) offset: u32,
    pub(crate) value: u32,
    pub(crate) rejection: Rejection,
}
impl fmt::Display for AmpereMethodError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let reason = match self.rejection {
            Rejection::Removed => "removed from the Ampere 3D class",
            Rejection::Unsupported => "unsupported Ampere 3D method",
            Rejection::UnsupportedValue => "unsupported Ampere 3D method value",
            Rejection::RootTableOffset => "root table load outside its table",
        };
        write!(
            f,
            "{reason}: method {:#x} value {:#x}",
            self.offset, self.value
        )
    }
}
impl std::error::Error for AmpereMethodError {}

/// What the 3D engine does with a C797 method.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Admission {
    /// Stored, with the Maxwell callback of its offset if it has one.
    Store,
    /// Stored, then runs an Ampere action instead of any Maxwell callback.
    Act(WriteCallback),
    /// Stored when the value is this one, which needs no action.
    Only(u32),
    /// Stored when the value is below this one.
    Below(u32),
    /// `CLEAR_REPORT_VALUE`, stored when it resets a counter jinnxd keeps.
    CounterReset,
    Reject(Rejection),
}

/// `SET_INSTANCE_COUNT`, the instance count of an iterated `BEGIN`/`END`.
pub(crate) const SET_INSTANCE_COUNT: u32 = 0x220;
/// `SET_DRAW_CONTROL_A` and `_B`, the topology, instance and base index
/// fields and the instance count of the combined draws.
pub(crate) const SET_DRAW_CONTROL_A: u32 = 0x260;
pub(crate) const SET_DRAW_CONTROL_B: u32 = 0x264;
/// `DRAW_INDEX_BUFFER_BEGIN_END_A` (first index) and `_B` (index count,
/// which draws).
pub(crate) const DRAW_INDEX_BUFFER_BEGIN_END_A: u32 = 0x268;
const DRAW_INDEX_BUFFER_BEGIN_END_B: u32 = 0x26c;
/// `DRAW_VERTEX_ARRAY_BEGIN_END_A` (first vertex) and `_B` (vertex count,
/// which draws).
pub(crate) const DRAW_VERTEX_ARRAY_BEGIN_END_A: u32 = 0x270;
const DRAW_VERTEX_ARRAY_BEGIN_END_B: u32 = 0x274;
/// `SET_ROOT_TABLE_SELECTOR`, the position of the next root table load.
const SET_ROOT_TABLE_SELECTOR: u32 = 0x504;
/// `BEGIN` and `END`.
pub(crate) const BEGIN: u32 = 0x1618;
pub(crate) const END: u32 = 0x1614;

const fn admission(offset: u32) -> Admission {
    use Admission::{Act, Below, CounterReset, Only, Reject, Store};
    match offset {
        // The B197 methods C797 removed whose offsets it leaves unused, among
        // them SET_ISBE_SAVE_RESTORE_PROGRAM, SET_ZT_MARK,
        // SET_SELECT_MAXWELL_TEXTURE_HEADERS, the cache invalidations of all
        // entries, SET_PROGRAM_REGION_A/B, SET_INDEX_BUFFER_C/D,
        // SET_VERTEX_STREAM_LIMIT_A/B, SET_BINDLESS_TEXTURE and
        // SET_TRAP_HANDLER. C797 reuses the offsets of the other removed
        // methods for methods of its own.
        0x74c
        | 0x7ac
        | 0xdb8
        | 0xf10
        | 0xffc
        | 0x120c
        | 0x1210
        | 0x1420
        | 0x1608
        | 0x160c
        | 0x17d0
        | 0x17d4
        | 0x1f00..=0x1ffc
        | 0x2608
        | 0x260c => Reject(Rejection::Removed),
        // NOTIFY, PEER_SEMAPHORE_RELEASE, DRAW_ZERO_INDEX, UNBIND_ALL,
        // DRAW_AUTO, SET_BACK_END_COPY_E (the copy launch), the primitive ID
        // loads, CLEAR_CLIP_ID_SURFACE and the shader performance counter
        // actions.
        0x10c | 0x2f0 | 0x304 | 0x10f4 | 0x123c | 0x1274 | 0x1620 | 0x1624 | 0x19d4 | 0x3334
        | 0x3338 | 0x33e0 | 0x33e4 => Reject(Rejection::Unsupported),
        // SET_ROOT_TABLE_SELECTOR and LOAD_ROOT_TABLE fill the root tables.
        SET_ROOT_TABLE_SELECTOR => Act(WriteCallback::SelectRootTable),
        LOAD_ROOT_TABLE => Act(WriteCallback::LoadRootTable),
        // PM_TRIGGER, PM_TRIGGER_WFI, PM_LOCAL_TRIGGER, PM_TRIGGER_END and the
        // instrumentation methods mark points for performance monitors and
        // profilers; nothing the guest reads depends on them.
        0x140 | 0x144 | 0xf18 | 0x1114 | 0x150 | 0x154 => Store,
        // CHECK_CLASS_VERSION, CHECK_SPH_VERSION and CHECK_AAM_VERSION
        // assert the encodings the driver uses, and the class traps on one it
        // does not support. jinnxd validates each program header and
        // attribute map when it decodes them, so the checks are stored.
        0x16a0 | 0x16a8 | 0x1794 => Store,
        // SET_MME_SHADOW_RAM_CONTROL: the register file reads its shadow RAM
        // mode from this register, so storing it applies track, passthrough
        // and replay, as the FIFO class's method does on Switch 1.
        0x124 => Store,
        // SET_FALCON04 sets the register its macros poll, as on Switch 1;
        // the other Falcon firmware methods have no established effect.
        0x2310 => Store,
        0x2300..=0x237c => Reject(Rejection::Unsupported),
        // SET_MME_SWITCH_STATE names macros that save and restore state
        // around a context switch. jinnxd keeps each channel's state across
        // switches, so no switch loses state and the macros never run.
        0x1ec => Store,
        // SET_GS_MODE's FAST_GS tunes how a pass-through geometry stage
        // runs; the stage's header selects pass-through.
        0x208 => Store,
        // SET_MESH_CONTROL: draws read it, with the mesh shader parameters,
        // to bind task and mesh programs.
        0x114c => Store,
        // Methods that select a mode jinnxd does not perform, admitted at
        // their reset value: SET_POSITION_W_SCALED_OFFSET_ENABLE, SET_MULTI_VIEW,
        // SET_COLOR_RENDER_TO_ZETA_SURFACE and SET_CONSERVATIVE_RASTER. The
        // methods that only parameterize these modes are stored, since they
        // have no effect while the mode is off: the W-scaled offset
        // parameters, the multi-view offsets and the conservative raster
        // control. The 2D class admits rendering to a depth surface because a
        // blit only writes color bits in the layout jinnxd reads depth with;
        // here a color render target over a depth surface would go through
        // the render target path, which is unverified for it.
        0x224 | 0x228 | 0x2b8 | 0x1148 => Only(0),
        // The global render enable, admitted when it leaves rendering to
        // SET_RENDER_ENABLE_C. The render enable override's three modes
        // (use the render enable, always render, never render) are stored,
        // and draws and clears evaluate them.
        0x138 => Only(1),
        RENDER_ENABLE_OVERRIDE => Below(render_enable_override::NEVER_RENDER + 1),
        // SET_INLINE_INDEX4X8_ALIGN and SET_INLINE_INDEX2X16_ALIGN: inline
        // indices start aligned and fill their last word.
        0x1300 | 0x15ec => Only(0),
        0x1530 => CounterReset,
        // REPORT_SEMAPHORE_EXECUTE: a release or report through the class
        // report semaphore path.
        0x168 => Act(WriteCallback::Semaphore),
        END => Act(WriteCallback::IteratedDrawEnd),
        DRAW_INDEX_BUFFER_BEGIN_END_B => Act(WriteCallback::DrawIndexBufferBeginEnd),
        DRAW_VERTEX_ARRAY_BEGIN_END_B => Act(WriteCallback::DrawVertexArrayBeginEnd),
        // INVALIDATE_SAMPLER_CACHE and INVALIDATE_TEXTURE_HEADER_CACHE act as
        // their NO_WFI forms do: methods run in order.
        0x1330 | 0x1334 => Act(WriteCallback::Backend),
        // Offsets C797 does not name are stored with the Maxwell callback of
        // the offset, as on Switch 1: 0x10ac draws a texture and 0xf7c is a
        // texture barrier there. NVN writes other registers the public
        // definition omits, whose effect, if any, is unknown. Each viewport's
        // SET_VARIABLE_PIXEL_RATE_SHADING_CONTROL, with its rate tables and
        // index surfaces, is stored too: translation shades every fragment
        // at the full rate, which a variable rate only coarsens.
        _ => Store,
    }
}

/// Method offsets below the macro methods, which the decoder sends as
/// macro calls instead of register writes.
const METHOD_COUNT: usize = 0x3800 / 4;

static ADMISSIONS: [Admission; METHOD_COUNT] = {
    let mut table = [Admission::Store; METHOD_COUNT];
    let mut index = 0;
    while index < METHOD_COUNT {
        table[index] = admission(index as u32 * 4);
        index += 1;
    }
    table
};

fn lookup(offset: u32) -> Admission {
    ADMISSIONS
        .get(offset as usize / 4)
        .copied()
        .unwrap_or(Admission::Store)
}

/// Admits a C797 method write before the engine stores it: the Ampere
/// action it runs instead of a Maxwell callback, if any.
pub(crate) fn admit(offset: u32, value: u32) -> Result<Option<WriteCallback>, ThreedError> {
    let reject = |rejection| {
        Err(ThreedError::backend(AmpereMethodError {
            offset,
            value,
            rejection,
        }))
    };
    match lookup(offset) {
        Admission::Store => Ok(None),
        Admission::Act(callback) => Ok(Some(callback)),
        Admission::Only(admitted) if value == admitted => Ok(None),
        Admission::Below(limit) if value < limit => Ok(None),
        Admission::CounterReset if crate::report_semaphore::reset_counter(value).is_some() => {
            Ok(None)
        }
        Admission::Only(_) | Admission::Below(_) | Admission::CounterReset => {
            reject(Rejection::UnsupportedValue)
        }
        Admission::Reject(rejection) => reject(rejection),
    }
}

/// Whether a C797 write to `offset` only stores its value, so that the
/// front may drop one that leaves the register unchanged.
#[inline]
pub(crate) fn stores_only(offset: u32) -> bool {
    lookup(offset) == Admission::Store
}

/// The error of a draw whose register at `offset` holds a `value` jinnxd
/// does not draw: a zero instance count under iteration, or a split mode.
pub(crate) fn unsupported_value(offset: u32, value: u32) -> ThreedError {
    ThreedError::backend(AmpereMethodError {
        offset,
        value,
        rejection: Rejection::UnsupportedValue,
    })
}
