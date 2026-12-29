//! Register write callbacks, selected after the register value is written.
use crate::threed_dirty::REGISTER_BYTES;

/// What a write to a register runs once the register is set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WriteCallback {
    DrawBegin,
    DrawEnd,
    /// Mark the next draw as indexed.
    IndexBufferCount,
    /// Append packed 8-bit, 16-bit or 32-bit inline indices.
    InlineIndex,
    /// Begin and end one non-indexed instance.
    DrawVertexArrayInstance,
    /// Begin and end one indexed instance.
    DrawIndexBufferInstance,
    /// End a Switch 2 draw, with `SET_INSTANCE_COUNT` instances when its
    /// `BEGIN` enables instance iteration.
    IteratedDrawEnd,
    /// Begin and end a Switch 2 indexed draw under `SET_DRAW_CONTROL_A`.
    DrawIndexBufferBeginEnd,
    /// Begin and end a Switch 2 non-indexed draw under `SET_DRAW_CONTROL_A`.
    DrawVertexArrayBeginEnd,
    /// Append uniform buffer data.
    UniformBufferUpdate,
    /// Bind or disable one stage uniform buffer slot.
    UniformBufferBind,
    Clear,
    DrawTexture,
    LoadBlendUcodeStart,
    LoadBlendUcodeInstruction,
    SetFalcon04,
    /// Set the table and offset of the next Switch 2 root table load.
    SelectRootTable,
    /// Load a word into a Switch 2 root table.
    LoadRootTable,
    /// Delegate DMA, texture barrier, cache invalidation and counter reset
    /// operations to the backend. The Switch 2 cache invalidations with a
    /// wait for idle use it too.
    Backend,
    /// Delegate a report semaphore method or a syncpoint increment to the
    /// backend once the deferred draws are issued: the value it writes
    /// follows them.
    Semaphore,
    /// Delegate a stream-out write pointer load
    /// (`SET_STREAM_OUT_BUFFER_LOAD_WRITE_POINTER`) to the backend once the
    /// deferred draws are issued: their captures end before it.
    WritePointerLoad,
}

impl WriteCallback {
    /// Whether the callback appends the written word to a stream of data
    /// (uniform data, inline indices, blend microcode) rather than running
    /// an operation on the engine's state.
    pub(crate) fn appends_data(self) -> bool {
        matches!(
            self,
            Self::UniformBufferUpdate | Self::InlineIndex | Self::LoadBlendUcodeInstruction
        )
    }
}

const fn write_callback(offset: u32) -> Option<WriteCallback> {
    Some(match offset {
        0x1618 => WriteCallback::DrawBegin,
        0x1614 => WriteCallback::DrawEnd,
        0x17e0 => WriteCallback::IndexBufferCount,
        0x1304 | 0x15f0 | 0x15e8 => WriteCallback::InlineIndex,
        0x1214 | 0x1218 => WriteCallback::DrawVertexArrayInstance,
        0x17e4..=0x17f8 => WriteCallback::DrawIndexBufferInstance,
        0x2390..=0x23cc => WriteCallback::UniformBufferUpdate,
        0x2410 | 0x2430 | 0x2450 | 0x2470 | 0x2490 => WriteCallback::UniformBufferBind,
        0x19d0 => WriteCallback::Clear,
        0x10ac => WriteCallback::DrawTexture,
        0xdf0 => WriteCallback::LoadBlendUcodeStart,
        0xdf4 => WriteCallback::LoadBlendUcodeInstruction,
        0x2310 => WriteCallback::SetFalcon04,
        0x1b4 | 0x1b0 | 0x1424 | 0x1428 | 0xde0 | 0xf7c | 0x1530 => WriteCallback::Backend,
        0x2c8 | 0x1b0c => WriteCallback::Semaphore,
        0x390 | 0x3b0 | 0x3d0 | 0x3f0 => WriteCallback::WritePointerLoad,
        _ => return None,
    })
}

const REGISTER_COUNT: usize = REGISTER_BYTES / 4;

static WRITE_CALLBACKS: [Option<WriteCallback>; REGISTER_COUNT] = {
    let mut table = [None; REGISTER_COUNT];
    let mut index = 0;
    while index < REGISTER_COUNT {
        table[index] = write_callback(index as u32 * 4);
        index += 1;
    }
    table
};

/// The callback of the register at `offset`, a validated register offset.
pub(crate) fn register_callback(offset: u32) -> Option<WriteCallback> {
    WRITE_CALLBACKS[offset as usize / 4]
}
