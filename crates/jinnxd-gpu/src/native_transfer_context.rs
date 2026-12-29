//! Channel-owned transfer effects over live GPU mappings.
use crate::{
    CommandWords, GuestResources, InlineEngine, NativeTransferSink, TransferError, TransferOrdering,
};

/// Channel transfer settings; helper execution belongs to the render owner.
pub(crate) struct NativeTransferContext {
    fast_2d_copy: bool,
}
impl NativeTransferContext {
    pub(crate) fn new(fast_2d_copy: bool) -> Self {
        Self { fast_2d_copy }
    }

    /// Use the retained live reader without taking the mapping writer lock.
    /// Tracked accesses may invoke mapping or cache callbacks.
    pub(crate) fn with_sink<O: TransferOrdering, T>(
        &self,
        resources: &mut GuestResources,
        ordering: &mut O,
        action: impl FnOnce(&mut NativeTransferSink<'_, O>) -> Result<T, TransferError>,
    ) -> Result<T, TransferError> {
        let mut sink = NativeTransferSink {
            memory: &resources.channel.memory,
            maps: resources.maps,
            buffers: resources.buffers,
            gal: &mut resources.renderer_resources.gal,
            textures: resources.textures,
            sync: &resources.channel.sync,
            ordering,
            fast_2d_copy: self.fast_2d_copy,
        };
        action(&mut sink)
    }

    pub(crate) fn inline_launch(
        &self,
        engine: &mut InlineEngine,
        registers: &[u32; 12],
        flags: u32,
    ) -> Result<(), TransferError> {
        engine.launch_from_state(registers, flags)
    }

    pub(crate) fn inline_data<O: TransferOrdering>(
        &self,
        engine: &mut InlineEngine,
        words: CommandWords<'_>,
        resources: &mut GuestResources,
        ordering: &mut O,
    ) -> Result<(), TransferError> {
        self.with_sink(resources, ordering, |sink| engine.load(words, sink))
    }
}
