//! The records of symbolic macro values on the back: data RAM homes, the
//! compute class registers that keep a symbolic value, and reads of a value
//! where a use needs it.
use super::{
    Batched, ClassContext, Devices, OrderingEffects, ThreedError, compute_write, flush,
    transfer_error,
};
use crate::MacroSymbol;
use crate::compute::LOAD_INLINE_DATA;
use crate::guest_resources::GuestResources;
use crate::macro_values::{self, GuestRange, Home, MacroValues};

/// The channel's macro value buffer, created on first use.
pub(super) fn values<'a>(
    devices: &'a mut Devices,
    resources: &GuestResources,
) -> Result<&'a MacroValues, ThreedError> {
    if devices.macro_values.is_none() {
        devices.macro_values = Some(MacroValues::new(resources)?);
    }
    Ok(devices.macro_values.as_ref().unwrap())
}

/// A `DWRITE` of `symbol`: data RAM word `word`'s home receives its value
/// at this place in the stream.
pub(super) fn store(
    c: ClassContext<'_>,
    word: u16,
    symbol: MacroSymbol,
) -> Result<(), ThreedError> {
    let ClassContext {
        context,
        devices,
        mut resources,
        compiler,
        ..
    } = c;
    // Batched draws and uniform updates come before the copy in the stream.
    flush(
        devices,
        context,
        &mut resources,
        compiler,
        Batched::DrawsAndUniforms,
    )?;
    let values = values(devices, &resources)?;
    let source = values.source(&mut resources, symbol)?;
    macro_values::copy(&resources, source, values.range(Home::DataRam(word), 1))
}

/// A compute class write of `symbol` at `offset`, a method
/// `macro_values::register_slot` names. A QMD group count word keeps it
/// symbolic, and so does `LOAD_INLINE_DATA` of an upload that streams;
/// `LOAD_INLINE_DATA` of any other upload reads the value first.
pub(super) fn write(
    c: ClassContext<'_>,
    offset: u32,
    symbol: MacroSymbol,
) -> Result<(), ThreedError> {
    if offset == LOAD_INLINE_DATA {
        return inline_data(c, symbol);
    }
    let ClassContext {
        context,
        devices,
        mut resources,
        compiler,
        ..
    } = c;
    flush(
        devices,
        context,
        &mut resources,
        compiler,
        Batched::DrawsAndUniforms,
    )?;
    let store = devices
        .compute
        .write_symbolic(offset)
        .map_err(ThreedError::backend)?;
    let values = values(devices, &resources)?;
    if let Some((from, to)) = store.keep_shadow {
        macro_values::copy(&resources, values.range(from, 1), values.range(to, 1))?;
    }
    if let Some(home) = store.value {
        let source = values.source(&mut resources, symbol)?;
        macro_values::copy(&resources, source, values.range(home, 1))?;
    }
    Ok(())
}

/// Reads the value of `symbol` and writes it at `offset`.
fn write_value(c: ClassContext<'_>, offset: u32, symbol: MacroSymbol) -> Result<(), ThreedError> {
    let value = values(c.devices, &c.resources)?.read_symbol(&c.resources, symbol)?;
    compute_write(c, offset, value)
}

/// `LOAD_INLINE_DATA` of `symbol`: zero takes the word's place in an
/// upload that streams, and the value is copied over it on the GPU.
fn inline_data(c: ClassContext<'_>, symbol: MacroSymbol) -> Result<(), ThreedError> {
    let ClassContext {
        context,
        devices,
        mut resources,
        compiler,
        qmds,
    } = c;
    if !devices.inline.streams_next_word() {
        return write_value(
            ClassContext {
                context,
                devices,
                resources,
                compiler,
                qmds,
            },
            LOAD_INLINE_DATA,
            symbol,
        );
    }
    flush(
        devices,
        context,
        &mut resources,
        compiler,
        Batched::DrawsAndUniforms,
    )?;
    let store = devices
        .compute
        .write_symbolic(LOAD_INLINE_DATA)
        .map_err(ThreedError::backend)?;
    let mut ordering = OrderingEffects::new(context, devices.architecture);
    let Devices {
        transfers, inline, ..
    } = devices;
    let address = transfers
        .with_sink(&mut resources, &mut ordering, |sink| {
            inline.load_placeholder(sink)
        })
        .map_err(transfer_error)?;
    ordering.signal_after_counters(&mut resources)?;
    // Both guest ranges exist before either's buffer range is taken: the
    // second's buffers can replace the first's.
    let destination = GuestRange::create(&mut resources, address, 4, true)?;
    let values = values(devices, &resources)?;
    let source = values.source(&mut resources, symbol)?;
    let destination = destination.get(&mut resources)?;
    if let Some(home) = store.value {
        macro_values::copy(&resources, source, values.range(home, 1))?;
    }
    macro_values::copy(&resources, source, destination)
}
