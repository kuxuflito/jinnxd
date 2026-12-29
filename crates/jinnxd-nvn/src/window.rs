//! The native producer of an NVN window's textures. Binder windows share their crop,
//! transform and mutex with the guest's VI surface. A Switch 2 window applies its NVN
//! crop at present and uses the registered layer's display slots and compositor.
mod native;

use super::{
    entries::{Driver, Entry},
    fields::{u32_at, u64_at},
    formats,
    guest::{self, Result},
    objects,
    release::build::{BinderWindow, SdkFacts, WindowConnection},
    texture,
};
use jinnxd_cpu::guest::{HostCall, HostCallFailed};
use jinnxd_gpu::{DisplayCrop, DisplayFormat, HostDriverError};
use jinnxd_kernel::{HostWait, wait_in_host_function};
use jinnxd_services::display::{Dequeued, HostNativeWindow, HostSurface, HostWindow};
use std::sync::Arc;

const DEVICE: u32 = 0x00;
const TEXTURES: u32 = 0x08;
const NATIVE_WINDOW: u32 = 0x10;
const TEXTURE_COUNT: u32 = 0x18;
const ACTIVE_TEXTURES: u32 = 0x1c;
/// The present interval minus one, so the cleared builder has an interval of one.
const INTERVAL_LESS_ONE: u32 = 0x20;
pub(crate) const BUILDER_END: u32 = 0x24;
/// `NVN_MAX_WINDOW_TEXTURES` and the fewest a window takes.
const MAX_TEXTURES: u32 = 4;
const MIN_TEXTURES: u32 = 2;
/// `NVNwindowAcquireTextureResult`.
const ACQUIRE_SUCCESS: u64 = 0;
const ACQUIRE_NATIVE_ERROR: u64 = 1;
/// A wait for a free slot without end.
const NO_TIMEOUT: i64 = -1;
/// `NVN_FORMAT_RGBA8`, `NVN_FORMAT_RGBA8_SRGB`, `NVN_FORMAT_RGBX8`: the formats the display
/// scans out as RGBA8.
const DISPLAY_FORMATS: [u32; 3] = [0x25, 0x38, 0x6d];
/// The native producer's vertical display inversion.
const FLIP_VERTICAL: u32 = 2;

/// A window's crop rectangle in its textures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Crop {
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
}

pub(crate) struct Window {
    textures: Box<[(HostSurface, DisplayFormat)]>,
    releases: Releases,
    active: u32,
    interval: u32,
    crop: Option<Crop>,
    native: u64,
    producer: Producer,
}

/// The fence value each texture's acquire sync takes: the completion of the presentation that
/// took the texture off the display, the window's next presentation after the texture's last
/// one, or that last one while the display still shows the texture. Reached before any
/// texture is presented and after a presentation without a fence value, which unbounded pacing
/// makes.
struct Releases {
    values: [u64; MAX_TEXTURES as usize],
    /// The texture of the window's last presentation.
    shown: Option<usize>,
}
impl Releases {
    fn new() -> Self {
        Self {
            values: [crate::timeline::REACHED; MAX_TEXTURES as usize],
            shown: None,
        }
    }
    /// Notes the presentation of `texture`, whose completion reaches fence `value`. Without a
    /// value, the texture's sync is reached and the texture shown before keeps the value of its
    /// own presentation.
    fn presented(&mut self, texture: usize, value: Option<u64>) {
        match value {
            Some(value) => {
                if let Some(shown) = self.shown {
                    self.values[shown] = value;
                }
                self.values[texture] = value;
            }
            None => self.values[texture] = crate::timeline::REACHED,
        }
        self.shown = Some(texture);
    }
    /// The fence value of `texture`'s acquire sync.
    fn released(&self, texture: usize) -> u64 {
        self.values
            .get(texture)
            .copied()
            .unwrap_or(crate::timeline::REACHED)
    }
}

impl Window {
    /// The crop the game set, or the whole of the first texture.
    fn crop_or_full(&self) -> Crop {
        self.crop.unwrap_or(Crop {
            x: 0,
            y: 0,
            width: self.textures[0].0.width as i32,
            height: self.textures[0].0.height as i32,
        })
    }
}

enum Producer {
    /// Binder transactions run outside the driver object lock and can wait on the queue.
    Binder {
        window: Arc<HostWindow>,
        layout: BinderWindow,
    },
    DisplaySession {
        window: HostNativeWindow,
        flip_y: bool,
    },
}

pub(crate) const ENTRIES: &[(&str, Entry)] = &[
    (
        "nvnWindowBuilderSetDefaults",
        Entry::defaults(TEXTURES..BUILDER_END, &[]),
    ),
    ("nvnWindowBuilderSetDevice", Entry::set(&[u64_at(DEVICE)])),
    ("nvnWindowBuilderGetDevice", Entry::get(u64_at(DEVICE))),
    (
        "nvnWindowBuilderSetNativeWindow",
        Entry::set(&[u64_at(NATIVE_WINDOW)]),
    ),
    (
        "nvnWindowBuilderGetNativeWindow",
        Entry::get(u64_at(NATIVE_WINDOW)),
    ),
    (
        "nvnWindowBuilderSetTextures",
        Entry::set(&[u32_at(TEXTURE_COUNT), u64_at(TEXTURES)]),
    ),
    (
        "nvnWindowBuilderGetNumTextures",
        Entry::get(u32_at(TEXTURE_COUNT)),
    ),
    ("nvnWindowBuilderGetTexture", Entry::Call(builder_texture)),
    (
        "nvnWindowBuilderSetNumActiveTextures",
        Entry::set(&[u32_at(ACTIVE_TEXTURES)]),
    ),
    (
        "nvnWindowBuilderGetNumActiveTextures",
        Entry::get(u32_at(ACTIVE_TEXTURES)),
    ),
    (
        "nvnWindowBuilderSetPresentInterval",
        Entry::Call(builder_set_interval),
    ),
    (
        "nvnWindowBuilderGetPresentInterval",
        Entry::Call(builder_interval),
    ),
    ("nvnWindowInitialize", Entry::Call(initialize)),
    ("nvnWindowFinalize", Entry::Call(finalize)),
    ("nvnWindowSetDebugLabel", Entry::NOTHING),
    (
        "nvnWindowGetNativeWindow",
        Entry::Call(|call| query(call, |window| window.native)),
    ),
    (
        "nvnWindowGetNumTextures",
        Entry::Call(|call| query(call, |window| window.textures.len() as u64)),
    ),
    (
        "nvnWindowGetNumActiveTextures",
        Entry::Call(|call| query(call, |window| window.active.into())),
    ),
    (
        "nvnWindowGetPresentInterval",
        Entry::Call(|call| query(call, |window| window.interval.into())),
    ),
    (
        "nvnWindowSetNumActiveTextures",
        Entry::Call(|call| {
            let active = guest::argument(call, 1) as u32;
            with_window(call, |window| {
                window.active = active.clamp(MIN_TEXTURES, window.textures.len() as u32);
            })
        }),
    ),
    (
        "nvnWindowSetPresentInterval",
        Entry::Call(|call| {
            let interval = guest::argument(call, 1) as u32;
            with_window(call, |window| window.interval = interval)
        }),
    ),
    ("nvnWindowSetCrop", Entry::Call(set_crop)),
    ("nvnWindowGetCrop", Entry::Call(crop)),
    ("nvnWindowAcquireTexture", Entry::Call(acquire_texture)),
    ("nvnQueueAcquireTexture", Entry::Call(queue_acquire_texture)),
    ("nvnQueuePresentTexture", Entry::Call(present_texture)),
];

/// `nvnWindowBuilderGetTexture(builder, index)`: null past the builder's textures.
fn builder_texture(call: &mut HostCall<'_>) -> Result {
    Driver::enter(call);
    let [builder, index] = guest::arguments(call);
    let count = guest::read_u32(call, builder + u64::from(TEXTURE_COUNT))?;
    let texture = match u32::try_from(index as i32) {
        Ok(index) if index < count => {
            let textures = guest::read_u64(call, builder + u64::from(TEXTURES))?;
            guest::read_u64(call, textures + u64::from(index) * 8)?
        }
        _ => 0,
    };
    guest::set_result(call, texture);
    Ok(())
}
fn builder_set_interval(call: &mut HostCall<'_>) -> Result {
    Driver::enter(call);
    let [builder, interval] = guest::arguments(call);
    let stored = (interval as u32).wrapping_sub(1);
    guest::write_u32(call, builder + u64::from(INTERVAL_LESS_ONE), stored)
}
fn builder_interval(call: &mut HostCall<'_>) -> Result {
    Driver::enter(call);
    let builder = guest::argument(call, 0);
    let stored = guest::read_u32(call, builder + u64::from(INTERVAL_LESS_ONE))?;
    guest::set_result(call, stored.wrapping_add(1).into());
    Ok(())
}

/// `nvnWindowInitialize(window, builder)`.
fn initialize(call: &mut HostCall<'_>) -> Result {
    let driver = Driver::enter(call);
    let [window, builder] = guest::arguments(call);
    let count = guest::read_u32(call, builder + u64::from(TEXTURE_COUNT))?;
    if !(MIN_TEXTURES..=MAX_TEXTURES).contains(&count) {
        log::error!(target: "Nvn", "a window of {count} textures");
        return Err(HostCallFailed);
    }
    let list = guest::read_u64(call, builder + u64::from(TEXTURES))?;
    let mut textures = Vec::with_capacity(count as usize);
    for index in 0..u64::from(count) {
        let texture = guest::read_u64(call, list + index * 8)?;
        textures.push(texture::current_name(call, driver, texture)?);
    }
    let native = guest::read_u64(call, builder + u64::from(NATIVE_WINDOW))?;
    let device = guest::read_u64(call, builder + u64::from(DEVICE))?;
    let device = objects::load_id(call, device, "window device")?;
    let lower_left = {
        let mut objects = driver.objects();
        objects::entry(&mut objects.devices, device, "window device")?.window_origin_mode == 0
    };
    let surfaces = {
        let objects = driver.objects();
        textures
            .iter()
            .map(|&name| {
                let texture = objects::found(driver.recording_objects.texture(name), "texture")?;
                surface(&texture, objects.images.storage(&texture)?.address)
                    .map_err(|error| call.fail(error))
            })
            .collect::<Result<Vec<_>>>()?
    };
    let producer = match driver.release().sdk {
        SdkFacts::Binder(layout) => {
            if surfaces
                .iter()
                .any(|(_, format)| *format != DisplayFormat::Rgba8)
            {
                return Err(call.fail(crate::unsupported::unsupported(
                    "nvnWindowInitialize",
                    "a non-RGBA8 Binder window",
                )));
            }
            if lower_left
                && native::with_state(call, native, layout, |call| {
                    guest::write_u32(call, native + layout.native_window_transform, FLIP_VERTICAL)
                })?
                .is_none()
            {
                call.restart();
                return Ok(());
            }
            let Some(mut window) = driver.host_window() else {
                return Err(call.fail(crate::unsupported::unsupported(
                    "nvnWindowInitialize",
                    "no open display layer",
                )));
            };
            if layout.window_connection == WindowConnection::Driver {
                window.connect().map_err(|e| call.fail(Box::new(e)))?;
            }
            for (slot, (surface, _)) in surfaces.iter().enumerate() {
                window
                    .preallocate(slot, surface)
                    .map_err(|e| call.fail(Box::new(e)))?;
            }
            Producer::Binder {
                window: Arc::new(window),
                layout,
            }
        }
        SdkFacts::DisplaySession {
            interface,
            swap_chain,
            layer,
        } => {
            let interface = guest::read_u64(call, native + interface)?;
            let swap_chain = guest::read_u64(call, interface + swap_chain)?;
            let layer = guest::read_u64(call, swap_chain + layer)?;
            Producer::DisplaySession {
                window: driver
                    .host_native_window(layer, surfaces.len())
                    .map_err(|e| call.fail(Box::new(e)))?,
                flip_y: lower_left,
            }
        }
    };
    let active = match guest::read_u32(call, builder + u64::from(ACTIVE_TEXTURES))? {
        0 => count,
        active => active.clamp(MIN_TEXTURES, count),
    };
    let interval = guest::read_u32(call, builder + u64::from(INTERVAL_LESS_ONE))?.wrapping_add(1);
    let id = driver.objects().windows.insert(Window {
        textures: surfaces.into_boxed_slice(),
        releases: Releases::new(),
        active,
        interval,
        crop: None,
        native,
        producer,
    });
    objects::store_id(call, window, id)?;
    guest::set_result(call, 1);
    Ok(())
}
fn finalize(call: &mut HostCall<'_>) -> Result {
    let driver = Driver::enter(call);
    let window = guest::argument(call, 0);
    let id = objects::load_id(call, window, "window")?;
    let removed = driver.objects().windows.remove(id);
    if let Some(Window {
        producer: Producer::Binder { window, layout },
        ..
    }) = removed
        && layout.window_connection == WindowConnection::Driver
        && let Err(error) = window.disconnect()
    {
        log::error!(target: "Nvn", "a window's layer did not disconnect: {error}");
        return Err(HostCallFailed);
    }
    objects::clear_id(call, window)
}

/// Runs `access` on the host window of the game's window in `x0`.
fn with_window<R>(call: &mut HostCall<'_>, access: impl FnOnce(&mut Window) -> R) -> Result<R> {
    let driver = Driver::enter(call);
    let window = guest::argument(call, 0);
    let id = objects::load_id(call, window, "window")?;
    let mut objects = driver.objects();
    Ok(access(objects::entry(&mut objects.windows, id, "window")?))
}
fn query(call: &mut HostCall<'_>, read: impl FnOnce(&Window) -> u64) -> Result {
    let value = with_window(call, |window| read(window))?;
    guest::set_result(call, value);
    Ok(())
}

/// `nvnWindowSetCrop(window, x, y, width, height)`: an empty crop is the whole texture. The
/// game's driver keeps the crop for `nvnWindowGetCrop` and hands the native window the same
/// rectangle as left, top, right and bottom, the form the native window's crop takes; it is
/// stored there as the native window stores a crop it is given, an inverted rectangle as none.
fn set_crop(call: &mut HostCall<'_>) -> Result {
    let [_, x, y, width, height] = guest::arguments(call);
    let crop = (width as u32 != 0 && height as u32 != 0).then_some(Crop {
        x: x as i32,
        y: y as i32,
        width: width as i32,
        height: height as i32,
    });
    let Some((native, binder, texture_width, texture_height)) =
        with_window(call, |window| match window.producer {
            Producer::Binder { layout, .. } => Some((
                window.native,
                layout,
                window.textures[0].0.width,
                window.textures[0].0.height,
            )),
            Producer::DisplaySession { .. } => {
                window.crop = crop;
                None
            }
        })?
    else {
        return Ok(());
    };
    let rectangle = match crop {
        Some(crop) => [
            crop.x,
            crop.y,
            crop.x.wrapping_add(crop.width),
            crop.y.wrapping_add(crop.height),
        ],
        None => [0, 0, texture_width as i32, texture_height as i32],
    };
    let [left, top, right, bottom] = rectangle;
    let stored = if right > left && bottom > top {
        rectangle
    } else {
        [0; 4]
    };
    let address = native + binder.native_window_crop;
    match native::with_state(call, native, binder, |call| {
        with_window(call, |window| window.crop = crop)?;
        for (index, value) in stored.into_iter().enumerate() {
            guest::write_u32(call, address + index as u64 * 4, value as u32)?;
        }
        Ok(())
    })? {
        Some(()) => Ok(()),
        None => {
            call.restart();
            Ok(())
        }
    }
}
/// `nvnWindowGetCrop(window, rectangle)`.
fn crop(call: &mut HostCall<'_>) -> Result {
    let driver = Driver::enter(call);
    let [window, rectangle] = guest::arguments(call);
    let id = objects::load_id(call, window, "window")?;
    let crop = {
        let mut objects = driver.objects();
        objects::entry(&mut objects.windows, id, "window")?.crop_or_full()
    };
    for (offset, value) in [crop.x, crop.y, crop.width, crop.height]
        .into_iter()
        .enumerate()
    {
        guest::write_u32(call, rectangle + offset as u64 * 4, value as u32)?;
    }
    Ok(())
}

/// The display surface of a window texture whose bytes are at process address `storage`.
fn surface(
    texture: &texture::Texture,
    storage: u64,
) -> std::result::Result<(HostSurface, DisplayFormat), HostDriverError> {
    let description = &texture.description;
    let format = match description.format {
        0x3d => DisplayFormat::Rgb10A2,
        format if DISPLAY_FORMATS.contains(&format) => DisplayFormat::Rgba8,
        format => {
            return Err(crate::unsupported::unsupported(
                "nvnWindowInitialize",
                format!("window format {format:#x}"),
            ));
        }
    };
    let block = formats::block(description.format).filter(|_| description.target == 1);
    let shown = |size: u64| u32::try_from(size).ok();
    let (Some(block), Some(size)) = (block, texture::storage_size(description).and_then(shown))
    else {
        return Err(crate::unsupported::unsupported(
            "nvnWindowInitialize",
            format!("a window texture the display cannot show: {description:?}"),
        ));
    };
    Ok((
        HostSurface {
            address: storage,
            size,
            width: description.width,
            height: description.height,
            block_height_log2: texture::block_logarithms(description, block)[1],
        },
        format,
    ))
}

/// `nvnWindowAcquireTexture(window, sync, index)`: the slot the layer's queue frees, waiting in
/// the kernel while none is free. The acquire sync is reached once the GPU completed the
/// presentation that took the texture off the display, which bounds how far the game runs ahead
/// of the GPU. In unbounded pacing the sync is reached at once.
fn acquire_texture(call: &mut HostCall<'_>) -> Result {
    let [window, sync, index] = guest::arguments(call);
    acquire(call, window, Some(sync), index)
}
/// `nvnQueueAcquireTexture(queue, window, index)`: the same slot and the same wait, with no
/// sync to fence: the queue's later work follows that presentation in queue order.
fn queue_acquire_texture(call: &mut HostCall<'_>) -> Result {
    let [_, window, index] = guest::arguments(call);
    acquire(call, window, None, index)
}
/// Dequeues a free slot of `window`'s layer and stores its texture index at `index`.
fn acquire(call: &mut HostCall<'_>, window: u64, sync: Option<u64>, index: u64) -> Result {
    let driver = Driver::enter(call);
    let id = objects::load_id(call, window, "window")?;
    let mut objects = driver.objects();
    let window = objects::entry(&mut objects.windows, id, "window")?;
    let dequeued = match &mut window.producer {
        Producer::Binder {
            window: producer, ..
        } => {
            let producer = Arc::clone(producer);
            let (width, height) = (window.textures[0].0.width, window.textures[0].0.height);
            drop(objects);
            let free = producer.free_event().clone();
            free.clear();
            (producer.dequeue(width, height), free)
        }
        Producer::DisplaySession {
            window: producer, ..
        } => {
            let dequeued = producer.dequeue(window.active as usize);
            let free = producer.free_event().clone();
            drop(objects);
            (Ok(dequeued), free)
        }
    };
    let slot = match dequeued {
        (Ok(Dequeued::Slot(slot)), _) => slot,
        (Ok(Dequeued::WouldBlock), free) => match wait_in_host_function(&free, NO_TIMEOUT) {
            Ok(HostWait::Signaled | HostWait::TimedOut | HostWait::Interrupted) => {
                call.restart();
                return Ok(());
            }
            Err(error) => {
                log::error!(target: "Nvn", "window texture wait failed: {error}");
                return Err(HostCallFailed);
            }
        },
        (Err(error), _) => {
            log::error!(target: "Nvn", "window texture acquire: {error}");
            guest::set_result(call, ACQUIRE_NATIVE_ERROR);
            return Ok(());
        }
    };
    if let Some(sync) = sync {
        // Read after the dequeue: the presentation that released the slot recorded its value
        // before the display could release it.
        let released = if driver.unbounded_pacing() {
            crate::timeline::REACHED
        } else {
            let mut objects = driver.objects();
            objects::entry(&mut objects.windows, id, "window")?
                .releases
                .released(slot)
        };
        super::sync::signal_acquired(call, driver, sync, released)?;
    }
    guest::write_u32(call, index, slot as u32)?;
    guest::set_result(call, ACQUIRE_SUCCESS);
    Ok(())
}
/// `nvnQueuePresentTexture(queue, window, index)`: queues the texture's slot after the queue's
/// submissions so far. The display waits until the executor records that position. The queued
/// slot remains unavailable for reuse until presentation releases it.
fn present_texture(call: &mut HostCall<'_>) -> Result {
    let driver = Driver::enter(call);
    let Some(mut claim) = driver.claim_work(call, 1)? else {
        return Ok(());
    };
    let [queue, window, index] = guest::arguments(call);
    let queue = objects::load_id(call, queue, "queue")?;
    let id = objects::load_id(call, window, "window")?;
    let (native, binder, storage, width, height, interval, producer, pools) = {
        let mut objects = driver.objects();
        let pools = objects.pool_ranges.clone();
        let window = objects::entry(&mut objects.windows, id, "window")?;
        let Some(slot) = window.textures.get(index as usize) else {
            log::error!(target: "Nvn", "present of window texture {index}");
            return Err(HostCallFailed);
        };
        let (surface, format) = *slot;
        let crop = window.crop_or_full();
        match &mut window.producer {
            Producer::DisplaySession {
                window: producer,
                flip_y,
            } => {
                let crop = DisplayCrop {
                    left: crop.x,
                    top: crop.y,
                    right: crop.x.saturating_add(crop.width),
                    bottom: crop.y.saturating_add(crop.height),
                    flip_y: *flip_y,
                    ..Default::default()
                };
                let (fence, released) = driver
                    .present(&mut claim, queue, surface.address, pools)
                    .map_err(|e| call.fail(e))?;
                window.releases.presented(index as usize, released);
                return producer
                    .present(
                        index as usize,
                        (surface, format),
                        crop,
                        window.interval,
                        fence,
                    )
                    .map_err(|e| call.fail(e));
            }
            Producer::Binder {
                window: producer,
                layout,
            } => (
                window.native,
                *layout,
                surface.address,
                surface.width,
                surface.height,
                window.interval,
                Arc::clone(producer),
                pools,
            ),
        }
    };
    let address = native + binder.native_window_crop;
    match native::with_state(call, native, binder, |call| {
        let crop = native_crop(call, address, width, height)?;
        let transform = guest::read_u32(call, native + binder.native_window_transform)?;
        let (fence, released) = driver
            .present(&mut claim, queue, storage, pools)
            .map_err(|error| call.fail(error))?;
        let mut objects = driver.objects();
        objects::entry(&mut objects.windows, id, "window")?
            .releases
            .presented(index as usize, released);
        drop(objects);
        producer
            .queue(index as usize, crop, transform, interval as i32, 0, fence)
            .map_err(|error| {
                log::error!(target: "Nvn", "window texture present: {error}");
                HostCallFailed
            })
    })? {
        Some(()) => Ok(()),
        None => {
            call.restart();
            Ok(())
        }
    }
}

/// The native window's crop at `address`, clipped to the presented texture's dimensions;
/// the native window's queue operation clips it to the buffer it sends.
fn native_crop(call: &HostCall<'_>, address: u64, width: u32, height: u32) -> Result<[i32; 4]> {
    let mut crop = [0; 4];
    for (index, value) in crop.iter_mut().enumerate() {
        *value = guest::read_u32(call, address + index as u64 * 4)? as i32;
    }
    let [left, top, right, bottom] = crop;
    Ok([
        left.max(0),
        top.max(0),
        right.min(width as i32),
        bottom.min(height as i32),
    ])
}
