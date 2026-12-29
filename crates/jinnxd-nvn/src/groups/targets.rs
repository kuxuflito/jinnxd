//! Render targets and the rectangles that bound drawing to them: `SetRenderTargets`, viewports,
//! scissors and depth ranges.
use crate::{
    commands,
    draw::DrawState,
    entries::{Driver, Entry},
    executor::{Executor, StateCommand, floats},
    guest, guest_texture,
    image_table::{Backing, Rebacking},
    images::{Access, BlockView, Reach, WrittenRegion},
    record::{
        ARGUMENTS, Command, Dispatch, FLOATS, Length, Recorded, Run, copy, element_address,
        texture_record,
    },
    texture::{self, RECORD_SIZE, Registration, VIEW_SIZE, View},
    unsupported::unsupported,
};
use jinnxd_cpu::guest::{HostCall, HostCallFailed};
use jinnxd_gpu::{HostDriverContext, HostDriverError, TextureInfo};
use jinnxd_vulkan::{Format, driver::TargetSet, graphics::ImageView};
use std::sync::Arc;

/// The counters under which bound targets' GPU writes were registered.
#[derive(Clone, Copy, PartialEq, Eq)]
struct WriteKey {
    /// Global write-back, reload, remap and alias-registration count
    /// (`HostImages::write_registration`).
    registration: u64,
    /// Overlapping paged-image write count (`HostImages::paged_overlap_writes`), or zero when
    /// no covered attachment can overlap another paged image.
    overlap: u64,
    /// Pool completion sequence (`HostPools::recording`), so `gpu_writes` runs in every
    /// completion.
    completion: u64,
    /// Present frame number (`HostImages::current_frame`), so `last_used_frame` stays fresh.
    frame: u64,
    /// Recorder epoch, or zero when no covered attachment needs per-epoch updates.
    epoch: u64,
}
impl WriteKey {
    /// The current value of every counter.
    fn current(draws: &mut DrawState) -> Self {
        Self {
            registration: draws.images.write_registration(),
            overlap: draws.images.paged_overlap_writes(),
            completion: draws.pools.recording(),
            frame: draws.images.current_frame(),
            epoch: draws.recorder().epoch(),
        }
    }
}

/// Which components of [`WriteKey`] the cached `Targets::write_use` depends on.
#[derive(Clone, Copy, Default)]
struct WriteScope {
    watch_overlap: bool,
    watch_epoch: bool,
    /// Every attachment that watches overlaps held exclusive whole-image ownership at
    /// registration, so unrelated overlapping writes leave the registration valid while every
    /// such attachment keeps whole-image ownership.
    whole_owners_only: bool,
}

/// Per-attachment write registration cached by a draw or whole-view clear.
#[derive(Clone, Copy)]
struct TargetRegistration {
    key: WriteKey,
    watch_overlap: bool,
    watch_epoch: bool,
    whole_owner: bool,
}

/// The bound render targets: each color target's slot and view, the depth target and the
/// extent, which a texture clear binds again. A remap or absorption updates the views.
#[derive(Default)]
pub(crate) struct Targets {
    colors: Vec<(u32, Target)>,
    color_indices: [Option<usize>; COLOR_TARGETS],
    depth: Option<Target>,
    pub(crate) extent: [u32; 2],
    /// The key under which the targets' GPU writes were registered; none from the bind to the
    /// first command that writes them.
    write_use: Option<WriteKey>,
    write_scope: WriteScope,
    /// Raw `(count, data)` of the last `SetRenderTargets` call so identical re-binds skip
    /// re-resolving views and clearing `write_use`.
    last_bind_count: usize,
    last_bind_data: Vec<u8>,
    /// Last frame in which bound targets' `last_used_frame` was touched on an identical re-bind.
    last_bind_frame: Option<u64>,
    /// Set when a surface absorption or eviction invalidated views kept on a parked queue;
    /// resolved lazily when that queue becomes active again.
    stale_views: bool,
}
/// The targets last sent to the recorder, from any queue: each color target's slot and view,
/// the depth view and the extent.
#[derive(Default)]
pub(crate) struct BoundTargets {
    colors: Vec<(u32, Arc<ImageView>)>,
    depth: Option<Arc<ImageView>>,
    extent: [u32; 2],
    /// Whether the recorder holds these targets.
    current: bool,
}
impl Targets {
    /// Drops the targets whose texture's image id `released` holds, sorted: their memory pool
    /// was finalized, and the id can name a new image. A draw then has no target in that place,
    /// as when none is bound there. True when a target was dropped.
    pub(crate) fn drop_released(&mut self, released: &[u32]) -> bool {
        let named = |target: &Target| {
            released
                .binary_search(&target.registration.texture.image)
                .is_ok()
        };
        let colors = self.colors.len();
        self.colors.retain(|(_, target)| !named(target));
        let depth = self.depth.take_if(|target| named(target)).is_some();
        let changed = depth || self.colors.len() != colors;
        if changed {
            self.index_colors();
            self.last_bind_data.clear();
            self.last_bind_frame = None;
            if self.colors.is_empty() && self.depth.is_none() {
                self.stale_views = false;
            }
        }
        changed
    }
    /// Applies a storage change to the attachments of this queue. An unmap invalidates the
    /// registered write use so a draw before the next mapping reaches the unbacked texture.
    pub(crate) fn remap(
        &mut self,
        change: &Rebacking,
        draws: &mut DrawState,
    ) -> Result<bool, HostDriverError> {
        if change.backing == Backing::Paged {
            return Ok(false);
        }
        let mut changed = false;
        let mut named = false;
        let backed = matches!(change.backing, Backing::Storage(_));
        for target in self
            .colors
            .iter_mut()
            .map(|(_, target)| target)
            .chain(&mut self.depth)
        {
            if draws
                .images
                .listed_surface(target.registration.texture.image)
                == Some(change.id)
            {
                named = true;
                if backed {
                    target.resolve(draws)?;
                    changed = true;
                }
            }
        }
        if named {
            self.forget_write_use();
            self.last_bind_data.clear();
            self.last_bind_frame = None;
        }
        Ok(changed)
    }
    fn index_colors(&mut self) {
        self.color_indices.fill(None);
        for (index, (slot, _)) in self.colors.iter().enumerate() {
            self.color_indices[*slot as usize] = Some(index);
        }
    }

    /// The next draw renders to the targets, once all its writes are registered.
    pub(crate) fn rendered(&self, draws: &mut DrawState) -> Result<(), HostDriverError> {
        self.attachments()
            .try_for_each(|target| target.rendered(draws))
    }

    fn attachments(&self) -> impl Iterator<Item = &Target> {
        self.colors
            .iter()
            .map(|(_, target)| target)
            .chain(self.depth.iter())
    }

    fn attachments_mut(&mut self) -> impl Iterator<Item = &mut Target> {
        self.colors
            .iter_mut()
            .map(|(_, target)| target)
            .chain(self.depth.iter_mut())
    }

    /// Marks this queue's bound views stale so they re-resolve lazily if the queue runs again.
    pub(crate) fn invalidate_views(&mut self) {
        self.forget_write_use();
        self.last_bind_data.clear();
        self.last_bind_frame = None;
        if !self.colors.is_empty() || self.depth.is_some() {
            self.stale_views = true;
        }
    }

    /// Re-resolves every backed bound attachment's host view and clears cached write registrations.
    fn resolve_attachments(&mut self, draws: &mut DrawState) -> Result<(), HostDriverError> {
        for target in self
            .colors
            .iter_mut()
            .map(|(_, target)| target)
            .chain(&mut self.depth)
        {
            if draws
                .images
                .target_is_backed(target.registration.texture.image)
            {
                target.resolve(draws)?;
            }
        }
        self.forget_write_use();
        self.last_bind_data.clear();
        self.last_bind_frame = None;
        self.stale_views = false;
        Ok(())
    }

    /// Makes the next command that writes the targets register every attachment.
    fn forget_write_use(&mut self) {
        self.write_use = None;
        self.write_scope = WriteScope::default();
        for target in self.attachments_mut() {
            target.registered = None;
        }
    }
}
impl BoundTargets {
    /// Makes the next bind send the targets again, whatever it held.
    pub(crate) fn forget(&mut self) {
        self.current = false;
    }
    fn holds(&self, targets: &Targets) -> bool {
        let same_view = |bound: &Arc<ImageView>, view: &Arc<ImageView>| Arc::ptr_eq(bound, view);
        self.current
            && self.extent == targets.extent
            && self.colors.len() == targets.colors.len()
            && self
                .colors
                .iter()
                .zip(&targets.colors)
                .all(|((slot, view), (bound, target))| {
                    slot == bound && same_view(view, &target.host)
                })
            && match (&self.depth, &targets.depth) {
                (None, None) => true,
                (Some(view), Some(target)) => same_view(view, &target.host),
                _ => false,
            }
    }
}
/// A bound target's texture and view, retained so that its GPU writes register again after
/// each fence.
struct Target {
    registration: Registration,
    host: Arc<ImageView>,
    /// The blocks of the texture the target renders, when it renders into a target surface.
    block: Option<BlockView>,
    /// The registration under which the target's GPU writes were recorded as a draw records them.
    registered: Option<TargetRegistration>,
}
impl Target {
    /// Whether the target's writes are registered under `current`, the current counters.
    fn is_registered(&self, draws: &DrawState, current: WriteKey) -> bool {
        let Some(registered) = self.registered else {
            return false;
        };
        let image = self.registration.texture.image;
        if draws.images.image_alias_is_stale(image) {
            return false;
        }
        let expected_epoch = if registered.watch_epoch {
            current.epoch
        } else {
            0
        };
        if registered.key.registration != current.registration
            || registered.key.completion != current.completion
            || registered.key.frame != current.frame
            || registered.key.epoch != expected_epoch
        {
            return false;
        }
        if !registered.watch_overlap || registered.key.overlap == current.overlap {
            return true;
        }
        registered.whole_owner && draws.images.target_is_whole_owner(image)
    }

    /// The registration of the target's writes under `current`, the current counters.
    fn record_registration(&self, draws: &DrawState, current: WriteKey) -> TargetRegistration {
        let image = self.registration.texture.image;
        let watch_overlap = draws.images.target_watches_overlaps(image);
        let watch_epoch = self.block.is_some() || draws.images.target_needs_epoch(image);
        let whole_owner = watch_overlap && draws.images.target_is_whole_owner(image);
        TargetRegistration {
            key: WriteKey {
                overlap: if watch_overlap { current.overlap } else { 0 },
                epoch: if watch_epoch { current.epoch } else { 0 },
                ..current
            },
            watch_overlap,
            watch_epoch,
            whole_owner,
        }
    }
    fn prepare_write(
        &self,
        draws: &mut DrawState,
        reach: Reach,
    ) -> Result<std::ops::Range<u64>, HostDriverError> {
        draws.prepare_attachment_write(
            &self.registration.texture,
            &self.host,
            self.block,
            reach,
            TARGETS,
        )
    }

    /// Prepares the target for a draw's writes, which reach any of its texels.
    fn prepare_draw(&self, draws: &mut DrawState) -> Result<std::ops::Range<u64>, HostDriverError> {
        let reach = if self.block.is_some() {
            Reach::Blocks
        } else {
            Reach::Used
        };
        self.prepare_write(draws, reach)
    }

    fn register_write(
        &self,
        draws: &mut DrawState,
        storage: std::ops::Range<u64>,
        rectangle: Option<[u32; 4]>,
    ) -> Result<(), HostDriverError> {
        let texture = &self.registration.texture;
        let region = match self.block {
            Some(block) => draws.images.block_target_region(texture, block),
            None => WrittenRegion::replaced(&self.host, rectangle, None),
        };
        draws.mark_texture_written(texture.image, storage, region)
    }

    /// The next command renders to the target. Call it once every write of the command is
    /// registered, as registering one can change the texels of a target.
    fn rendered(&self, draws: &mut DrawState) -> Result<(), HostDriverError> {
        match self.block {
            Some(block) => draws.block_target_rendered(&self.registration.texture, block),
            None => Ok(()),
        }
    }

    fn resolve(&mut self, draws: &mut DrawState) -> Result<(), HostDriverError> {
        let Registration { texture, view } = &mut self.registration;
        let TargetView { host, block, .. } =
            target_view(texture, view, Access::Read, None, TARGETS, draws)?;
        self.host = host;
        self.block = block;
        Ok(())
    }
}
/// `NVN_MAX_COLOR_TARGETS`.
const MAX_COLOR_TARGETS: u64 = 8;
const COLOR_TARGETS: usize = MAX_COLOR_TARGETS as usize;
/// The entry whose render targets `set_render_targets` binds.
const TARGETS: &str = "nvnCommandBufferSetRenderTargets";

pub(crate) const ENTRIES: &[(&str, Entry)] = &[
    (
        TARGETS,
        Entry::Record(
            &Recorded::by(record_render_targets, Run::Write(set_render_targets)).taking(1, 0),
        ),
    ),
    (
        "nvnCommandBufferSetViewport",
        Entry::Record(
            &Recorded::plain(Run::State(Dispatch::Direct(StateCommand::SetViewport))).taking(4, 0),
        ),
    ),
    (
        "nvnCommandBufferSetViewports",
        Entry::Record(
            &Recorded::with(
                &[(3, counted(2, 16))],
                Run::State(Dispatch::Direct(StateCommand::SetViewports)),
            )
            .taking(1, 0),
        ),
    ),
    (
        "nvnCommandBufferSetViewportSwizzles",
        Entry::Record(
            &Recorded::with(
                &[(3, counted(2, 16))],
                Run::State(Dispatch::Direct(StateCommand::SetViewportSwizzles)),
            )
            .taking(1, 0),
        ),
    ),
    (
        "nvnCommandBufferSetScissor",
        Entry::Record(
            &Recorded::plain(Run::State(Dispatch::Direct(StateCommand::SetScissor))).taking(4, 0),
        ),
    ),
    (
        "nvnCommandBufferSetScissors",
        Entry::Record(
            &Recorded::with(
                &[(3, counted(2, 16))],
                Run::State(Dispatch::Direct(StateCommand::SetScissors)),
            )
            .taking(1, 0),
        ),
    ),
    (
        "nvnCommandBufferSetDepthRange",
        Entry::Record(
            &Recorded::plain(Run::State(Dispatch::Direct(StateCommand::SetDepthRange)))
                .taking(0, 2),
        ),
    ),
    (
        "nvnCommandBufferSetDepthRanges",
        Entry::Record(
            &Recorded::with(
                &[(3, counted(2, 8))],
                Run::State(Dispatch::Direct(StateCommand::SetDepthRanges)),
            )
            .taking(1, 0),
        ),
    ),
];
/// `size`-byte items, as many as argument `count` holds.
const fn counted(count: usize, size: u32) -> Length {
    Length::Counted { count, size }
}

/// `nvnCommandBufferSetRenderTargets(cmd, numColors, colors, colorViews, depth, depthView)`: the
/// data holds each color target's texture record and view, then the depth target's.
fn record_render_targets(call: &mut HostCall<'_>) -> guest::Result {
    let driver = Driver::enter(call);
    let [buffer, count, colors, views, depth, depth_view] = guest::arguments(call);
    if count > MAX_COLOR_TARGETS {
        return Err(too_many_color_targets());
    }
    let mut arguments = [0; ARGUMENTS];
    arguments[0] = count;
    let entry = call.data() as u16;
    let target = |call: &HostCall<'_>, texture: u64, view: u64, data: &mut Vec<u8>| {
        texture_record(call, driver, texture, data)?;
        copy(call, view, texture::VIEW_SIZE, data)
    };
    let element = |call: &HostCall<'_>, array: u64, index: u64| match array {
        0 => Ok(0),
        array => guest::read_u64(call, element_address(array, index)?),
    };
    let out = commands::append(
        call,
        driver,
        buffer,
        entry,
        arguments,
        [0.0; FLOATS],
        |call, buffer| {
            let data = &mut buffer.storage.data;
            for index in 0..count {
                target(
                    call,
                    element(call, colors, index)?,
                    element(call, views, index)?,
                    data,
                )?;
            }
            target(call, depth, depth_view, data)
        },
    )?;
    commands::call_back(call, buffer, out);
    Ok(())
}

#[cold]
fn too_many_color_targets() -> HostCallFailed {
    log::error!(target: "Nvn", "color target count exceeds eight");
    HostCallFailed
}

/// `nvnCommandBufferSetRenderTargets(cmd, count, colors, colorViews, depth, depthView)`:
/// binds the renderer images of the targets' views; a null color target leaves its slot
/// unbound.
fn set_render_targets(
    executor: &mut Executor,
    command: &Command,
    data: &[u8],
    _: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    let count = command.argument(0) as usize;
    if !executor.targets.stale_views
        && !executor.targets.last_bind_data.is_empty()
        && executor.targets.last_bind_count == count
        && executor.targets.last_bind_data.as_slice() == data
        && executor.bound_targets.holds(&executor.targets)
    {
        let frame = executor.draws.images.current_frame();
        if executor.targets.last_bind_frame != Some(frame) {
            for target in executor.targets.attachments() {
                executor
                    .draws
                    .images
                    .touch_image(target.registration.texture.image);
            }
            executor.targets.last_bind_frame = Some(frame);
        }
        return Ok(());
    }
    executor.draws.images.flush_active_render_targets();
    executor.draws.copy_out_block_targets()?;
    let read = |target: &[u8]| {
        let texture = texture::read_record(target[..RECORD_SIZE].try_into().unwrap());
        let view = View::from_bytes(target[RECORD_SIZE..].try_into().unwrap());
        texture.map(|texture| (texture, view))
    };
    // Every target's format is admitted before any target's view is made, so no view below
    // shows a host image that a later target's format creates again: the color targets, then
    // the depth target.
    for (texture, view) in data
        .chunks_exact(RECORD_SIZE + VIEW_SIZE)
        .take(count + 1)
        .filter_map(read)
    {
        executor.draws.admit_view((&texture, &view))?;
    }
    executor.refresh_widened()?;
    let mut targets = data.chunks_exact(RECORD_SIZE + VIEW_SIZE).map(read);
    let mut colors = std::mem::take(&mut executor.targets.colors);
    colors.clear();
    let mut formats = [None; COLOR_TARGETS];
    let mut extent = [u32::MAX; 2];
    let mut samples = None;
    let mut include = |size: [u32; 2], host: &ImageView| {
        let count = host.image().info().samples;
        if *samples.get_or_insert(count) != count {
            return Err(unsupported(TARGETS, "mixed attachment sample counts"));
        }
        extent = [extent[0].min(size[0]), extent[1].min(size[1])];
        Ok(())
    };
    for (slot, target) in targets.by_ref().take(count).enumerate() {
        let Some((target, mut view)) = target else {
            continue;
        };
        let TargetView {
            host,
            format,
            extent: size,
            block,
        } = target_view(
            &target,
            &mut view,
            Access::Read,
            None,
            TARGETS,
            &mut executor.draws,
        )?;
        include(size, &host)?;
        colors.push((
            slot as u32,
            Target {
                registration: Registration {
                    texture: target,
                    view,
                },
                host,
                block,
                registered: None,
            },
        ));
        formats[slot] = Some(format);
    }
    let depth = match targets.next().flatten() {
        Some((depth, mut view)) => {
            let TargetView {
                host,
                extent: size,
                block,
                ..
            } = target_view(
                &depth,
                &mut view,
                Access::Read,
                None,
                TARGETS,
                &mut executor.draws,
            )?;
            include(size, &host)?;
            Some(Target {
                registration: Registration {
                    texture: depth,
                    view,
                },
                host,
                block,
                registered: None,
            })
        }
        None => None,
    };
    if extent[0] == u32::MAX {
        extent = [1, 1];
    }
    executor.draws.set_target_formats(formats);
    executor.targets.colors = colors;
    executor.targets.index_colors();
    executor.targets.depth = depth;
    executor.targets.extent = extent;
    executor.targets.write_use = None;
    executor.targets.write_scope = WriteScope::default();
    executor.targets.last_bind_count = count;
    executor.targets.last_bind_data.clear();
    executor.targets.last_bind_data.extend_from_slice(data);
    executor.targets.last_bind_frame = Some(executor.draws.images.current_frame());
    executor.targets.stale_views = false;
    bind_targets(executor)
}

/// `nvnCommandBufferSetViewport(cmd, x, y, w, h)`.
#[inline(always)]
pub(crate) fn set_viewport(
    executor: &mut Executor,
    command: &Command,
    _: &[u8],
    _: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    let [x, y, width, height] = command.arguments().map(|value| value as i32 as f32);
    executor
        .rectangles
        .set_viewports(0, std::iter::once([x, y, width, height]));
    Ok(())
}
/// `nvnCommandBufferSetViewports(cmd, first, count, ranges)`.
#[inline(always)]
pub(crate) fn set_viewports(
    executor: &mut Executor,
    command: &Command,
    data: &[u8],
    _: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    let viewports = data.chunks_exact(16).map(floats);
    executor
        .rectangles
        .set_viewports(command.argument(0) as usize, viewports);
    Ok(())
}
/// `nvnCommandBufferSetViewportSwizzles(cmd, first, count, swizzles)`.
/// Each entry holds four 32-bit `NVNviewportSwizzle` enums (`[x, y, z, w]`,
/// `0 = +X .. 7 = -W`). Viewport 0's swizzle drives shader clip-space
/// swizzling. The application's swizzle arrives here unchanged, so only
/// `[+X, +Y, +Z, +W]` is the identity; the window-origin flip that the
/// emulated path folds into the viewport is not part of it.
#[inline(always)]
pub(crate) fn set_viewport_swizzles(
    executor: &mut Executor,
    command: &Command,
    data: &[u8],
    _: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    let first = command.argument(0);
    for (offset, chunk) in data.chunks_exact(16).enumerate() {
        let [x, y, z, w]: [u32; 4] = std::array::from_fn(|index| {
            u32::from_le_bytes(chunk[index * 4..index * 4 + 4].try_into().unwrap())
        });
        if x > 7 || y > 7 || z > 7 || w > 7 {
            return Err(unsupported(
                "nvnCommandBufferSetViewportSwizzles",
                format!("viewport swizzle [{x}, {y}, {z}, {w}]"),
            ));
        }
        let packed = jinnxd_shader::pack_viewport_swizzle([x, y, z, w]);
        if first == 0 && offset == 0 {
            executor.draws.set_viewport_swizzle(packed);
        } else if packed != 0 {
            return Err(unsupported(
                "nvnCommandBufferSetViewportSwizzles",
                format!(
                    "non-identity viewport swizzle [{x}, {y}, {z}, {w}] on viewport {}",
                    first.saturating_add(offset as u64)
                ),
            ));
        }
    }
    Ok(())
}
/// `nvnCommandBufferSetScissor(cmd, x, y, w, h)`.
#[inline(always)]
pub(crate) fn set_scissor(
    executor: &mut Executor,
    command: &Command,
    _: &[u8],
    _: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    let [x, y, width, height] = command.arguments().map(|value| value as i32);
    executor
        .rectangles
        .set_scissors(0, std::iter::once([x, y, width, height]));
    Ok(())
}
/// `nvnCommandBufferSetScissors(cmd, first, count, rectangles)`.
#[inline(always)]
pub(crate) fn set_scissors(
    executor: &mut Executor,
    command: &Command,
    data: &[u8],
    _: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    let scissors = data.chunks_exact(16).map(|bytes| {
        std::array::from_fn(|index| {
            i32::from_le_bytes(bytes[index * 4..index * 4 + 4].try_into().unwrap())
        })
    });
    executor
        .rectangles
        .set_scissors(command.argument(0) as usize, scissors);
    Ok(())
}
/// `nvnCommandBufferSetDepthRange(cmd, near, far)`.
#[inline(always)]
pub(crate) fn set_depth_range(
    executor: &mut Executor,
    command: &Command,
    _: &[u8],
    _: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    let range = [command.float(0), command.float(1)];
    executor
        .rectangles
        .set_depth_ranges(0, std::iter::once(range));
    Ok(())
}
/// `nvnCommandBufferSetDepthRanges(cmd, first, count, ranges)`.
#[inline(always)]
pub(crate) fn set_depth_ranges(
    executor: &mut Executor,
    command: &Command,
    data: &[u8],
    _: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    let ranges = data.chunks_exact(8).map(floats);
    executor
        .rectangles
        .set_depth_ranges(command.argument(0) as usize, ranges);
    Ok(())
}

/// Makes the bound targets' views again after an image they show became part of another
/// surface, and binds them.
#[cold]
pub(crate) fn resolve_again(executor: &mut Executor) -> Result<(), HostDriverError> {
    executor.targets.resolve_attachments(&mut executor.draws)?;
    executor.bound_targets.forget();
    bind_targets(executor)
}

/// Sends the bound render targets to the recorder unless it holds them already, so consecutive
/// binds of the same targets continue one pass.
pub(crate) fn bind_targets(executor: &mut Executor) -> Result<(), HostDriverError> {
    if executor.targets.stale_views {
        executor.targets.resolve_attachments(&mut executor.draws)?;
        executor.bound_targets.forget();
    }
    let (targets, bound) = (&executor.targets, &mut executor.bound_targets);
    let samples = targets
        .attachments()
        .next()
        .map_or(1, |target| target.host.image().info().samples.as_raw());
    executor.draws.set_target_samples(samples);
    if bound.holds(targets) {
        return Ok(());
    }
    bound.colors.clear();
    bound.colors.extend(
        targets
            .colors
            .iter()
            .map(|(slot, target)| (*slot, target.host.clone())),
    );
    bound.depth = targets.depth.as_ref().map(|target| target.host.clone());
    bound.extent = targets.extent;
    bound.current = false;
    let slots = bound
        .colors
        .iter()
        .map(|(slot, _)| *slot as usize + 1)
        .max()
        .unwrap_or(0);
    let mut colors: [Option<&Arc<ImageView>>; COLOR_TARGETS] = [None; COLOR_TARGETS];
    for (slot, view) in &bound.colors {
        colors[*slot as usize] = Some(view);
    }
    executor
        .draws
        .recorder()
        .set_targets(&colors[..slots], bound.depth.as_ref(), bound.extent)?;
    bound.current = true;
    let image = |target: &Target| target.registration.texture.image;
    let color_images = targets
        .colors
        .iter()
        .map(|(slot, target)| (image(target), TargetSet::color(*slot as usize)));
    let depth_image = targets
        .depth
        .iter()
        .map(|target| (image(target), TargetSet::DEPTH));
    executor
        .draws
        .targets_bound(color_images.chain(depth_image));
    Ok(())
}

/// Registers the bound targets' GPU writes at the first command that writes them after the
/// bind, a write-back point, a region reload, a conflicting alias write or (for targets with
/// CPU-visible saves, block targets or shared sparse tiles) the start of a recorder epoch. The
/// commands until the next such point compare the cached [`WriteKey`] without re-entering write
/// registration.
///
/// Registers nothing when preparing a target waited for the GPU (`HostPools::finishes`): the
/// draw records nothing then and resolves again, and a target it left registered as written
/// would be saved, and waited for, by each attempt that reads the target's storage.
pub(crate) fn write_use(
    draws: &mut DrawState,
    targets: &mut Targets,
) -> Result<(), HostDriverError> {
    let completion = draws.pools.recording();
    let frame = draws.images.current_frame();
    if let Some(cached) = targets.write_use {
        let registration = draws.images.write_registration();
        let epoch = if targets.write_scope.watch_epoch {
            draws.recorder().epoch()
        } else {
            0
        };
        if cached.registration == registration
            && cached.completion == completion
            && cached.frame == frame
            && cached.epoch == epoch
        {
            let overlap = if targets.write_scope.watch_overlap {
                draws.images.paged_overlap_writes()
            } else {
                0
            };
            if cached.overlap == overlap {
                return Ok(());
            }
            if targets.write_scope.whole_owners_only
                && targets.attachments().all(|target| {
                    let image = target.registration.texture.image;
                    !draws.images.target_watches_overlaps(image)
                        || draws.images.target_is_whole_owner(image)
                })
            {
                targets.write_use = Some(WriteKey {
                    registration,
                    overlap,
                    completion,
                    frame,
                    epoch,
                });
                return Ok(());
            }
        }
    }
    let finishes = draws.pools.finishes();
    let current = WriteKey::current(draws);
    let mut prepared =
        smallvec::SmallVec::<[(&Target, Option<std::ops::Range<u64>>); COLOR_TARGETS + 1]>::new();
    for target in targets.attachments() {
        // A clear registered it as this registration would.
        if target.is_registered(draws, current) {
            prepared.push((target, None));
            continue;
        }
        prepared.push((target, Some(target.prepare_draw(draws)?)));
    }
    // Preparing one target can end the epoch another was registered in, whose save would then
    // not wait for this draw.
    let current = WriteKey::current(draws);
    for (target, storage) in &mut prepared {
        if storage.is_none() && !target.is_registered(draws, current) {
            *storage = Some(target.prepare_draw(draws)?);
        }
    }
    if draws.pools.finishes() != finishes {
        return Ok(());
    }
    for (target, storage) in prepared {
        draws
            .images
            .mark_render_target_active(target.registration.texture.image);
        if let Some(storage) = storage {
            target.register_write(draws, storage, None)?;
        }
    }
    let current = WriteKey::current(draws);
    let mut watch_overlap = false;
    let mut watch_epoch = false;
    let mut whole_owners_only = true;
    for target in targets.attachments_mut() {
        let recorded = target.record_registration(draws, current);
        watch_overlap |= recorded.watch_overlap;
        watch_epoch |= recorded.watch_epoch;
        if recorded.watch_overlap && !recorded.whole_owner {
            whole_owners_only = false;
        }
        target.registered = Some(recorded);
    }
    targets.write_scope = WriteScope {
        watch_overlap,
        watch_epoch,
        whole_owners_only,
    };
    // An attachment whose alias another attachment's registration made stale prepares its
    // write again at the next draw.
    let has_stale_attachment = targets.attachments().any(|target| {
        draws
            .images
            .image_alias_is_stale(target.registration.texture.image)
    });
    targets.write_use = (!has_stale_attachment).then_some(WriteKey {
        overlap: if watch_overlap { current.overlap } else { 0 },
        epoch: if watch_epoch { current.epoch } else { 0 },
        ..current
    });
    Ok(())
}

/// A clear writes only its selected color slot or the depth/stencil attachment. Where the
/// attachment renders into pool storage directly, or the clear covers the view's level, the
/// clear's registration is the one a draw makes, whatever its components: the region of a
/// write decides only which of a surface's mapped pages it writes, and a rectangle over the
/// whole level writes the pages of the whole view. A clear of such an attachment already
/// registered under the current key registers nothing, and the next draw does not register it
/// again.
pub(crate) fn clear_use(
    executor: &mut Executor,
    color_slot: Option<u32>,
    reach: Reach,
) -> Result<(), HostDriverError> {
    let (draws, targets) = (&mut executor.draws, &mut executor.targets);
    let target = match color_slot {
        Some(slot) => {
            targets.color_indices[slot as usize].map(|index| &mut targets.colors[index].1)
        }
        None => targets.depth.as_mut(),
    };
    let Some(target) = target else {
        return Ok(());
    };
    let rectangle = if let Some(scissor) = executor.rectangles.first_scissor() {
        let Some(area) = jinnxd_vulkan::driver::clear_area(targets.extent, Some(scissor)) else {
            return Ok(());
        };
        Some([
            area.offset.x as u32,
            area.offset.y as u32,
            area.extent.width,
            area.extent.height,
        ])
    } else {
        None
    };
    let image = target.registration.texture.image;
    let as_drawn = target.block.is_none()
        && draws.images.writes_whole_view(
            image,
            target.host.subresources().base_mip_level,
            rectangle,
        )
        && !draws.images.image_alias_is_stale(image);
    if as_drawn {
        let current = WriteKey::current(draws);
        if target.is_registered(draws, current) {
            return Ok(());
        }
    }
    let storage = target.prepare_write(draws, reach)?;
    target.register_write(draws, storage, rectangle)?;
    target.rendered(draws)?;
    target.registered = as_drawn.then(|| {
        let current = WriteKey::current(draws);
        target.record_registration(draws, current)
    });
    targets.write_use = None;
    targets.write_scope = WriteScope::default();
    Ok(())
}

/// Whether the bound depth/stencil target's present aspects are all fully overwritten by a clear
/// with `depth_mask` and `stencil_mask`.
pub(crate) fn depth_clear_is_full_aspect(
    targets: &Targets,
    depth_mask: bool,
    stencil_mask: u32,
    full_stencil_mask: u32,
) -> bool {
    targets.depth.as_ref().is_some_and(|target| {
        let aspect = target.host.image().info().aspect();
        (!aspect.contains(ash::vk::ImageAspectFlags::DEPTH) || depth_mask)
            && (!aspect.contains(ash::vk::ImageAspectFlags::STENCIL)
                || stencil_mask == full_stencil_mask)
    })
}

/// A render target's host view, its format and the extent drawing renders to.
pub(crate) struct TargetView {
    pub(crate) host: Arc<ImageView>,
    pub(crate) format: Format,
    pub(crate) extent: [u32; 2],
    /// The blocks the target renders when it is a block view.
    pub(crate) block: Option<BlockView>,
}

/// The host view of `view` of a render target. `view` becomes the attachment view the host
/// makes, which later uses of the bound target name.
pub(crate) fn target_view(
    target: &texture::Texture,
    view: &mut View,
    access: Access,
    rectangle: Option<[u32; 4]>,
    entry: &'static str,
    draws: &mut DrawState,
) -> Result<TargetView, HostDriverError> {
    if view.set & texture::VIEW_LEVELS == 0 {
        view.base_level = 0;
    }
    view.set |= texture::VIEW_ATTACHMENT | texture::VIEW_LEVELS;
    view.level_count = 1;
    let target_kind = if view.set & texture::VIEW_TARGET != 0 {
        view.target
    } else {
        target.description.target
    };
    // Cube faces are framebuffer layers, not a sampled cube view.
    if matches!(
        target_kind,
        texture::TARGET_CUBEMAP | texture::TARGET_CUBEMAP_ARRAY
    ) {
        view.set |= texture::VIEW_TARGET;
        view.target = texture::TARGET_2D_ARRAY;
    }
    let (info, _, _) = described(target, view, entry)?;
    let format = info.format.format;
    let block = BlockView::of(target, view);
    let (host, extent) = match block {
        Some(block) => (
            draws.block_target_view((target, block), access, entry)?,
            block.extent(),
        ),
        None => {
            let host = match access {
                Access::Read => draws.attachment_view(target, view, entry)?,
                Access::Written => {
                    draws.image_region_view(target, view, access, (rectangle, None), entry)?
                }
            };
            let [width, height, _] = host.extent();
            (host, [width, height])
        }
    };
    Ok(TargetView {
        host,
        format,
        extent,
        block,
    })
}
/// The cache's description of `view` of `texture`, which `entry` uses.
pub(crate) fn described(
    texture: &texture::Texture,
    view: &View,
    entry: &'static str,
) -> Result<(TextureInfo, u64, u64), HostDriverError> {
    guest_texture::view_info(texture, view)
        .ok_or_else(|| unsupported(entry, format!("{view:?} of {:?}", texture.description)))
}
