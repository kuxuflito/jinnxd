use super::*;
use crate::graphics::{
    NativeBufferView, NativeSampler, ShaderProgram, buffer_uses::Access, descriptor::RetainedArray,
};
use std::sync::{
    Mutex,
    atomic::{AtomicU64, Ordering},
};

const BUFFER_USE_MEMO_LEN: usize = 4;

#[derive(Clone, Copy)]
struct RecordedBufferUse {
    buffer_address: usize,
    offset: u64,
    size: u64,
    access: Access,
}

/// A bit per command buffer slot that holds the
/// resource, so that each lease takes it once without searching its list.
/// The bit is set by the slot's lease and cleared when the slot is released.
/// The release runs under the pool's lock, which the slot's next lease takes
/// first. A pool's bits reach another pool only through the ownership
/// space's lock, after the lists that clear them have dropped. A lease
/// therefore always reads the current value of its own bit.
/// The first word, which the render queue's pool and the first background
/// pools own, is lock-free; the bits of further pools, whose number grows
/// with the background threads, are behind a lock.
#[derive(Default)]
pub(crate) struct RetentionMark {
    low: AtomicU64,
    high: Mutex<Vec<u64>>,
}
impl RetentionMark {
    fn held(&self, owner: u32) -> bool {
        let bit = 1 << (owner % 64);
        match (owner / 64).checked_sub(1) {
            None => self.low.load(Ordering::Relaxed) & bit != 0,
            Some(word) => self
                .high
                .lock()
                .unwrap()
                .get(word as usize)
                .is_some_and(|word| word & bit != 0),
        }
    }
    /// Marks the resource held by `owner`; returns whether it was not held yet.
    fn take(&self, owner: u32) -> Result<bool> {
        let bit = 1 << (owner % 64);
        let Some(word) = (owner / 64).checked_sub(1) else {
            // Most takes find the bit set, where a write would change
            // nothing: read first and write only a clear bit.
            let held = self.low.load(Ordering::Relaxed) & bit != 0;
            return Ok(!held && self.low.fetch_or(bit, Ordering::Relaxed) & bit == 0);
        };
        let word = word as usize;
        let mut high = self.high.lock().unwrap();
        let missing = (word + 1).saturating_sub(high.len());
        if missing != 0 {
            high.try_reserve(missing)
                .map_err(|_| Error::Unsupported("retained resource metadata"))?;
            high.resize(word + 1, 0);
        }
        let added = high[word] & bit == 0;
        high[word] |= bit;
        Ok(added)
    }
    fn release(&self, owner: u32) {
        let bit = 1 << (owner % 64);
        match (owner / 64).checked_sub(1) {
            None => {
                self.low.fetch_and(!bit, Ordering::Relaxed);
            }
            Some(word) => {
                if let Some(word) = self.high.lock().unwrap().get_mut(word as usize) {
                    *word &= !bit;
                }
            }
        }
    }
}

/// What a command buffer lease retains. On drop the lists are handed to the
/// slot, which drops them when it is released.
pub(super) struct NativeResources {
    owner: u32,
    recording: std::marker::PhantomData<std::rc::Rc<()>>,
    use_token: Arc<crate::resources::CommandBufferUse>,
    device: Arc<Device>,
    views: Vec<Arc<ImageView>>,
    samplers: Vec<Arc<NativeSampler>>,
    buffer_views: Vec<Arc<NativeBufferView>>,
    /// Programs whose shaders and layouts recorded commands use.
    programs: Vec<Arc<ShaderProgram>>,
    pub(super) buffers: Vec<Arc<NativeBuffer>>,
    pub(super) images: Vec<Arc<NativeImage>>,
    /// Image and sampler arrays retained as units.
    arrays: Vec<Arc<RetainedArray>>,
    /// Identity belongs to this immutable lease token, including its pool and
    /// generation. Retained buffers own their immutable sparse backings, so
    /// these comparison-only addresses cannot be reused during the recording.
    buffer_uses: [Option<RecordedBufferUse>; BUFFER_USE_MEMO_LEN],
    next_buffer_use: usize,
}
/// The lists of a released lease: dropping them clears the slot's bit on
/// each resource before the
/// bit can be given to another pool.
struct Dependants {
    owner: u32,
    _bits: Arc<crate::device::OwnershipBits>,
    views: Vec<Arc<ImageView>>,
    samplers: Vec<Arc<NativeSampler>>,
    buffer_views: Vec<Arc<NativeBufferView>>,
    programs: Vec<Arc<ShaderProgram>>,
    buffers: Vec<Arc<NativeBuffer>>,
    images: Vec<Arc<NativeImage>>,
    arrays: Vec<Arc<RetainedArray>>,
}
impl Drop for Dependants {
    fn drop(&mut self) {
        let owner = self.owner;
        self.views
            .iter()
            .for_each(|view| view.retention.release(owner));
        self.samplers
            .iter()
            .for_each(|sampler| sampler.retention.release(owner));
        self.buffer_views
            .iter()
            .for_each(|view| view.retention.release(owner));
        self.programs
            .iter()
            .for_each(|program| program.retention.release(owner));
        self.buffers
            .iter()
            .for_each(|buffer| buffer.retention.release(owner));
        self.images
            .iter()
            .for_each(|image| image.retention.release(owner));
        self.arrays
            .iter()
            .for_each(|array| array.retention.release(owner));
    }
}
impl Drop for NativeResources {
    fn drop(&mut self) {
        let dependants = Dependants {
            owner: self.owner,
            _bits: self.use_token.ownership_bits().clone(),
            views: std::mem::take(&mut self.views),
            samplers: std::mem::take(&mut self.samplers),
            buffer_views: std::mem::take(&mut self.buffer_views),
            programs: std::mem::take(&mut self.programs),
            buffers: std::mem::take(&mut self.buffers),
            images: std::mem::take(&mut self.images),
            arrays: std::mem::take(&mut self.arrays),
        };
        if !(dependants.views.is_empty()
            && dependants.samplers.is_empty()
            && dependants.buffer_views.is_empty()
            && dependants.programs.is_empty()
            && dependants.buffers.is_empty()
            && dependants.images.is_empty()
            && dependants.arrays.is_empty())
        {
            // SAFETY: NativeResources is !Send and belongs to the still-held
            // recording lease; main/child handoff precedes every lease release.
            unsafe {
                self.use_token.retain_until_release(Box::new(dependants));
            }
        }
    }
}
impl NativeResources {
    pub(super) fn has_image(&self, image: &NativeImage) -> bool {
        image.retention.held(self.owner) || self.arrays.iter().any(|array| array.holds_image(image))
    }
    pub(super) fn has_buffer(&self, buffer: &NativeBuffer) -> bool {
        buffer.retention.held(self.owner)
    }
    fn bindings(
        &mut self,
        bindings: &super::super::DescriptorBindings,
        skipped: bool,
        upload: &mut buffer_upload::UploadContext<'_>,
    ) -> Result<()> {
        for (_, _, elements) in bindings.iter() {
            for e in elements {
                match e {
                    DescriptorElement::AbsentBuffer(Some(buffer)) if !skipped => {
                        self.buffer(buffer)?
                    }
                    DescriptorElement::AbsentBuffer(_) => {}
                    DescriptorElement::EmptyBuffer(buffer) => self.buffer(buffer)?,
                    DescriptorElement::Buffer(r) if !skipped => {
                        self.buffer(&r.buffer)?;
                        r.buffer.range(r.offset, r.size)?;
                    }
                    DescriptorElement::TexelBuffer(view) if !skipped => {
                        self.ordinary_buffer(upload, view.buffer(), view.offset(), view.size())?
                    }
                    DescriptorElement::Buffer(_) | DescriptorElement::TexelBuffer(_) => {}
                    // The renderer's own passes bind these tables; their
                    // images count as written, like every host use.
                    DescriptorElement::Image { view, .. } => self.image(&view.image)?,
                    DescriptorElement::Sampler(_) | DescriptorElement::NullTexelBuffer => {}
                }
            }
        }
        Ok(())
    }
    fn pass(
        &mut self,
        pass: &RenderPass,
        upload: &mut buffer_upload::UploadContext<'_>,
    ) -> Result<()> {
        // Transform feedback writes its buffers and counters.
        for span in &pass.transform_feedback {
            if span.recorded_draws(&pass.borrow()).is_some() {
                for range in span
                    .buffers
                    .iter()
                    .flatten()
                    .chain(span.cursor.iter().map(|cursor| &cursor.range))
                {
                    upload.ordinary(&range.buffer, range.offset, range.size)?;
                    self.used_range(&range.buffer, range.offset, range.size, Access::Write)?;
                }
            }
        }
        for c in &pass.colors {
            self.view(&c.view)?;
        }
        if let Some(d) = &pass.depth_stencil {
            self.view(&d.view)?;
        }
        for draw in &pass.draws {
            if !Arc::ptr_eq(draw.program.device(), &self.device) {
                return Err(Error::Message("graphics program device mismatch".into()));
            }
            let skipped = draw.command.skips_recording();
            self.bindings(&draw.descriptors, skipped, upload)?;
            if !skipped {
                self.draw_buffers(draw, upload)?;
            }
        }
        Ok(())
    }
    fn draw_buffers(
        &mut self,
        draw: &super::super::Draw,
        upload: &mut buffer_upload::UploadContext<'_>,
    ) -> Result<()> {
        for v in &draw.vertex_buffers {
            if v.range.size == 0 {
                // Empty restrides bind a real allocation with no
                // readable bytes, so retain it without a byte use.
                self.buffer(&v.range.buffer)?;
                v.range.buffer.range(v.range.offset, 1)?;
            } else {
                self.ordinary_range(upload, &v.range)?;
            }
        }
        match &draw.command {
            DrawCommand::Direct { .. } | DrawCommand::MeshTasks { .. } => {}
            DrawCommand::Indexed { indices, .. } => {
                self.buffer(&indices.buffer)?;
                indices.buffer.range(indices.offset, indices.size)?;
            }
            DrawCommand::Indirect { commands, .. }
            | DrawCommand::MeshTasksIndirect { commands } => {
                self.ordinary_range(upload, commands)?;
            }
            DrawCommand::IndexedIndirect {
                indices, commands, ..
            } => {
                self.buffer(&indices.buffer)?;
                indices.buffer.range(indices.offset, indices.size)?;
                self.ordinary_range(upload, commands)?;
            }
            DrawCommand::IndirectCount {
                commands, count, ..
            } => {
                self.ordinary_range(upload, commands)?;
                self.ordinary_range(upload, count)?;
            }
            DrawCommand::IndexedIndirectCount {
                indices,
                commands,
                count,
                ..
            } => {
                self.buffer(&indices.buffer)?;
                indices.buffer.range(indices.offset, indices.size)?;
                self.ordinary_range(upload, commands)?;
                self.ordinary_range(upload, count)?;
            }
        }
        Ok(())
    }

    pub(super) fn new(
        device: Arc<Device>,
        use_token: Arc<crate::resources::CommandBufferUse>,
    ) -> Self {
        Self {
            recording: Default::default(),
            owner: use_token.ownership(),
            use_token,
            device,
            views: vec![],
            samplers: vec![],
            buffer_views: vec![],
            programs: vec![],
            buffers: vec![],
            images: vec![],
            arrays: vec![],
            buffer_uses: [None; BUFFER_USE_MEMO_LEN],
            next_buffer_use: 0,
        }
    }
    /// Appends the resources `other` took for the same lease: the shared
    /// ownership bit kept it from taking any this list holds.
    /// The destination keeps its memo; incoming uses are recorded on that lease.
    pub(super) fn absorb(&mut self, mut other: Self) -> Result<()> {
        debug_assert_eq!(self.owner, other.owner);
        debug_assert!(Arc::ptr_eq(&self.use_token, &other.use_token));
        append(&mut self.buffers, &mut other.buffers)?;
        append(&mut self.views, &mut other.views)?;
        append(&mut self.samplers, &mut other.samplers)?;
        append(&mut self.buffer_views, &mut other.buffer_views)?;
        append(&mut self.programs, &mut other.programs)?;
        append(&mut self.images, &mut other.images)?;
        append(&mut self.arrays, &mut other.arrays)
    }
    pub(super) fn buffer(&mut self, b: &Arc<NativeBuffer>) -> Result<()> {
        b.require_ready()?;
        if !Arc::ptr_eq(b.device(), &self.device) {
            return Err(Error::Message("native buffer device mismatch".into()));
        }
        hold(self.owner, &mut self.buffers, &b.retention, || b.clone()).map(drop)
    }
    pub(super) fn range(&mut self, range: &BufferRange) -> Result<()> {
        self.buffer_range(&range.buffer, range.offset, range.size)
    }
    pub(super) fn buffer_range(
        &mut self,
        buffer: &Arc<NativeBuffer>,
        offset: u64,
        size: u64,
    ) -> Result<()> {
        self.used_range(buffer, offset, size, Access::Read)
    }
    /// Retains `buffer` and records the use of the range.
    pub(super) fn used_range(
        &mut self,
        buffer: &Arc<NativeBuffer>,
        offset: u64,
        size: u64,
        access: Access,
    ) -> Result<()> {
        self.buffer(buffer)?;
        buffer.range(offset, size)?;
        let mut recorded = Ok(());
        buffer.visit_write_targets(offset, size, &mut |target, start, bytes| {
            if recorded.is_ok() {
                recorded = self.record_buffer_use(target, start, bytes, access);
            }
        });
        recorded
    }
    fn record_buffer_use(
        &mut self,
        buffer: &Arc<NativeBuffer>,
        offset: u64,
        size: u64,
        access: Access,
    ) -> Result<()> {
        let address = Arc::as_ptr(buffer) as usize;
        let previous = self.buffer_uses.iter_mut().flatten().find(|recorded| {
            recorded.buffer_address == address && recorded.offset == offset && recorded.size == size
        });
        if let Some(previous) = previous {
            if previous.access == Access::Write || access == Access::Read {
                return Ok(());
            }
            previous.access = Access::Write;
        } else {
            self.buffer_uses[self.next_buffer_use] = Some(RecordedBufferUse {
                buffer_address: address,
                offset,
                size,
                access,
            });
            self.next_buffer_use = (self.next_buffer_use + 1) % BUFFER_USE_MEMO_LEN;
        }
        match access {
            Access::Read => buffer.uses.record(&self.use_token, offset, size),
            Access::Write => buffer.uses.record_write(&self.use_token, offset, size),
        }
    }
    /// Retains an image the renderer's own commands use, as a write.
    pub(super) fn image(&mut self, image: &Arc<NativeImage>) -> Result<()> {
        self.image_use(image, Access::Write)
    }
    fn image_use(&mut self, image: &Arc<NativeImage>, access: Access) -> Result<()> {
        if !Arc::ptr_eq(image.device(), &self.device) {
            return Err(Error::Message("native image device mismatch".into()));
        }
        let added = hold(self.owner, &mut self.images, &image.retention, || {
            image.clone()
        })?;
        // A read orders once per lease; a write, which may follow a read in
        // the same lease, orders each time.
        if added || access == Access::Write {
            image.queue_uses.follow(&self.use_token, access)?;
        }
        Ok(())
    }
    pub(super) fn ordinary_range(
        &mut self,
        upload: &mut buffer_upload::UploadContext<'_>,
        range: &BufferRange,
    ) -> Result<()> {
        self.ordinary_buffer(upload, &range.buffer, range.offset, range.size)
    }
    pub(super) fn ordinary_buffer(
        &mut self,
        upload: &mut buffer_upload::UploadContext<'_>,
        buffer: &Arc<NativeBuffer>,
        offset: u64,
        size: u64,
    ) -> Result<()> {
        upload.ordinary(buffer, offset, size)?;
        self.buffer_range(buffer, offset, size)
    }
    pub(super) fn command(
        &mut self,
        command: &RenderCommand,
        upload: &mut buffer_upload::UploadContext<'_>,
    ) -> Result<()> {
        match command {
            RenderCommand::Dispatch(dispatch) => {
                if !Arc::ptr_eq(dispatch.program.device(), &self.device) {
                    return Err(Error::Message("compute program device mismatch".into()));
                }
                self.bindings(&dispatch.descriptors, false, upload)?;
                if let DispatchCommand::Indirect { commands } = &dispatch.command {
                    self.ordinary_range(upload, commands)?;
                }
            }
            RenderCommand::HelperRender { pass, .. } => {
                self.pass(pass, upload)?;
            }
            RenderCommand::CopyImage {
                source,
                destination,
            }
            | RenderCommand::ResolveDepthStencil {
                source,
                destination,
            }
            | RenderCommand::CopyImageRegion {
                source,
                destination,
                ..
            }
            | RenderCommand::BlitImage {
                source,
                destination,
                ..
            } => {
                self.view(source)?;
                self.view(destination)?;
            }
            RenderCommand::UploadImage { .. }
            | RenderCommand::UploadImageRegion { .. }
            | RenderCommand::UploadImageFromBuffer { .. } => {}
            RenderCommand::ClearColor { view, .. } => self.image(&view.image)?,
            RenderCommand::CopyImageToBuffer {
                source,
                destination,
                ..
            } => {
                self.image(&source.image)?;
                self.ordinary_range(upload, destination)?;
            }
            RenderCommand::CopyBufferToImage {
                source,
                destination,
                ..
            } => {
                self.ordinary_range(upload, source)?;
                self.image(&destination.image)?;
            }
            RenderCommand::CopyBuffer {
                source,
                destination,
            }
            | RenderCommand::CopyBufferRecords {
                source,
                destination,
                ..
            } => {
                self.ordinary_range(upload, source)?;
                self.ordinary_range(upload, destination)?;
            }
            RenderCommand::ClearBuffer { range, .. } => self.ordinary_range(upload, range)?,
            RenderCommand::LoadFeedbackPositions { counters, .. } => {
                upload.ordinary(&counters.buffer, counters.offset, counters.size)?;
                self.used_range(
                    &counters.buffer,
                    counters.offset,
                    counters.size,
                    Access::Write,
                )?;
            }
            RenderCommand::GuestBarrier(_) | RenderCommand::ComputeBarrier => {}
            RenderCommand::RetainBuffer(buffer) => self.buffer(buffer)?,
        }
        Ok(())
    }
}
impl NativeResources {
    pub(super) fn sampler(&mut self, sampler: &Arc<NativeSampler>) -> Result<()> {
        hold(self.owner, &mut self.samplers, &sampler.retention, || {
            sampler.clone()
        })
        .map(drop)
    }
    pub(super) fn buffer_view(&mut self, view: &Arc<NativeBufferView>) -> Result<()> {
        hold(self.owner, &mut self.buffer_views, &view.retention, || {
            view.clone()
        })
        .map(drop)
    }
    pub(super) fn program(&mut self, program: &Arc<ShaderProgram>) -> Result<()> {
        hold(self.owner, &mut self.programs, &program.retention, || {
            program.clone()
        })
        .map(drop)
    }
    pub(super) fn view(&mut self, view: &Arc<ImageView>) -> Result<()> {
        self.image(&view.image)?;
        self.view_only(view)
    }
    /// Retains a view the guest's shaders use through a descriptor, with
    /// the descriptor type's `access`.
    pub(super) fn guest_view(&mut self, view: &Arc<ImageView>, access: Access) -> Result<()> {
        self.image_use(&view.image, access)?;
        self.view_only(view)
    }
    /// Retains an image or sampler array as one unit, with the descriptor
    /// type's `access`, and orders the use of its images as for an image
    /// retained alone: a read once per lease, a write each time.
    pub(super) fn array(&mut self, array: &Arc<RetainedArray>, access: Access) -> Result<()> {
        let added = hold(self.owner, &mut self.arrays, &array.retention, || {
            array.clone()
        })?;
        if added || access == Access::Write {
            for image in array.images() {
                image.queue_uses.follow(&self.use_token, access)?;
            }
        }
        Ok(())
    }
    fn view_only(&mut self, view: &Arc<ImageView>) -> Result<()> {
        hold(self.owner, &mut self.views, &view.retention, || {
            view.clone()
        })
        .map(drop)
    }
}

/// Adds the entry `entry` makes to `held` once per lease, returning whether
/// it was added; the entry is reserved before the mark changes, so a marked
/// resource is always held.
fn hold<E>(
    owner: u32,
    held: &mut Vec<E>,
    mark: &RetentionMark,
    entry: impl FnOnce() -> E,
) -> Result<bool> {
    held.try_reserve(1)
        .map_err(|_| Error::Unsupported("retained resource metadata"))?;
    let added = mark.take(owner)?;
    if added {
        held.push(entry());
    }
    Ok(added)
}
/// Moves `from` to the end of `to`; on an allocation failure `from` keeps
/// its entries, so its marked resources stay held.
fn append<T>(to: &mut Vec<T>, from: &mut Vec<T>) -> Result<()> {
    to.try_reserve(from.len())
        .map_err(|_| Error::Unsupported("retained resource metadata"))?;
    to.append(from);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graphics::BufferMemoryClass;
    #[test]
    fn each_slot_takes_a_resource_once_until_its_release() {
        let mark = RetentionMark::default();
        assert!(mark.take(3).unwrap());
        assert!(!mark.take(3).unwrap());
        // A slot of a later pool holds it independently, past the first word.
        assert!(mark.take(130).unwrap());
        mark.release(3);
        assert!(mark.take(3).unwrap());
        assert!(!mark.take(130).unwrap());
        mark.release(130);
        assert!(mark.take(130).unwrap());
    }

    #[test]
    #[ignore = "requires Vulkan and Khronos validation"]
    fn repeated_buffer_uses_keep_validation_upgrades_and_leases() {
        let instance = crate::Instance::new(&[], true).unwrap();
        let log = instance.validation_log();
        let (device, queue) = Device::headless(&instance).unwrap();
        let buffer =
            NativeBuffer::allocate(device.clone(), 65536, BufferMemoryClass::DeviceLocal).unwrap();
        let commands = Commands::new(&queue, 1).unwrap();
        let first_slot = commands.command_use().slot();
        let first_generation = commands.command_use().generation();
        let mut resources = NativeResources::new(device.clone(), commands.use_token());
        for _ in 0..2 {
            resources.used_range(&buffer, 0, 16, Access::Read).unwrap();
        }
        assert!(buffer.uses.rented(commands.command_use(), 0, 16));
        assert!(!buffer.uses.write_in_use(0, 16));
        assert!(resources.used_range(&buffer, 0, 0, Access::Read).is_err());
        assert!(
            resources
                .used_range(&buffer, u64::MAX, 16, Access::Read)
                .is_err()
        );
        for _ in 0..2 {
            resources.used_range(&buffer, 0, 16, Access::Write).unwrap();
            resources.used_range(&buffer, 0, 16, Access::Read).unwrap();
        }
        assert!(buffer.uses.write_in_use(0, 16));
        drop(resources);
        drop(commands);
        assert!(!buffer.uses.in_use(0, 16));

        let commands = Commands::new(&queue, 1).unwrap();
        assert_eq!(commands.command_use().slot(), first_slot);
        assert_ne!(commands.command_use().generation(), first_generation);
        let mut resources = NativeResources::new(device.clone(), commands.use_token());
        resources
            .used_range(&buffer, 4096, 16, Access::Read)
            .unwrap();
        assert!(!buffer.uses.rented(commands.command_use(), 0, 16));
        assert!(!buffer.uses.write_in_use(4096, 16));
        resources.used_range(&buffer, 0, 16, Access::Read).unwrap();
        assert!(buffer.uses.rented(commands.command_use(), 0, 16));
        let weak = Arc::downgrade(&buffer);
        drop(buffer);
        drop(resources);
        assert!(weak.upgrade().is_some());
        drop(commands);
        assert!(weak.upgrade().is_none());
        drop((queue, device, instance));
        assert!(log.messages().is_empty(), "{:?}", log.messages());
    }

    #[test]
    #[ignore = "requires sparse Vulkan buffers and Khronos validation"]
    fn sparse_uses_track_physical_ranges_and_retain_owners() {
        use crate::graphics::{SparseBinding, sparse::SparseSubmission};

        let instance = crate::Instance::new(&[], true).unwrap();
        let log = instance.validation_log();
        let (device, mut queue) = crate::test_devices::headless_with(&instance, |capabilities| {
            capabilities.sparse_buffer
        });
        let block = 65536;
        let ranges: Vec<_> = (0..3)
            .map(|_| SparseBinding {
                buffer: NativeBuffer::allocate(
                    device.clone(),
                    2 * block,
                    BufferMemoryClass::DeviceLocal,
                )
                .unwrap(),
                offset: block,
                size: block,
            })
            .collect();
        let alias = NativeBuffer::sparse_alias(device.clone(), &ranges).unwrap();
        let commands = Commands::new(&queue, 1).unwrap();
        let mut resources = NativeResources::new(device.clone(), commands.use_token());
        assert!(
            resources
                .used_range(&alias, block - 16, block + 32, Access::Read)
                .is_err()
        );
        alias.sparse.as_ref().unwrap().claim().unwrap();
        let mut binding = SparseSubmission::new(alias.clone());
        binding.enqueue(&mut queue).unwrap();
        binding.wait().unwrap();
        for access in [Access::Read, Access::Read, Access::Write, Access::Write] {
            resources
                .used_range(&alias, block - 16, block + 32, access)
                .unwrap();
            for (range, start) in ranges.iter().zip([2 * block - 16, block, block]) {
                assert!(range.buffer.uses.rented(commands.command_use(), start, 1));
                assert_eq!(
                    range.buffer.uses.write_in_use(start, 1),
                    access == Access::Write
                );
                assert!(!range.buffer.uses.in_use(0, 1));
            }
        }
        let weak = Arc::downgrade(&ranges[0].buffer);
        drop((alias, ranges));
        drop(resources);
        assert!(weak.upgrade().is_some());
        drop(commands);
        assert!(weak.upgrade().is_none());
        drop((queue, device, instance));
        assert!(log.messages().is_empty(), "{:?}", log.messages());
    }
}
