//! GAL resources: the owners the producer side holds, the ids commands carry
//! and the render thread's tables.
use super::{
    command::{ColdCommand, Command},
    ids::{
        BufferViewId, IdAllocator, ProgramId, ResourceArrayId, ResourceId, SamplerId, TextureId,
        TextureViewId, kind,
    },
    slab::{NativeCell, Slab},
    stream::Shared,
};
use crate::compute::compiler::ProgramCompilation;
use crate::graphics::{ImageView, NativeBuffer, NativeImage, NativeSampler, ShaderProgram};
use std::{
    marker::PhantomData,
    rc::Rc,
    sync::{Arc, Condvar, Mutex, OnceLock, Weak},
};

pub type Result<T> = std::result::Result<T, Arc<crate::Error>>;

/// The id allocators of one renderer.
#[derive(Default)]
pub(super) struct Ids {
    pub(super) buffers: IdAllocator<kind::Buffer>,
    pub(super) textures: IdAllocator<kind::Texture>,
    pub(super) views: IdAllocator<kind::TextureView>,
    pub(super) samplers: IdAllocator<kind::Sampler>,
    pub(super) programs: IdAllocator<kind::Program>,
    pub(super) buffer_views: IdAllocator<kind::BufferView>,
    pub(super) arrays: IdAllocator<kind::ResourceArray>,
    pub(super) buffer_textures: IdAllocator<kind::BufferTexture>,
}

/// The render thread's resource tables, indexed by id.
#[derive(Default)]
pub(crate) struct Slabs {
    pub(super) buffers: Slab<kind::Buffer, NativeBuffer>,
    pub(super) textures: Slab<kind::Texture, NativeImage>,
    pub(super) views: Slab<kind::TextureView, ImageView>,
    pub(super) samplers: Slab<kind::Sampler, NativeSampler>,
    pub(super) buffer_views: Slab<kind::BufferView, crate::graphics::NativeBufferView>,
    pub(super) programs: Slab<kind::Program, ProgramShared>,
    _thread: PhantomData<Rc<()>>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BufferAccess(u32);
impl BufferAccess {
    pub const DEFAULT: Self = Self(0);
    pub const HOST_MEMORY: Self = Self(1);
    pub const DEVICE_MEMORY: Self = Self(2);
    pub const DEVICE_MEMORY_MAPPED: Self = Self(3);
    pub const STREAM: Self = Self(1 << 4);
    pub const SPARSE_COMPATIBLE: Self = Self(1 << 5);
    /// Shaders may reach the buffer through its device address. The render
    /// thread adds it to the buffers of a guest that asked for addresses.
    pub(crate) const DEVICE_ADDRESS: Self = Self(1 << 6);
    /// Device memory a host driver stage block names by address.
    pub(crate) const ADDRESSED_DEVICE_MEMORY: Self =
        Self(Self::DEVICE_MEMORY.0 | Self::DEVICE_ADDRESS.0);
    /// Mapped device memory, which a host driver stage block names by address.
    pub(crate) const ADDRESSED_DEVICE_MEMORY_MAPPED: Self =
        Self(Self::DEVICE_MEMORY_MAPPED.0 | Self::DEVICE_ADDRESS.0);
    /// Host memory, which a host driver stage block names by address.
    pub(crate) const ADDRESSED_HOST_MEMORY: Self =
        Self(Self::HOST_MEMORY.0 | Self::DEVICE_ADDRESS.0);
    pub fn contains(self, flag: Self) -> bool {
        self.0 & flag.0 == flag.0
    }
    pub(crate) fn memory_class(self) -> Option<crate::graphics::BufferMemoryClass> {
        use crate::graphics::BufferMemoryClass as Class;
        if self.contains(Self::STREAM) {
            Some(Class::HostMapped)
        } else {
            match self.0 & 0xf {
                1 => Some(Class::HostMapped),
                2 => Some(Class::DeviceLocal),
                3 => Some(Class::DeviceLocalMapped),
                _ => None,
            }
        }
    }
}
impl std::ops::BitOr for BufferAccess {
    type Output = Self;
    fn bitor(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

/// A resource kind released through the queue: its delete command and its
/// renderer's allocator.
pub(super) trait Released: Sized + 'static {
    fn delete(id: ResourceId<Self>) -> Command;
    fn ids(ids: &Ids) -> &IdAllocator<Self>;
}
macro_rules! released {
    ($($kind:ident: $command:ident, $allocator:ident;)*) => {$(
        impl Released for kind::$kind {
            fn delete(id: ResourceId<Self>) -> Command {
                Command::$command(id)
            }
            fn ids(ids: &Ids) -> &IdAllocator<Self> {
                &ids.$allocator
            }
        }
    )*};
}
released! {
    Buffer: DeleteBuffer, buffers;
    Texture: DeleteTexture, textures;
    TextureView: DeleteTextureView, views;
    Sampler: DeleteSampler, samplers;
    Program: DeleteProgram, programs;
    BufferView: DeleteBufferView, buffer_views;
    ResourceArray: DeleteArray, arrays;
    BufferTexture: DeleteBufferTexture, buffer_textures;
}
/// The release of one resource: its delete command is queued, and the
/// render thread recycles its id when it runs the deletion. A dropped
/// renderer has finished teardown and needs neither.
pub(super) struct Release<K: Released> {
    pub(super) renderer: Weak<Shared>,
    pub(super) id: ResourceId<K>,
}
impl<K: Released> Release<K> {
    pub(super) fn new(renderer: &Arc<Shared>) -> Self {
        Self {
            renderer: Arc::downgrade(renderer),
            id: K::ids(&renderer.ids).allocate(),
        }
    }
    pub(super) fn run(&self) -> crate::Result<()> {
        self.renderer
            .upgrade()
            .map_or(Ok(()), |renderer| renderer.release(self.id))
    }
    /// `run` for an owner's drop or disposal, which has no caller to tell:
    /// only a closed renderer refuses the release, and its teardown drops
    /// every native it holds.
    pub(super) fn run_on_drop(&self) {
        let queued = self.run();
        debug_assert!(
            queued.is_ok()
                || self
                    .renderer
                    .upgrade()
                    .is_none_or(|renderer| renderer.is_closed())
        );
    }
}

mod buffers;
pub(super) use buffers::BufferMap;
pub use buffers::{ImportedGuestMemory, MappedBuffer, OwnedBuffer};

#[derive(Clone, Copy, Debug)]
pub struct TextureInfo {
    pub image: crate::graphics::ImageInfo,
    pub format: crate::Format,
    /// The guest's sample count; the image may use a lower count the host supports.
    pub samples: u32,
}
/// A renderer texture whose last clone queues its release.
#[derive(Clone)]
pub struct Texture(Arc<TextureRecord>);
struct TextureRecord {
    release: Release<kind::Texture>,
    info: TextureInfo,
    native: Arc<NativeCell<NativeImage>>,
}
impl Drop for TextureRecord {
    fn drop(&mut self) {
        self.release.run_on_drop();
    }
}
impl PartialEq for Texture {
    fn eq(&self, other: &Self) -> bool {
        self.id() == other.id()
    }
}
impl Eq for Texture {}
impl Texture {
    pub(super) fn new(
        shared: &Arc<Shared>,
        info: TextureInfo,
    ) -> (Self, Arc<NativeCell<NativeImage>>) {
        let native = NativeCell::new();
        let texture = Self(Arc::new(TextureRecord {
            release: Release::new(shared),
            info,
            native: native.clone(),
        }));
        (texture, native)
    }
    pub fn id(&self) -> TextureId {
        self.0.release.id
    }
    pub fn info(&self) -> &TextureInfo {
        &self.0.info
    }
    /// The native image once created, for threads other than the render
    /// thread.
    pub(super) fn native(&self) -> Result<Arc<NativeImage>> {
        self.0.native.get()
    }
    /// The native image for the render thread inside a texture action
    /// (`NativeCell::created`).
    pub(super) fn created_native(&self) -> Result<Arc<NativeImage>> {
        self.0.native.created()
    }
    /// The full-storage constructor's caller-side equivalent of the consumer's
    /// renderer check, before creating the native view on that caller.
    pub(super) fn background_view(
        &self,
        renderer: &Arc<Shared>,
        info: crate::graphics::ViewInfo,
        format: crate::Format,
    ) -> Result<Arc<ImageView>> {
        if self.0.release.renderer.as_ptr() != Arc::as_ptr(renderer) {
            return Err(Arc::new(crate::Error::GalResourceRendererMismatch));
        }
        self.native()?
            .view_with_format(info, format.vulkan())
            .map_err(Arc::new)
    }
}

/// A renderer texture view that keeps its storage's handle. The last clone
/// queues its release.
#[derive(Clone)]
pub struct TextureView(Arc<ViewRecord>);
struct ViewRecord {
    release: Release<kind::TextureView>,
    texture: Texture,
    info: crate::graphics::ViewInfo,
    format: crate::Format,
    native: Arc<NativeCell<ImageView>>,
}
impl Drop for ViewRecord {
    fn drop(&mut self) {
        self.release.run_on_drop();
    }
}
impl PartialEq for TextureView {
    fn eq(&self, other: &Self) -> bool {
        self.id() == other.id()
    }
}
impl Eq for TextureView {}
impl TextureView {
    pub(super) fn new(
        shared: &Arc<Shared>,
        texture: Texture,
        info: crate::graphics::ViewInfo,
        format: crate::Format,
    ) -> (Self, Arc<NativeCell<ImageView>>) {
        let native = NativeCell::new();
        let view = Self(Arc::new(ViewRecord {
            release: Release::new(shared),
            texture,
            info,
            format,
            native: native.clone(),
        }));
        (view, native)
    }
    pub fn id(&self) -> TextureViewId {
        self.0.release.id
    }
    /// The native view once created, for threads other than the render
    /// thread.
    pub(crate) fn native(&self) -> Result<Arc<ImageView>> {
        self.0.native.get()
    }
    /// The native view for the render thread inside a texture action
    /// (`NativeCell::created`).
    pub(super) fn created_native(&self) -> Result<Arc<ImageView>> {
        self.0.native.created()
    }
    pub fn texture(&self) -> &Texture {
        &self.0.texture
    }
    pub fn texture_info(&self) -> &TextureInfo {
        self.0.texture.info()
    }
    pub fn format(&self) -> crate::Format {
        self.0.format
    }
    pub fn info(&self) -> &crate::graphics::ViewInfo {
        &self.0.info
    }
    pub fn subresources(&self) -> ash::vk::ImageSubresourceRange {
        let info = &self.0.info;
        ash::vk::ImageSubresourceRange {
            aspect_mask: info.aspect,
            base_mip_level: info.mips.start,
            level_count: info.mips.end - info.mips.start,
            base_array_layer: info.layers.start,
            layer_count: info.layers.end - info.layers.start,
        }
    }
    pub fn extent(&self) -> [u32; 3] {
        self.texture_info().image.view_extent(&self.0.info)
    }
    pub fn transfer_block(&self) -> crate::Result<[u32; 3]> {
        self.texture_info().image.transfer_block(self.0.info.aspect)
    }
}

/// A renderer sampler. Deletion or the last
/// clone's drop queues its release once.
#[derive(Clone)]
pub struct Sampler(Arc<SamplerRecord>);
struct SamplerRecord {
    release: Release<kind::Sampler>,
    deleted: std::sync::atomic::AtomicBool,
}
impl SamplerRecord {
    fn delete(&self) {
        if !self.deleted.swap(true, std::sync::atomic::Ordering::AcqRel) {
            self.release.run_on_drop();
        }
    }
}
impl Drop for SamplerRecord {
    fn drop(&mut self) {
        self.delete();
    }
}
impl PartialEq for Sampler {
    fn eq(&self, other: &Self) -> bool {
        self.id() == other.id()
    }
}
impl Eq for Sampler {}
impl Sampler {
    pub(super) fn new(shared: &Arc<Shared>) -> Self {
        Self(Arc::new(SamplerRecord {
            release: Release::new(shared),
            deleted: std::sync::atomic::AtomicBool::new(false),
        }))
    }
    pub fn id(&self) -> SamplerId {
        self.0.release.id
    }
    /// Queues release even if other clones remain.
    pub(super) fn delete(&self) {
        self.0.delete();
    }
}

/// A texel view of a buffer range. The last clone queues its release.
#[derive(Clone)]
pub struct BufferView(Arc<BufferViewRecord>);
struct BufferViewRecord {
    release: Release<kind::BufferView>,
}
impl Drop for BufferViewRecord {
    fn drop(&mut self) {
        self.release.run_on_drop();
    }
}
impl PartialEq for BufferView {
    fn eq(&self, other: &Self) -> bool {
        self.id() == other.id()
    }
}
impl Eq for BufferView {}
impl BufferView {
    pub(super) fn new(shared: &Arc<Shared>) -> Self {
        Self(Arc::new(BufferViewRecord {
            release: Release::new(shared),
        }))
    }
    pub fn id(&self) -> BufferViewId {
        self.0.release.id
    }
}

/// A texture, sampler or image array. A binding holds it as one element; its
/// elements are set with [`super::ThreadedRenderer::set_array_elements`]. The last clone
/// queues its release, which the render thread completes at its next
/// submission.
#[derive(Clone)]
pub struct ResourceArray(Arc<ArrayRecord>);
struct ArrayRecord {
    release: Release<kind::ResourceArray>,
}
impl Drop for ArrayRecord {
    fn drop(&mut self) {
        self.release.run_on_drop();
    }
}
impl PartialEq for ResourceArray {
    fn eq(&self, other: &Self) -> bool {
        self.id() == other.id()
    }
}
impl Eq for ResourceArray {}
impl ResourceArray {
    pub(super) fn new(shared: &Arc<Shared>) -> Self {
        Self(Arc::new(ArrayRecord {
            release: Release::new(shared),
        }))
    }
    pub fn id(&self) -> ResourceArrayId {
        self.0.release.id
    }
}

/// A guest program handle. Its creation state is
/// shared with the compiler; binding it to a renderer gives it an id there,
/// which the last clone releases.
#[derive(Clone)]
pub struct Program(Arc<ProgramRecord>);
struct ProgramRecord {
    shared: Arc<ProgramShared>,
    registration: OnceLock<Release<kind::Program>>,
}
impl Drop for ProgramRecord {
    fn drop(&mut self) {
        if let Some(release) = self.registration.get() {
            release.run_on_drop();
        }
    }
}
/// A program's creation state, which the compiler completes and the render
/// thread waits for.
pub struct ProgramShared {
    value: OnceLock<Result<Arc<ShaderProgram>>>,
    wait: Mutex<()>,
    changed: Condvar,
    sources: Option<Arc<crate::compute::compiler::SourceCompletion>>,
    native: OnceLock<NativeAdmission>,
    compilation: OnceLock<Arc<ProgramCompilation>>,
}
#[derive(Debug)]
struct NativeAdmission;
impl std::ops::Deref for Program {
    type Target = ProgramShared;
    fn deref(&self) -> &ProgramShared {
        &self.0.shared
    }
}
/// Whether program sources are ready at admission or generated asynchronously.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Generation {
    /// Sources exist at admission, including native helpers and stored translations.
    Immediate,
    /// A live prepared program whose generation runs on the shared CPU pool.
    Deferred,
}
/// Completes a program handle published before native creation finishes.
/// Discarding it completes the program with an error.
pub(crate) struct ProgramCreation(Option<Arc<ProgramShared>>);
impl ProgramCreation {
    pub(crate) fn complete(mut self, program: Result<Arc<ShaderProgram>>) {
        self.0.take().unwrap().complete(program);
    }
}
impl Drop for ProgramCreation {
    fn drop(&mut self) {
        if let Some(shared) = self.0.take() {
            shared.complete(Err(Arc::new(crate::Error::Unsupported(
                "GAL resource creation discarded",
            ))));
        }
    }
}
impl Program {
    /// Whether `other` is a clone of this program.
    pub(crate) fn same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
    /// Pointer identity of the underlying program allocation for slot hashing.
    pub(crate) fn identity(&self) -> usize {
        Arc::as_ptr(&self.0) as usize
    }
    fn with_sources(
        sources: Option<Arc<crate::compute::compiler::SourceCompletion>>,
    ) -> (Self, ProgramCreation) {
        let shared = Arc::new(ProgramShared {
            value: OnceLock::new(),
            wait: Mutex::new(()),
            changed: Condvar::new(),
            sources,
            native: OnceLock::new(),
            compilation: OnceLock::new(),
        });
        (
            Self(Arc::new(ProgramRecord {
                shared: shared.clone(),
                registration: OnceLock::new(),
            })),
            ProgramCreation(Some(shared)),
        )
    }
    pub(crate) fn pending_creation(
        sources: Option<Arc<crate::compute::compiler::SourceCompletion>>,
    ) -> (Self, ProgramCreation) {
        Self::with_sources(sources)
    }
    pub(crate) fn pending_companion(source: &Self) -> (Self, ProgramCreation) {
        Self::with_sources(source.sources.clone())
    }
    /// Registers the program with `renderer` before its first use there.
    /// Admission registers under the compiler's state lock, which the render
    /// thread takes to create programs, so the registration never waits for
    /// queue room.
    pub(super) fn bind_renderer(&self, renderer: &Arc<Shared>) {
        self.0.registration.get_or_init(|| {
            let release = Release::new(renderer);
            let registered = renderer.send_without_waiting(ColdCommand::RegisterProgram {
                id: release.id,
                program: self.0.shared.clone(),
            });
            // Only a closed renderer refuses it, and it takes no later
            // command that could name the program.
            debug_assert!(registered.is_ok() || renderer.is_closed());
            release
        });
    }
    /// The program's id on `renderer`, which registered it.
    pub(super) fn id(&self, renderer: &Arc<Shared>) -> crate::Result<ProgramId> {
        match self.0.registration.get() {
            Some(release) if release.renderer.as_ptr() == Arc::as_ptr(renderer) => Ok(release.id),
            _ => Err(crate::Error::GalResourceRendererMismatch),
        }
    }
}
impl ProgramShared {
    fn complete(&self, program: Result<Arc<ShaderProgram>>) {
        let _wait = self.wait.lock().unwrap();
        assert!(self.value.set(program).is_ok(), "program completed twice");
        if let Some(compilation) = self.compilation.get() {
            compilation.complete();
        }
        self.changed.notify_all();
    }
    /// Whether waiting for this program lifts the producer pacing cap.
    pub(crate) fn is_deferred(&self) -> bool {
        self.sources.is_some()
    }
    pub(crate) fn source_completion(
        &self,
    ) -> Option<&Arc<crate::compute::compiler::SourceCompletion>> {
        self.sources.as_ref()
    }
    /// Registered by guest renderer admission before any native work can run.
    pub(crate) fn track_compilation(&self, compilation: Arc<ProgramCompilation>) {
        self.compilation
            .set(compilation)
            .expect("single renderer native task");
    }
    pub(crate) fn compilation(&self) -> &Arc<ProgramCompilation> {
        self.compilation.get().expect("renderer native task")
    }
    pub(crate) fn admit_native(&self) {
        if let Some(compilation) = self.compilation.get() {
            compilation.admit_native();
        } else {
            self.native
                .set(NativeAdmission)
                .expect("single native admission");
        }
    }
    pub(crate) fn native_admitted(&self) -> bool {
        self.compilation.get().map_or_else(
            || self.native.get().is_some(),
            |compilation| compilation.native_admitted(),
        )
    }
    pub(crate) fn source_state(&self) -> Option<&crate::compute::compiler::SourceState> {
        self.sources.as_ref().and_then(|source| source.get())
    }
    pub(crate) fn wait_sources_for(&self, duration: std::time::Duration) {
        if let Some(source) = &self.sources {
            source.wait_for(duration);
        }
    }
    pub(crate) fn is_created(&self) -> bool {
        self.value.get().is_some()
    }
    pub(crate) fn wait_created_for(&self, duration: std::time::Duration) {
        let wait = self.wait.lock().unwrap();
        if self.value.get().is_none() {
            drop(self.changed.wait_timeout(wait, duration).unwrap());
        }
    }
    /// The driver's recorder needs the native program or its creation error before issuing work.
    pub(crate) fn wait_native(&self) -> Result<&Arc<ShaderProgram>> {
        let created = match self.value.get() {
            Some(created) => created,
            None => {
                let _wait = crate::ShaderWait::start();
                self.value.wait()
            }
        };
        created.as_ref().map_err(Arc::clone)
    }
    /// The created native program, or `None` when creation failed so the
    /// backend skips its draws and dispatches.
    pub(crate) fn created_native(&self) -> Result<Option<&Arc<ShaderProgram>>> {
        match self.value.get() {
            Some(Ok(native)) => Ok(Some(native)),
            Some(Err(_)) => Ok(None),
            None => Err(Arc::new(crate::Error::Unsupported(
                "GAL resource creation pending",
            ))),
        }
    }
}

/// A canonical image helper of a renderer, addressed by its kind; the
/// render thread owns the helper itself.
#[derive(Clone)]
pub struct ImageHelper {
    pub(super) kind: crate::graphics::ImageHelperKind,
    pub(super) shared: Arc<Shared>,
}

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct BufferRange {
    pub buffer: super::BufferHandle,
    pub offset: i32,
    pub size: i32,
    /// Whether a shader binding writes this range.
    pub write: bool,
}
#[derive(Clone, Copy)]
pub struct SparseBinding {
    /// The native allocation can include padding beyond the logical handle size.
    /// The renderer validates this extent against the retained physical owner.
    pub buffer: super::BufferHandle,
    pub offset: u64,
    pub size: u64,
}
const _: () = assert!(size_of::<BufferRange>() == 20);

impl BufferRange {
    #[inline]
    pub const fn new(buffer: super::BufferHandle, offset: i32, size: i32) -> Self {
        Self {
            buffer,
            offset,
            size,
            write: false,
        }
    }
    pub(super) fn native(&self, slabs: &Slabs) -> Result<crate::graphics::BufferRange> {
        crate::graphics::BufferRange::new(
            slabs.buffers.get(self.buffer)?.clone(),
            self.offset as u64,
            self.size as u64,
        )
        .map_err(Arc::new)
    }
}
