//! Ordered renderer calls, consumed on the native rendering owner.
mod allocations;
mod arrays;
mod background;
pub(crate) mod buffer_texture;
pub use buffer_texture::OwnedBufferTexture;
mod command;
mod conversion;
mod counter;
mod driver_queries;
mod feedback;
mod helpers;
pub(crate) use helpers::ImageHelpers;
mod ids;
mod image_helper;
mod pacing;
mod pipeline;
mod producer;
mod renderer;
mod reply;
mod resources;
mod ring;
mod shader_request;
mod slab;
mod span_pool;
mod stream;
mod sync;
mod texture_data;
mod upload_bytes;
mod window;

pub use ids::{
    BufferHandle, BufferTextureId, BufferViewId, ProgramId, ResourceArrayId, TextureId,
    TextureViewId,
};
pub use resources::{
    BufferAccess, BufferRange, BufferView, ImageHelper, ImportedGuestMemory, MappedBuffer,
    OwnedBuffer, Program, ResourceArray, Result, Sampler, SparseBinding, Texture, TextureInfo,
    TextureView,
};

use background::{FlushData, ReadbackData};
pub use command::{
    BindPoint, Binding, BindingElements, BlendDescriptor, ColorTarget, DepthStencilClear,
    DepthStencilValues, DescriptorBinding, Draw, ElementSlot, ImageSlot, PolygonModeMask,
    VertexAttribute, VertexBuffer, binding_elements,
};
pub use conversion::PrimitiveTopology;
pub use counter::{
    CounterConsumer, CounterContext, CounterEvent, CounterQueueEvents, CounterReader, CounterView,
    HostCounterAccess, PendingCounterReport,
};
pub(crate) use counter::{NativeCounterReport, NativeCounterRetention};
pub use pipeline::ThreadedPipeline;
pub use producer::GalProducer;
pub use renderer::{NativeTextureIo, RenderLoop, TextureIo, ThreadedRenderer};
pub(crate) use resources::{Generation, ProgramCreation, ProgramShared};
pub use sync::SyncSubmission;
pub use upload_bytes::UploadBytes;
pub use window::{ImageCrop, PresentationCommands, ThreadedWindow, WindowPresenter};

pub(crate) use renderer::{DriverShared, ProgramCommandSender};
