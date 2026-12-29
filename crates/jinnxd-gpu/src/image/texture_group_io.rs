use super::TextureShared;
use jinnxd_vulkan::{
    Device, Format, Result,
    gal::{Texture as HostStorage, TextureInfo, TextureIo, TextureView, ThreadedRenderer},
    graphics::ViewInfo,
};
use std::sync::Arc;

/// The storage selected by the tracking action's existing flushability gate.
/// That gate excludes multisample targets. Its scaled-host copy reads this
/// storage's host view and creates the destination from the same TextureInfo.
pub(super) struct BackgroundFlushIo<'a>(pub(super) &'a TextureShared);
impl BackgroundFlushIo<'_> {
    fn renderer(&self) -> &ThreadedRenderer {
        &self.0.context().renderer
    }
}
impl TextureIo for BackgroundFlushIo<'_> {
    fn device(&self) -> &Arc<Device> {
        self.renderer().device()
    }
    fn create_texture_with_view_formats(
        &mut self,
        info: TextureInfo,
        formats: &[ash::vk::Format],
        mutable: bool,
    ) -> Result<HostStorage> {
        self.renderer()
            .create_texture_with_view_formats(info, formats, mutable)
    }
    fn create_texture_view_with_format(
        &mut self,
        storage: HostStorage,
        info: ViewInfo,
        format: Format,
    ) -> Result<TextureView> {
        self.renderer()
            .create_background_texture_full_view(storage, info, format)
    }
    fn copy_texture_scaled(
        &mut self,
        source: &TextureView,
        destination: &TextureView,
        source_region: [[i32; 2]; 2],
        destination_region: [[i32; 2]; 2],
        linear: bool,
    ) -> Result<()> {
        self.renderer().copy_background_flush_texture(
            source,
            destination,
            source_region,
            destination_region,
            linear,
        )
    }
    fn with_texture_data<R>(
        &mut self,
        view: &TextureView,
        selection: Option<[u32; 2]>,
        action: impl FnOnce(&[u8]) -> R,
    ) -> jinnxd_vulkan::gal::Result<R> {
        self.renderer().with_texture_data(view, selection, action)
    }
}
