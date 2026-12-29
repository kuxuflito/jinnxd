use super::super::{ImageAllocation, ImageInfo, MemoryAllocationDomain, NativeImage};
use crate::{Queue, Result};
use ash::vk;
use std::sync::Arc;

/// The native owner on which a texture constructor records its initialization.
pub struct ImageCreation<'a> {
    pub(super) owner: CreationOwner<'a>,
}
pub(super) enum CreationOwner<'a> {
    Main(&'a mut super::QueryRecording),
    Temporary {
        queue: &'a mut Queue,
        submitted: &'a mut Vec<super::buffer_upload::SubmittedUpload>,
    },
}
impl ImageCreation<'_> {
    pub(crate) fn initialize_uploaded(
        &mut self,
        allocation: ImageAllocation,
        source: &super::super::BufferRange,
    ) -> Result<Arc<super::super::ImageView>> {
        match &mut self.owner {
            CreationOwner::Main(native) => {
                let image = native.initialize_image(allocation)?;
                let view = image.full_view()?;
                native
                    .preload
                    .as_mut()
                    .unwrap()
                    .upload_image(&view, source)?;
                Ok(view)
            }
            CreationOwner::Temporary { queue, submitted } => {
                submitted
                    .try_reserve(1)
                    .map_err(|_| crate::Error::Unsupported("image initialization submission"))?;
                let mut commands = super::buffer_upload::UploadCommands::standalone(queue)?;
                let image = commands.initialize_image(allocation)?;
                let view = image.full_view()?;
                commands.upload_image(&view, source)?;
                submitted.push(commands.submit(queue)?);
                Ok(view)
            }
        }
    }
    pub(crate) fn allocate(
        &mut self,
        images: &MemoryAllocationDomain,
        info: ImageInfo,
        formats: &[vk::Format],
    ) -> Result<Arc<NativeImage>> {
        self.initialize(images.allocate_image_uninitialized(info, formats)?)
    }
    pub(crate) fn initialize(&mut self, allocation: ImageAllocation) -> Result<Arc<NativeImage>> {
        match &mut self.owner {
            CreationOwner::Main(native) => native.initialize_image(allocation),
            CreationOwner::Temporary { queue, submitted } => {
                submitted
                    .try_reserve(1)
                    .map_err(|_| crate::Error::Unsupported("image initialization submission"))?;
                let (image, upload) = initialize_image(queue, allocation)?;
                submitted.push(upload);
                Ok(image)
            }
        }
    }
}

pub(crate) fn initialize_image(
    queue: &Queue,
    allocation: ImageAllocation,
) -> Result<(Arc<NativeImage>, super::buffer_upload::SubmittedUpload)> {
    let mut commands = super::buffer_upload::UploadCommands::standalone(queue)?;
    let image = commands.initialize_image(allocation)?;
    Ok((image, commands.submit(queue)?))
}

pub(crate) fn initialize_background_image(
    queue: &Queue,
    allocation: ImageAllocation,
) -> Result<Arc<NativeImage>> {
    let mut commands = super::buffer_upload::UploadCommands::standalone(queue)?;
    let image = commands.initialize_image(allocation)?;
    commands.submit_to_pool(queue)?;
    Ok(image)
}
