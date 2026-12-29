use super::*;

impl RenderRecorder {
    pub(crate) fn blit_aliases(
        &mut self,
        source: &Arc<ImageView>,
        destination: &Arc<ImageView>,
        regions: super::super::CopyToRegions,
        mut initialize: impl FnMut(&mut Self, super::super::ImageAllocation) -> Result<Arc<NativeImage>>,
    ) -> Result<()> {
        // SAFETY: This recorder owns the active rendering scope and ends it
        // before selecting or creating storage aliases.
        unsafe {
            self.scope.end(
                &self.device,
                self.native.commands.buffers[0],
                self.render.access(),
            );
        }
        if !Arc::ptr_eq(source.image.device(), &self.device)
            || !Arc::ptr_eq(destination.image.device(), &self.device)
        {
            return Err(Error::Unsupported("alias blit device mismatch"));
        }
        let source_alias = source.image.alias(regions.formats[0], |allocation| {
            initialize(self, allocation)
        })?;
        self.resources.image(source_alias)?;
        let destination_alias = destination.image.alias(regions.formats[1], |allocation| {
            initialize(self, allocation)
        })?;
        self.resources.image(destination_alias)?;
        let source_range = vk::ImageSubresourceRange {
            aspect_mask: source_alias.info.aspect(),
            ..source.range
        };
        let destination_range = vk::ImageSubresourceRange {
            aspect_mask: destination_alias.info.aspect(),
            ..destination.range
        };
        self.blit_storage(
            transfer::BlitImage::alias(source, source_alias, &source_range),
            transfer::BlitImage::alias(destination, destination_alias, &destination_range),
            regions.source,
            regions.destination,
            regions.linear,
        )
    }
}
