use super::*;

impl Renderer {
    pub(super) fn bind_targets(
        &mut self,
        colors: Vec<graphics::ColorAttachment>,
        color_slots: usize,
        depth: Option<Arc<graphics::ImageView>>,
        extent: [u32; 2],
        layers: u32,
    ) -> crate::Result<()> {
        let same_view = |a: &Option<Arc<graphics::ImageView>>,
                         b: &Option<Arc<graphics::ImageView>>| {
            match (a, b) {
                (None, None) => true,
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                _ => false,
            }
        };
        let changed = self.state.extent != extent
            || self.state.layers != layers
            || self.state.color_slots != color_slots
            || self.state.colors.len() != colors.len()
            || !same_view(&self.state.depth, &depth)
            || self
                .state
                .colors
                .iter()
                .zip(&colors)
                .any(|(old, new)| old.slot != new.slot || !Arc::ptr_eq(&old.view, &new.view));
        self.state.spare_colors = std::mem::replace(&mut self.state.colors, colors);
        self.state.spare_colors.clear();
        self.state.color_slots = color_slots;
        self.state.depth = depth;
        self.state.extent = extent;
        self.state.layers = layers;
        // Rebind target storage and prepare every bound image again.
        descriptor_state(&mut self.recorder, &mut self.queue)
            .graphics()
            .set_attachments(
                self.state
                    .colors
                    .iter()
                    .map(|color| &color.view)
                    .chain(&self.state.depth),
            )?;
        if let Some(recorder) = &mut self.recorder {
            recorder.bind_render_targets(changed);
        }
        self.pass_depth_stencil(true);
        self.attachment_change()
    }
    /// Removes each aliased color attachment that draws leave unmodified, so
    /// the attachments that remain name distinct image subresources.
    pub(super) fn filter_unwritten_aliases(
        &mut self,
        colors: &mut Vec<graphics::ColorAttachment>,
        color_slots: &mut usize,
        layers: u32,
    ) {
        let unwritten = self.unwritten_color_slots();
        let mut removed: smallvec::SmallVec<[bool; 8]> = smallvec::smallvec![false; colors.len()];
        let mut has_aliases = false;
        for index in 0..colors.len() {
            for previous in 0..index {
                if removed[index]
                    || removed[previous]
                    || !colors[index]
                        .view
                        .overlaps_attachment(&colors[previous].view, layers)
                {
                    continue;
                }
                has_aliases = true;
                let unmodified = |position: usize| unwritten & (1 << colors[position].slot) != 0;
                if unmodified(index) {
                    removed[index] = true;
                } else if unmodified(previous) {
                    removed[previous] = true;
                }
            }
        }
        if has_aliases && self.state.original_colors.is_none() {
            // A later mask or program can omit or restore an alias without a
            // new binding.
            // Clears must still address every original slot independently.
            self.state.original_colors = Some((colors.clone(), *color_slots));
        }
        let mut index = 0;
        *color_slots = 0;
        colors.retain(|color| {
            let keep = !removed[index];
            index += 1;
            if keep {
                *color_slots = (*color_slots).max(color.slot as usize + 1);
            }
            keep
        });
    }
    /// Color slots that draws leave unmodified, one bit per slot: those with
    /// an empty write mask, and those the last bound graphics program has no
    /// fragment output for. Vulkan does not modify an attachment without a
    /// fragment output at its location.
    pub(super) fn unwritten_color_slots(&self) -> u32 {
        let masked = self
            .state
            .render
            .blend
            .iter()
            .enumerate()
            .filter(|(_, blend)| blend.write_mask.is_empty())
            .fold(0, |slots, (slot, _)| slots | 1 << slot);
        masked | !self.state.fragment_outputs
    }
    pub(super) fn rebind_aliased_targets(&mut self) -> crate::Result<()> {
        let mut colors = std::mem::take(&mut self.state.spare_colors);
        colors.clear();
        let (original, count) = self.state.original_colors.as_ref().unwrap();
        let mut color_slots = *count;
        colors.extend_from_slice(original);
        self.filter_unwritten_aliases(&mut colors, &mut color_slots, self.state.layers);
        self.bind_targets(
            colors,
            color_slots,
            self.state.depth.clone(),
            self.state.extent,
            self.state.layers,
        )
    }
    pub(super) fn original_color_targets(&self) -> &[graphics::ColorAttachment] {
        self.state
            .original_colors
            .as_ref()
            .map_or(self.state.colors.as_slice(), |(colors, _)| {
                colors.as_slice()
            })
    }
    pub(super) fn attachment_change(&mut self) -> crate::Result<()> {
        if self.auto_flush.attachment_change(|| self.clock.elapsed()) {
            self.flush()?;
        }
        Ok(())
    }
}

/// Color slots `program` has a fragment output for, one bit per slot, or
/// `None` for a compute program. A program without guest fragment metadata,
/// or whose creation failed, counts as writing every slot. The program must
/// not be pending: its creation finished or failed.
pub(super) fn fragment_output_slots(program: &super::super::ProgramShared) -> Option<u32> {
    match program.created_native() {
        Ok(Some(native)) if native.compute() => None,
        Ok(Some(native)) => Some(native.fragment_output_slots()),
        Ok(None) | Err(_) => Some(u32::MAX),
    }
}
