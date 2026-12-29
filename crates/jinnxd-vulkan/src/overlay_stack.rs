use crate::{
    Overlay, OverlayContext, OverlayPrepareContext, OverlayResources, OverlayRetained, Result,
    ui::UiRenderer,
};
use std::sync::Arc;

const BEHIND: usize = 2;
/// The overlays drawn behind the interface, the lowest first.
pub(crate) type Behind<'a> = [Option<&'a mut dyn Overlay>; BEHIND];
pub(crate) type BehindResources = [Option<OverlayResources>; BEHIND];

pub(crate) fn replace_background(behind: &Behind<'_>) -> bool {
    behind
        .iter()
        .flatten()
        .any(|overlay| overlay.replaces_background())
}
/// Records the prepared overlays `behind` the interface.
pub(crate) fn record_behind(
    behind: &mut Behind<'_>,
    context: OverlayContext<'_>,
) -> Result<BehindResources> {
    let mut resources = BehindResources::default();
    for (overlay, resources) in behind.iter_mut().zip(&mut resources) {
        if let Some(overlay) = overlay {
            *resources = overlay.record(context)?;
        }
    }
    Ok(resources)
}

/// The interface and the overlays behind it, for one present. An interface
/// that composes its own background draws them into it.
pub struct OverlayStack<'a> {
    behind: Behind<'a>,
    ui: Option<&'a mut UiRenderer>,
}
impl<'a> OverlayStack<'a> {
    /// None without any overlay. `behind` has the lowest first.
    pub fn new(
        behind: [Option<&'a mut dyn Overlay>; BEHIND],
        ui: Option<&'a mut UiRenderer>,
    ) -> Option<Self> {
        let empty = ui.is_none() && behind.iter().all(Option::is_none);
        (!empty).then_some(Self { behind, ui })
    }
}

struct Retained([Option<OverlayResources>; BEHIND + 1]);
impl OverlayRetained for Retained {
    fn submitted(&self) {
        for resources in self.0.iter().flatten() {
            resources.submitted();
        }
    }
}

impl Overlay for OverlayStack<'_> {
    fn prepare(&mut self, context: OverlayPrepareContext<'_>) -> Result<()> {
        for overlay in self.behind.iter_mut().flatten() {
            overlay.prepare(context)?;
        }
        match &mut self.ui {
            Some(ui) => ui.prepare_over(context, &mut self.behind),
            None => Ok(()),
        }
    }
    fn replaces_background(&self) -> bool {
        self.ui.as_ref().is_some_and(|ui| ui.replaces_background())
            || replace_background(&self.behind)
    }
    fn record(&mut self, context: OverlayContext<'_>) -> Result<Option<OverlayResources>> {
        let [low, high] = match &self.ui {
            Some(ui) if ui.replaces_background() => BehindResources::default(),
            _ => record_behind(&mut self.behind, context)?,
        };
        let ui = match &mut self.ui {
            Some(ui) => ui.record(context)?,
            None => None,
        };
        // A lone overlay, such as the status bar over a game, allocates nothing.
        Ok(match [low, high, ui] {
            [None, None, resources] | [None, resources, None] | [resources, None, None] => {
                resources
            }
            resources => Some(Arc::new(Retained(resources))),
        })
    }
}
