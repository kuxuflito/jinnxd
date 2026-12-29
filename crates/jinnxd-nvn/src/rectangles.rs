//! Viewports, depth ranges and scissors in texture rows. The default lower-left mode uses
//! positive viewport height; the upper-left mode negates it around the viewport's center.
//! Scissors keep their row coordinates in both modes. Windows apply the display inversion.
use ash::vk;
use jinnxd_vulkan::driver::DriverRecorder;
use std::cell::Cell;

/// `NVN_MAX_VIEWPORTS`.
const VIEWPORTS: usize = 16;
/// The exclusive end of a native scissor axis.
const SCISSOR_END: i32 = u16::MAX as i32;
/// The x, y, width and height of a viewport before the game sets it.
const INITIAL_VIEWPORT: [f32; 4] = [0.0, 0.0, 1.0, 1.0];

/// `NVNwindowOriginMode`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Origin {
    #[default]
    LowerLeft,
    UpperLeft,
}

/// The game's rectangles and viewport orientation.
pub(crate) struct Rectangles {
    viewports: [[f32; 4]; VIEWPORTS],
    depth_ranges: [[f32; 2]; VIEWPORTS],
    /// The viewports the game set, at least one.
    viewport_count: usize,
    scissors: [[i32; 4]; VIEWPORTS],
    /// The scissors the game set, at least one.
    scissor_count: usize,
    origin: Origin,
    /// The rectangles changed since the driver's recording last took them.
    changed: Cell<bool>,
}
impl Default for Rectangles {
    fn default() -> Self {
        Self {
            viewports: [INITIAL_VIEWPORT; VIEWPORTS],
            depth_ranges: [[0.0, 1.0]; VIEWPORTS],
            viewport_count: 1,
            scissors: [[0, 0, SCISSOR_END, SCISSOR_END]; VIEWPORTS],
            scissor_count: 1,
            origin: Origin::default(),
            changed: Cell::new(true),
        }
    }
}
impl Rectangles {
    /// Sends the rectangles to the recording again before its next draw or clear: another
    /// queue's rectangles may be set there.
    pub(crate) fn restore(&self) {
        self.changed.set(true);
    }
    /// Viewports `first..` from x, y, width and height each.
    pub(crate) fn set_viewports(&mut self, first: usize, values: impl Iterator<Item = [f32; 4]>) {
        let count = set(&mut self.viewports, first, values);
        self.viewport_count = self.viewport_count.max(count);
        self.changed.set(true);
    }
    /// Depth ranges `first..` from near and far each.
    pub(crate) fn set_depth_ranges(
        &mut self,
        first: usize,
        values: impl Iterator<Item = [f32; 2]>,
    ) {
        set(&mut self.depth_ranges, first, values);
        self.changed.set(true);
    }
    /// Scissors `first..` from x, y, width and height each.
    pub(crate) fn set_scissors(&mut self, first: usize, values: impl Iterator<Item = [i32; 4]>) {
        let count = set(&mut self.scissors, first, values);
        self.scissor_count = self.scissor_count.max(count);
        self.changed.set(true);
    }
    pub(crate) fn set_origin(&mut self, origin: Origin) {
        if self.origin != origin {
            self.origin = origin;
            self.changed.set(true);
        }
    }
    /// The viewports in host form.
    fn host_viewports(&self) -> [vk::Viewport; VIEWPORTS] {
        std::array::from_fn(|index| {
            let [x, y, width, size] = self.viewports[index];
            let [near, far] = self.depth_ranges[index];
            let (y, size) = match self.origin {
                Origin::LowerLeft => (y, size),
                Origin::UpperLeft => (y + size, -size),
            };
            vk::Viewport {
                x,
                y,
                width,
                height: size,
                min_depth: near,
                max_depth: far,
            }
        })
    }
    /// The scissors in host form.
    fn host_scissors(&self) -> [vk::Rect2D; VIEWPORTS] {
        let mut scissors = [vk::Rect2D::default(); VIEWPORTS];
        for (scissor, values) in scissors.iter_mut().zip(&self.scissors) {
            *scissor = scissor_rectangle(*values);
        }
        scissors
    }
    /// With no scissor to emit, the recorder may retain one from another queue.
    pub(crate) fn first_scissor(&self) -> Option<vk::Rect2D> {
        (self.scissor_count != 0).then(|| scissor_rectangle(self.scissors[0]))
    }
    /// Gives the driver's recording the rectangles when they changed since it last took them:
    /// as many viewports as scissors, each slot the game did not set at its initial value.
    pub(crate) fn emit(&self, recorder: &mut DriverRecorder) {
        if !self.changed.replace(false) {
            return;
        }
        let count = self.viewport_count.max(self.scissor_count);
        recorder.set_viewports(&self.host_viewports()[..count]);
        recorder.set_scissors(&self.host_scissors()[..count]);
    }
}

/// Stores `values` from index `first` of `slots`, ignoring those past the last slot, and
/// returns the index after the last stored.
fn set<T>(slots: &mut [T], first: usize, values: impl Iterator<Item = T>) -> usize {
    let mut end = 0;
    for (index, value) in values.enumerate() {
        if let Some(slot) = slots.get_mut(first + index) {
            *slot = value;
            end = first + index + 1;
        }
    }
    end
}

/// The rectangle the native packet holds for a scissor of x, y, width and height.
fn scissor_rectangle([x, y, width, height]: [i32; 4]) -> vk::Rect2D {
    let (x, width) = scissor_axis(x, width);
    let (y, height) = scissor_axis(y, height);
    vk::Rect2D {
        offset: vk::Offset2D { x, y },
        extent: vk::Extent2D { width, height },
    }
}
/// The first texel and length of one scissor axis.
fn scissor_axis(start: i32, size: i32) -> (i32, u32) {
    let first = start.max(0);
    let size = size.wrapping_add(start.min(0));
    if first >= SCISSOR_END || size <= 0 {
        return (0, 0);
    }
    let end = first.wrapping_add(size);
    let end = if end >= SCISSOR_END {
        SCISSOR_END
    } else {
        // The native packet packs the end in sixteen bits after wrapping addition.
        i32::from(end as u16)
    };
    (first, (end - first).max(0) as u32)
}
