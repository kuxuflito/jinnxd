//! Guest display frames are acquired from the display service's queue. The
//! native consumer retains each lease until frame-command admission or cancellation, and
//! the lease of a host driver's frame until its composition is submitted. A presentation
//! retains native images independently of the released VI slot.
use jinnxd_kernel::RetainedProcessMemory;
use std::{error::Error, fmt};

pub type DisplayError = Box<dyn Error + Send + Sync>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DisplayFormat {
    Rgba8,
    Bgra8,
    Rgb565,
    Rgba4,
    /// Ten-bit red, green and blue channels and a two-bit alpha channel, red
    /// lowest.
    Rgb10A2,
}
impl DisplayFormat {
    pub fn bytes_per_pixel(self) -> u8 {
        match self {
            Self::Rgba8 | Self::Bgra8 | Self::Rgb10A2 => 4,
            Self::Rgb565 | Self::Rgba4 => 2,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DisplayCrop {
    pub left: i32,
    pub right: i32,
    pub top: i32,
    pub bottom: i32,
    pub flip_x: bool,
    pub flip_y: bool,
    /// Presentation policy selected when the frame enters the GPU consumer.
    pub is_stretched: bool,
    pub aspect_ratio_x: f32,
    pub aspect_ratio_y: f32,
}
impl Default for DisplayCrop {
    fn default() -> Self {
        Self {
            left: 0,
            right: 0,
            top: 0,
            bottom: 0,
            flip_x: false,
            flip_y: false,
            is_stretched: false,
            aspect_ratio_x: 16.0,
            aspect_ratio_y: 9.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DisplayFrameInfo {
    pub process_id: u64,
    pub cpu_address: u64,
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub is_linear: bool,
    pub gob_blocks_y: u32,
    /// The segment order of the frame's block-linear GOBs.
    pub gob: jinnxd_texture::GobArrangement,
    pub format: DisplayFormat,
    pub crop: DisplayCrop,
    pub swap_interval: i32,
    pub timestamp: i64,
    pub frame_number: u64,
    /// Host-driver queue fence recorded before this slot was queued for display.
    pub host_driver_fence: Option<u64>,
}

/// The display service retains its slot, map lease and acquire fence here.
/// Release returns the guest slot without a release fence; the presenter
/// retires native images independently.
pub trait DisplayFrameLease: Send {
    /// Waits for the frame's acquire fence before accessing the surface.
    fn wait(&mut self) -> Result<(), DisplayError>;
    fn release(&mut self);
}

pub struct DisplayFrame {
    pub info: DisplayFrameInfo,
    pub memory: RetainedProcessMemory,
    lease: Option<Box<dyn DisplayFrameLease>>,
}
impl DisplayFrame {
    pub fn new(
        info: DisplayFrameInfo,
        memory: RetainedProcessMemory,
        lease: Box<dyn DisplayFrameLease>,
    ) -> Self {
        Self {
            info,
            memory,
            lease: Some(lease),
        }
    }
    pub fn wait(&mut self) -> Result<(), DisplayError> {
        self.lease.as_mut().expect("live display lease").wait()
    }
    pub fn release(mut self) {
        self.release_once();
    }
    fn release_once(&mut self) {
        if let Some(mut lease) = self.lease.take() {
            lease.release();
        }
    }
}
impl Drop for DisplayFrame {
    fn drop(&mut self) {
        self.release_once();
    }
}
impl fmt::Debug for DisplayFrame {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DisplayFrame")
            .field("info", &self.info)
            .finish_non_exhaustive()
    }
}

/// VI/SurfaceFlinger owns the only guest frame queue and its pacing. A native
/// redraw never acquires another frame through this interface.
pub trait DisplayFrameSource: Send {
    fn acquire(&mut self) -> Result<Option<DisplayFrame>, DisplayError>;
}
