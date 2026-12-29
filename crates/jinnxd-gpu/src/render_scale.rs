use crate::ChannelError;
use std::sync::{
    Arc,
    atomic::{AtomicU32, Ordering},
};

/// Shared render scale for one process, set by the session and read by textures.
#[derive(Clone)]
pub struct RenderScale(Arc<AtomicU32>);

impl Default for RenderScale {
    fn default() -> Self {
        Self(Arc::new(AtomicU32::new(1.0f32.to_bits())))
    }
}

impl RenderScale {
    pub fn set(&self, factor: f32) -> Result<(), ChannelError> {
        if !factor.is_finite() || factor <= 0.0 {
            return Err(ChannelError::Engine("texture scale factor"));
        }
        self.0.store(factor.to_bits(), Ordering::Release);
        Ok(())
    }

    pub(crate) fn get(&self) -> f32 {
        f32::from_bits(self.0.load(Ordering::Acquire))
    }
}
