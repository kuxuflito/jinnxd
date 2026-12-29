//! Indirect-layer registry: applets that can draw into a guest indirect layer.
//!
//! Library applet accessor command 160 registers its applet and returns the
//! handle; VI `GetIndirectLayerImageMap` looks the handle up and asks the applet
//! to draw.
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
};

/// An A8B8G8R8 indirect-layer image requested by the guest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerSurface {
    pub width: u32,
    pub height: u32,
    pub pitch: u32,
    pub size: u32,
}

pub trait IndirectLayerSource: Send + Sync {
    /// Draws into `pixels` (`surface.size` bytes). Returns false when there is
    /// no image to draw.
    fn draw(&self, surface: &LayerSurface, pixels: &mut [u8]) -> bool;
}

/// Handles are the lowest free ID from 1.
#[derive(Default)]
pub struct IndirectLayers {
    entries: Mutex<BTreeMap<i32, Arc<dyn IndirectLayerSource>>>,
}
impl IndirectLayers {
    pub fn add(&self, source: Arc<dyn IndirectLayerSource>) -> i32 {
        let mut entries = self.entries.lock().unwrap();
        let id = (1..i32::MAX)
            .find(|id| !entries.contains_key(id))
            .expect("indirect-layer handles exhausted");
        entries.insert(id, source);
        id
    }
    pub fn get(&self, handle: i32) -> Option<Arc<dyn IndirectLayerSource>> {
        self.entries.lock().unwrap().get(&handle).cloned()
    }
    pub fn remove(&self, handle: i32) -> Option<Arc<dyn IndirectLayerSource>> {
        self.entries.lock().unwrap().remove(&handle)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    struct Blank;
    impl IndirectLayerSource for Blank {
        fn draw(&self, _: &LayerSurface, _: &mut [u8]) -> bool {
            false
        }
    }
    #[test]
    fn handles_reuse_the_lowest_free_id_from_one() {
        let layers = IndirectLayers::default();
        assert_eq!(layers.add(Arc::new(Blank)), 1);
        assert_eq!(layers.add(Arc::new(Blank)), 2);
        assert!(layers.remove(1).is_some());
        assert!(layers.get(1).is_none());
        assert!(layers.remove(0).is_none());
        assert_eq!(layers.add(Arc::new(Blank)), 1);
        assert_eq!(layers.add(Arc::new(Blank)), 3);
    }
}
