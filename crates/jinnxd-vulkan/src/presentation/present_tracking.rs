//! How the presenter learns that a present completed and how it gives back an
//! acquired image that it does not present. The device's capabilities choose
//! one of two ways once, when the presenter is created.
use super::{SLOTS, Swapchain};
use crate::{
    Device, Queue, Result,
    resources::{Fence, FencePurpose},
};
use ash::vk;
use std::sync::Arc;

#[expect(
    clippy::large_enum_variant,
    reason = "a presenter holds exactly one, so the larger variant costs only its own size"
)]
pub(super) enum PresentTracking {
    Maintenance(Maintenance),
    PresentOrder(PresentOrder),
}

/// Swapchain maintenance: every present signals its image's present fence,
/// and `vkReleaseSwapchainImages` gives back an image that is not presented.
/// A replaced swapchain is destroyed once its present fences signaled.
pub(super) struct Maintenance {
    device: Arc<Device>,
    release_swapchain_images: vk::PFN_vkReleaseSwapchainImagesEXT,
    /// One per image of the current swapchain.
    images: Vec<PresentFence>,
}

struct PresentFence {
    fence: Fence,
    /// A present that signals the fence is not observed complete.
    pending: bool,
}

/// No swapchain maintenance. Presents carry sequence numbers in issue order,
/// and a present is known complete in these cases:
///
/// - Its image is acquired again and the render fence of the submission that
///   waits on that acquisition's semaphore signals. The acquisition's
///   semaphore signal operation includes the acquisition of the image, which
///   the presentation engine gives up only after it performed the present,
///   and a present waits on its semaphores before it is performed. The render
///   submission waits on the acquire semaphore before it signals the image's
///   `finished` semaphore again, so that reuse needs no CPU wait.
/// - Every present is known complete once a later present on the same queue
///   is: `vkQueuePresentKHR` performs the presentation requests sent to one
///   queue in order. The presenter's presents all go to the device's present
///   queue (`Queue::with_present_queue`): every `Queue` a caller outside this
///   crate holds is the device's main queue, and the crate's background
///   queues never present.
/// - The queue that presents use is idle, observed by `vkQueueWaitIdle`. The
///   specification defines this wait only for commands that accept a fence,
///   which a present without maintenance does not; it is the practice the
///   Vulkan guide describes for destroying swapchain resources without
///   present fences, and the presenter uses it only in `Presenter::drain`.
///
/// A replaced swapchain with a present whose semaphore wait is not known
/// complete stays alive, with its semaphores, in [`Self::kept`]. While one is
/// kept, presents wait for the frame's render fence on the CPU and pass no
/// semaphore, so the swapchains replaced meanwhile have no semaphore wait
/// outstanding and are destroyed at once: destroying a swapchain requires that
/// the uses of its acquired images completed, and the presentation engine
/// keeps the memory of an image it still shows. At most one swapchain is kept
/// for any pattern of resizes.
///
/// An acquired image that is not presented stays acquired until its swapchain
/// is destroyed, so the presenter replaces the swapchain.
pub(super) struct PresentOrder {
    /// The sequence number of the latest present.
    presents: u64,
    /// Every present up to this sequence number is complete.
    complete_through: u64,
    /// The sequence number of the latest present that waited on a semaphore.
    latest_semaphore_wait: u64,
    /// One per image of the current swapchain: the sequence number of its
    /// latest present while that is not known complete.
    images: Vec<Option<u64>>,
    /// One per presentation slot: the sequence number of the present that the
    /// slot's latest acquisition follows, until the slot's render fence shows
    /// that acquisition complete.
    acquisitions: [Option<u64>; SLOTS],
    kept: Option<KeptSwapchain>,
}

/// A replaced swapchain whose presents up to `latest` include a semaphore wait
/// that is not known complete.
struct KeptSwapchain {
    swapchain: Swapchain,
    latest: u64,
    state: KeptState,
}

#[derive(PartialEq, Eq)]
enum KeptState {
    /// No swapchain replaced it yet; the next swapchain of the surface is
    /// created with it as `oldSwapchain`, as a surface has only one swapchain
    /// that is not retired.
    Standby,
    /// A swapchain creation took it as `oldSwapchain`.
    Retired,
}

impl PresentTracking {
    pub(super) fn new(device: &Arc<Device>) -> Self {
        match device.release_swapchain_images {
            Some(release_swapchain_images) => Self::Maintenance(Maintenance {
                device: device.clone(),
                release_swapchain_images,
                images: Vec::new(),
            }),
            None => Self::PresentOrder(PresentOrder {
                presents: 0,
                complete_through: 0,
                latest_semaphore_wait: 0,
                images: Vec::new(),
                acquisitions: [None; SLOTS],
                kept: None,
            }),
        }
    }

    /// Takes the swapchain that a new one replaces, after the GPU finished
    /// the presenter's frames, and destroys it when nothing needs it.
    pub(super) fn replace(&mut self, replaced: Option<Swapchain>) {
        // With maintenance the callers observed its present fences. Without,
        // semaphore waits are outstanding only on the kept swapchain, or on
        // the replaced one when none is kept.
        if let (Self::PresentOrder(order), Some(swapchain)) = (self, replaced)
            && order.kept.is_none()
            && order.complete_through < order.latest_semaphore_wait
        {
            order.kept = Some(KeptSwapchain {
                swapchain,
                latest: order.latest_semaphore_wait,
                state: KeptState::Standby,
            });
        }
    }

    /// The swapchain the next `vkCreateSwapchainKHR` takes as
    /// `oldSwapchain`. A creation retires it even when it fails.
    pub(super) fn old_swapchain(&mut self) -> vk::SwapchainKHR {
        if let Self::PresentOrder(order) = self
            && let Some(kept) = &mut order.kept
            && kept.state == KeptState::Standby
        {
            kept.state = KeptState::Retired;
            return kept.swapchain.handle;
        }
        vk::SwapchainKHR::null()
    }

    pub(super) fn swapchain_created(&mut self, images: usize) -> Result<()> {
        match self {
            Self::Maintenance(maintenance) => {
                maintenance.images.truncate(images);
                while maintenance.images.len() < images {
                    maintenance.images.push(PresentFence {
                        fence: Fence::new(
                            maintenance.device.clone(),
                            false,
                            FencePurpose::Present,
                        )?,
                        pending: false,
                    });
                }
            }
            Self::PresentOrder(order) => order.images = vec![None; images],
        }
        Ok(())
    }

    /// Records that the slot's previous acquisition is complete, before the
    /// slot acquires again: slot retirement observed the render fence of the
    /// submission that waited on it.
    pub(super) fn acquiring(&mut self, slot: usize) {
        if let Self::PresentOrder(order) = self
            && let Some(sequence) = order.acquisitions[slot].take()
        {
            order.confirm_through(sequence);
        }
    }

    /// Records that every slot's acquisition is complete: the slots' render
    /// fences were observed signaled.
    pub(super) fn frames_complete(&mut self) {
        for slot in 0..SLOTS {
            self.acquiring(slot);
        }
    }

    /// Whether the acquired image can be rendered to: its previous present no
    /// longer reads it or waits on its `finished` semaphore.
    pub(super) fn image_ready(
        &mut self,
        slot: usize,
        image: usize,
        nonblocking: bool,
    ) -> Result<bool> {
        match self {
            Self::Maintenance(maintenance) => {
                let present = &mut maintenance.images[image];
                if present.pending {
                    if nonblocking {
                        if !present.fence.ready()? {
                            return Ok(false);
                        }
                    } else {
                        present.fence.wait()?;
                    }
                    present.pending = false;
                }
            }
            // The acquisition follows the image's previous present.
            Self::PresentOrder(order) => {
                if let Some(sequence) = order.images[image].take() {
                    order.acquisitions[slot] = Some(sequence);
                }
            }
        }
        Ok(true)
    }

    /// Whether the next present waits on the frame's `finished` semaphore;
    /// otherwise it waits for the frame's render fence before presenting.
    pub(super) fn present_waits_on_semaphore(&self) -> bool {
        match self {
            Self::Maintenance(_) => true,
            Self::PresentOrder(order) => order.kept.is_none(),
        }
    }

    /// The present fence of `image`, reset for the next present.
    pub(super) fn present_fence(&self, image: usize) -> Result<Option<vk::Fence>> {
        let Self::Maintenance(maintenance) = self else {
            return Ok(None);
        };
        let present = &maintenance.images[image];
        present.fence.reset()?;
        Ok(Some(present.fence.handle))
    }

    /// Records an enqueued present of `image`, which waited on a semaphore
    /// when [`Self::present_waits_on_semaphore`] said so.
    pub(super) fn presented(&mut self, image: usize) {
        match self {
            Self::Maintenance(maintenance) => maintenance.images[image].pending = true,
            Self::PresentOrder(order) => {
                order.presents += 1;
                order.images[image] = Some(order.presents);
                if order.kept.is_none() {
                    order.latest_semaphore_wait = order.presents;
                }
            }
        }
    }

    /// Gives back an acquired image that is not presented. Returns false when
    /// it stays acquired until the swapchain is replaced.
    pub(super) fn release(&self, swapchain: vk::SwapchainKHR, image: usize) -> Result<bool> {
        let Self::Maintenance(maintenance) = self else {
            return Ok(false);
        };
        let indices = [image as u32];
        let release = vk::ReleaseSwapchainImagesInfoEXT::default()
            .swapchain(swapchain)
            .image_indices(&indices);
        // SAFETY: The device enables the command's extension, and the image
        // of this device's swapchain is acquired and not presented.
        unsafe {
            (maintenance.release_swapchain_images)(maintenance.device.raw.handle(), &release)
        }
        .result()?;
        Ok(true)
    }

    /// Whether the presents that a swapchain replacement needs complete are,
    /// without waiting.
    pub(super) fn try_presents_complete(&mut self) -> Result<bool> {
        if let Self::Maintenance(maintenance) = self {
            for present in &mut maintenance.images {
                if present.pending {
                    if !present.fence.ready()? {
                        return Ok(false);
                    }
                    present.pending = false;
                }
            }
        }
        Ok(true)
    }

    /// Waits for the presents that a swapchain replacement needs complete.
    pub(super) fn wait_presents(&mut self) -> Result<()> {
        if let Self::Maintenance(maintenance) = self {
            for present in &mut maintenance.images {
                if present.pending {
                    present.fence.wait()?;
                    present.pending = false;
                }
            }
        }
        Ok(())
    }

    /// Without present fences, waits for the queue that presents use to go
    /// idle while a present's semaphore wait is not known complete, and then
    /// destroys the kept swapchain.
    pub(super) fn wait_for_present_queue_idle(&mut self, queue: &mut Queue) -> Result<()> {
        let Self::PresentOrder(order) = self else {
            return Ok(());
        };
        if order.complete_through < order.latest_semaphore_wait {
            let device = queue.device().clone();
            // SAFETY: `with_present_queue` synchronizes the queue for the call.
            queue.with_present_queue(|present| unsafe { device.raw.queue_wait_idle(present) })?;
        }
        order.confirm_through(order.presents);
        Ok(())
    }
}

impl PresentOrder {
    /// Records that every present up to `sequence` is complete and destroys
    /// the kept swapchain when that covers its presents.
    fn confirm_through(&mut self, sequence: u64) {
        self.complete_through = self.complete_through.max(sequence);
        if self
            .kept
            .as_ref()
            .is_some_and(|kept| kept.latest <= self.complete_through)
        {
            self.kept = None;
        }
    }
}
