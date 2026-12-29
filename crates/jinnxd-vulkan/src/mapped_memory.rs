//! The kernel driver's limit on the processor's memory that an integrated GPU maps (amdgpu's
//! GTT), and the check that keeps jinnxd's memory under it. Every buffer of jinnxd's process
//! takes part in each of its submissions, and a submission whose buffers do not all fit under
//! the limit fails: the device is lost, and the kernel driver has hung in its teardown. So
//! jinnxd counts its memory under the limit and checks where it grows, before it allocates or
//! imports, and the game ends with a `MappedMemoryShortfall` instead.
use crate::{
    Error, Result,
    allocation_policy::{node_file, read_bytes},
};
use std::{
    fmt,
    path::PathBuf,
    sync::{
        Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

const MIB: u64 = 1024 * 1024;
const GIB: f64 = (1024 * MIB) as f64;
/// The memory under the limit that jinnxd does not count, such as RADV's own buffers, with room
/// to spare: the kernel driver's count exceeded jinnxd's by 26 to 62 MiB on a ROG Ally.
const UNCOUNTED_BYTES: u64 = 256 * MIB;
/// How close to the limit the last growth must have left what jinnxd counts for a lost device to
/// be put down to the limit: the most the kernel driver's count has exceeded jinnxd's, 558 MiB
/// when it moved device-local buffers out of a full reserved memory, with room to spare.
const DEVICE_LOSS_WINDOW_BYTES: u64 = 768 * MIB;

/// What a refused growth means to the caller.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Growth {
    /// The work fails without the memory: the refusal is kept for the game's failure, which may
    /// end on another thread or lose the refusal's type on its way.
    Required,
    /// The caller does without the memory or tries another way to get it.
    Optional,
}

/// The limit of one GPU, and jinnxd's memory under it.
pub(crate) struct MappedMemoryLimit {
    total: u64,
    used_file: PathBuf,
    /// The bytes of jinnxd's allocations and imports under the limit.
    counted: AtomicU64,
    /// `counted` after the last growth admitted since `reset`.
    last_grown: AtomicU64,
    /// The first required growth refused since `reset`.
    refused: Mutex<Option<MappedMemoryShortfall>>,
}

impl MappedMemoryLimit {
    /// The limit of the GPU of `drm_node`, where its kernel driver reports one.
    pub(crate) fn read(drm_node: Option<(i64, i64)>) -> Option<Self> {
        let node = drm_node?;
        Some(Self {
            total: read_bytes(&node_file(node, "mem_info_gtt_total"))?,
            used_file: node_file(node, "mem_info_gtt_used"),
            counted: AtomicU64::new(0),
            last_grown: AtomicU64::new(0),
            refused: Mutex::new(None),
        })
    }

    /// Counts `bytes` more of jinnxd's memory under the limit, or refuses them where what
    /// jinnxd counts, `UNCOUNTED_BYTES` and `bytes` would pass it.
    pub(crate) fn grow(&self, bytes: u64, growth: Growth) -> Result<()> {
        let admitted = self
            .counted
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |counted| {
                let grown = counted.saturating_add(bytes);
                (grown.saturating_add(UNCOUNTED_BYTES) <= self.total).then_some(grown)
            });
        match admitted {
            Ok(counted) => {
                self.last_grown.store(counted + bytes, Ordering::Relaxed);
                Ok(())
            }
            Err(counted) => {
                let shortfall = MappedMemoryShortfall {
                    needed: Some(
                        counted
                            .saturating_add(bytes)
                            .saturating_add(UNCOUNTED_BYTES),
                    ),
                    allowed: self.total,
                };
                if growth == Growth::Required {
                    self.record(shortfall, bytes, counted);
                }
                Err(Error::MappedMemoryShortfall(shortfall))
            }
        }
    }

    /// Keeps the first required growth refused, and logs it with the numbers behind it.
    #[cold]
    fn record(&self, shortfall: MappedMemoryShortfall, bytes: u64, counted: u64) {
        let mut refused = self.refused.lock().unwrap_or_else(|e| e.into_inner());
        if refused.is_some() {
            return;
        }
        *refused = Some(shortfall);
        drop(refused);
        let used = read_bytes(&self.used_file).map_or_else(
            || "unknown".to_owned(),
            |used| format!("{} MiB", used / MIB),
        );
        log::error!(
            target: "Gpu",
            "{shortfall} Refused {} MiB more with {} MiB counted under the limit of {} MiB; \
             the kernel driver reports {used} in use",
            bytes / MIB,
            counted / MIB,
            self.total / MIB,
        );
    }

    /// Stops counting `bytes` of jinnxd's memory, freed.
    pub(crate) fn shrink(&self, bytes: u64) {
        self.counted.fetch_sub(bytes, Ordering::AcqRel);
    }

    /// Forgets the refusal and the last growth of an earlier game.
    pub(crate) fn reset(&self) {
        *self.refused.lock().unwrap_or_else(|e| e.into_inner()) = None;
        self.last_grown.store(0, Ordering::Relaxed);
    }

    /// Forgets `recovered`, a refusal its caller went on without, where it is the refusal kept.
    /// Only the first refusal is kept, so another thread's may be kept instead while its failure
    /// is on the way; that one stays.
    pub(crate) fn forget_refused(&self, recovered: MappedMemoryShortfall) {
        let mut refused = self.refused.lock().unwrap_or_else(|e| e.into_inner());
        if *refused == Some(recovered) {
            *refused = None;
        }
    }

    /// The shortfall that ended a game with `failure`, if one did, and the refusal kept since
    /// `reset`, which this takes: a refusal in `failure`'s source chain, else the refusal kept,
    /// else, where the chain holds a lost device, a shortfall if the last growth admitted left
    /// what jinnxd counts within `DEVICE_LOSS_WINDOW_BYTES` of the limit. The memory jinnxd does
    /// not count may then have passed its estimate, and a submission the limit. RADV reports a
    /// submission the kernel driver refuses for want of memory as a lost device. A caller above
    /// the pool that recovers from a refusal, as the emulated renderer's ASTC conversions do on
    /// the CPU, has it forgotten where it is the refusal kept (`forget_refused`).
    pub(crate) fn take_shortfall(
        &self,
        failure: &(dyn std::error::Error + 'static),
    ) -> Option<MappedMemoryShortfall> {
        let refused = self
            .refused
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        carried_shortfall(failure).or(refused).or_else(|| {
            let last_grown = self.last_grown.load(Ordering::Relaxed);
            let device_lost = vulkan_errors(failure).any(Error::is_device_lost);
            (device_lost && last_grown + DEVICE_LOSS_WINDOW_BYTES > self.total).then_some(
                MappedMemoryShortfall {
                    needed: None,
                    allowed: self.total,
                },
            )
        })
    }
}

/// The refusal of mapped memory that `failure` carries in its source chain, if any.
pub fn carried_shortfall(
    failure: &(dyn std::error::Error + 'static),
) -> Option<MappedMemoryShortfall> {
    vulkan_errors(failure).find_map(|error| match error {
        Error::MappedMemoryShortfall(shortfall) => Some(*shortfall),
        _ => None,
    })
}

/// The errors of this crate in `failure`'s source chain.
fn vulkan_errors<'a>(
    failure: &'a (dyn std::error::Error + 'static),
) -> impl Iterator<Item = &'a Error> {
    std::iter::successors(Some(failure), |error| error.source())
        .filter_map(|error| error.downcast_ref::<Error>())
}

/// Memory a game needed past the kernel driver's limit on the processor's memory the GPU maps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MappedMemoryShortfall {
    /// The bytes under the limit with the memory refused: what jinnxd counted, its estimate of
    /// what it does not count, and the memory refused. None where the device was lost instead.
    needed: Option<u64>,
    /// The limit in bytes.
    allowed: u64,
}

impl fmt::Display for MappedMemoryShortfall {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Rounded apart, so that the need reads larger than the limit.
        let allowed = (self.allowed as f64 / GIB * 10.0).floor() / 10.0;
        f.write_str(
            "Not enough GPU memory: this game needs more memory than the GPU can use on this \
             system (",
        )?;
        if let Some(needed) = self.needed {
            let needed = (needed as f64 / GIB * 10.0).ceil() / 10.0;
            write!(f, "about {needed:.1} GiB needed, ")?;
        }
        write!(f, "{allowed:.1} GiB available).")
    }
}

impl std::error::Error for MappedMemoryShortfall {}

#[cfg(test)]
mod tests {
    use super::*;

    /// A failure names a shortfall only where the game needed the memory: a refusal it carries
    /// or a required growth refused, or a lost device close to the limit. An optional growth
    /// refused and an unrelated failure name none.
    #[test]
    fn failures_name_needed_refusals_and_device_loss_near_limit() {
        let limit = MappedMemoryLimit {
            total: 2048 * MIB,
            used_file: PathBuf::new(),
            counted: AtomicU64::new(0),
            last_grown: AtomicU64::new(0),
            refused: Mutex::new(None),
        };
        let unrelated = Error::Unsupported("unrelated");
        let lost = Error::Vulkan(ash::vk::Result::ERROR_DEVICE_LOST);
        limit.grow(1024 * MIB, Growth::Required).unwrap();
        assert!(limit.grow(1024 * MIB, Growth::Optional).is_err());
        assert_eq!(limit.take_shortfall(&unrelated), None);
        assert_eq!(limit.take_shortfall(&lost), None);

        limit.grow(512 * MIB, Growth::Required).unwrap();
        assert_eq!(limit.take_shortfall(&unrelated), None);
        assert!(limit.take_shortfall(&lost).is_some());

        let refused = limit.grow(1024 * MIB, Growth::Required).unwrap_err();
        assert!(limit.take_shortfall(&unrelated).is_some());
        assert_eq!(limit.take_shortfall(&unrelated), None);
        let Error::MappedMemoryShortfall(shortfall) = refused else {
            panic!("a refusal is a shortfall");
        };
        let carried = Error::Shared(std::sync::Arc::new(refused));
        assert_eq!(limit.take_shortfall(&carried), Some(shortfall));
    }
}
