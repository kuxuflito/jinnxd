//! GPU timestamps of host-driver reports. Each report writes one query of a ring, and the
//! report pass converts the queries to the producer's ticks on the GPU (`super::report_pass`).
//!
//! The pass copies 32-bit results where they carry every distance from its anchor: when the
//! device's timestamps have at most 32 valid bits, or when the anchor follows calibrated
//! timestamps, a 32-bit result reaches [`NARROW_REACH`] and the device's copies wrap. The
//! specification lets a 32-bit result that overflows wrap or saturate, so setup copies its
//! calibration timestamp as one and compares.
use super::NativeBuffer;
use crate::{Device, Result};
use ash::vk;
use jinnxd_common::host_time::HostInstant;
use std::{
    sync::Arc,
    time::{Duration, Instant},
};

/// The reports in flight at most: recorded, and not yet through a report pass. The bound is
/// the reports one recording makes, about two thousand a frame, with room for several frames
/// of reports in one recording.
pub(super) const RING_SLOTS: u64 = 16384;
/// The slots one reset command makes writable again.
const SEGMENT_SLOTS: u64 = 256;
/// The query after the ring, written once at setup to calibrate the clock.
pub(super) const CALIBRATION_SLOT: u32 = RING_SLOTS as u32;
pub(super) const QUERY_COUNT: u32 = CALIBRATION_SLOT + 1;
const NANOSECONDS_PER_SECOND: u64 = 1_000_000_000;
/// How often calibrated timestamps correct the anchor for clock drift.
const CALIBRATION_INTERVAL: Duration = Duration::from_secs(1);
const CALIBRATION_SAMPLES: usize = 4;
/// Fractional bits of the anchor's ticks and of the scale.
pub(super) const FRACTION_BITS: u32 = 32;
/// The farthest a report's timestamp lies from its pass's anchor with calibrated timestamps.
/// The queue reaches a pass's reports after the pass is recorded, since both belong to the
/// part submitted after it, and the anchor is at most [`CALIBRATION_INTERVAL`] older than the
/// recording; a queue that takes this long to reach a recorded part is hung.
const NARROW_REACH: Duration = Duration::from_secs(16);
/// The distances a 32-bit result carries: half its range forward, as the pass reads the upper
/// half as timestamps before the anchor.
const NARROW_DISTANCES: u64 = 1 << 31;

/// The report timestamp pool of one producer, which every recording that writes it retains.
pub(crate) struct ReportTimestamps {
    device: Arc<Device>,
    /// None when the graphics queue has no timestamps: reports then carry the host time of
    /// their report pass.
    pool: Option<vk::QueryPool>,
    epoch: Instant,
    ticks_per_second: u64,
}

/// The line from GPU timestamps to the producer's ticks: a GPU timestamp and the producer's
/// ticks at it in 32.32 fixed point, and the ticks per GPU timestamp unit.
#[derive(Clone, Copy)]
pub(crate) struct Clock {
    pub(super) mask: u64,
    /// The width of the results the report pass copies.
    width: ResultWidth,
    pub(super) scale: u64,
    pub(super) anchor_gpu: u64,
    pub(super) anchor_ticks: u128,
    /// When calibrated timestamps correct the anchor next; none without them.
    next_calibration: Option<HostInstant>,
}

/// The width of a copied timestamp result.
#[derive(Clone, Copy)]
enum ResultWidth {
    Bits32,
    Bits64,
}
impl ResultWidth {
    /// The flags that copy results of this width.
    fn flags(self) -> vk::QueryResultFlags {
        match self {
            Self::Bits32 => vk::QueryResultFlags::empty(),
            Self::Bits64 => vk::QueryResultFlags::TYPE_64,
        }
    }
}
impl Clock {
    /// The mask of a timestamp's distance from the anchor: the valid bits a copied result
    /// holds.
    pub(super) fn distance_mask(&self) -> u64 {
        match self.width {
            ResultWidth::Bits32 => self.mask & u64::from(u32::MAX),
            ResultWidth::Bits64 => self.mask,
        }
    }
}

impl ReportTimestamps {
    pub(super) fn pool(&self) -> Option<vk::QueryPool> {
        self.pool
    }
    /// The producer's ticks at epoch time `time`, in 32.32 fixed point.
    fn fixed_ticks(&self, time: Duration) -> u128 {
        ((time.as_nanos() * u128::from(self.ticks_per_second)) << FRACTION_BITS)
            / u128::from(NANOSECONDS_PER_SECOND)
    }
    /// The clock for a report pass recorded now. Calibrated timestamps move the anchor once
    /// an interval has passed; without a timestamp pool the anchor is the current host time
    /// and the scale zero.
    pub(super) fn clock(&self, clock: &mut Clock) -> Result<Clock> {
        if self.pool.is_none() {
            return Ok(Clock {
                anchor_ticks: self.fixed_ticks(self.epoch.elapsed()),
                ..*clock
            });
        }
        if let Some(next) = clock.next_calibration
            && HostInstant::now() >= next
        {
            let (gpu, time) = calibrated_anchor(&self.device, self.epoch, clock.mask)?;
            clock.anchor_gpu = gpu;
            clock.anchor_ticks = self.fixed_ticks(time);
            clock.next_calibration = Some(HostInstant::now() + CALIBRATION_INTERVAL);
        }
        Ok(*clock)
    }
}
impl Drop for ReportTimestamps {
    fn drop(&mut self) {
        if let Some(pool) = self.pool {
            // SAFETY: The render thread and every recording that writes the pool have
            // released it.
            unsafe { self.device.raw.destroy_query_pool(pool, None) };
        }
    }
}

/// Samples the device clock between two epoch readings; the narrowest of several brackets
/// gives a GPU timestamp and the epoch time of the same instant.
fn calibrated_anchor(device: &Device, epoch: Instant, mask: u64) -> Result<(u64, Duration)> {
    let api = device
        .calibrated_timestamps
        .as_ref()
        .expect("calibrated timestamps enabled");
    let info = vk::CalibratedTimestampInfoKHR::default().time_domain(vk::TimeDomainKHR::DEVICE);
    let mut best = (u64::MAX, 0, Duration::ZERO);
    for _ in 0..CALIBRATION_SAMPLES {
        let before = epoch.elapsed();
        let mut gpu = 0;
        let mut deviation = 0;
        // SAFETY: The extension is enabled with the DEVICE domain, and the pointers address
        // live stack values for one timestamp.
        unsafe {
            (api.fp().get_calibrated_timestamps_ext)(
                device.raw.handle(),
                1,
                &info,
                &mut gpu,
                &mut deviation,
            )
            .result()?;
        }
        let span = epoch.elapsed() - before;
        let uncertainty = (span.as_nanos() as u64).saturating_add(deviation);
        if uncertainty < best.0 {
            best = (uncertainty, gpu & mask, before + span / 2);
        }
    }
    log::debug!(target: "Gpu", "GPU timestamp calibration uncertainty: {} ns", best.0);
    Ok((best.1, best.2))
}

/// A producer's report timestamps and their clock. With a pool for a graphics queue with
/// timestamps, `setup` records and waits for the submission that resets the pool, writes
/// [`CALIBRATION_SLOT`] and copies it as a 32-bit result into the host-visible buffer it is
/// given; without calibrated timestamps the epoch times around it anchor the clock.
pub(crate) fn report_timestamps(
    device: &Arc<Device>,
    epoch: Instant,
    ticks_per_second: u64,
    setup: impl FnOnce(vk::QueryPool, vk::Buffer) -> Result<()>,
) -> Result<(Arc<ReportTimestamps>, Clock)> {
    let bits = timestamp_bits(device);
    let pool = match bits {
        0 => None,
        _ => Some(create_pool(device)?),
    };
    let timestamps = Arc::new(ReportTimestamps {
        device: device.clone(),
        pool,
        epoch,
        ticks_per_second,
    });
    let period = f64::from(device.limits().timestamp_period);
    let mut clock = Clock {
        mask: u64::MAX >> (64 - bits.max(1)),
        width: ResultWidth::Bits64,
        scale: (period * ticks_per_second as f64 * 2f64.powi(FRACTION_BITS as i32)
            / NANOSECONDS_PER_SECOND as f64)
            .round() as u64,
        anchor_gpu: 0,
        anchor_ticks: 0,
        next_calibration: None,
    };
    let Some(pool) = pool else {
        log::warn!(target: "Gpu", "Graphics queue without timestamps: reports carry host time");
        clock.scale = 0;
        return Ok((timestamps, clock));
    };
    let narrow = NativeBuffer::allocate(
        device.clone(),
        NARROW_BYTES,
        super::BufferMemoryClass::HostMapped,
    )?;
    let start = epoch.elapsed();
    setup(pool, narrow.staging_buffer().handle)?;
    let bracket = start..epoch.elapsed();
    let mut calibration = [0u64];
    // SAFETY: The setup submission that wrote the slot has completed.
    unsafe {
        device.raw.get_query_pool_results(
            pool,
            CALIBRATION_SLOT,
            &mut calibration,
            vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
        )?;
    }
    let calibration = calibration[0];
    clock.width = result_width(device, bits, narrow_wraps(&narrow, calibration)?);
    let (gpu, time) = match &device.calibrated_timestamps {
        Some(_) => {
            clock.next_calibration = Some(HostInstant::now() + CALIBRATION_INTERVAL);
            calibrated_anchor(device, epoch, clock.mask)?
        }
        None => {
            let span = bracket.end - bracket.start;
            log::debug!(
                target: "Gpu",
                "GPU timestamp calibration uncertainty: {} ns",
                span.as_nanos() / 2
            );
            (calibration & clock.mask, bracket.start + span / 2)
        }
    };
    clock.anchor_gpu = gpu;
    clock.anchor_ticks = timestamps.fixed_ticks(time);
    Ok((timestamps, clock))
}

/// Bytes of the calibration timestamp's 32-bit copy.
const NARROW_BYTES: u64 = 4;

/// Whether the device's 32-bit copy of the calibration timestamp, in `narrow`, wraps: holds the
/// low bits of `calibration`, its 64-bit result, which overflows 32 bits. A timestamp that
/// does not overflow leaves the question open.
fn narrow_wraps(narrow: &NativeBuffer, calibration: u64) -> Result<bool> {
    let mut bytes = [0; NARROW_BYTES as usize];
    narrow.read_mapped(0, &mut bytes)?;
    Ok(calibration > u64::from(u32::MAX) && u32::from_le_bytes(bytes) == calibration as u32)
}

/// The width of the results the report pass copies, for timestamps with `bits` valid bits on
/// a device whose 32-bit copies of an overflowing timestamp wrap when `narrow_wraps` holds.
fn result_width(device: &Device, bits: u32, narrow_wraps: bool) -> ResultWidth {
    if bits <= 32 {
        return ResultWidth::Bits32;
    }
    let period = f64::from(device.limits().timestamp_period);
    let reach =
        Duration::from_secs_f64(NARROW_DISTANCES as f64 * period / NANOSECONDS_PER_SECOND as f64);
    if device.calibrated_timestamps.is_some() && reach >= NARROW_REACH && narrow_wraps {
        log::debug!(target: "Gpu", "Report passes copy 32-bit timestamps");
        ResultWidth::Bits32
    } else {
        ResultWidth::Bits64
    }
}

/// The graphics queue's valid timestamp bits; zero when it has no timestamps.
fn timestamp_bits(device: &Device) -> u32 {
    // SAFETY: The physical device belongs to this live instance.
    let families = unsafe {
        device
            .instance
            .raw
            .get_physical_device_queue_family_properties(device.physical)
    };
    families[device.family as usize].timestamp_valid_bits
}

/// A timestamp query pool with the ring and the calibration slot.
fn create_pool(device: &Device) -> Result<vk::QueryPool> {
    // SAFETY: The pool belongs to this live device; timestamp pools need no feature.
    // The setup recording resets every slot before any write.
    Ok(unsafe {
        device.raw.create_query_pool(
            &vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::TIMESTAMP)
                .query_count(QUERY_COUNT),
            None,
        )?
    })
}

mod ring;
pub(crate) use ring::{DriverTimestamps, ReportRecord};
