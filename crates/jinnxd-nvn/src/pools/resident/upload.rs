//! Uploads of process memory into resident chunk buffers through staging.
use super::UPLOAD_SLICE_BYTES;
use jinnxd_gpu::HostDriverError;
use jinnxd_vulkan::driver::{DriverPoolBuffer, DriverRecorder, LoadOrder};
use std::ops::Range;

fn collect_resident_guest_runs(
    view: &jinnxd_kernel::DeviceMemoryView<'_>,
    guest_start: u64,
    chunk_size: u64,
) -> Result<Vec<Range<u64>>, jinnxd_memory::GuestMemoryError> {
    let mut runs: Vec<Range<u64>> = Vec::new();
    for (seg_guest, segment) in view.resolve_mapped(guest_start, chunk_size) {
        segment
            .backing()
            .resident_ranges(segment.offset(), segment.size(), |off, end| {
                let run_start = seg_guest + (off - segment.offset());
                let run_end = seg_guest + (end - segment.offset());
                if let Some(last) = runs.last_mut()
                    && last.end == run_start
                {
                    last.end = run_end;
                } else if run_start < run_end {
                    runs.push(run_start..run_end);
                }
            })?;
    }
    Ok(runs)
}

enum UploadError {
    Vulkan(jinnxd_vulkan::Error),
    Memory(jinnxd_memory::GuestMemoryError),
}

impl From<jinnxd_vulkan::Error> for UploadError {
    fn from(error: jinnxd_vulkan::Error) -> Self {
        Self::Vulkan(error)
    }
}

impl From<UploadError> for HostDriverError {
    fn from(error: UploadError) -> Self {
        match error {
            UploadError::Vulkan(error) => Box::new(error),
            UploadError::Memory(error) => Box::new(error),
        }
    }
}

/// Uploads the chunk's resident guest pages, zero-filling the chunk first when they do not cover
/// all of it. `buffer` is the chunk's new buffer, which no command and no other CPU access has
/// reached.
pub(super) fn upload_chunk(
    view: &jinnxd_kernel::DeviceMemoryView<'_>,
    buffer: &DriverPoolBuffer,
    guest_start: u64,
    chunk_size: u64,
    recorder: &mut DriverRecorder,
) -> Result<(), HostDriverError> {
    let mapped_runs = collect_resident_guest_runs(view, guest_start, chunk_size)?;
    let whole = guest_start..guest_start + chunk_size;
    if mapped_runs.len() == 1 && mapped_runs[0] == whole {
        if buffer.is_host_mapped() {
            // SAFETY: the caller's buffer is new, so no command or other CPU access reaches it,
            // and nothing is recorded against it here.
            return unsafe { write_mapped_run(view, buffer, guest_start, whole) };
        }
        return upload_recorded_run(view, buffer, guest_start, whole, recorder);
    }
    recorder.fill_buffer(&buffer.range(0, chunk_size), 0);
    for run in mapped_runs {
        upload_recorded_run(view, buffer, guest_start, run, recorder)?;
    }
    Ok(())
}

/// Maximum number of `vk::BufferCopy` regions packed into a single `vkCmdCopyBuffer` batch.
const MAX_BATCH_REGIONS: usize = 1024;

/// Bytes of a chunk an upload copies: `len` bytes at chunk offset `offset`, read from guest
/// memory, or from the sync's scratch at the given offset when the sync has read them already.
#[derive(Clone, Copy)]
pub(super) struct UploadRun {
    pub(super) offset: u64,
    pub(super) len: u64,
    pub(super) scratch: Option<usize>,
}

/// Uploads `runs` into the chunk's `buffer`, coalescing adjacent runs into single
/// `vk::BufferCopy` regions and batching them into one staging allocation and
/// `vkCmdCopyBuffer` per slice. A run read already copies from `scratch`, so guest memory is
/// never read twice for it.
pub(super) fn upload_runs(
    view: &jinnxd_kernel::DeviceMemoryView<'_>,
    buffer: &DriverPoolBuffer,
    guest_start: u64,
    runs: &[UploadRun],
    scratch: &[u8],
    order: LoadOrder,
    recorder: &mut DriverRecorder,
) -> Result<(), HostDriverError> {
    let mut regions = smallvec::SmallVec::<[ash::vk::BufferCopy; 16]>::new();
    let mut idx = 0usize;
    while idx < runs.len() {
        let batch_start = idx;
        let mut batch_bytes = 0u64;
        let mut region_count = 0usize;
        while idx < runs.len() {
            let run = runs[idx];
            let new_region =
                idx == batch_start || runs[idx - 1].offset + runs[idx - 1].len != run.offset;
            if idx > batch_start
                && (batch_bytes + run.len > UPLOAD_SLICE_BYTES
                    || (new_region && region_count >= MAX_BATCH_REGIONS))
            {
                break;
            }
            if new_region {
                region_count += 1;
            }
            batch_bytes += run.len;
            idx += 1;
        }
        let batch = &runs[batch_start..idx];
        let staged = recorder.stage_with(batch_bytes as usize, |dst| {
            let mut cursor = 0usize;
            for run in batch {
                let len = run.len as usize;
                let dst_slice = &mut dst[cursor..cursor + len];
                match run.scratch {
                    Some(at) => dst_slice.copy_from_slice(&scratch[at..at + len]),
                    None => view
                        .read_untracked(guest_start + run.offset, dst_slice)
                        .map_err(UploadError::Memory)?,
                }
                cursor += len;
            }
            Ok::<(), UploadError>(())
        })?;
        regions.clear();
        let mut src_cursor = staged.offset();
        let mut dst_buffer = None;
        let mut run_idx = 0usize;
        while run_idx < batch.len() {
            let start = batch[run_idx].offset;
            let mut end = start + batch[run_idx].len;
            run_idx += 1;
            while run_idx < batch.len() && batch[run_idx].offset == end {
                end += batch[run_idx].len;
                run_idx += 1;
            }
            let target = buffer.range(start, end - start);
            dst_buffer = Some(target.buffer);
            regions.push(ash::vk::BufferCopy {
                src_offset: src_cursor,
                dst_offset: target.offset,
                size: end - start,
            });
            src_cursor += end - start;
        }
        if let Some(dst_buffer) = dst_buffer {
            recorder.copy_staged_regions(staged, dst_buffer, &regions, order);
        }
    }
    Ok(())
}

fn upload_guest_slice(
    view: &jinnxd_kernel::DeviceMemoryView<'_>,
    buffer: &DriverPoolBuffer,
    guest_addr: u64,
    offset: u64,
    len: u64,
    recorder: &mut DriverRecorder,
) -> Result<(), HostDriverError> {
    let staged = recorder.stage_with(len as usize, |dst| {
        view.read_untracked(guest_addr, dst)
            .map_err(UploadError::Memory)
    })?;
    recorder.copy_buffer(staged, &buffer.range(offset, len));
    Ok(())
}

/// Writes the guest bytes of `run` into host-mapped `buffer` on the CPU.
///
/// # Safety
/// No GPU access to `buffer` may be pending or recorded, and no other CPU access may reach it.
#[inline(never)]
unsafe fn write_mapped_run(
    view: &jinnxd_kernel::DeviceMemoryView<'_>,
    buffer: &DriverPoolBuffer,
    guest_start: u64,
    run: Range<u64>,
) -> Result<(), HostDriverError> {
    let total = (run.end - run.start) as usize;
    let bytes = view.untracked_bytes(run.start, total)?;
    let base_offset = run.start - guest_start;
    // SAFETY: the caller guarantees that nothing else accesses `buffer`.
    unsafe {
        buffer.write_mapped_with(base_offset, total as u64, |dst| {
            bytes.read_into(dst);
        })?;
    }
    Ok(())
}

/// Records uploads of the guest bytes of `run` into `buffer`, in command order.
fn upload_recorded_run(
    view: &jinnxd_kernel::DeviceMemoryView<'_>,
    buffer: &DriverPoolBuffer,
    guest_start: u64,
    run: Range<u64>,
    recorder: &mut DriverRecorder,
) -> Result<(), HostDriverError> {
    let mut at = run.start;
    while at < run.end {
        let len = (run.end - at).min(UPLOAD_SLICE_BYTES);
        let offset = at - guest_start;
        upload_guest_slice(view, buffer, at, offset, len, recorder)?;
        at += len;
    }
    Ok(())
}
