//! Test-only tracing of command buffer calls; every observed call still
//! reaches Vulkan. A trace belongs to the thread that installs it and sees
//! the calls that thread makes.
use ash::vk;
use std::{cell::RefCell, ffi::CStr, sync::Arc};

/// The calls a trace records.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Calls {
    /// Transform feedback buffer binds, begins and ends.
    TransformFeedback,
    /// Direct compute dispatches and the memory barriers around them.
    DispatchOrder,
}
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Event {
    Bind(u32, u32),
    Begin(u32),
    End(u32),
    /// `vkCmdDispatch` on a command buffer.
    Dispatch(vk::CommandBuffer),
    /// `vkCmdPipelineBarrier` with memory barriers: the command buffer and
    /// the source accesses of those barriers together.
    MemoryBarrier(vk::CommandBuffer, vk::AccessFlags),
}
struct Trace {
    calls: Calls,
    get: vk::PFN_vkGetDeviceProcAddr,
    api: Option<ash::ext::transform_feedback::DeviceFn>,
    dispatch: Option<vk::PFN_vkCmdDispatch>,
    barrier: Option<vk::PFN_vkCmdPipelineBarrier>,
    events: Vec<Event>,
}
thread_local! {
    static TRACE: RefCell<Option<Trace>> = const { RefCell::new(None) };
}
/// Makes the devices created from `instance` record `calls` made on this
/// thread until [`take`].
pub(crate) fn install(instance: &mut Arc<crate::Instance>, calls: Calls) {
    let instance = Arc::get_mut(instance).unwrap();
    let mut functions = instance.raw.fp_v1_0().clone();
    TRACE.with_borrow_mut(|trace| {
        *trace = Some(Trace {
            calls,
            get: functions.get_device_proc_addr,
            api: None,
            dispatch: None,
            barrier: None,
            events: Vec::new(),
        });
    });
    functions.get_device_proc_addr = get_device_proc_addr;
    instance.raw = ash::Instance::from_parts_1_3(
        instance.raw.handle(),
        functions,
        instance.raw.fp_v1_1().clone(),
        instance.raw.fp_v1_3().clone(),
    );
}
pub(crate) fn take() -> Vec<Event> {
    TRACE.with_borrow_mut(|trace| trace.take().unwrap().events)
}
unsafe extern "system" fn get_device_proc_addr(
    device: vk::Device,
    name: *const std::ffi::c_char,
) -> vk::PFN_vkVoidFunction {
    let (get, calls) = TRACE.with_borrow(|trace| {
        let trace = trace.as_ref().unwrap();
        (trace.get, trace.calls)
    });
    if calls == Calls::TransformFeedback {
        let api = ash::ext::transform_feedback::DeviceFn::load(|name| unsafe {
            get(device, name.as_ptr()).map_or(std::ptr::null(), |f| f as *const _)
        });
        TRACE.with_borrow_mut(|trace| trace.as_mut().unwrap().api = Some(api));
    }
    unsafe {
        match (calls, CStr::from_ptr(name).to_bytes()) {
            (Calls::TransformFeedback, b"vkCmdBindTransformFeedbackBuffersEXT") => {
                Some(std::mem::transmute::<
                    vk::PFN_vkCmdBindTransformFeedbackBuffersEXT,
                    unsafe extern "system" fn(),
                >(bind))
            }
            (Calls::TransformFeedback, b"vkCmdBeginTransformFeedbackEXT") => {
                Some(std::mem::transmute::<
                    vk::PFN_vkCmdBeginTransformFeedbackEXT,
                    unsafe extern "system" fn(),
                >(begin))
            }
            (Calls::TransformFeedback, b"vkCmdEndTransformFeedbackEXT") => {
                Some(std::mem::transmute::<
                    vk::PFN_vkCmdEndTransformFeedbackEXT,
                    unsafe extern "system" fn(),
                >(end))
            }
            (Calls::DispatchOrder, b"vkCmdDispatch") => {
                // SAFETY: the driver's entry for this name has the signature
                // of `vkCmdDispatch`, and so does the hook returned for it.
                let real = get(device, name).map(|entry| {
                    std::mem::transmute::<unsafe extern "system" fn(), vk::PFN_vkCmdDispatch>(entry)
                });
                TRACE.with_borrow_mut(|trace| trace.as_mut().unwrap().dispatch = real);
                real.map(|_| {
                    std::mem::transmute::<vk::PFN_vkCmdDispatch, unsafe extern "system" fn()>(
                        dispatch,
                    )
                })
            }
            (Calls::DispatchOrder, b"vkCmdPipelineBarrier") => {
                // SAFETY: as for `vkCmdDispatch`, with the signature of
                // `vkCmdPipelineBarrier`.
                let real =
                    get(device, name).map(|entry| {
                        std::mem::transmute::<
                            unsafe extern "system" fn(),
                            vk::PFN_vkCmdPipelineBarrier,
                        >(entry)
                    });
                TRACE.with_borrow_mut(|trace| trace.as_mut().unwrap().barrier = real);
                real.map(|_| {
                    std::mem::transmute::<
                        vk::PFN_vkCmdPipelineBarrier,
                        unsafe extern "system" fn(),
                    >(pipeline_barrier)
                })
            }
            _ => get(device, name),
        }
    }
}
unsafe extern "system" fn dispatch(command: vk::CommandBuffer, x: u32, y: u32, z: u32) {
    let call = TRACE.with_borrow_mut(|trace| {
        let trace = trace.as_mut().unwrap();
        trace.events.push(Event::Dispatch(command));
        trace.dispatch.unwrap()
    });
    // SAFETY: the caller's arguments go unchanged to the driver's entry.
    unsafe { call(command, x, y, z) };
}
unsafe extern "system" fn pipeline_barrier(
    command: vk::CommandBuffer,
    source_stages: vk::PipelineStageFlags,
    dest_stages: vk::PipelineStageFlags,
    flags: vk::DependencyFlags,
    memory_count: u32,
    memory: *const vk::MemoryBarrier<'_>,
    buffer_count: u32,
    buffers: *const vk::BufferMemoryBarrier<'_>,
    image_count: u32,
    images: *const vk::ImageMemoryBarrier<'_>,
) {
    let call = TRACE.with_borrow_mut(|trace| {
        let trace = trace.as_mut().unwrap();
        if memory_count != 0 {
            // SAFETY: the caller passes `memory_count` barriers at `memory`.
            let barriers = unsafe { std::slice::from_raw_parts(memory, memory_count as usize) };
            let source = barriers
                .iter()
                .fold(vk::AccessFlags::empty(), |all, barrier| {
                    all | barrier.src_access_mask
                });
            trace.events.push(Event::MemoryBarrier(command, source));
        }
        trace.barrier.unwrap()
    });
    // SAFETY: the caller's arguments go unchanged to the driver's entry.
    unsafe {
        call(
            command,
            source_stages,
            dest_stages,
            flags,
            memory_count,
            memory,
            buffer_count,
            buffers,
            image_count,
            images,
        );
    }
}
unsafe extern "system" fn bind(
    command: vk::CommandBuffer,
    first: u32,
    count: u32,
    buffers: *const vk::Buffer,
    offsets: *const u64,
    sizes: *const u64,
) {
    let call = TRACE.with_borrow_mut(|trace| {
        let trace = trace.as_mut().unwrap();
        trace.events.push(Event::Bind(first, count));
        trace
            .api
            .as_ref()
            .unwrap()
            .cmd_bind_transform_feedback_buffers_ext
    });
    unsafe { call(command, first, count, buffers, offsets, sizes) };
}
unsafe extern "system" fn begin(
    command: vk::CommandBuffer,
    first: u32,
    count: u32,
    buffers: *const vk::Buffer,
    offsets: *const u64,
) {
    let call = TRACE.with_borrow_mut(|trace| {
        let trace = trace.as_mut().unwrap();
        trace.events.push(Event::Begin(count));
        trace.api.as_ref().unwrap().cmd_begin_transform_feedback_ext
    });
    unsafe { call(command, first, count, buffers, offsets) };
}
unsafe extern "system" fn end(
    command: vk::CommandBuffer,
    first: u32,
    count: u32,
    buffers: *const vk::Buffer,
    offsets: *const u64,
) {
    let call = TRACE.with_borrow_mut(|trace| {
        let trace = trace.as_mut().unwrap();
        trace.events.push(Event::End(count));
        trace.api.as_ref().unwrap().cmd_end_transform_feedback_ext
    });
    unsafe { call(command, first, count, buffers, offsets) };
}
