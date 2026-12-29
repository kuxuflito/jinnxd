//! Native lifetime instrumentation, compiled only by the fault-injection feature.
use super::*;
use ash::vk::Handle;
use jinnxd_shader::spirv;
use jinnxd_shader::{BindingLimits, BindingPolicy};
use std::collections::HashSet;
#[derive(Default)]
struct Trace {
    live: HashSet<(usize, u64)>,
    created: [usize; 3],
    destroyed: [usize; 3],
    fail: Option<(usize, bool)>,
    duplicate_destroy: bool,
}
static TRACE: std::sync::Mutex<Option<Trace>> = std::sync::Mutex::new(None);
fn with_trace<R>(access: impl FnOnce(&mut Option<Trace>) -> R) -> R {
    access(&mut TRACE.lock().unwrap())
}
pub(super) fn created(kind: usize, handle: impl Handle) {
    with_trace(|trace| {
        if let Some(t) = trace {
            assert!(t.live.insert((kind, handle.as_raw())));
            t.created[kind] += 1;
        }
    });
}
pub(super) fn destroyed(kind: usize, handle: impl Handle) {
    with_trace(|trace| {
        if let Some(t) = trace {
            t.duplicate_destroy |= !t.live.remove(&(kind, handle.as_raw()));
            t.destroyed[kind] += 1;
        }
    });
}
pub(super) fn stage(kind: usize, handle: impl Handle) -> Result<()> {
    created(kind, handle);
    inject(kind)
}
pub(super) fn after_shaders() -> Result<()> {
    inject(2)
}
fn inject(kind: usize) -> Result<()> {
    let failure = with_trace(|trace| trace.as_ref().and_then(|t| t.fail));
    if let Some((point, panic)) = failure
        && point == kind
    {
        if panic {
            panic!("injected native compute construction panic");
        }
        return Err(Error::Vulkan(vk::Result::ERROR_OUT_OF_HOST_MEMORY));
    }
    Ok(())
}
#[derive(Debug)]
pub struct ComputeCleanupReport {
    pub created: [usize; 3],
    pub destroyed: [usize; 3],
    pub live: usize,
    pub duplicate_destroy: bool,
    pub errors: usize,
    pub panics: usize,
    pub partial_batch_handles: usize,
    pub startup_threads_joined: usize,
}
/// Runs deliberate errors and unwinding with real objects on the supplied Device.
/// Object kinds are descriptor layout, pipeline layout and shader object.
pub fn compute_failure_cleanup(device: Arc<Device>) -> Result<ComputeCleanupReport> {
    with_trace(|t| {
        assert!(t.is_none());
        *t = Some(Trace::default());
    });
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            with_trace(|t| {
                t.take();
            });
        }
    }
    let _reset = Reset;
    let input = empty_compute_input(&device)?;
    let shader = jinnxd_shader::spirv::compile_compute(&input).map_err(Error::GuestShader)?;
    let layout = ComputeLayout::new(vec![super::super::BufferDeclaration {
        min_size: 1,
        set: 0,
        binding: 0,
        kind: super::super::BufferKind::Storage,
        access: super::super::BufferAccess::Read,
    }])?;
    let key = compute_layout_key(&compute_declaration(&layout));
    let mut errors = 0;
    let mut panics = 0;
    let partial_batch_handles;
    {
        for panic in [false, true] {
            for stage in 0..3 {
                with_trace(|t| t.as_mut().unwrap().fail = Some((stage, panic)));
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    build(
                        device.clone(),
                        shader.words(),
                        &layout,
                        &key,
                        &super::super::diagnostics::Trace::new(false),
                        None,
                    )
                }));
                match result {
                    Err(_) => panics += 1,
                    Ok(Err(Error::Vulkan(vk::Result::ERROR_OUT_OF_HOST_MEMORY))) => errors += 1,
                    _ => panic!("fault did not fire"),
                }
                with_trace(|t| t.as_mut().unwrap().fail = None);
                assert_eq!(
                    with_trace(|t| t.as_ref().unwrap().live.len()),
                    0,
                    "failed construction retains no objects"
                );
            }
        }
        let mut first = build(
            device.clone(),
            shader.words(),
            &layout,
            &key,
            &super::super::diagnostics::Trace::new(false),
            None,
        )?;
        let mut second = build(
            device.clone(),
            shader.words(),
            &layout,
            &key,
            &super::super::diagnostics::Trace::new(false),
            None,
        )?;
        let mut batch = ShaderOwner::new(device.clone());
        let mut handles = std::mem::take(&mut first.shaders);
        handles.push(vk::ShaderEXT::null());
        handles.append(&mut second.shaders);
        partial_batch_handles = handles
            .iter()
            .filter(|p| **p != vk::ShaderEXT::null())
            .count();
        assert!(matches!(
            adopt_shaders(
                &mut batch,
                Err((handles, vk::Result::ERROR_OUT_OF_DEVICE_MEMORY))
            ),
            Err(Error::Vulkan(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY))
        ));
        drop(batch);
        drop((first, second));
    }
    let exited = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    {
        let observed = exited.clone();
        let mut attempts = 0;
        let result = super::super::compiler::ComputeCompiler::start(
            CompileLimits {
                workers: 3,
                ..Default::default()
            },
            super::super::compiler::Backend::Native(device.clone()),
            move |builder, task| {
                attempts += 1;
                if attempts == 3 {
                    return Err(std::io::Error::other(
                        "injected native worker startup failure",
                    ));
                }
                let observed = observed.clone();
                builder.spawn(move || {
                    task();
                    observed.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                })
            },
        );
        assert!(matches!(result, Err(Error::Worker(_))));
    }
    let t = with_trace(|t| t.take().unwrap());
    Ok(ComputeCleanupReport {
        created: t.created,
        destroyed: t.destroyed,
        live: t.live.len(),
        duplicate_destroy: t.duplicate_destroy,
        errors,
        panics,
        partial_batch_handles,
        startup_threads_joined: exited.load(std::sync::atomic::Ordering::SeqCst),
    })
}

#[derive(Debug)]
pub struct ComputeDiagnosticReport {
    pub created: [usize; 3],
    pub destroyed: [usize; 3],
    pub live: usize,
    pub duplicate_destroy: bool,
    pub panic_failed: bool,
    pub write_ready: bool,
    pub retries_ready: usize,
}
/// Exercise post-return instrumentation through actual compiler workers and native shader owners.
pub fn compute_diagnostic_cleanup(device: Arc<Device>) -> Result<ComputeDiagnosticReport> {
    use crate::{
        compute::{ComputeCompiler, Priority, ShaderStatus},
        fault::{self, FaultPoint},
    };
    with_trace(|trace| {
        assert!(trace.is_none());
        *trace = Some(Trace::default());
    });
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            with_trace(|trace| {
                trace.take();
            });
        }
    }
    let _reset = Reset;
    let input = empty_compute_input(&device)?;
    let shader = jinnxd_shader::spirv::compile_compute(&input).map_err(Error::GuestShader)?;
    // SAFETY: the empty guest program emits no resource accesses and a unit local size.
    let source = unsafe {
        super::super::HostComputeSource::new(
            shader.words().into(),
            [1; 3],
            ComputeLayout::default(),
        )
    }?;
    let terminal = |ticket: &crate::compute::CompileTicket| {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
        loop {
            let status = ticket.poll();
            if !matches!(status, ShaderStatus::Pending) {
                break status;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "diagnostic compiler watchdog"
            );
            std::thread::yield_now();
        }
    };
    let mut panic_failed = false;
    let mut write_ready = false;
    let mut retries_ready = 0;
    for point in [
        FaultPoint::ComputeDiagnosticPanic,
        FaultPoint::ComputeDiagnosticWrite,
    ] {
        let mut compiler = ComputeCompiler::new(
            device.clone(),
            CompileLimits {
                workers: 1,
                max_pending_shaders: 1,
                ..Default::default()
            },
        )?;
        compiler.enable_diagnostics();
        fault::fail_once(point);
        let ticket = compiler
            .try_compile(source.clone(), Priority::Demand)
            .unwrap();
        let status = terminal(&ticket);
        match point {
            FaultPoint::ComputeDiagnosticPanic => {
                panic_failed = matches!(&status, ShaderStatus::Failed(error) if matches!(**error, Error::CompilePanicked))
            }
            FaultPoint::ComputeDiagnosticWrite => {
                write_ready = matches!(status, ShaderStatus::Ready(_))
            }
            _ => unreachable!(),
        }
        assert_eq!(
            fault::remaining(point),
            0,
            "post-return diagnostic fault was exercised"
        );
        drop(status);
        drop(ticket);
        // A single pending stage makes worker retirement observable through admission.
        let retry = compiler
            .try_compile(source.clone(), Priority::Demand)
            .unwrap();
        retries_ready += usize::from(matches!(terminal(&retry), ShaderStatus::Ready(_)));
        drop(retry);
        compiler.shutdown();
    }
    let trace = with_trace(|trace| trace.take().unwrap());
    Ok(ComputeDiagnosticReport {
        created: trace.created,
        destroyed: trace.destroyed,
        live: trace.live.len(),
        duplicate_destroy: trace.duplicate_destroy,
        panic_failed,
        write_ready,
        retries_ready,
    })
}

fn empty_compute_input(device: &Device) -> Result<jinnxd_shader::CompilationInput> {
    use jinnxd_shader::{
        CompilationInput, CompileOptions, ComputeState, ResourceCapture, StageCapture,
        TransformFeedback,
    };
    let capture_error = |error| Error::GuestShader(spirv::ShaderError::Capture(error));
    let resources = ResourceCapture::capture(
        0,
        false,
        &[None; 18],
        0,
        0,
        &[],
        TransformFeedback::Disabled,
    )
    .map_err(capture_error)?;
    let stage = StageCapture::compute(
        jinnxd_shader::ShaderIsa::Maxwell,
        &[0, 0xe300_0000_0007_000f],
        &[],
        ComputeState {
            local_size: [1; 3],
            local_memory_bytes: 0,
            shared_memory_bytes: 0,
        },
        resources,
    )
    .map_err(capture_error)?;
    let limits = BindingLimits {
        set: 0,
        per_stage: 0,
    };
    CompilationInput::compute(
        stage,
        device.capabilities().shader_host(),
        BindingPolicy {
            constant_buffers: limits,
            storage_buffers: limits,
            textures: limits,
            images: limits,
            extra_set_base: 0,
            extra_sets: 0,
        },
        CompileOptions {
            analyze_vertex_inputs: false,
            pool_handles: None,
            buffers: jinnxd_shader::blocks::BufferForm::Descriptors,
            address_translation: jinnxd_shader::AddressTranslation::Tables,
            task_stage: jinnxd_shader::TaskStage::Native,
        },
    )
    .map_err(capture_error)
}

fn build(
    device: Arc<Device>,
    words: &[u32],
    layout: &ComputeLayout,
    key: &DescriptorLayoutKey,
    trace: &super::super::diagnostics::Trace,
    cache: Option<&super::super::cache::ShaderDiskCache>,
) -> Result<ShaderOwner> {
    let owner = prepare_compute_layout(device, layout)?;
    compile_compute_owner(owner, words, layout, key, trace, cache)
}
