//! Runtime executable loading and process queries over the kernel's real owners.

mod pm;
mod ro;
use jinnxd_content::{ExecutableImage, GuestTarget};
use jinnxd_ipc::{
    CommandSpec, Protocol, RequestContext, Service, ServiceFault, ServiceObject, ServiceReply,
};
use jinnxd_kernel::KernelRegistry;
use std::sync::Arc;

/// The runtime mod owner patches the decoded image after authorization.
pub type NroPatches = Arc<dyn Fn(&mut ExecutableImage) -> Result<(), ServiceFault> + Send + Sync>;

pub const SERVICE_NAMES: &[&str] = &[
    "pm:info", "pm:dmnt", "pm:shell", "pm:bm", "ldr:dmnt", "ldr:pm", "ldr:shel", "ldr:ro", "ro:1",
];
pub struct ProcessServices {
    kernel: Arc<KernelRegistry>,
    patches: NroPatches,
    target: GuestTarget,
}
impl ProcessServices {
    /// `target` selects the NRR layout that the runtime loader reads.
    pub fn new(kernel: Arc<KernelRegistry>, target: GuestTarget) -> Self {
        Self {
            kernel,
            patches: Arc::new(|_| Ok(())),
            target,
        }
    }
    pub fn with_nro_patches(mut self, patches: NroPatches) -> Self {
        self.patches = patches;
        self
    }
    pub fn service(&self, name: &str) -> Option<ServiceObject> {
        Some(match name {
            "pm:info" => Arc::new(pm::ProcessManager::new(
                self.kernel.clone(),
                pm::Interface::Information,
            )),
            "pm:dmnt" => Arc::new(pm::ProcessManager::new(
                self.kernel.clone(),
                pm::Interface::DebugMonitor,
            )),
            "pm:shell" => Arc::new(pm::ProcessManager::new(
                self.kernel.clone(),
                pm::Interface::Shell,
            )),
            "ldr:ro" | "ro:1" => {
                Arc::new(ro::RuntimeLoader::new(self.patches.clone(), self.target))
            }
            "pm:bm" | "ldr:dmnt" | "ldr:pm" | "ldr:shel" => Arc::new(Empty),
            _ => return None,
        })
    }
}
struct Empty;
impl Service for Empty {
    fn command(&self, _: Protocol, _: u32) -> Option<CommandSpec> {
        None
    }
    fn dispatch(&self, _: &mut RequestContext<'_>) -> ServiceReply {
        unreachable!()
    }
}
fn native(message: &'static str) -> ServiceFault {
    ServiceFault::Native(Box::new(std::io::Error::new(
        std::io::ErrorKind::InvalidData,
        message,
    )))
}
fn u64_at(context: &RequestContext<'_>, offset: usize) -> Result<u64, ServiceFault> {
    let bytes = context
        .data
        .get(offset..offset + 8)
        .ok_or_else(|| native("truncated process service request"))?;
    Ok(u64::from_le_bytes(bytes.try_into().unwrap()))
}
fn finish(result: Result<ServiceReply, ServiceFault>) -> ServiceReply {
    result.unwrap_or_else(|fault| ServiceReply {
        fault: Some(fault),
        ..ServiceReply::default()
    })
}
