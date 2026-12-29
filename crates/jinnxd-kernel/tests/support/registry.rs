use jinnxd_kernel::{ProcessError, ProcessRegistry, Resource};

pub fn create(memory_limit: u64) -> Result<ProcessRegistry, ProcessError> {
    let registry = ProcessRegistry::configured(
        Default::default(),
        jinnxd_kernel::GuestPlatform::for_target(jinnxd_content::GuestTarget::Nx1),
    )?;
    registry.kernel.resource_limit.set_limit(
        Resource::Memory,
        i64::try_from(memory_limit).map_err(|_| ProcessError::InvalidConfig)?,
    )?;
    Ok(registry)
}
