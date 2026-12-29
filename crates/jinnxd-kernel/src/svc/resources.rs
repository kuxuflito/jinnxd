use super::SvcReply;
use crate::{
    KernelError,
    handles::HandleTable,
    resources::{Resource, ResourceLimit},
};
use std::sync::Arc;

pub(super) enum ResourceValue {
    Limit,
    Current,
    Peak,
}

pub(super) fn get(
    handles: &HandleTable,
    handle: i32,
    resource: u8,
    field: ResourceValue,
) -> Result<SvcReply, KernelError> {
    let resource = Resource::try_from(u32::from(resource))?;
    let limit = handles
        .get_typed::<ResourceLimit>(handle as u32)
        .ok_or(KernelError::InvalidHandle)?;
    let values = limit.values(resource);
    let value = match field {
        ResourceValue::Limit => values.limit,
        ResourceValue::Current => values.current,
        ResourceValue::Peak => values.peak,
    };
    Ok(SvcReply::success(&[value as u64]))
}

pub(super) fn create(
    handles: &mut HandleTable,
    wake: &crate::SchedulerWake,
) -> Result<SvcReply, KernelError> {
    let handle = handles.insert(Arc::new(ResourceLimit::new(wake)))?;
    Ok(SvcReply::success(&[u64::from(handle)]))
}

pub(super) fn set(
    handles: &HandleTable,
    handle: i32,
    resource: u8,
    value: i64,
) -> Result<SvcReply, KernelError> {
    let resource = Resource::try_from(u32::from(resource))?;
    let limit = handles
        .get_typed::<ResourceLimit>(handle as u32)
        .ok_or(KernelError::InvalidHandle)?;
    limit.set_limit(resource, value)?;
    Ok(SvcReply::default())
}
