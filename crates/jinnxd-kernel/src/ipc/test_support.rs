use super::{ClientSession, CommandBuffer, IpcThreadContext, RequestTicket};

pub(crate) fn submit_sync(
    scheduler: &mut crate::Scheduler,
    client: &ClientSession,
    context: &IpcThreadContext,
    buffer: CommandBuffer,
    now: impl FnOnce(&crate::Scheduler) -> u64,
) -> RequestTicket {
    scheduler
        .take_completion(crate::ThreadId(context.thread_id))
        .unwrap();
    let admission = client.begin_sync(context, buffer, false).unwrap();
    let now = now(scheduler);
    scheduler
        .wait_external(crate::ThreadId(context.thread_id), -1, &|| now)
        .unwrap();
    admission.publish(scheduler)
}
