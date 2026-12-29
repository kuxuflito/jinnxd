//! Reusable synchronous requests for the render owner's shader-copy operation.
use super::{command::ColdCommand, renderer::NativeTextureIo, stream::Shared};
use crate::{Error, Result, graphics::ShaderBlit};
use std::{
    cell::{RefCell, UnsafeCell},
    sync::{Arc, Condvar, Mutex, Weak},
};

struct Request {
    operation: UnsafeCell<Option<ShaderBlit>>,
    result: Mutex<Option<Result<()>>>,
    completed: Condvar,
}
// SAFETY: A request is checked out of its thread-local pool before its producer
// writes operation. Queue publication transfers exclusive payload access to one
// Pending command. That command takes the operation before publishing a terminal
// result under the mutex. Only after consuming that result may the producer
// return the request to its pool. Pending disarms before publishing completion;
// any remaining Arc release cannot touch operation or result. Abandoned producer
// requests never return to the pool. Request fields are private to this module.
unsafe impl Sync for Request {}

struct Pool {
    renderer: Weak<Shared>,
    idle: Vec<Arc<Request>>,
}
thread_local! {
    static POOLS: RefCell<Vec<Pool>> = const { RefCell::new(Vec::new()) };
}

fn checkout(renderer: &Arc<Shared>) -> Arc<Request> {
    POOLS.with_borrow_mut(|pools| {
        if let Some(pool) = pools
            .iter_mut()
            .find(|pool| pool.renderer.as_ptr() == Arc::as_ptr(renderer))
        {
            if let Some(request) = pool.idle.pop() {
                return request;
            }
        } else {
            pools.retain(|pool| pool.renderer.strong_count() != 0);
            pools.push(Pool {
                renderer: Arc::downgrade(renderer),
                idle: Vec::new(),
            });
        }
        Arc::new(Request {
            operation: UnsafeCell::new(None),
            result: Mutex::new(None),
            completed: Condvar::new(),
        })
    })
}

/// Owns the queue's sole access to a checked-out request's operation.
pub(super) struct Pending(Option<Arc<Request>>);
impl Pending {
    pub(super) fn record(mut self, io: &mut NativeTextureIo<'_>) {
        let request = self.0.as_ref().unwrap();
        // SAFETY: Pending owns the published operation until terminal completion;
        // the producer only waits on result. See Request's Sync invariant.
        let operation = unsafe { (*request.operation.get()).take().unwrap() };
        let result = io.shader_blit(operation);
        self.complete(result);
    }

    fn complete(&mut self, result: Result<()>) {
        let request = self.0.take().unwrap();
        *request.result.lock().unwrap() = Some(result);
        request.completed.notify_one();
    }
}
impl Drop for Pending {
    fn drop(&mut self) {
        if let Some(request) = self.0.as_ref() {
            // SAFETY: This armed command is the sole payload owner, including
            // failed publication and unwind after taking the operation.
            drop(unsafe { (*request.operation.get()).take() });
            self.complete(Err(Error::Unsupported("GAL shader command discarded")));
        }
    }
}

pub(super) fn execute(renderer: &Arc<Shared>, operation: ShaderBlit) -> Result<()> {
    let request = checkout(renderer);
    // SAFETY: Checkout removes this request from the producer's pool. Its prior
    // command has published terminal completion and can no longer touch payload.
    unsafe { *request.operation.get() = Some(operation) };
    renderer.send_cold(ColdCommand::ShaderBlit(Pending(Some(request.clone()))))?;
    let result = {
        let mut result = request.result.lock().unwrap();
        loop {
            if let Some(result) = result.take() {
                break result;
            }
            result = request.completed.wait(result).unwrap();
        }
    };
    POOLS.with_borrow_mut(|pools| {
        // The Weak pins the renderer allocation, so its address cannot be reused
        // while this pool entry exists. The caller retains the live renderer.
        pools
            .iter_mut()
            .find(|pool| pool.renderer.as_ptr() == Arc::as_ptr(renderer))
            .unwrap()
            .idle
            .push(request);
    });
    result
}
