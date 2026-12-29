//! Division of a large copy among threads. A copy of many MiB into new
//! memory is bound by the page faults of its destination, and they divide
//! among threads.
//!
//! The figures below are medians of a transfer into memory no load has
//! touched, on a CPU with 8 cores and 16 threads under other load. One
//! thread takes about 0.6 ms per MiB.
use std::sync::{Mutex, Once};

/// Bytes from which a copy divides. Eight threads take 8 MiB in 1.0 ms
/// against 4.7 ms on one, and 2 MiB in 0.4 ms against 1.0 ms. With sixteen
/// spinning processes keeping every CPU busy, the eight take 8 MiB in 5 ms
/// against 15 ms, but 2 MiB in 2.7 ms against 1.8 ms: below 8 MiB starting
/// the threads can cost more than it saves, and one thread needs under 5 ms.
pub const DIVIDE_BYTES: usize = 8 << 20;
/// Bytes of one piece of a divided copy.
pub const PIECE_BYTES: usize = 512 << 10;
/// Threads that copy beside the calling thread. Eight threads take 128 MiB
/// in 16 ms where four take 23 ms and one 80 ms; sixteen gain nothing more.
const HELPERS: usize = 7;

/// Runs `copy` on every piece of `pieces`, on the calling thread and on
/// [`HELPERS`] threads started for the call, and returns the first error;
/// no piece starts after one. The threads are the copy's own: a shared pool
/// would make the calling thread, which shows no frame meanwhile, wait for
/// whatever else the pool runs. The pieces sit behind a lock that a thread
/// holds only to take its next piece.
///
/// A helper the host does not start leaves its pieces to the threads that
/// run, so the copy completes; the failure, which means the process is out
/// of threads or memory, is logged the first time.
pub fn divide<T: Send, E: Send>(
    pieces: impl Iterator<Item = T> + Send,
    copy: impl Fn(T) -> Result<(), E> + Sync,
) -> Result<(), E> {
    let state = Mutex::new((pieces, Ok(())));
    let take = || {
        let mut state = state.lock().unwrap();
        state.1.is_ok().then(|| state.0.next()).flatten()
    };
    let work = || {
        while let Some(piece) = take() {
            if let Err(error) = copy(piece) {
                let mut state = state.lock().unwrap();
                if state.1.is_ok() {
                    state.1 = Err(error);
                }
            }
        }
    };
    std::thread::scope(|scope| {
        for _ in 0..HELPERS {
            let helper = std::thread::Builder::new().name("Texture.Copy".into());
            if let Err(error) = helper.spawn_scoped(scope, work) {
                static REPORTED: Once = Once::new();
                REPORTED.call_once(|| {
                    log::warn!(
                        target: "Gpu",
                        "A thread for a texture copy did not start ({error}); the copy runs on fewer threads"
                    );
                });
                break;
            }
        }
        work();
    });
    state.into_inner().unwrap().1
}

/// Runs `copy` on the pieces of `host`, whole rows of `row` bytes, with the
/// index of each piece's first row; a copy of [`DIVIDE_BYTES`] or more
/// divides among threads.
pub(crate) fn for_each_piece(host: &mut [u8], row: usize, copy: impl Fn(usize, &mut [u8]) + Sync) {
    let rows = (PIECE_BYTES / row).max(1);
    let divided = host.len() >= DIVIDE_BYTES;
    let pieces = host.chunks_mut(row * rows).enumerate();
    if !divided {
        pieces.for_each(|(index, piece)| copy(index * rows, piece));
        return;
    }
    let Ok(()) = divide(pieces, |(index, piece)| {
        copy(index * rows, piece);
        Ok::<(), std::convert::Infallible>(())
    });
}
