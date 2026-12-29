#![cfg(target_arch = "x86_64")]

use jinnxd_memory::{Access, HostMemoryLayout, SharedMemory, SparseMemoryBlock};
use std::sync::{
    Arc, Barrier, Mutex,
    atomic::{AtomicUsize, Ordering},
};

#[test]
fn shared_fill_reads_and_private_cells_keep_one_stable_address() {
    let page = HostMemoryLayout::query().page_size;
    let fill = SharedMemory::new(page * 2).unwrap();
    let view = fill.map(0, page * 2, Access::ReadWrite).unwrap();
    // SAFETY: the retained writable view covers this entire fill and has no concurrent accessor.
    unsafe { view.write(0, &vec![17; page * 2]).unwrap() };
    let initialized = Arc::new(AtomicUsize::new(0));
    let count = initialized.clone();
    let block = SparseMemoryBlock::new(
        page * 5,
        Some(fill),
        Arc::new(move |bytes| {
            count.fetch_add(1, Ordering::Relaxed);
            bytes.fill(29);
        }),
    )
    .unwrap();
    let base = block.as_ptr();
    // SAFETY: the retained shared-fill reservation maps this byte inside its five-page range.
    assert_eq!(unsafe { base.add(page * 4).read_volatile() }, 17);
    assert_eq!(initialized.load(Ordering::Relaxed), 0);
    block.ensure_mapped(page + 8).unwrap();
    block.ensure_mapped(page + 9).unwrap();
    // SAFETY: the page is materialized and this thread exclusively accesses the selected byte.
    unsafe { base.add(page + 8).write_volatile(51) };
    assert_eq!(block.as_ptr(), base);
    assert_eq!(initialized.load(Ordering::Relaxed), 1);
    // SAFETY: the retained private page covers this byte and its write completed on this thread.
    assert_eq!(unsafe { base.add(page + 8).read_volatile() }, 51);
    // SAFETY: this adjacent byte is initialized in the same retained private page.
    assert_eq!(unsafe { base.add(page + 9).read_volatile() }, 29);
    // SAFETY: this retained byte remains on the shared-fill mapping, outside the private page.
    assert_eq!(unsafe { base.add(page * 3 + 8).read_volatile() }, 17);
    let mut original = [0];
    // SAFETY: the retained shared view covers this offset and its private alias does not modify it.
    unsafe { view.read(page + 8, &mut original).unwrap() };
    assert_eq!(original, [17]);
    assert!(block.ensure_mapped(page * 5).is_err());
}

#[test]
fn unmapped_read_materializes_and_retries_on_faulting_thread() {
    let page = HostMemoryLayout::query().page_size;
    let entered = Arc::new(Mutex::new(Vec::new()));
    let observation = entered.clone();
    let block = SparseMemoryBlock::new(
        page * 3,
        None,
        Arc::new(move |bytes| {
            observation
                .lock()
                .unwrap()
                .push(std::thread::current().id());
            bytes.fill(43);
        }),
    )
    .unwrap();
    // SAFETY: the retained reservation resolves this synchronous fault without a Rust byte borrow.
    let value = unsafe { block.as_ptr().add(page + 3).read_volatile() };
    assert_eq!(value, 43);
    assert_eq!(*entered.lock().unwrap(), [std::thread::current().id()]);
    // SAFETY: the synchronous initializer has published this retained page before the load.
    assert_eq!(unsafe { block.as_ptr().add(page + 4).read_volatile() }, 43);
    assert_eq!(entered.lock().unwrap().len(), 1);
}

#[test]
fn concurrent_materialization_publishes_one_initialized_page() {
    let page = HostMemoryLayout::query().page_size;
    let initialized = Arc::new(AtomicUsize::new(0));
    let count = initialized.clone();
    let block = SparseMemoryBlock::new(
        page * 2,
        None,
        Arc::new(move |bytes| {
            count.fetch_add(1, Ordering::Relaxed);
            bytes.fill(0);
        }),
    )
    .unwrap();
    let start = Arc::new(Barrier::new(2));
    let workers: Vec<_> = (0..2)
        .map(|index| {
            let block = block.clone();
            let start = start.clone();
            std::thread::spawn(move || {
                start.wait();
                block.ensure_mapped(index).unwrap();
                // SAFETY: materialization completed; each worker exclusively writes a distinct
                // byte.
                unsafe { block.as_ptr().add(index).write_volatile(index as u8 + 61) };
            })
        })
        .collect();
    for worker in workers {
        worker.join().unwrap();
    }
    assert_eq!(initialized.load(Ordering::Relaxed), 1);
    // SAFETY: all writers are joined and this byte remains in the retained initialized page.
    assert_eq!(unsafe { block.as_ptr().read_volatile() }, 61);
    // SAFETY: all writers are joined and this adjacent byte remains in the retained page.
    assert_eq!(unsafe { block.as_ptr().add(1).read_volatile() }, 62);
}
