//! Native event-boundary regression driver; not part of the shipped CLI.
use jinnxd_host::{
    Options,
    input::{Input, Recipient, Scancode},
    run_with_input,
};
use jinnxd_vulkan::fault::{FaultPoint, fail_times, remaining};
use std::{
    io::Write,
    sync::{Arc, Mutex, mpsc},
};
fn main() {
    let args: Vec<_> = std::env::args().collect();
    let log = &args[1];
    let fault = if args.get(2).is_some_and(|v| v == "fence") {
        FaultPoint::RenderNotReady
    } else {
        FaultPoint::AcquireTimeout
    };
    let (release, pending) = mpsc::channel();
    let producer = std::thread::spawn(move || {
        pending.recv().unwrap();
        vec![128u8; 16 * 9 * 4]
    });
    let events = Arc::new(Mutex::new(vec![]));
    let observed = events.clone();
    run_with_input(
        Options {
            width: 320,
            height: 240,
            validation: true,
            frames: None,
            ..Options::default()
        },
        move |recipient, event| {
            if recipient == Recipient::Guest && event == Input::Key(Scancode::R, true) {
                fail_times(fault, 1000);
            }
            observed.lock().unwrap().push((recipient, event));
        },
    )
    .unwrap();
    assert!(
        !producer.is_finished(),
        "the producer remains pending through window close"
    );
    release.send(()).unwrap();
    assert_eq!(producer.join().unwrap().len(), 16 * 9 * 4);
    let mut output = std::fs::File::create(log).unwrap();
    for (recipient, event) in events.lock().unwrap().iter() {
        writeln!(output, "{recipient:?} {event:?}").unwrap();
    }
    let left = remaining(fault);
    assert!(
        (950..1000).contains(&left),
        "retry attempts were not paced: {}",
        1000 - left
    );
    writeln!(output, "retry attempts: {}", 1000 - left).unwrap();
}
