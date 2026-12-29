//! Capability, layout and permission decoding compared with observations recorded
//! from a reference implementation; these are not hardware tests.
use crate::{AddressSpaceMode, KernelError, PageState, capabilities, layout};

fn hex(value: &str) -> Vec<u8> {
    if value == "-" {
        return Vec::new();
    }
    value
        .as_bytes()
        .chunks_exact(2)
        .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap())
        .collect()
}
#[test]
fn capability_and_layout_match_recording() {
    let mut counts = [0; 2];
    for line in include_str!("../tests/fixtures/kernel.tsv").lines() {
        let fields: Vec<_> = line.split('\t').collect();
        let number = |index: usize| fields[index].parse::<u64>().unwrap();
        match fields[0] {
            "caps" => {
                counts[0] += 1;
                let actual = capabilities::decode(
                    &hex(fields[2]),
                    crate::GuestPlatform::for_target(jinnxd_content::GuestTarget::Nx1),
                );
                let code = actual.as_ref().err().map_or(0, |error| error.result_code());
                assert_eq!(u64::from(code), number(3), "{}", fields[1]);
                if let Ok(caps) = actual {
                    assert_eq!(
                        [
                            caps.allowed_cpu_cores,
                            caps.allowed_priorities,
                            u64::from(caps.debugging_flags),
                            u64::from(caps.handle_table_size),
                            u64::from(caps.kernel_release_version),
                            u64::from(caps.application_type)
                        ],
                        [
                            number(4),
                            number(5),
                            number(6),
                            number(7),
                            number(8),
                            number(9)
                        ],
                        "{}",
                        fields[1]
                    );
                    assert_eq!(caps.svc_mask.as_slice(), hex(fields[10]), "{}", fields[1]);
                    assert_eq!(caps.irq_mask.as_slice(), hex(fields[11]), "{}", fields[1]);
                    // Region mapping is not implemented and makes no mapping call.
                    assert_eq!(
                        caps.mapping_required,
                        number(12) != 0 || fields[1] == "map-region-todo",
                        "{}",
                        fields[1]
                    );
                }
            }
            "layout" => {
                counts[1] += 1;
                let mode = AddressSpaceMode::from_flags(number(2) as u8).unwrap();
                let actual = layout::layout(mode, number(3)..number(3) + number(4)).unwrap();
                assert_eq!(number(5), 0);
                assert_eq!(
                    actual.can_contain(number(3)..number(3) + number(4), PageState::ModCodeStatic),
                    match fields[17] {
                        "True" => true,
                        "False" => false,
                        other => panic!("unknown reference boolean {other}"),
                    },
                    "{}",
                    fields[1]
                );
                // The application guard returns a literal kernel result and calls
                // cleanup once on rejection, unlike KIP initialization.
                let (expected_result, expected_cleanups) = match number(2) {
                    2 | 6 => (0xdc01, 1),
                    0 | 1 | 3 | 4 | 5 | 7 => (0, 0),
                    flags => panic!("unknown layout flags {flags}"),
                };
                assert_eq!(
                    number(18),
                    expected_result,
                    "{} application guard result",
                    fields[1]
                );
                assert_eq!(
                    number(19),
                    expected_cleanups,
                    "{} application guard cleanup",
                    fields[1]
                );
                let caller_result = if actual
                    .can_contain(number(3)..number(3) + number(4), PageState::ModCodeStatic)
                {
                    0
                } else {
                    KernelError::InvalidMemoryRange.result_code()
                };
                assert_eq!(
                    u64::from(caller_result),
                    number(18),
                    "{} caller guard",
                    fields[1]
                );
                assert_eq!(
                    [
                        actual.code.start,
                        actual.code.end,
                        actual.alias.start,
                        actual.alias.end,
                        actual.heap.start,
                        actual.heap.end,
                        actual.stack.start,
                        actual.stack.end,
                        actual.tls_io.start,
                        actual.tls_io.end,
                        actual.address_space.end
                    ],
                    std::array::from_fn::<_, 11, _>(|index| number(6 + index)),
                    "{}",
                    fields[1]
                );
            }
            other => panic!("unknown observation {other}"),
        }
    }
    assert_eq!(counts, [27, 8]);
}

pub(crate) fn fixture_wake() -> crate::SchedulerWake {
    static KERNEL: std::sync::OnceLock<std::sync::Arc<crate::SchedulerLock>> =
        std::sync::OnceLock::new();
    KERNEL
        .get_or_init(|| {
            crate::SchedulerLock::new(crate::Scheduler::new(crate::GuestPlatform::for_target(
                jinnxd_content::GuestTarget::Nx1,
            )))
        })
        .wake_handle()
}
