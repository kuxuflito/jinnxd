//! Linux topology from sysfs: the cache group is the highest-level cache a
//! CPU shares, the rank is the scheduler's declared `cpu_capacity` and the
//! preference is the core ranking of the frequency driver. The restriction is
//! the calling thread's affinity, which later threads inherit.

use super::Processor;
use std::fs;
use std::path::Path;

const CPU_ROOT: &str = "/sys/devices/system/cpu";

/// The online CPUs; none when any of them lacks a cache or capacity entry.
pub(super) fn processors() -> Option<Vec<Processor>> {
    let online = fs::read_to_string(Path::new(CPU_ROOT).join("online")).ok()?;
    cpu_list(&online)?.into_iter().map(processor).collect()
}

fn processor(number: u32) -> Option<Processor> {
    let cpu = Path::new(CPU_ROOT).join(format!("cpu{number}"));
    Some(Processor {
        id: number,
        number,
        cache: last_level_cache(&cpu)?,
        rank: read_number(&cpu.join("cpu_capacity"))?,
        core: lowest_sibling(&cpu).unwrap_or(number),
        preference: core_ranking(&cpu).unwrap_or(0),
    })
}

/// The lowest CPU of the CPU's physical core.
fn lowest_sibling(cpu: &Path) -> Option<u32> {
    let siblings = fs::read_to_string(cpu.join("topology/thread_siblings_list")).ok()?;
    cpu_list(&siblings)?.into_iter().min()
}

/// The ranking by which the scheduler prefers a core for a running thread: the
/// AMD driver's, else the performance the firmware declares, which the Intel
/// driver ranks cores by.
fn core_ranking(cpu: &Path) -> Option<u32> {
    read_number(&cpu.join("cpufreq/amd_pstate_prefcore_ranking"))
        .or_else(|| read_number(&cpu.join("acpi_cppc/highest_perf")))
}

/// The lowest CPU sharing the CPU's highest-level cache.
fn last_level_cache(cpu: &Path) -> Option<u32> {
    let mut highest: Option<(u32, u32)> = None;
    for entry in fs::read_dir(cpu.join("cache")).ok()? {
        let cache = entry.ok()?.path();
        if !cache.file_name()?.to_str()?.starts_with("index") {
            continue;
        }
        let level = read_number(&cache.join("level"))?;
        if highest.is_some_and(|(highest_level, _)| highest_level >= level) {
            continue;
        }
        let sharers = fs::read_to_string(cache.join("shared_cpu_list")).ok()?;
        highest = Some((level, cpu_list(&sharers)?.into_iter().min()?));
    }
    highest.map(|(_, lowest_sharer)| lowest_sharer)
}

fn read_number(path: &Path) -> Option<u32> {
    fs::read_to_string(path).ok()?.trim().parse().ok()
}

/// Parses a kernel CPU list such as `0-3,8,10-11`.
fn cpu_list(text: &str) -> Option<Vec<u32>> {
    let mut cpus = Vec::new();
    for range in text.trim().split(',') {
        let (first, last) = range.split_once('-').unwrap_or((range, range));
        cpus.extend(first.parse::<u32>().ok()?..=last.parse().ok()?);
    }
    Some(cpus)
}

/// The processors in the calling thread's affinity.
pub(super) fn allowed(processors: &[Processor]) -> Option<Vec<Processor>> {
    // SAFETY: cpu_set_t is plain data; all zeroes is the empty set.
    let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    // SAFETY: sched_getaffinity writes one cpu_set_t of the size passed.
    if unsafe { libc::sched_getaffinity(0, size_of::<libc::cpu_set_t>(), &mut set) } != 0 {
        return None;
    }
    let in_set = |processor: &&Processor| {
        let cpu = processor.id as usize;
        // SAFETY: CPU_ISSET reads one bit of the initialized set below
        // CPU_SETSIZE.
        cpu < libc::CPU_SETSIZE as usize && unsafe { libc::CPU_ISSET(cpu, &set) }
    };
    Some(processors.iter().filter(in_set).copied().collect())
}

/// Sets the calling thread's affinity to `processors`, which come from
/// `allowed`.
pub(super) fn restrict_to(processors: &[Processor]) -> bool {
    place_thread(CALLING_THREAD, processors)
}

/// A thread of this process by its kernel ID.
pub(super) type ThreadId = libc::pid_t;
/// The ID that names the calling thread in the affinity calls.
const CALLING_THREAD: ThreadId = 0;

pub(super) fn current_thread() -> ThreadId {
    // SAFETY: gettid has no inputs.
    unsafe { libc::gettid() }
}

/// Sets the affinity of `thread` to `processors`, whose numbers are below
/// `CPU_SETSIZE`.
pub(super) fn place_thread(thread: ThreadId, processors: &[Processor]) -> bool {
    // SAFETY: as in `allowed`.
    let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    for processor in processors {
        // SAFETY: CPU_SET writes one bit of the initialized set, below
        // CPU_SETSIZE.
        unsafe { libc::CPU_SET(processor.id as usize, &mut set) };
    }
    // SAFETY: sched_setaffinity reads one cpu_set_t of the size passed and
    // changes only the named thread.
    unsafe { libc::sched_setaffinity(thread, size_of::<libc::cpu_set_t>(), &set) == 0 }
}

/// A thread's nice value.
pub(super) type ThreadPriority = libc::c_int;
/// The `RLIMIT_NICE` that lets a thread return to nice 0; each step below takes one more.
const NICE_LIMIT_BASE: libc::c_int = 20;

/// The nice value of the calling thread, which the threads it starts inherit, once the process
/// may return them to it. The kernel refuses that to an unprivileged process whose nice limit is
/// below the value, so this raises the process's own limit as far as that needs. None where the
/// system does not allow it.
pub(super) fn permit_priority_restore() -> Option<ThreadPriority> {
    // SAFETY: getpriority has no pointer inputs. It fails only for a thread that does not exist,
    // so -1 is the thread's value.
    let nice = unsafe { libc::getpriority(libc::PRIO_PROCESS, CALLING_THREAD as libc::id_t) };
    let needed = libc::rlim_t::try_from(NICE_LIMIT_BASE - nice).ok()?;
    let mut limit = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: getrlimit writes the local it is passed.
    if unsafe { libc::getrlimit(libc::RLIMIT_NICE, &mut limit) } != 0 {
        return None;
    }
    if limit.rlim_cur >= needed {
        return Some(nice);
    }
    if limit.rlim_max < needed {
        return None;
    }
    limit.rlim_cur = needed;
    // SAFETY: setrlimit reads the local, whose soft limit is within the hard one.
    (unsafe { libc::setrlimit(libc::RLIMIT_NICE, &limit) } == 0).then_some(nice)
}

/// Returns `thread` to `priority`.
pub(super) fn restore_priority(thread: ThreadId, priority: ThreadPriority) {
    // SAFETY: setpriority changes only the named thread's nice value.
    unsafe { libc::setpriority(libc::PRIO_PROCESS, thread as libc::id_t, priority) };
}
