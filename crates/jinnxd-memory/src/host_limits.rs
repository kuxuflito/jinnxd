//! Host limits on mappings. Every process maps its guest pages into two host
//! views, and each discontiguous mapping adds host mappings, so a guest with a
//! fragmented address space can reach Linux's `vm.max_map_count`.

/// The minimum `vm.max_map_count` the launch check recommends, 2^19 mappings.
/// Below it, a guest with a fragmented address space can run out of host
/// mappings, and guest memory mapping then fails.
pub const RECOMMENDED_MAX_MAP_COUNT: u64 = 524288;

/// The host's per-process mapping limit (`vm.max_map_count`), if readable.
/// Reads into a stack buffer, so it is usable on a fatal error path.
pub fn max_map_count() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        use std::io::Read;
        let mut buffer = [0u8; 32];
        let mut file = std::fs::File::open("/proc/sys/vm/max_map_count").ok()?;
        let length = file.read(&mut buffer).ok()?;
        std::str::from_utf8(&buffer[..length])
            .ok()?
            .trim()
            .parse()
            .ok()
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}
