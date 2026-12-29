//! Cheat installation and selection, and the kernel process behind a cheat.

use crate::discovery::{CHEAT_ID_SIZE, find_application_dir};
use crate::{LOG_TARGET, ModError, ModLoader, ensure_base_dir_structure, name_of, split_extension};
use jinnxd_cheats::{MemoryFault, RegionBases, TamperMachine, TamperedProcess};
use jinnxd_kernel::{Process, ProcessIdentity, ProcessStatus, WeakProcessMemory};
use std::collections::HashMap;
use std::ops::Range;
use std::sync::{Arc, Weak};

/// A kernel process as cheats see it. It holds the process weakly: once the
/// process has exited or is gone, `is_valid` is false and the tamper machine
/// drops its cheats and stops.
struct TamperedKProcess {
    pid: u64,
    identity: Weak<ProcessIdentity>,
    memory: WeakProcessMemory,
    code_region: Range<u64>,
}

impl TamperedKProcess {
    fn new(identity: &Arc<ProcessIdentity>) -> Self {
        Self {
            pid: identity.id,
            identity: Arc::downgrade(identity),
            memory: identity.resources.memory.downgrade(),
            code_region: identity.layout.code.clone(),
        }
    }
}

impl TamperedProcess for TamperedKProcess {
    fn pid(&self) -> u64 {
        self.pid
    }

    /// Invalid once the process is exiting or has exited; a crashed process
    /// is one of the two.
    fn is_valid(&self) -> bool {
        self.identity.upgrade().is_some_and(|identity| {
            !matches!(
                identity.status(),
                ProcessStatus::Exiting | ProcessStatus::Exited
            )
        })
    }

    fn is_mapped(&self, address: u64) -> bool {
        self.memory
            .upgrade()
            .is_some_and(|memory| memory.is_mapped(address))
    }

    fn is_range_mapped(&self, address: u64, size: u64) -> bool {
        self.memory
            .upgrade()
            .is_some_and(|memory| memory.is_range_mapped(address, size))
    }

    fn code_region(&self) -> Range<u64> {
        self.code_region.clone()
    }

    fn read(&self, address: u64, data: &mut [u8]) -> Result<(), MemoryFault> {
        let size = data.len() as u64;
        self.memory
            .upgrade()
            .and_then(|memory| memory.read_mapped(address, data).ok())
            .ok_or_else(|| invalid_access(address, size))
    }

    fn write(&self, address: u64, data: &[u8]) -> Result<(), MemoryFault> {
        self.memory
            .upgrade()
            .and_then(|memory| memory.write_mapped(address, data).ok())
            .ok_or_else(|| invalid_access(address, data.len() as u64))
    }
}

/// Logs a failed guest memory access under the `Cpu` target and returns the
/// fault that stops the cheat's run.
fn invalid_access(address: u64, size: u64) -> MemoryFault {
    log::error!(
        target: "Cpu",
        "InvalidAccessHandler: Invalid memory access at virtual address 0x{address:016X}."
    );
    MemoryFault { address, size }
}

/// The process facts cheats need: the build id and load address of every
/// module, and the region bases.
pub struct ProcessTamperInfo {
    process: Arc<dyn TamperedProcess>,
    /// Upper-case hex of each module's full build id, in load order.
    build_ids: Vec<String>,
    code_addresses: Vec<u64>,
    heap_address: u64,
    alias_address: u64,
    /// The code region start, the base of ASLR-relative cheat addresses.
    aslr_address: u64,
}

impl ProcessTamperInfo {
    /// Collects the facts of a created process; `None` once its prepared memory
    /// is gone, which [`ModLoader::load_cheats`] logs as an invalid process.
    pub fn from_process(process: &Process) -> Option<Self> {
        let memory = process.memory()?;
        let layout = memory.layout();
        Some(Self {
            process: Arc::new(TamperedKProcess::new(&process.identity())),
            build_ids: memory
                .modules()
                .iter()
                .map(|module| module.build_id.iter().map(|b| format!("{b:02X}")).collect())
                .collect(),
            code_addresses: memory.modules().iter().map(|m| m.base_address).collect(),
            heap_address: layout.heap.start,
            alias_address: layout.alias.start,
            aslr_address: layout.code.start,
        })
    }
}

impl ModLoader {
    /// After the process has been created, installs each cheat whose file name
    /// matches the start of a module's build id, then applies `enabled.txt`.
    /// Two modules sharing the first 8 build id bytes fail the call.
    pub fn load_cheats(
        &self,
        application_id: u64,
        info: Option<&ProcessTamperInfo>,
        machine: &TamperMachine,
    ) -> Result<(), ModError> {
        let Some(info) = info else {
            log::error!(
                target: LOG_TARGET,
                "LoadCheats: Unable to install cheat because the associated process is invalid"
            );
            return Ok(());
        };
        log::info!(
            target: LOG_TARGET,
            "LoadCheats: Build ids found for application {application_id:016X}:\n    {}",
            info.build_ids.join("\n    ")
        );
        let Some(mods) = self
            .mods(application_id)
            .filter(|mods| !mods.cheats.is_empty())
        else {
            return Ok(());
        };
        let mut executables = HashMap::new();
        for (build_id, &address) in info.build_ids.iter().zip(&info.code_addresses) {
            let key: String = build_id.chars().take(CHEAT_ID_SIZE).collect();
            if executables.insert(key.clone(), address).is_some() {
                return Err(ModError::Rejected(format!(
                    "An item with the same key has already been added. Key: {key}"
                )));
            }
        }
        for cheat in &mods.cheats {
            let file_name = name_of(&cheat.path);
            let cheat_id = split_extension(&file_name).0.to_uppercase();
            let Some(&exe) = executables.get(&cheat_id) else {
                log::warn!(
                    target: LOG_TARGET,
                    "LoadCheats: Skipping cheat '{}' because no executable matches its BuildId {cheat_id} (check if the game title and version are correct)",
                    cheat.name
                );
                continue;
            };
            log::info!(target: LOG_TARGET, "LoadCheats: Installing cheat '{}'", cheat.name);
            machine.install_atmosphere_cheat(
                &cheat.name,
                &cheat_id,
                &cheat.instructions,
                info.process.clone(),
                RegionBases {
                    exe,
                    heap: info.heap_address,
                    alias: info.alias_address,
                    aslr: info.aslr_address,
                },
            );
        }
        self.enable_cheats(application_id, machine)
    }

    /// Enables the cheats listed in `contents/<application id>/cheats/enabled.txt`
    /// of the mods directory; also the user's "apply cheats" action. Without
    /// that application directory the call fails.
    pub fn enable_cheats(
        &self,
        application_id: u64,
        machine: &TamperMachine,
    ) -> Result<(), ModError> {
        let base = ensure_base_dir_structure(&self.settings.mods_dir)?;
        let Some(dir) =
            find_application_dir(&base.join("contents"), &format!("{application_id:016x}"))?
        else {
            return Err(ModError::Rejected(
                "Object reference not set to an instance of an object.".into(),
            ));
        };
        let path = dir.join("cheats").join("enabled.txt");
        if path.is_file() {
            machine.enable_cheats(jinnxd_patches::text_lines(&std::fs::read(path)?));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ModSettings, test_support::*};
    use std::sync::Mutex;

    /// Flat memory at 0x1000..0x2000 recording writes.
    struct Memory(Mutex<Vec<u8>>);

    impl TamperedProcess for Memory {
        fn pid(&self) -> u64 {
            0x80
        }
        fn is_valid(&self) -> bool {
            true
        }
        fn is_mapped(&self, address: u64) -> bool {
            (0x1000..0x2000).contains(&address)
        }
        fn is_range_mapped(&self, address: u64, size: u64) -> bool {
            address >= 0x1000 && address + size <= 0x2000
        }
        fn code_region(&self) -> Range<u64> {
            0..0
        }
        fn read(&self, address: u64, data: &mut [u8]) -> Result<(), MemoryFault> {
            let at = (address - 0x1000) as usize;
            data.copy_from_slice(&self.0.lock().unwrap()[at..at + data.len()]);
            Ok(())
        }
        fn write(&self, address: u64, data: &[u8]) -> Result<(), MemoryFault> {
            let at = (address - 0x1000) as usize;
            self.0.lock().unwrap()[at..at + data.len()].copy_from_slice(data);
            Ok(())
        }
    }

    fn info(process: Arc<dyn TamperedProcess>, build_ids: &[&str]) -> ProcessTamperInfo {
        ProcessTamperInfo {
            process,
            build_ids: build_ids.iter().map(|id| (*id).to_owned()).collect(),
            code_addresses: vec![0x1000, 0x1800],
            heap_address: 0,
            alias_address: 0,
            aslr_address: 0,
        }
    }

    #[test]
    fn matching_cheats_install_at_modules_with_enabled_list() {
        let root = tempfile::tempdir().unwrap();
        let mods = root.path().join("mods");
        let cheats = mods.join("contents/0100000000010000/cheats");
        // Main at 0x1800: write 0x2A to main + 0x10.
        write(
            &cheats.join("bbbbbbbbbbbbbbbb.txt"),
            b"[Set]\n04000000 00000010 0000002A\n",
        );
        write(
            &cheats.join("CCCCCCCCCCCCCCCC.txt"),
            b"[Other]\n04000000 00000000 00000001\n",
        );
        write(
            &cheats.join("enabled.txt"),
            b"BBBBBBBBBBBBBBBB-<Set Cheat>\n",
        );
        let mut loader = ModLoader::new(ModSettings {
            mods_dir: mods.clone(),
            ..Default::default()
        });
        loader.collect_mods([0x0100000000010000], &[mods]).unwrap();
        let memory = Arc::new(Memory(Mutex::new(vec![0; 0x1000])));
        let machine = TamperMachine::new();
        let info = info(
            memory.clone(),
            &["AAAAAAAAAAAAAAAA0000", "BBBBBBBBBBBBBBBB1111"],
        );
        let (result, logs) =
            capture_logs(|| loader.load_cheats(0x0100000000010000, Some(&info), &machine));
        result.unwrap();
        assert!(logs.contains(&(
            "Info".into(),
            "LoadCheats: Installing cheat '<Set Cheat>'".into()
        )));
        assert!(logs.iter().any(|(level, message)| level == "Warning"
            && message.starts_with("LoadCheats: Skipping cheat '<Other Cheat>' because no executable matches its BuildId CCCCCCCCCCCCCCCC")));
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while memory.0.lock().unwrap()[0x810] != 0x2a {
            assert!(std::time::Instant::now() < deadline, "cheat never ran");
            std::thread::yield_now();
        }
    }

    #[test]
    fn shared_build_id_prefix_fails() {
        let root = tempfile::tempdir().unwrap();
        let mods = root.path().join("mods");
        write(
            &mods.join("contents/0100000000010000/cheats/AAAAAAAAAAAAAAAA.txt"),
            b"[A]\n04000000 00000000 00000001\n",
        );
        let mut loader = ModLoader::new(ModSettings {
            mods_dir: mods.clone(),
            ..Default::default()
        });
        loader.collect_mods([0x0100000000010000], &[mods]).unwrap();
        let memory = Arc::new(Memory(Mutex::new(vec![0; 0x1000])));
        let info = info(memory, &["AAAAAAAAAAAAAAAA01", "AAAAAAAAAAAAAAAA02"]);
        assert!(matches!(
            loader.load_cheats(0x0100000000010000, Some(&info), &TamperMachine::new()),
            Err(ModError::Rejected(_))
        ));
    }

    /// A started guest process with one 0x1000-byte text page of NOPs.
    fn guest() -> (jinnxd_kernel::ProcessRegistry, u64) {
        let mut registry = crate::test_support::registry(0x1000000).unwrap();
        let mut bytes = vec![0; 0x3100];
        bytes[..4].copy_from_slice(b"NSO0");
        for (header, file, memory) in [
            (0x10, 0x100u32, 0u32),
            (0x20, 0x1100, 0x1000),
            (0x30, 0x2100, 0x2000),
        ] {
            bytes[header..header + 4].copy_from_slice(&file.to_le_bytes());
            bytes[header + 4..header + 8].copy_from_slice(&memory.to_le_bytes());
            bytes[header + 8..header + 12].copy_from_slice(&0x1000u32.to_le_bytes());
        }
        bytes[0x40] = 0x5a;
        let image = jinnxd_content::parse_nso(&bytes, 0x3000).unwrap();
        let metadata = include_bytes!("../../jinnxd-content/src/npdm/homebrew.npdm");
        let npdm = jinnxd_content::npdm::parse_npdm(metadata).unwrap();
        let input = jinnxd_kernel::ProcessMemoryInput::application(
            &[image],
            &npdm,
            b"guest",
            0,
            jinnxd_kernel::PreparationLimits {
                max_modules: 1,
                max_code_bytes: 0x3000,
                max_metadata_bytes: 0x8000,
            },
            jinnxd_kernel::PreparationOptions::default(),
        )
        .unwrap();
        let config = jinnxd_kernel::ProcessConfig {
            process_id: 0,
            main_thread_id: 0,
            memory_limit: 0x100000,
            thread_limit: 800,
            tls_page_limit: u32::MAX,
            check_kernel_version: false,
            allow_code_memory_for_jit: false,
        };
        let pid = registry.create_application(input, config).unwrap();
        let process = registry.process(pid).unwrap();
        process.set_execution_paused(true).unwrap();
        process.start().unwrap();
        (registry, pid)
    }

    #[test]
    fn kernel_process_reads_and_writes_code_until_it_exits() {
        let (registry, pid) = guest();
        let info = ProcessTamperInfo::from_process(&registry.process(pid).unwrap()).unwrap();
        let base = info.code_addresses[0];
        assert!(info.build_ids[0].starts_with("5A000000"));
        assert_eq!(info.aslr_address, info.process.code_region().start);
        let process = &info.process;
        assert!(process.is_valid());
        // Text is read-only to the guest, but cheats can write it.
        process.write(base, &[1, 2, 3, 4]).unwrap();
        let mut data = [0; 4];
        process.read(base, &mut data).unwrap();
        assert_eq!(data, [1, 2, 3, 4]);
        assert!(process.is_range_mapped(base, 0x1000));
        assert!(!process.is_mapped(base + 0x3000));
        let (result, logs) = capture_logs(|| process.read(base + 0x3000, &mut data));
        assert_eq!(
            result,
            Err(MemoryFault {
                address: base + 0x3000,
                size: 4
            })
        );
        assert_eq!(
            logs,
            [(
                "Error".to_owned(),
                format!(
                    "[Cpu] InvalidAccessHandler: Invalid memory access at virtual address 0x{:016X}.",
                    base + 0x3000
                )
            )]
        );
        registry.kernel.request_termination(pid).unwrap();
        assert!(!process.is_valid());
    }
}
