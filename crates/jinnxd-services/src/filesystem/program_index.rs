use jinnxd_catalog::ProgramIndexMapEntry;
use std::sync::Mutex;

/// Ordered FS program index map. Loader metadata and SDK ARP have separate owners.
#[derive(Default)]
pub struct FsProgramIndexMap(Mutex<Vec<ProgramIndexMapEntry>>);
impl FsProgramIndexMap {
    pub fn reset(&self, entries: &[ProgramIndexMapEntry]) {
        *self.0.lock().unwrap() = entries.to_vec();
    }
    pub fn get(&self, program: u64) -> Option<ProgramIndexMapEntry> {
        self.0
            .lock()
            .unwrap()
            .iter()
            .find(|entry| entry.program_id == program)
            .copied()
    }
    pub fn get_program_id(&self, program: u64, index: u8) -> u64 {
        let entries = self.0.lock().unwrap();
        let Some(current) = entries.iter().find(|entry| entry.program_id == program) else {
            return 0;
        };
        entries
            .iter()
            .find(|entry| {
                entry.main_program_id == current.main_program_id && entry.program_index == index
            })
            .map_or(0, |entry| entry.program_id)
    }
    pub fn count(&self) -> usize {
        self.0.lock().unwrap().len()
    }
    pub fn application_program_id(&self, program: u64) -> u64 {
        self.get(program).map_or(0, |entry| {
            entry
                .main_program_id
                .wrapping_add(u64::from(entry.program_index))
        })
    }
    pub fn save_data_owner(&self, program: u64) -> u64 {
        self.get(program)
            .map_or(program, |entry| entry.main_program_id)
    }
}
