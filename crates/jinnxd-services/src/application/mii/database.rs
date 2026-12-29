use super::data::{CharInfo, CoreData, StoreData, crc16, make_id, same_id};
use jinnxd_filesystem::{ExtraData, FileSystem, FsError, OpenMode, SaveAttribute, SaveRepository};
use std::sync::{Arc, Mutex};

fn ignore_result_code<T>(result: Result<T, FsError>) -> Result<Option<T>, FsError> {
    match result {
        Ok(value) => Ok(Some(value)),
        Err(FsError::Horizon(_)) => Ok(None),
        Err(error) => Err(error),
    }
}

pub(super) const fn error(description: u32) -> u32 {
    (description << 9) | 126
}
const SAVE_ID: u64 = 0x8000000000000030;
const NOT_MOUNTED: FsError = FsError::Horizon((6905 << 9) | 2);
const PATH: &str = "/MiiDatabase.dat";
const SIZE: usize = 0x1a98;
const VERSION: usize = 4 + 100 * 0x44;

pub(super) struct SessionMetadata {
    pub update_counter: u64,
    pub key: u32,
    pub version: u32,
}
impl SessionMetadata {
    pub fn special(&self) -> bool {
        self.key == 0xa523b78f
    }
}
struct State {
    bytes: [u8; SIZE],
    counter: u64,
    dirty: bool,
    broken: bool,
}
impl State {
    fn new() -> Self {
        let mut result = Self {
            bytes: [0; SIZE],
            counter: 1,
            dirty: false,
            broken: false,
        };
        result.format();
        result
    }
    fn format(&mut self) {
        self.bytes.fill(0);
        self.bytes[..4].copy_from_slice(b"NFDB");
        self.bytes[VERSION] = 1;
        self.crc();
    }
    fn len(&self) -> usize {
        self.bytes[VERSION + 1] as usize
    }
    fn full(&self) -> bool {
        self.len() >= 100
    }
    fn crc(&mut self) {
        let crc = crc16(&self.bytes[..SIZE - 2], 0);
        self.bytes[SIZE - 2..].copy_from_slice(&crc.to_be_bytes());
    }
    fn verify(&self) -> bool {
        &self.bytes[..4] == b"NFDB"
            && self.bytes[VERSION] == 1
            && crc16(&self.bytes, 0) == 0
            && self.len() <= 100
    }
    fn get(&self, index: usize) -> StoreData {
        StoreData(
            self.bytes[4 + index * 68..4 + (index + 1) * 68]
                .try_into()
                .unwrap(),
        )
    }
    fn replace(&mut self, index: usize, data: &StoreData) {
        self.bytes[4 + index * 68..4 + (index + 1) * 68].copy_from_slice(&data.0);
        self.crc();
    }
    fn find(&self, id: &[u8; 16]) -> Option<usize> {
        (0..self.len()).find(|&i| same_id(&self.get(i).id(), id))
    }
    fn delete(&mut self, index: usize) {
        let count = self.len() - 1;
        self.bytes
            .copy_within(4 + (index + 1) * 68..4 + (count + 1) * 68, 4 + index * 68);
        // The tail slot retains its bytes after deletion.
        self.bytes[VERSION + 1] = count as u8;
        self.crc();
    }
    fn visible(&self, special: bool) -> Vec<usize> {
        (0..self.len())
            .filter(|&i| special || !self.get(i).is_special())
            .collect()
    }
    fn fix(&mut self) {
        let mut index = 0;
        while index < self.len() {
            let mut data = self.get(index);
            if !data.is_valid() {
                if data.core().is_valid() && data.data_crc_valid() {
                    data.update_crc();
                    self.replace(index, &data);
                } else {
                    self.delete(index);
                    self.broken = true;
                }
            } else if (0..index).any(|i| same_id(&self.get(i).id(), &data.id())) {
                self.delete(index);
                self.broken = true;
            } else {
                index += 1;
            }
        }
        self.crc();
    }
    fn mark(&mut self, metadata: &mut SessionMetadata) {
        self.dirty = true;
        self.counter = self.counter.wrapping_add(1);
        metadata.update_counter = self.counter;
    }
}
pub struct MiiDatabase {
    fs: Option<Arc<dyn FileSystem>>,
    state: Mutex<State>,
    pub(super) rng: Mutex<super::random::MiiRandom>,
}
impl MiiDatabase {
    pub fn open(repository: Arc<SaveRepository>, ticks_nanos: u64) -> Result<Arc<Self>, FsError> {
        let attribute = SaveAttribute::new(0, [0, 0], SAVE_ID, 0, 0, 0);
        let fs = repository
            .open_filesystem(0, &attribute, false)
            .or_else(|failure| {
                if failure != FsError::TARGET_NOT_FOUND {
                    return Err(failure);
                }
                let mut extra = ExtraData::default();
                extra.set_data_size(0x10000);
                extra.set_journal_size(0x10000);
                extra.0[0x40..0x48].copy_from_slice(&0x010000000000001fu64.to_le_bytes());
                extra.0[0x50..0x54].copy_from_slice(&4u32.to_le_bytes());
                repository.create(0, attribute, extra)?;
                repository.open_filesystem(0, &attribute, false)
            });
        let fs = ignore_result_code(fs)?;
        let mut state = State::new();
        if let Some(fs) = &fs {
            match fs.open_file(PATH, OpenMode::READ) {
                Ok(file) => {
                    if let Some(size) = ignore_result_code(file.size())? {
                        if size == SIZE as u64 {
                            if ignore_result_code(file.read(0, &mut state.bytes))?.is_some() {
                                if state.verify() {
                                    state.fix();
                                } else {
                                    state.format();
                                    state.broken = true;
                                }
                            }
                        } else {
                            state.broken = true;
                        }
                    }
                }
                Err(FsError::PATH_NOT_FOUND) => {
                    ignore_result_code(Self::force_save(fs.as_ref(), &mut state))?;
                }
                Err(FsError::Horizon(_)) => {}
                Err(error) => return Err(error),
            }
        }
        if fs.is_none() {
            state.counter = 0;
        }
        // Initialization and load result codes are ignored; host failures propagate.
        Ok(Arc::new(Self {
            fs,
            state: Mutex::new(state),
            rng: Mutex::new(super::random::MiiRandom::new(ticks_nanos)),
        }))
    }
    fn force_save(fs: &dyn FileSystem, state: &mut State) -> Result<(), FsError> {
        match fs.create_file(PATH, SIZE as i64) {
            Ok(()) | Err(FsError::PATH_EXISTS) => {}
            Err(e) => return Err(e),
        }
        let mut file = fs.open_file(PATH, OpenMode::WRITE)?;
        if file.size()? != SIZE as u64 {
            drop(file);
            fs.delete_file(PATH)?;
            fs.create_file(PATH, SIZE as i64)?;
            file = fs.open_file(PATH, OpenMode::WRITE)?;
        }
        file.write(0, &state.bytes, true)?;
        drop(file);
        state.dirty = false;
        fs.commit()
    }
    fn save(&self, state: &mut State) -> Result<u32, FsError> {
        if !state.dirty {
            return Ok(error(3));
        }
        let fs = self.fs.as_ref().ok_or(NOT_MOUNTED)?;
        Self::force_save(fs.as_ref(), state)?;
        Ok(0)
    }
    pub(super) fn session(&self, key: u32) -> SessionMetadata {
        SessionMetadata {
            update_counter: self.state.lock().unwrap().counter,
            key,
            version: 0,
        }
    }
    pub(super) fn count(&self, metadata: &SessionMetadata, flags: u32) -> u32 {
        (if flags & 1 != 0 {
            self.state.lock().unwrap().visible(metadata.special()).len() as u32
        } else {
            0
        }) + if flags & 2 != 0 { 6 } else { 0 }
    }
    pub(super) fn is_updated(&self, metadata: &mut SessionMetadata, flags: u32) -> bool {
        if flags & 1 == 0 {
            return false;
        }
        let state = self.state.lock().unwrap();
        let updated = metadata.update_counter != state.counter;
        metadata.update_counter = state.counter;
        updated
    }
    pub(super) fn full(&self) -> bool {
        self.state.lock().unwrap().full()
    }
    pub(super) fn get(&self, metadata: &SessionMetadata, index: usize) -> StoreData {
        let state = self.state.lock().unwrap();
        let real = if metadata.special() {
            index
        } else {
            state.visible(false).get(index).copied().unwrap_or(0)
        };
        state.get(real)
    }
    pub(super) fn find(&self, id: [u8; 16], special: bool) -> i32 {
        let state = self.state.lock().unwrap();
        let Some(real) = state.find(&id) else {
            return -1;
        };
        if special {
            return real as i32;
        }
        if state.get(real).is_special() {
            return -1;
        }
        state
            .visible(false)
            .iter()
            .position(|&i| i == real)
            .unwrap() as i32
    }
    pub(super) fn add(
        &self,
        metadata: &mut SessionMetadata,
        data: StoreData,
    ) -> Result<u32, FsError> {
        if !data.is_valid() {
            return Ok(error(109));
        }
        if !metadata.special() && data.is_special() {
            return Ok(error(202));
        }
        let mut state = self.state.lock().unwrap();
        if let Some(index) = state.find(&data.id()) {
            if state.get(index).is_special() {
                return Ok(error(202));
            }
            state.replace(index, &data);
        } else {
            if state.full() {
                return Ok(error(5));
            }
            let index = state.len();
            state.bytes[VERSION + 1] += 1;
            state.replace(index, &data);
        }
        state.mark(metadata);
        self.save(&mut state)
    }
    pub(super) fn append(
        &self,
        metadata: &mut SessionMetadata,
        info: CharInfo,
    ) -> Result<u32, Box<dyn std::error::Error + Send + Sync>> {
        if !info.is_valid() {
            return Ok(error(100));
        }
        if info.0[43] == 1 {
            return Ok(error(202));
        }
        let core = info.to_core_data();
        loop {
            let id = make_id()?;
            if self.find(id, true) < 0 {
                return match self.add(metadata, StoreData::new(core, id)) {
                    Ok(result) | Err(FsError::Horizon(result)) => Ok(result),
                    Err(error) => Err(Box::new(error)),
                };
            }
        }
    }
    pub(super) fn delete(
        &self,
        metadata: &mut SessionMetadata,
        id: [u8; 16],
    ) -> Result<u32, FsError> {
        let mut state = self.state.lock().unwrap();
        let Some(index) = state.find(&id) else {
            return Ok(error(4));
        };
        if !metadata.special() && state.get(index).is_special() {
            return Ok(error(202));
        }
        state.delete(index);
        state.mark(metadata);
        self.save(&mut state)
    }
    pub(super) fn move_entry(
        &self,
        metadata: &mut SessionMetadata,
        id: [u8; 16],
        new: i32,
    ) -> Result<u32, FsError> {
        if new <= 0 || self.count(metadata, 1) <= new as u32 {
            return Ok(error(1));
        }
        let mut state = self.state.lock().unwrap();
        let new = if metadata.special() {
            new as usize
        } else {
            state.visible(false).get(new as usize).copied().unwrap_or(0)
        };
        let Some(old) = state.find(&id) else {
            return Ok(error(4));
        };
        if !metadata.special() && state.get(old).is_special() {
            return Ok(error(202));
        }
        if old == new {
            return Ok(error(3));
        }
        let data = state.get(old);
        if new < old {
            state
                .bytes
                .copy_within(4 + new * 68..4 + old * 68, 4 + (new + 1) * 68)
        } else {
            state
                .bytes
                .copy_within(4 + (old + 1) * 68..4 + (new + 1) * 68, 4 + old * 68)
        }
        state.replace(new, &data);
        state.mark(metadata);
        self.save(&mut state)
    }
    pub(super) fn format(&self, metadata: &mut SessionMetadata) -> Result<(), FsError> {
        let mut state = self.state.lock().unwrap();
        state.format();
        state.mark(metadata);
        match self.save(&mut state) {
            Ok(_) | Err(FsError::Horizon(_)) => Ok(()),
            Err(error) => Err(error),
        }
    }
    pub(super) fn destroy(&self, metadata: &mut SessionMetadata) -> Result<u32, FsError> {
        let mut state = self.state.lock().unwrap();
        state.broken = true;
        state.crc();
        state.bytes[SIZE - 2] ^= 0xff;
        state.bytes[SIZE - 1] ^= 0xff;
        state.mark(metadata);
        let result = self.save(&mut state);
        if !matches!(result, Err(FsError::HostFailure(_))) {
            state.format();
        }
        result
    }
    pub(super) fn delete_file(&self) -> Result<u32, FsError> {
        let fs = self.fs.as_ref().ok_or(NOT_MOUNTED)?;
        let result = fs.delete_file(PATH);
        if matches!(result, Err(FsError::HostFailure(_))) {
            return result.map(|()| 0);
        }
        ignore_result_code(fs.commit())?;
        result.map(|()| 0)
    }
    pub(super) fn is_broken_clear(&self) -> Result<bool, FsError> {
        let broken = {
            let mut state = self.state.lock().unwrap();
            let broken = state.broken;
            state.broken = false;
            broken
        };
        if broken {
            self.format(&mut SessionMetadata {
                update_counter: 0,
                key: 0,
                version: 0,
            })?;
        }
        Ok(broken)
    }
    pub(super) fn build_core(&self, core: CoreData) -> std::io::Result<CharInfo> {
        Ok(core.to_char_info(make_id()?))
    }
}
