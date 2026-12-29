//! SDK `ngc:u` filter with installed or independently authored dictionaries.
mod bundled;
mod content;
mod dictionary;
#[cfg(test)]
mod fixture;
#[cfg(test)]
mod tests;
mod text;
use dictionary::Dictionary;
use flate2::read::MultiGzDecoder;
use jinnxd_filesystem::{FileSystem, FsError, OpenMode};
use jinnxd_ipc::ServiceFault;
use std::borrow::Cow;
use std::io::Read;
use std::sync::Arc;
const SYSTEM_DICTIONARY_ID: u64 = 0x0100_0000_0000_0823;
const INVALID_UTF8: u32 = 146 | (5 << 9);
const DATA_ACCESS: u32 = 146 | (102 << 9);
#[derive(Debug)]
pub(crate) enum NgcError {
    Result(u32),
    Host(ServiceFault),
}
#[cfg(test)]
impl PartialEq for NgcError {
    fn eq(&self, other: &Self) -> bool {
        matches!((self,other),(Self::Result(a),Self::Result(b)) if a==b)
    }
}
impl NgcError {
    fn native(message: &'static str) -> Self {
        Self::Host(ServiceFault::Native(Box::new(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            message,
        ))))
    }
}
type MountSystemDictionary =
    Arc<dyn Fn() -> Result<Option<Arc<dyn FileSystem>>, NgcError> + Send + Sync>;
#[derive(Clone, Copy, Debug, Default)]
struct FilterOption {
    skip_at_sign_check: u32,
    mask_mode: u32,
    flags: u32,
    system_region_mask: u32,
}
enum Dictionaries {
    Installed(Arc<dyn FileSystem>),
    Bundled(Box<bundled::Bundled>),
}
impl Dictionaries {
    fn select(source: &MountSystemDictionary) -> Result<Self, NgcError> {
        Ok(match source()? {
            Some(mount) => Self::Installed(mount),
            None => Self::Bundled(Box::new(bundled::Bundled::new())),
        })
    }
}
struct ProfanityFilter {
    source: MountSystemDictionary,
    dictionaries: Option<Dictionaries>,
    initialized: bool,
}
impl From<FsError> for NgcError {
    fn from(error: FsError) -> Self {
        match error {
            FsError::Horizon(code) => Self::Result(code),
            error => Self::Host(ServiceFault::Native(Box::new(error))),
        }
    }
}
impl ProfanityFilter {
    fn new(source: MountSystemDictionary) -> Result<Self, NgcError> {
        let dictionaries = match Dictionaries::select(&source) {
            Ok(dictionaries) => Some(dictionaries),
            Err(NgcError::Result(_)) => None,
            Err(error) => return Err(error),
        };
        let initialized = dictionaries.is_some();
        Ok(Self {
            source,
            dictionaries,
            initialized,
        })
    }
    fn read(&self, path: &str) -> Result<Vec<u8>, NgcError> {
        let Some(Dictionaries::Installed(fs)) = self.dictionaries.as_ref() else {
            return Err(NgcError::Result(2 | (6905 << 9)));
        };
        let file = fs.open_file(path, OpenMode::READ)?;
        let size = usize::try_from(file.size()?).map_err(|_| NgcError::Result(DATA_ACCESS))?;
        let mut bytes = vec![0; size];
        file.read(0, &mut bytes)?;
        Ok(bytes)
    }
    fn compressed(&self, path: &str) -> Result<Vec<u8>, NgcError> {
        let bytes = self.read(path)?;
        let mut data = Vec::new();
        if let Err(error) = MultiGzDecoder::new(bytes.as_slice()).read_to_end(&mut data)
            && error.kind() != std::io::ErrorKind::UnexpectedEof
        {
            return Err(NgcError::Result(DATA_ACCESS));
        }
        Ok(data)
    }
    fn dictionary(&self, path: &str) -> Result<Dictionary, NgcError> {
        Dictionary::import(&self.compressed(path)?)
    }
    fn dictionaries(&self, region: i32) -> Result<Cow<'_, [Dictionary; 3]>, NgcError> {
        if let Some(Dictionaries::Bundled(bundled)) = &self.dictionaries {
            return Ok(Cow::Borrowed(bundled.region(region)));
        }
        let region = if region < 0 {
            "common".to_owned()
        } else {
            region.to_string()
        };
        let translate = |error| match error {
            NgcError::Result(_) => NgcError::Result(DATA_ACCESS),
            error => error,
        };
        let partial = self
            .dictionary(&format!("/ac_{region}_not_b_nx"))
            .map_err(translate)?;
        let complete = self
            .dictionary(&format!("/ac_{region}_b1_nx"))
            .map_err(translate)?;
        let delimited = self.dictionary(&format!("/ac_{region}_b2_nx"))?;
        Ok(Cow::Owned([partial, complete, delimited]))
    }
    fn version(&self) -> Result<u32, NgcError> {
        if matches!(self.dictionaries, Some(Dictionaries::Bundled(_))) {
            return Ok(bundled::VERSION);
        }
        let read = || -> Result<u32, NgcError> {
            let Some(Dictionaries::Installed(fs)) = self.dictionaries.as_ref() else {
                return Err(NgcError::Result(2 | (6905 << 9)));
            };
            // Query size through one handle, then open another to read four bytes.
            let file = fs.open_file("/version.dat", OpenMode::READ)?;
            file.size()?;
            drop(file);
            let file = fs.open_file("/version.dat", OpenMode::READ)?;
            let mut data = [0; 4];
            file.read(0, &mut data)?;
            Ok(u32::from_be_bytes(data))
        };
        match read() {
            Err(NgcError::Result(_)) => Ok(0),
            result => result,
        }
    }

    fn reload(&mut self) -> Result<(), NgcError> {
        if !self.initialized {
            return Ok(());
        }
        self.dictionaries = None;
        match Dictionaries::select(&self.source) {
            Ok(dictionaries) => {
                self.dictionaries = Some(dictionaries);
                Ok(())
            }
            Err(NgcError::Result(code)) => {
                self.initialized = false;
                Err(NgcError::Result(code))
            }
            Err(error) => Err(error),
        }
    }
    fn check(&self, word: &[u8], regions: u32, option: FilterOption) -> Result<u32, NgcError> {
        let word = &word[..word.iter().position(|&c| c == 0).unwrap_or(word.len())];
        let decoded = std::str::from_utf8(word).map_err(|_| NgcError::Result(INVALID_UTF8))?;
        let word = text::lower(decoded);
        let mut wrapped = b"\\b".to_vec();
        wrapped.extend(word.as_bytes());
        wrapped.extend(b"\\b\0");
        let mut mask = 0;
        let mut check = |region: i32, bit: u32| -> Result<(), NgcError> {
            if word.contains(['@', '＠']) {
                mask |= if bit != 0 {
                    bit
                } else {
                    option.system_region_mask
                };
            }
            let dictionaries = self.dictionaries(region)?;
            let [partial, _, delimited] = dictionaries.as_ref();
            if mask & bit == 0 && (partial.contains(&wrapped) || delimited.contains(&wrapped)) {
                mask |= if bit != 0 {
                    bit
                } else {
                    option.system_region_mask
                };
            }
            Ok(())
        };
        check(-1, 0)?;
        if mask != 0 {
            mask = (regions | option.system_region_mask) & 0xffff;
        }
        for region in 0..16 {
            let bit = 1 << region;
            if (regions | option.system_region_mask) & bit != 0 {
                if word.contains(['@', '＠']) {
                    mask |= bit;
                }
                let dictionaries = self.dictionaries(region)?;
                let [partial, _, delimited] = dictionaries.as_ref();
                if mask & bit == 0 && (partial.contains(&wrapped) || delimited.contains(&wrapped)) {
                    mask |= bit;
                }
            }
        }
        Ok(mask)
    }
    fn mask(
        &self,
        output: &mut [u8],
        regions: u32,
        option: FilterOption,
    ) -> (Result<(), NgcError>, i32) {
        let mut count = 0;
        let result = self.mask_impl(output, regions, option, &mut count);
        (result, count)
    }
    fn mask_impl(
        &self,
        output: &mut [u8],
        regions: u32,
        option: FilterOption,
        count: &mut i32,
    ) -> Result<(), NgcError> {
        let limit = text::utf8_limit(output);
        let replaced = if limit > 0 && limit < output.len() {
            let byte = output[limit];
            output[limit] = 0;
            byte
        } else {
            0
        };
        let length = output.iter().position(|&c| c == 0).unwrap_or(output.len());
        let mut original = output[..length].to_vec();
        fn publish(output: &mut [u8], original: &[u8], extent: usize) {
            output[..original.len()].copy_from_slice(original);
            output[original.len()..extent].fill(0);
        }
        if option.skip_at_sign_check == 0 {
            *count += text::filter_email(&mut original, option.mask_mode);
            let result = text::compact(&mut original);
            publish(output, &original, length);
            result?;
        }
        // Publish guest span changes before any later resource or host failure.
        publish(output, &original, length);
        let (mut converted, mut delta) = text::convert(&original)?;
        for region in std::iter::once(-1).chain(
            (0..16).filter(|&region| (regions | option.system_region_mask) & (1 << region) != 0),
        ) {
            let dictionaries = self.dictionaries(region)?;
            let result = Self::mask_region(
                &mut original,
                &mut converted,
                &mut delta,
                &dictionaries,
                option.mask_mode,
                count,
            );
            publish(output, &original, length);
            result?;
        }
        if option.flags != 0 {
            for region in std::iter::once(-1).chain(
                (0..16)
                    .filter(|&region| (regions | option.system_region_mask) & (1 << region) != 0),
            ) {
                let result = self.mask_canonical(&mut original, region, option, count);
                publish(output, &original, length);
                result?;
            }
        }
        if replaced != 0 {
            let position = original
                .iter()
                .position(|&c| c == 0)
                .unwrap_or(original.len());
            output[position] = replaced;
            output.copy_within(limit + 1.., position + 1);
        }
        Ok(())
    }
    fn mask_region(
        original: &mut Vec<u8>,
        converted: &mut Vec<u8>,
        delta: &mut [usize],
        dictionaries: &[Dictionary; 3],
        mode: u32,
        count: &mut i32,
    ) -> Result<(), NgcError> {
        let [partial, complete, delimited] = dictionaries;
        fn common(
            original: &mut [u8],
            converted: &mut [u8],
            delta: &[usize],
            start: usize,
            end: usize,
            mode: u32,
            count: &mut i32,
        ) {
            if start >= end
                || end > converted.len()
                || (start > 0 && converted[start - 1] == 0)
                || (start > 1 && converted[start - 2] == 0)
            {
                return;
            }
            let characters = text::chars(&converted[start..end]);
            if characters == 0 {
                return;
            }
            *count += 1;
            let from = delta[..start].iter().sum();
            let to = delta[..end].iter().sum();
            text::premask(converted, start, end, mode, characters);
            text::premask(original, from, to, mode, characters);
        }
        fn finish(
            original: &mut Vec<u8>,
            converted: &mut Vec<u8>,
            delta: &mut [usize],
        ) -> Result<(), NgcError> {
            text::compact(original)?;
            text::update_delta(delta, converted);
            text::compact(converted)?;
            Ok(())
        }
        partial.scan_mut(converted, |text, start, end| {
            common(original, text, delta, start, end, mode, count);
            true
        });
        finish(original, converted, delta)?;
        let (mut compact, positions) = text::strip(converted, text::SeparatorMode::Literal);
        partial.scan_mut(&mut compact, |_, start, end| {
            let Some(&from) = positions.get(start) else {
                return true;
            };
            let mut to = positions.get(end).copied().unwrap_or(converted.len());
            while to > from && text::separator_before(converted, to) {
                let mut at = from;
                let mut last = from;
                while at < to {
                    last = at;
                    at += text::utf8_width(converted[at]);
                }
                to = last;
            }
            common(original, converted, delta, from, to, mode, count);
            true
        });
        finish(original, converted, delta)?;
        let (compact, positions) = text::strip(converted, text::SeparatorMode::Literal);
        let mut fault = None;
        complete.scan(&compact, |start, end| {
            let Some(&from) = positions.get(start) else {
                return true;
            };
            let mut to = positions.get(end).copied().unwrap_or(converted.len());
            while to > from && text::separator_before(converted, to) {
                let mut at = from;
                let mut last = from;
                while at < to {
                    last = at;
                    at += text::utf8_width(converted[at]);
                }
                to = last;
            }
            let before = from == 0 || text::separator_before(converted, from);
            let after = to == converted.len()
                || converted.get(to) == Some(&0)
                || text::separator_at(converted, to) != 0;
            let mut wrapped = if before {
                b"\\b".to_vec()
            } else {
                b"a".to_vec()
            };
            wrapped.extend(&compact[start..end]);
            wrapped.extend(if after { b"\\b" as &[u8] } else { b"a" });
            wrapped.push(0);
            if wrapped.len() > 64 {
                fault = Some(NgcError::native("SDK delimiter buffer overflow"));
                return false;
            }
            if delimited.contains(&wrapped) {
                common(original, converted, delta, from, to, mode, count);
            }
            true
        });
        if let Some(error) = fault {
            return Err(error);
        }
        finish(original, converted, delta)?;
        Ok(())
    }
    fn similar(&self, bytes: &[u8]) -> Result<Vec<u8>, NgcError> {
        let imported;
        let (trie, table) = if let Some(Dictionaries::Bundled(bundled)) = &self.dictionaries {
            (&bundled.similar, &bundled.substitutions)
        } else {
            imported = (
                self.dictionary("/ac_similar_form_nx")?,
                dictionary::similar_table(&self.compressed("/table_similar_form_nx")?)?,
            );
            (&imported.0, &imported.1)
        };
        let ranges = trie.matches(bytes);
        let mut selected: Vec<(usize, usize)> = Vec::new();
        for (start, end) in ranges {
            if let Some(last) = selected.last_mut() {
                if last.0 == start {
                    last.1 = last.1.max(end);
                } else if last.1 <= start {
                    selected.push((start, end));
                }
            } else {
                selected.push((start, end));
            }
        }
        let mut output = Vec::new();
        let mut position = 0;
        for (start, end) in trie.matches(bytes) {
            if start < position || !selected.contains(&(start, end)) {
                continue;
            }
            output.extend(&bytes[position..start]);
            // Installed table strings have fixed-width trailing NULs and prefix lookup.
            if let Some((_, canonical)) = table
                .iter()
                .find(|(similar, _)| similar.starts_with(&bytes[start..end]))
            {
                let length = canonical
                    .iter()
                    .position(|&c| c == 0)
                    .unwrap_or(canonical.len());
                output.extend(&canonical[..length]);
            }
            position = end;
        }
        output.extend(&bytes[position..]);
        // Reserve space for a NUL in the 2049-byte similar-form scratch buffer.
        if output.len() >= 2049 {
            return Err(NgcError::native("SDK similar form output overflow"));
        }
        Ok(output)
    }
    fn canonical_matches(
        &self,
        bytes: &[u8],
        previous: &[u8],
        next: &[u8],
        region: i32,
        option: FilterOption,
    ) -> Result<bool, NgcError> {
        let mut converted = text::canonical(bytes, option.flags)?;
        if option.flags & 2 != 0 && !bytes.is_empty() {
            converted = self.similar(&converted)?;
        }
        let dictionaries = self.dictionaries(region)?;
        let [partial, complete, delimited] = dictionaries.as_ref();
        if partial.contains(&converted) {
            return Ok(true);
        }
        let (compact, positions) = text::strip(&converted, text::SeparatorMode::Unicode);
        if compact.len() > bytes.len() {
            return Err(NgcError::native("SDK separator buffer overflow"));
        }
        if partial.contains(&compact) {
            return Ok(true);
        }
        let before = previous.is_empty() || text::separator_unicode(previous);
        let after = next.is_empty() || text::separator_unicode(next);
        let mut found = false;
        let mut fault = None;
        complete.scan(&compact, |start, end| {
            let from = positions.get(start).copied().unwrap_or(converted.len());
            let to = positions.get(end).copied();
            let start_boundary =
                (from == 0 && before) || (from > 0 && !positions.contains(&(from - 1)));
            let end_boundary = (to.is_none() && after)
                || to.is_some_and(|to| to > 0 && !positions.contains(&(to - 1)));
            let mut wrapped = if start_boundary {
                b"\\b".to_vec()
            } else {
                b"a".to_vec()
            };
            wrapped.extend(&compact[start..end]);
            wrapped.extend(if end_boundary { b"\\b" as &[u8] } else { b"a" });
            wrapped.push(0);
            if wrapped.len() > 64 {
                fault = Some(NgcError::native("SDK delimiter buffer overflow"));
                return false;
            }
            found = delimited.contains(&wrapped);
            !found
        });
        if let Some(error) = fault {
            return Err(error);
        }
        Ok(found)
    }
    fn mask_canonical(
        &self,
        original: &mut [u8],
        region: i32,
        option: FilterOption,
        count: &mut i32,
    ) -> Result<(), NgcError> {
        let input = std::str::from_utf8(original).map_err(|_| NgcError::Result(INVALID_UTF8))?;
        if input.chars().any(|c| c as u32 > 0xffff) {
            return Err(NgcError::Result(INVALID_UTF8));
        }
        let mut offsets: Vec<_> = input.char_indices().map(|(i, _)| i).collect();
        offsets.push(original.len());
        let characters = offsets.len() - 1;
        let mut result = Vec::new();
        let mut previous = Vec::new();
        let mut start = 0;
        let mut end = 1;
        while start < characters {
            let next = if end < characters {
                &original[offsets[end]..offsets[end + 1]]
            } else {
                &[]
            };
            let mut matched = self.canonical_matches(
                &original[offsets[start]..offsets[end]],
                &previous,
                next,
                region,
                option,
            )?;
            if matched {
                let previous_start = start;
                while start < end {
                    matched = self.canonical_matches(
                        &original[offsets[start]..offsets[end]],
                        &previous,
                        next,
                        region,
                        option,
                    )?;
                    if !matched {
                        break;
                    }
                    start += 1;
                }
                result.extend(&original[offsets[previous_start]..offsets[start - 1]]);
                if option.mask_mode == 1 {
                    result.push(b'*');
                    previous = b"*".to_vec();
                } else if option.mask_mode == 0 {
                    result.resize(result.len() + end - start + 1, b'*');
                    previous = b"*".to_vec();
                }
                start = end;
                *count += 1;
            }
            if end < characters {
                end += 1;
            } else if start < characters {
                previous = original[offsets[start]..offsets[start + 1]].to_vec();
                result.extend(&previous);
                start += 1;
            }
        }
        if result.len() > original.len() {
            return Err(NgcError::native("SDK canonical output overflow"));
        }
        original[..result.len()].copy_from_slice(&result);
        if result.len() < original.len() {
            original[result.len()] = 0;
        }
        Ok(())
    }
}
mod service;
pub(crate) use service::NgcService;
