use super::*;
use std::collections::BTreeSet;

fn span(start: u64, size: u64, limit: u64) -> Result<Range<u64>> {
    let end = start
        .checked_add(size)
        .filter(|&end| end <= limit)
        .ok_or(NupError::InvalidTable)?;
    Ok(start..end)
}
fn take_records<'a>(
    toc: &'a [u8],
    cursor: &mut usize,
    count: usize,
    size: usize,
) -> Result<&'a [u8]> {
    let end = count
        .checked_mul(size)
        .and_then(|length| cursor.checked_add(length))
        .ok_or(NupError::InvalidTable)?;
    let records = toc.get(*cursor..end).ok_or(NupError::InvalidTable)?;
    *cursor = end;
    Ok(records)
}
fn name(strings: &str, record: &[u8]) -> Result<Range<usize>> {
    let range = span(
        u32_at(record, 0) as u64,
        u32_at(record, 4) as u64,
        strings.len() as u64,
    )?;
    let range = range.start as usize..range.end as usize;
    let label = strings.get(range.clone()).ok_or(NupError::InvalidTable)?;
    // Labels become guest path components, never host filenames.
    if label.contains(['/', '\\', '\0', ':']) || matches!(label, "." | "..") || label.len() > 0x2ff
    {
        return Err(NupError::InvalidTable);
    }
    Ok(range)
}
fn directory(value: u32, count: usize) -> Result<Option<u32>> {
    if value == ABSENT {
        Ok(None)
    } else if (value as usize) < count {
        Ok(Some(value))
    } else {
        Err(NupError::InvalidTable)
    }
}

impl<R: Read + Seek> NupArchive<R> {
    pub(super) fn parse_table(
        &mut self,
        toc: &[u8],
        count: usize,
        toc_end: u64,
        blob: u64,
        length: u64,
    ) -> Result<()> {
        if toc.len() < TOC_HEADER_SIZE
            || &toc[..4] != b"TOC\x01"
            || u32_at(toc, 4) as usize != count
            || u64_at(toc, 0x28) != 0
        {
            return Err(NupError::InvalidTable);
        }
        let dir_count = usize::try_from(u64_at(toc, 8)).map_err(|_| NupError::ResourceLimit)?;
        let file_count = usize::try_from(u64_at(toc, 0x10)).map_err(|_| NupError::ResourceLimit)?;
        if dir_count
            .checked_add(file_count)
            .is_none_or(|n| n > MAX_NODES || n > u32::MAX as usize)
            || count > MAX_PACKAGES
        {
            return Err(NupError::ResourceLimit);
        }
        let pool = span(u64_at(toc, 0x18), u64_at(toc, 0x20), toc.len() as u64)?;
        self.strings = std::str::from_utf8(&toc[pool.start as usize..pool.end as usize])
            .map_err(|_| NupError::InvalidTable)?
            .to_owned();
        let mut cursor = TOC_HEADER_SIZE;
        let packages = take_records(toc, &mut cursor, count, PACKAGE_SIZE)?;
        let directories = take_records(toc, &mut cursor, dir_count, DIRECTORY_SIZE)?;
        let files = take_records(toc, &mut cursor, file_count, FILE_SIZE)?;
        let child_count =
            directories
                .chunks_exact(DIRECTORY_SIZE)
                .try_fold(0usize, |sum, dir| {
                    sum.checked_add(u32_at(dir, 12) as usize)
                        .ok_or(NupError::InvalidTable)
                })?;
        let children = take_records(toc, &mut cursor, child_count, 4)?;
        if cursor > pool.start as usize {
            return Err(NupError::InvalidTable);
        }
        self.children = children.chunks_exact(4).map(|c| u32_at(c, 0)).collect();
        self.parse_packages(packages, dir_count, toc_end, length)?;
        self.parse_directories(directories, child_count)?;
        self.parse_files(files, blob, length)
    }

    fn parse_packages(
        &mut self,
        packages: &[u8],
        dir_count: usize,
        toc_end: u64,
        length: u64,
    ) -> Result<()> {
        reserve(&mut self.packages, packages.len() / PACKAGE_SIZE)?;
        for record in packages.chunks_exact(PACKAGE_SIZE) {
            let kind = match record[0x18] {
                0 => NupKind::Base,
                1 => NupKind::Update,
                2 => NupKind::AddOn,
                3 => NupKind::AddOnUpdate,
                4 => NupKind::System,
                value => return Err(NupError::UnsupportedKind(value)),
            };
            let root = u32_at(record, 8);
            let flags = record[0x19];
            if root as usize >= dir_count
                || flags & !1 != 0
                || (flags != 0 && kind != NupKind::Update)
                || record[0x1a..0x20]
                    .iter()
                    .chain(&record[0x2c..])
                    .any(|&b| b != 0)
            {
                return Err(NupError::InvalidTable);
            }
            let meta_start = u64_at(record, 0x20);
            let meta_size = u32_at(record, 0x28) as u64;
            // The specification does not say which region holds a metadata block; converters
            // write it in the blob or between the table and the blob.
            if (meta_size == 0) != (meta_start == 0) || (meta_size != 0 && meta_start < toc_end) {
                return Err(NupError::InvalidTable);
            }
            self.packages.push(NupPackage {
                title_id: u64_at(record, 0),
                version: u32_at(record, 0x14),
                kind,
                exefs: directory(u32_at(record, 0xc), dir_count)?,
                romfs: directory(u32_at(record, 0x10), dir_count)?,
                metadata: NupMetadata::default(),
                root,
                standalone: flags == 1,
                meta_range: span(meta_start, meta_size, length)?,
            });
        }
        Ok(())
    }
    fn parse_directories(&mut self, directories: &[u8], child_count: usize) -> Result<()> {
        let mut slots = vec![false; child_count];
        reserve(&mut self.directories, directories.len() / DIRECTORY_SIZE)?;
        for record in directories.chunks_exact(DIRECTORY_SIZE) {
            if u64_at(record, 0x10) != 0 {
                return Err(NupError::InvalidTable);
            }
            let range = span(
                u32_at(record, 8) as u64,
                u32_at(record, 12) as u64,
                child_count as u64,
            )?;
            let range = range.start as usize..range.end as usize;
            for slot in &mut slots[range.clone()] {
                if std::mem::replace(slot, true) {
                    return Err(NupError::InvalidTable);
                }
            }
            self.directories.push(Directory {
                name: name(&self.strings, record)?,
                children: range,
            });
        }
        Ok(())
    }
    fn parse_files(&mut self, files: &[u8], blob: u64, length: u64) -> Result<()> {
        reserve(&mut self.files, files.len() / FILE_SIZE)?;
        for record in files.chunks_exact(FILE_SIZE) {
            let codec = record[0x40];
            if codec > 1 {
                return Err(NupError::UnsupportedCodec(codec));
            }
            let size = u64_at(record, 8);
            let start = u64_at(record, 0x10);
            let stored = u64_at(record, 0x18);
            if record[0x41..].iter().any(|&b| b != 0)
                || size > i64::MAX as u64
                || (codec == 0 && stored != size)
                || (size == 0 && (codec != 0 || start != 0 || stored != 0))
                || (size != 0
                    && (start < blob || !start.is_multiple_of(EXTENT_ALIGNMENT) || stored == 0))
            {
                return Err(NupError::InvalidTable);
            }
            self.files.push(File {
                name: name(&self.strings, record)?,
                size,
                extent: span(start, stored, length)?,
                digest: record[0x20..0x40].try_into().expect("checked file record"),
                codec,
            });
        }
        Ok(())
    }
    pub(super) fn validate_extents(&self) -> Result<()> {
        let mut regions: Vec<_> = self
            .files
            .iter()
            .enumerate()
            .filter(|(_, f)| !f.extent.is_empty())
            .map(|(i, f)| (f.extent.clone(), Some(i)))
            .chain(
                self.packages
                    .iter()
                    .filter(|p| !p.meta_range.is_empty())
                    .map(|p| (p.meta_range.clone(), None)),
            )
            .collect();
        regions.sort_unstable_by_key(|(r, _)| (r.start, r.end));
        for pair in regions.windows(2) {
            let (left, left_file) = &pair[0];
            let (right, right_file) = &pair[1];
            if left.end <= right.start {
                continue;
            }
            let same_file = left_file.zip(*right_file).is_some_and(|(a, b)| {
                let (a, b) = (&self.files[a], &self.files[b]);
                a.size == b.size && a.digest == b.digest && a.codec == b.codec
            });
            if left != right || !same_file {
                return Err(NupError::InvalidTable);
            }
        }
        Ok(())
    }

    pub(super) fn validate_tree(&self) -> Result<()> {
        let base_count = self
            .packages
            .iter()
            .filter(|p| p.kind == NupKind::Base)
            .count();
        if base_count > 1 {
            return Err(NupError::InvalidTable);
        }
        let mut versions = BTreeSet::new();
        let mut seen = vec![false; self.directories.len() + self.files.len()];
        let mut pending = Vec::new();
        for package in &self.packages {
            if package.kind == NupKind::Update
                && (package.standalone != (base_count == 0)
                    || !versions.insert((package.title_id, package.version)))
            {
                return Err(NupError::InvalidTable);
            }
            if std::mem::replace(&mut seen[package.root as usize], true) {
                return Err(NupError::InvalidTable);
            }
            pending.push(package.root);
            let root_children = self.children(package.root).ok_or(NupError::InvalidTable)?;
            for section in [package.exefs, package.romfs].into_iter().flatten() {
                if !root_children.contains(&section) {
                    return Err(NupError::InvalidTable);
                }
            }
            if package.exefs.is_some() && package.exefs == package.romfs {
                return Err(NupError::InvalidTable);
            }
        }
        while let Some(directory) = pending.pop() {
            let mut previous = None;
            for &child in self.children(directory).ok_or(NupError::InvalidTable)? {
                let entry = self.entry(child).ok_or(NupError::InvalidTable)?;
                if entry.name.is_empty()
                    || previous.is_some_and(|name| name >= entry.name)
                    || std::mem::replace(&mut seen[child as usize], true)
                {
                    return Err(NupError::InvalidTable);
                }
                previous = Some(entry.name);
                if entry.size.is_none() {
                    pending.push(child);
                }
            }
        }
        if seen.contains(&false) {
            return Err(NupError::InvalidTable);
        }
        Ok(())
    }
}
