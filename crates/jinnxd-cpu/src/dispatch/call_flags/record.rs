//! CBF2 version 2 records. All counts are checked against input bytes before allocation.
use super::{Snapshot, Violation};
use std::{io, path::Path};
use xxhash_rust::xxh3::xxh3_128;
const MAGIC: u32 = 0x3246_4243;
const FORMAT: u32 = 2;
fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}
fn count(out: &mut Vec<u8>, value: usize) -> io::Result<()> {
    out.extend_from_slice(
        &i32::try_from(value)
            .map_err(|_| invalid("record count overflow"))?
            .to_le_bytes(),
    );
    Ok(())
}
fn var(out: &mut Vec<u8>, mut value: u64) {
    while value >= 0x80 {
        out.push(value as u8 | 0x80);
        value >>= 7;
    }
    out.push(value as u8);
}
fn address(out: &mut Vec<u8>, value: u64, previous: &mut u64) -> io::Result<()> {
    if value & 3 != 0 || value < *previous {
        return Err(invalid("unaligned or unsorted address"));
    }
    var(out, (value - *previous) >> 2);
    *previous = value;
    Ok(())
}
fn addresses(out: &mut Vec<u8>, values: &[u64]) -> io::Result<()> {
    count(out, values.len())?;
    let mut previous = 0;
    for &value in values {
        address(out, value, &mut previous)?;
    }
    Ok(())
}
fn payload(snapshot: &Snapshot) -> io::Result<Vec<u8>> {
    let mut out = Vec::new();
    for values in [
        &snapshot.sync_calls,
        &snapshot.sync_returns,
        &snapshot.reading_calls,
        &snapshot.sync_region,
    ] {
        addresses(&mut out, values)?;
    }
    count(&mut out, snapshot.coverage.len())?;
    for range in &snapshot.coverage {
        out.extend_from_slice(&range.start.to_le_bytes());
        out.extend_from_slice(&range.end.to_le_bytes());
    }
    addresses(&mut out, &snapshot.arrivals)?;
    count(&mut out, snapshot.stale_indirect.len())?;
    let mut previous = 0;
    for &(pc, is_ip) in &snapshot.stale_indirect {
        address(&mut out, pc, &mut previous)?;
        out.push(u8::from(is_ip));
    }
    count(&mut out, snapshot.stale_branches.len())?;
    previous = 0;
    for &(target, source) in &snapshot.stale_branches {
        address(&mut out, target, &mut previous)?;
        if source & 3 != 0 {
            return Err(invalid("unaligned branch source"));
        }
        let distance = (source.wrapping_sub(target) as i64) / 4;
        var(&mut out, ((distance << 1) ^ (distance >> 63)) as u64);
    }
    count(&mut out, snapshot.stale_pages.len())?;
    previous = 0;
    for (index, &(page, bits)) in snapshot.stale_pages.iter().enumerate() {
        if index != 0 && page <= previous {
            return Err(invalid("unsorted stale page"));
        }
        var(&mut out, page - previous);
        previous = page;
        let mask = bits.iter().enumerate().fold(0u16, |mask, (index, &word)| {
            mask | (u16::from(word != 0) << index)
        });
        out.extend_from_slice(&mask.to_le_bytes());
        for word in bits {
            if word != 0 {
                out.extend_from_slice(&word.to_le_bytes());
            }
        }
    }
    count(&mut out, snapshot.assumed_dead.len())?;
    for v in &snapshot.assumed_dead {
        let length = u32::try_from(v.kind.len()).map_err(|_| invalid("string length overflow"))?;
        if length > i32::MAX as u32 {
            return Err(invalid("string length overflow"));
        }
        var(&mut out, u64::from(length));
        out.extend_from_slice(v.kind.as_bytes());
        for value in [v.start, v.reader, v.site] {
            out.extend_from_slice(&value.to_le_bytes());
        }
    }
    Ok(out)
}
pub fn serialize(
    version: u32,
    ranges: &[(u64, u64)],
    text_hash: u128,
    armed: bool,
    snapshot: &Snapshot,
) -> io::Result<Vec<u8>> {
    let payload = payload(snapshot)?;
    let mut out = Vec::new();
    out.extend_from_slice(&MAGIC.to_le_bytes());
    out.extend_from_slice(&FORMAT.to_le_bytes());
    out.push(1);
    out.extend_from_slice(&version.to_le_bytes());
    count(&mut out, ranges.len())?;
    for &(address, size) in ranges {
        out.extend_from_slice(&address.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
    }
    out.extend_from_slice(&text_hash.to_le_bytes());
    out.push(u8::from(armed));
    count(&mut out, payload.len())?;
    let header_hash = xxh3_128(&out);
    out.extend_from_slice(&header_hash.to_le_bytes());
    out.extend_from_slice(&payload);
    out.extend_from_slice(&xxh3_128(&payload).to_le_bytes());
    Ok(out)
}
struct Reader<'a> {
    bytes: &'a [u8],
    position: usize,
}
impl<'a> Reader<'a> {
    fn take(&mut self, size: usize) -> io::Result<&'a [u8]> {
        let end = self
            .position
            .checked_add(size)
            .ok_or_else(|| invalid("truncated"))?;
        let bytes = self
            .bytes
            .get(self.position..end)
            .ok_or_else(|| invalid("truncated"))?;
        self.position = end;
        Ok(bytes)
    }
    fn u8(&mut self) -> io::Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> io::Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn u128(&mut self) -> io::Result<u128> {
        Ok(u128::from_le_bytes(self.take(16)?.try_into().unwrap()))
    }
    fn count(&mut self, item_size: usize) -> io::Result<usize> {
        let count = self.u32()? as i32;
        if count < 0 || count as usize > (self.bytes.len() - self.position) / item_size {
            return Err(invalid("count past end"));
        }
        Ok(count as usize)
    }
    fn var(&mut self) -> io::Result<u64> {
        let mut value = 0;
        for shift in (0..63).step_by(7) {
            let byte = self.u8()?;
            value |= u64::from(byte & 0x7f) << shift;
            if byte & 0x80 == 0 {
                return Ok(value);
            }
        }
        let last = self.u8()?;
        if last > 1 {
            return Err(invalid("malformed variable integer"));
        }
        Ok(value | (u64::from(last) << 63))
    }
    fn address(&mut self, previous: &mut u64) -> io::Result<u64> {
        let delta = self.var()?;
        if delta > (u64::MAX - *previous) >> 2 {
            return Err(invalid("address delta overflow"));
        }
        *previous += delta << 2;
        Ok(*previous)
    }
    fn addresses(&mut self) -> io::Result<Vec<u64>> {
        let count = self.count(1)?;
        let mut previous = 0;
        (0..count).map(|_| self.address(&mut previous)).collect()
    }
    fn string(&mut self) -> io::Result<String> {
        let mut length = 0u32;
        for shift in (0..35).step_by(7) {
            let byte = self.u8()?;
            length |= u32::from(byte & 0x7f).wrapping_shl(shift);
            if byte & 0x80 == 0 {
                if length > i32::MAX as u32 {
                    return Err(invalid("string length overflow"));
                }
                // Malformed UTF-8 decodes with replacement characters.
                return Ok(String::from_utf8_lossy(self.take(length as usize)?).into_owned());
            }
        }
        Err(invalid("malformed string length"))
    }
}
fn parse_payload(bytes: &[u8]) -> io::Result<Snapshot> {
    let mut reader = Reader { bytes, position: 0 };
    let mut snapshot = Snapshot {
        sync_calls: reader.addresses()?,
        sync_returns: reader.addresses()?,
        reading_calls: reader.addresses()?,
        sync_region: reader.addresses()?,
        ..Default::default()
    };
    let count = reader.count(16)?;
    for _ in 0..count {
        snapshot.coverage.push(reader.u64()?..reader.u64()?);
    }
    snapshot.arrivals = reader.addresses()?;
    let count = reader.count(2)?;
    let mut previous = 0;
    for _ in 0..count {
        snapshot
            .stale_indirect
            .push((reader.address(&mut previous)?, reader.u8()? != 0));
    }
    let count = reader.count(2)?;
    previous = 0;
    for _ in 0..count {
        let target = reader.address(&mut previous)?;
        let zigzag = reader.var()?;
        let distance = ((zigzag >> 1) as i64) ^ -((zigzag & 1) as i64);
        snapshot.stale_branches.push((
            target,
            target.wrapping_add((distance as u64).wrapping_mul(4)),
        ));
    }
    let count = reader.count(3)?;
    previous = 0;
    for index in 0..count {
        let delta = reader.var()?;
        if (index != 0 && delta == 0) || delta > u64::MAX - previous {
            return Err(invalid("stale page delta overflow"));
        }
        let page = previous + delta;
        previous = page;
        let mask = reader.u16()?;
        let mut bits = [0; 16];
        for (index, word) in bits.iter_mut().enumerate() {
            if mask & (1 << index) != 0 {
                *word = reader.u64()?;
            }
        }
        snapshot.stale_pages.push((page, bits));
    }
    let count = reader.count(25)?;
    for _ in 0..count {
        snapshot.assumed_dead.push(Violation {
            kind: reader.string()?,
            start: reader.u64()?,
            reader: reader.u64()?,
            site: reader.u64()?,
        });
    }
    if reader.position != bytes.len() {
        return Err(invalid("unread payload bytes"));
    }
    Ok(snapshot)
}
pub fn parse(
    bytes: &[u8],
    version: u32,
    ranges: &[(u64, u64)],
    text_hash: u128,
) -> io::Result<(bool, Snapshot)> {
    let mut reader = Reader { bytes, position: 0 };
    if reader.u32()? != MAGIC {
        return Err(invalid("bad magic"));
    }
    if reader.u32()? != FORMAT {
        return Err(invalid("format version"));
    }
    if reader.u8()? != 1 {
        return Err(invalid("mode"));
    }
    if reader.u32()? != version {
        return Err(invalid("runtime version"));
    }
    let count = reader.count(16)?;
    let mut recorded = Vec::with_capacity(count);
    for _ in 0..count {
        recorded.push((reader.u64()?, reader.u64()?));
    }
    let recorded_text = reader.u128()?;
    let armed = reader.u8()? != 0;
    let payload_length = reader.u32()? as i32;
    let header_end = reader.position;
    if reader.u128()? != xxh3_128(&bytes[..header_end]) {
        return Err(invalid("header hash mismatch"));
    }
    if recorded != ranges {
        return Err(invalid("text ranges differ"));
    }
    if recorded_text != text_hash {
        return Err(invalid("text hash differs"));
    }
    if payload_length < 0 {
        return Err(invalid("negative payload length"));
    }
    let payload = reader.take(payload_length as usize)?;
    if reader.u128()? != xxh3_128(payload) {
        return Err(invalid("payload hash mismatch"));
    }
    if reader.position != bytes.len() {
        return Err(invalid("bytes after payload"));
    }
    Ok((armed, parse_payload(payload)?))
}
pub fn read(
    path: &Path,
    version: u32,
    ranges: &[(u64, u64)],
    text_hash: u128,
) -> io::Result<(bool, Snapshot)> {
    parse(&std::fs::read(path)?, version, ranges, text_hash)
}
pub fn write(
    path: &Path,
    version: u32,
    ranges: &[(u64, u64)],
    text_hash: u128,
    armed: bool,
    snapshot: &Snapshot,
) -> io::Result<()> {
    let bytes = serialize(version, ranges, text_hash, armed, snapshot)?;
    let mut temporary = path.as_os_str().to_os_string();
    temporary.push(format!(".{}.tmp", std::process::id()));
    let result = std::fs::write(&temporary, bytes).and_then(|_| std::fs::rename(&temporary, path));
    if result.is_err() {
        // The write error is the result; a leftover temporary file is harmless.
        drop(std::fs::remove_file(&temporary));
    }
    result
}

/// XXH3-128 of successive 1 MiB text-piece digests in registration order. GuestMemory owns
/// concurrent read semantics. Copying into one reusable piece avoids forming an immutable Rust
/// slice over writable native guest memory. Unmapped page segments contribute zeros.
pub fn hash_text(
    memory: &dyn jinnxd_memory::GuestMemory,
    ranges: &[(u64, u64)],
) -> io::Result<u128> {
    const PIECE: usize = 1 << 20;
    let mut scratch = vec![0; PIECE];
    let mut digests = Vec::new();
    for &(address, size) in ranges {
        let end = address.saturating_add(size);
        let mut va = address;
        while va < end {
            let length = (end - va).min(PIECE as u64) as usize;
            let piece_end = va + length as u64;
            let bytes = &mut scratch[..length];
            if memory
                .mapped_size(va, length as u64)
                .ok_or_else(|| invalid("mapped query unavailable"))?
                == length as u64
            {
                memory
                    .read(va, bytes)
                    .map_err(|error| io::Error::other(error.to_string()))?;
            } else {
                let mut current = va;
                while current < piece_end {
                    let next = ((current & !0xfff).saturating_add(0x1000)).min(piece_end);
                    let offset = (current - va) as usize;
                    let size = (next - current) as usize;
                    if memory
                        .mapped_size(current, 1)
                        .ok_or_else(|| invalid("mapped query unavailable"))?
                        != 0
                    {
                        memory
                            .read(current, &mut bytes[offset..offset + size])
                            .map_err(|error| io::Error::other(error.to_string()))?;
                    } else {
                        bytes[offset..offset + size].fill(0);
                    }
                    current = next;
                }
            }
            digests.extend_from_slice(&xxh3_128(bytes).to_le_bytes());
            va = piece_end;
        }
    }
    Ok(xxh3_128(&digests))
}
