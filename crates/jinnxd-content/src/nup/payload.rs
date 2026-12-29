use super::*;
use std::io::BufReader;

const COPY_BUFFER_SIZE: usize = 64 << 10;
const MAX_WINDOW_LOG: u32 = 27;
const ZSTD_HEADER_SIZE: usize = 18;

/// Streams exactly `size` decoded bytes of a file record into `destination`.
pub(super) fn copy(
    reader: &mut (impl Read + Seek),
    size: u64,
    extent: Range<u64>,
    codec: u8,
    destination: &mut dyn Write,
) -> Result<()> {
    reader.seek(SeekFrom::Start(extent.start))?;
    if codec == 0 {
        return copy_exact(&mut reader.take(size), size, destination);
    }
    let mut header = [0; ZSTD_HEADER_SIZE];
    let count = header.len().min((extent.end - extent.start) as usize);
    reader.read_exact(&mut header[..count])?;
    // A frame may omit its content size: a streaming compressor writes the
    // field only when the size is known up front. The record's size is
    // checked against the decoded length either way.
    if header[..4] != [0x28, 0xb5, 0x2f, 0xfd]
        || zstd::zstd_safe::get_frame_content_size(&header[..count])
            .map_err(|_| NupError::InvalidCompression)?
            .is_some_and(|declared| declared != size)
    {
        return Err(NupError::InvalidCompression);
    }
    reader.seek(SeekFrom::Start(extent.start))?;
    let source = BufReader::with_capacity(COPY_BUFFER_SIZE, reader.take(extent.end - extent.start));
    let mut decoder = zstd::stream::read::Decoder::with_buffer(source)?.single_frame();
    decoder.window_log_max(MAX_WINDOW_LOG)?;
    // A frame that ends before the record's size is corrupt data, not an
    // I/O fault: the stored extent lies inside the archive.
    copy_exact(&mut decoder, size, destination).map_err(|error| match error {
        NupError::Io(error) if error.kind() == io::ErrorKind::UnexpectedEof => {
            NupError::InvalidCompression
        }
        error => error,
    })?;
    let source = decoder.finish();
    if !source.buffer().is_empty() || source.get_ref().limit() != 0 {
        return Err(NupError::InvalidCompression);
    }
    Ok(())
}
/// Writes `size` bytes and checks that the source ends there. The destination
/// is asked for no more than `size` bytes, so a vector reserved to `size`
/// never grows.
fn copy_exact(reader: &mut dyn Read, size: u64, destination: &mut dyn Write) -> Result<()> {
    let mut buffer = [0; COPY_BUFFER_SIZE];
    let mut remaining = size;
    while remaining != 0 {
        let count = remaining.min(buffer.len() as u64) as usize;
        reader.read_exact(&mut buffer[..count])?;
        destination.write_all(&buffer[..count])?;
        remaining -= count as u64;
    }
    if reader.read(&mut buffer[..1])? != 0 {
        return Err(NupError::InvalidCompression);
    }
    Ok(())
}

/// Hashes the bytes its destination accepts.
pub(super) struct Hashed<'a> {
    pub hash: Sha256,
    pub destination: &'a mut dyn Write,
}
impl Write for Hashed<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let count = self.destination.write(bytes)?;
        self.hash.update(&bytes[..count]);
        Ok(count)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.destination.flush()
    }
}
