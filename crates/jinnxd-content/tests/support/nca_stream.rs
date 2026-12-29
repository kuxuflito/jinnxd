use jinnxd_content::nca::NcaError;
use std::io::{Read, Seek, SeekFrom};

/// Reads through the public stream boundary, leaving its cursor after the read.
pub fn read_range<R: Read + Seek>(
    reader: &mut R,
    offset: u64,
    destination: &mut [u8],
) -> Result<(), NcaError> {
    reader
        .seek(SeekFrom::Start(offset))
        .and_then(|_| reader.read_exact(destination))
        .map_err(|error| {
            if error.get_ref().is_some_and(|inner| inner.is::<NcaError>()) {
                *error.into_inner().unwrap().downcast::<NcaError>().unwrap()
            } else {
                NcaError::Io(error)
            }
        })
}
