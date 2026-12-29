use super::invalid;
use std::{cell::RefCell, io, sync::Arc};

pub(super) const SESSION_LEVEL: i32 = 3;
pub(super) const COMPACTION_LEVEL: i32 = 9;
const DICTIONARY_CAPACITY: usize = 112640;
const MAX_DICTIONARY_RECORD: usize = 1 << 20;

struct Compressor {
    context: zstd::bulk::Compressor<'static>,
    level: i32,
    dictionary: Option<Arc<[u8]>>,
}
struct Decompressor {
    context: zstd::bulk::Decompressor<'static>,
    dictionary: Option<Arc<[u8]>>,
}
thread_local! {
    static COMPRESSOR: RefCell<Option<Compressor>> = const { RefCell::new(None) };
    static DECOMPRESSOR: RefCell<Option<Decompressor>> = const { RefCell::new(None) };
}
fn same(left: &Option<Arc<[u8]>>, right: Option<&Arc<[u8]>>) -> bool {
    match (left, right) {
        (None, None) => true,
        (Some(left), Some(right)) => Arc::ptr_eq(left, right),
        _ => false,
    }
}
pub(super) fn compress(
    payload: &[u8],
    level: i32,
    dictionary: Option<&Arc<[u8]>>,
) -> io::Result<(Vec<u8>, u8)> {
    let dictionary = dictionary.filter(|_| payload.len() <= MAX_DICTIONARY_RECORD);
    COMPRESSOR.with_borrow_mut(|cached| {
        if cached.as_ref().is_none_or(|cached| cached.level != level) {
            let mut context = zstd::bulk::Compressor::new(level)?;
            context.include_checksum(true)?;
            *cached = Some(Compressor {
                context,
                level,
                dictionary: None,
            });
        }
        let cached = cached.as_mut().unwrap();
        if !same(&cached.dictionary, dictionary) {
            cached
                .context
                .set_dictionary(level, dictionary.map_or(&[], |bytes| &**bytes))?;
            cached.dictionary = dictionary.cloned();
        }
        Ok((
            cached.context.compress(payload)?,
            if dictionary.is_some() { 2 } else { 1 },
        ))
    })
}
pub(super) fn decompress(
    packed: &[u8],
    length: usize,
    codec: u8,
    dictionary: Option<&Arc<[u8]>>,
) -> io::Result<Vec<u8>> {
    let dictionary = match codec {
        1 => None,
        2 if dictionary.is_some() => dictionary,
        _ => return Err(invalid("unsupported translation cache codec")),
    };
    DECOMPRESSOR.with_borrow_mut(|cached| {
        let result = (|| {
            if cached.is_none() {
                *cached = Some(Decompressor {
                    context: zstd::bulk::Decompressor::new()?,
                    dictionary: None,
                });
            }
            let cached = cached.as_mut().unwrap();
            if !same(&cached.dictionary, dictionary) {
                cached
                    .context
                    .set_dictionary(dictionary.map_or(&[], |bytes| &**bytes))?;
                cached.dictionary = dictionary.cloned();
            }
            let payload = cached.context.decompress(packed, length)?;
            if payload.len() != length {
                return Err(invalid("translation cache payload length differs"));
            }
            Ok(payload)
        })();
        if result.is_err() {
            *cached = None;
        }
        result
    })
}
pub(super) fn train(samples: &[Vec<u8>]) -> Option<Arc<[u8]>> {
    if samples.len() < 100 {
        return None;
    }
    zstd::dict::from_samples(samples, DICTIONARY_CAPACITY)
        .ok()
        .map(Into::into)
}
