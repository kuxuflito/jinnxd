# Local ruzstd changes

This directory contains the crates.io `ruzstd` 0.8.3 package, upstream commit
`1c7aafb8e668f9ea2f44e6155bb7429e2442a3c1`, from
https://github.com/KillingSpark/zstd-rs. The upstream MIT license is retained
in LICENSE. The workspace manifest patches crates.io `ruzstd` with this
directory, so every jinnxd crate builds this one copy.

The local changes add ZBIC, the Zstandard variant that compresses NSO
segments of Switch executables from system version 22.0.0 on. ZBIC differs
from Zstandard in the frame magic number (`ZBIC`, 0x4349425A) and in the
encoding of every FSE table description; everything else is unchanged.

- `decoding::FrameFormat` selects Zstandard or ZBIC.
  `FrameDecoder::with_format` builds a decoder that accepts only that
  format's magic number; `FrameDecoder::new` is the Zstandard decoder.
- `FSETable` records the format and reads ZBIC descriptions with
  `fse/zbic_description.rs`. The literal length, offset and match length
  tables and the FSE table of compressed Huffman weights take the format
  from the decoder that owns them. ZBIC dictionaries are not supported:
  `Dictionary::decode_dict` reads Zstandard tables only, and a ZBIC decoder
  fails a frame that names a dictionary, and `force_dict`, with
  `FrameDecoderError::UnsupportedDictionary`. NSO segments use no dictionary.
- The Huffman weight reader passes the FSE description only the compressed
  weight bytes that the header byte declares, not the rest of the literals
  section. A ZBIC description must be shorter than the space available to it,
  and for weights that space is the declared size. Valid Zstandard data never
  reads past it, so standard frames decode as before.
- The manifest declares an empty workspace so the package does not join
  jinnxd's.

The published package omits the upstream test corpus. The crate's tests run
with `decodecorpus_files/`, `dict_tests/` and `fuzz/` copied from the same
upstream commit into a copy of this directory.

Remove the changes when an upstream release decodes ZBIC.
