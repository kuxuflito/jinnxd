# LibHac provenance

The LibHac-derived code in jinnxd comes from the `Ryujinx.LibHac` package
`0.21.0-alpha.133+9f3a2cff`, upstream commit
`9f3a2cff862c324e08079a18bd60ba2d35815975`. The package's `.nuspec` records
that commit, the repository `https://git.ryujinx.app/ryubing/libhac.git`, the
MIT license and copyright © 2018–2025 Alex Barney. Ryubing at
`475615f0431b4995b03c930c5089d20f6f3570e0` references this package version.

## Source archive

The [Software Heritage revision API](https://archive.softwareheritage.org/api/1/revision/9f3a2cff862c324e08079a18bd60ba2d35815975/)
identifies a nonsynthetic Git revision with ID
`9f3a2cff862c324e08079a18bd60ba2d35815975`, parent
`514f47d49fcdee09cbe12239c29fbc81f25af60b`, and directory
`cc13154772ff075b11cbfda57234ca205170fa82`. The archive root is
`swh:1:dir:cc13154772ff075b11cbfda57234ca205170fa82`.

An archive of that directory can be requested through the
[Software Heritage vault](https://archive.softwareheritage.org/api/1/vault/flat/swh:1:dir:cc13154772ff075b11cbfda57234ca205170fa82/).
Verify the revision-to-directory mapping before using an archive. These IDs
establish provenance; they are not regression-test expectations.

## Licensing

The source [LICENSE](LICENSE) is retained in full. It includes LibHac's MIT
notice (Alex Barney), hactool's ISC notice (SciresM) and XTSSharp's BSD-style
notice (Gareth Lennox). Five crates carry LibHac-derived material, so their
distribution retains that notice:

- `jinnxd-catalog` follows LibHac's firmware package walk, which yields a
  split NCA directory before recursing into it.
- `jinnxd-content` translates loader behaviour, and carries LibHac's encrypted
  master-key generation vectors (`crates/jinnxd-content/src/keys_vectors.rs`).
- `jinnxd-filesystem` follows LibHac's save data handling: the extra-data
  record, save meta files and thumbnails, save-index attribute ordering,
  multi-commit context files, and the open-directory mode check.
- `jinnxd-mods` builds modded RomFS images with LibHac's RomFS builder
  layout (`crates/jinnxd-mods/src/romfs.rs`): entry order, the entry name
  hash, the bucket table size and bucket-chain ordering.
- `jinnxd-services` carries LibHac's result name table
  (`crates/jinnxd-services/src/result_names.rs`, `FILESYSTEM`), which names result
  codes in log messages. It is generated from this revision's
  `build/CodeGen/result_modules.csv`, `result_namespaces.csv` and
  `results.csv`, with the `ResultLibHac` name prefix changed to
  `ResultFilesystem` for local log messages. The table retains the package's
  numeric codes. The crate also follows LibHac's application save-management
  client and server initialization order. Its BCAT launch-ID publication follows
  Ryubing's loader and `LibHacIReader` adapter, and its save-owner access policy
  follows LibHac with the BCAT program and client permissions configured by
  Ryubing at commit `475615f04` (`crates/jinnxd-services/src/network/bcat/`).

None of them vendors LibHac's managed implementation or the XTS cryptography
implementation.

The Ryujinx and Ryubing MIT notice is reproduced in [NOTICE](../../NOTICE).
