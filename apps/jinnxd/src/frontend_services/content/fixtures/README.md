# Synthetic content packages

These packages contain generated metadata and marker bytes only, with no game assets or production keys. They exercise decoded update/DLC discovery and persisted selection behavior through the real content loader.

The layouts come from the package helpers in `crates/jinnxd-catalog/tests/support/mod.rs`:

- `base.nsp`: `app_package(APP, 0, 0x31, "1.0")`, where `APP = 0x0100000012340000`.
- `bundle.nsp`: unpack the PFS entries of `patch_package(APP, 0, 0x72, "2.0", true)`, append `(format!("{}.nca", hex(7)), nca(APP + 0x1001, 5, &[(0, true, rom("payload", b"DLC"))]))`, then package the entries with `pfs`.

Each NCA header uses the synthetic `header_key` of 32 bytes equal to `0x41`. The header encryption follows the helper's AES-XTS convention: six 512-byte sectors with each sector number supplied as a big-endian 128-bit tweak input. The payloads use the helper's generated PFS/RomFS structures and SHA-256 integrity trees. The base NSO marker/build ID is `0x31`; the patch marker/build ID is `0x72`.

The packages were produced by a Python translation of those helpers, using AES-ECB primitives for the XTS block/tweak operations because the synthetic key has equal halves. Tests consume the packages and assert decoded behavior, rather than comparing their encoded bytes.
