# totk-pc-recomp host driver provenance

Source: [valentderah/totk-pc-recomp](https://github.com/valentderah/totk-pc-recomp), commit
`7a37fc3c346cd6f2b3c80637effb27b880ce817b`.

The host driver uses this project's NVN declarations as a reference for entry
names, argument shapes and enum values. The local code is in
`crates/jinnxd-nvn/src/`: `names.rs` and `entries.rs` name and dispatch the
entries; the entry handlers decode their arguments; `record.rs` describes
command arguments and pointed data; `formats.rs`, `sampler.rs` and `draw/`
interpret format, sampler and render-state enum values.

This attribution covers API declarations, not a copy of the project's renderer
or runtime. The local code does not record which individual declarations came
from which reference. The game's object layouts, release facts and command
memory charges are outside this attribution.

Copyright (c) 2026 Valiantsin Dzerakh

Under the MIT License in [LICENSE](LICENSE), copied verbatim from the project's
LICENSE at this commit.

Its README and `THIRD_PARTY_NOTICES.md` identify these inherited sources:

- MacNativeGames at `b75be8cfa704df3701e86130c8ced268e79d6b11`: the NVN
  procedure-name list, from `NVN/names.txt` and the `NVN_EXTRA` names of
  `totk_nvn_ext.c` into `tools/gen_nvn_procs.py` and `runtime/nvn_procs.inc`.
- d2r-mobile at `53e7c5bb9ca3ea53e2160005be8fbe920cd9cb53`, through that
  MacNativeGames revision's `games/totk/third_party/d2r_gfx` copy: NVN host
  object layouts, command record format and NVN front end.
- nxnative at `d5b380b3a80495609c2e751bb994911a638935ad`: the NVN front end's
  texture view depth-stencil mode bits, stencil-view rule, `Downsample` and
  indirect draw and dispatch records.

Their MIT licences and provenance are retained in
[MacNativeGames](../MacNativeGames/PROVENANCE.md),
[d2r-mobile](../d2r-mobile/PROVENANCE.md) and
[nxnative](../nxnative/PROVENANCE.md). These are inherited notices for the API
reference; they do not establish jinnxd's object layouts or command format.
