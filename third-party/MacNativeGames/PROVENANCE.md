# MacNativeGames host driver provenance

Source: [ly05010419/MacNativeGames](https://github.com/ly05010419/MacNativeGames),
commit `b75be8cfa704df3701e86130c8ced268e79d6b11`.

This is an inherited attribution through totk-pc-recomp at
`7a37fc3c346cd6f2b3c80637effb27b880ce817b`. Its `THIRD_PARTY_NOTICES.md` names
`games/totk/runtime/` and `games/totk/scripts/prepare_runtime.py` as source
locations, and identifies `NVN/names.txt` and the `NVN_EXTRA` names of
`totk_nvn_ext.c` as sources for `tools/gen_nvn_procs.py` and
`runtime/nvn_procs.inc`.

The same totk-pc-recomp notices attribute its NVN host object layouts, command
record format and NVN front end to d2r-mobile through MacNativeGames'
`games/totk/third_party/d2r_gfx` copy. That lineage is recorded in
[d2r-mobile provenance](../d2r-mobile/PROVENANCE.md).

jinnxd uses totk-pc-recomp's NVN declarations as an API reference. This
inherited attribution covers that reference's procedure-name and front-end
lineage; it does not identify individual declarations as derived from a
particular upstream file.

Copyright (c) 2026 MacNativeGames contributors

Under the MIT License in [LICENSE](LICENSE), copied verbatim from the project's
LICENSE at this commit.
