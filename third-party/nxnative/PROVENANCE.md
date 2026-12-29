# nxnative host driver provenance

Source: [seedds/nxnative](https://github.com/seedds/nxnative),
commit `d5b380b3a80495609c2e751bb994911a638935ad`.

This is an inherited attribution through totk-pc-recomp at
`7a37fc3c346cd6f2b3c80637effb27b880ce817b`. Its `THIRD_PARTY_NOTICES.md`
identifies nxnative as d2r-mobile's successor and attributes texture view
depth-stencil mode bits, the stencil-view rule, `Downsample` and indirect draw
and dispatch records to its NVN front end. It names `dm/gfx/nvn/hle_nvn.c`,
`nvn_obj.h` and `nvn_mtl.m` as sources for totk-pc-recomp's `runtime/nvn_obj.h`,
`runtime/nvn_ext.c`, `runtime/nvn_api_cmd.c` and `runtime/vk_exec_draw.c`.

jinnxd uses totk-pc-recomp's NVN declarations as an API reference. This notice
retains that reference's inherited attribution; it does not assign individual
jinnxd declarations to an upstream file.

Copyright (c) 2026 jhaizhou

Under the MIT License in [LICENSE](LICENSE), copied verbatim from the project's
LICENSE at this commit.
