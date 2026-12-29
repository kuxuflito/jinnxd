# SavageWindRecomp host driver provenance

Source: [Revivedx/SavageWindRecomp](https://github.com/Revivedx/SavageWindRecomp), commit
`740b18025fe11ba03c117dbb56668db304b5043e`.

The host driver uses this project's NVN declarations as a reference for entry
names, argument shapes and enum values. The local code is in
`crates/jinnxd-nvn/src/`: `names.rs` and `entries.rs` name and dispatch the
entries; the entry handlers decode their arguments; `record.rs` describes
command arguments and pointed data; `formats.rs`, `sampler.rs` and `draw/`
interpret format, sampler and render-state enum values.

The host driver's command queue (`crates/jinnxd-vulkan/src/driver/queue.rs`) follows the design
of the project's recorder ring (`runtime/nvn/vulkan/record.c`): a byte ring of packets that one
thread writes and another runs in order. The local code is written for jinnxd; no code was
copied.

This attribution covers API declarations, not a copy of the project's renderer
or runtime. The local code does not record which individual declarations came
from which reference. The game's object layouts, release facts and command
memory charges are outside this attribution.

Copyright (c) 2026 Revivedx and the Savage Wind Recomp contributors
Copyright (c) 2026 Peiikai (LAS Recomp, on which this project is built)

Under the MIT License in [LICENSE](LICENSE), copied verbatim from the project's
LICENSE at this commit.
