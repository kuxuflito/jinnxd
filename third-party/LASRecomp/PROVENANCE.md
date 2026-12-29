# LASRecomp host driver provenance

Source: [peiikai/LASRecomp](https://github.com/peiikai/LASRecomp), commit
`579fdad6d736c8fbf1d21943593731eb926b6659`.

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

Copyright (c) 2026 Peiikai

Under the MIT License in [LICENSE](LICENSE), copied verbatim from the project's
LICENSE at this commit.
