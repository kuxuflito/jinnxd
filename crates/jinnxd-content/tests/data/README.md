# Content test data

The tables were recorded from a reference implementation.

## NUP containers

`nup-bundle.nup` and `nup-update.nup` are derived from tables recorded from a
reference implementation. The recordings contain synthetic NSO/NPDM data, short
raw files, repeated-byte compressed files, empty files/directories, shared
extents, localized metadata, two bundled update versions and two add-on records
with the same title ID. The update container has no base and marks its update
standalone. Tests compare decoded content and reject malformed tables and
payloads.

`complete_nup_updates.py` rewrites both tables in place so that every update
carries a complete ExeFS and RomFS, as a console patch does: each update's
ExeFS has the base's `main.npdm` beside its own `main`, and its RomFS holds the
base's tree with the update's files in place. The base gains a `subsdk0`
module and a `removed` file that no update carries. Each NSO's data segment
is padded with zeros to 0x1000 bytes, so that NSO patches, whose offsets count
the 0x100-byte header, fall inside the module. Run
`python3 -I complete_nup_updates.py nup-bundle.nup nup-update.nup` in this
directory with Python 3.14 or later. On the recorded tables it produces the
files here, byte for byte with libzstd 1.5.7, since the script recompresses
the padded modules; on these files it changes nothing.
