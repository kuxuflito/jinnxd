# RmlUi test fonts

Shipping executable dependency inspection belongs to
`ci/native_dependencies.py`, shared by `ci/check_native.py` and
`ci/ffmpeg_bundle.py`. It checks ELF direct imports and rejects RPATH/RUNPATH;
on Windows it checks normal and delayed PE imports, allowing Windows API sets.

`assets/` holds the fonts and the SVG that `crates/jinnxd-rmlui/tests/document.rs`
renders; [fonts.md](assets/fonts.md) records their provenance.

Dependency inspection tests run with `python3 -m unittest discover -s ci/tests`.
