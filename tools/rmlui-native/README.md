# Vendored RmlUi dependencies

`jinnxd-rmlui`'s build script compiles RmlUi, FreeType, LunaSVG and PlutoVG
from `vendor/rmlui`, `vendor/freetype`, `vendor/lunasvg` and `vendor/plutovg`
([sources and options](../../third-party/NATIVE-UI.md)). `sources.json` pins
each upstream archive by URL and SHA-256 and lists the paths kept from it; build
system files (`omit`) are left out of kept directories. It also names each
source's license files and notice excerpts, which `vendor.py` writes to the
source's `third-party/` directory.

To change a pin, download the archives named in `sources.json` from their URLs
into one directory, update the URL and hash, then run from the repository root:

```sh
python3 -I tools/rmlui-native/vendor.py update ARCHIVES
```

`update` verifies every archive and selects its kept files before it replaces
any vendored tree or notice directory. Archive extraction rejects absolute
paths, `..`, links, special files and paths that differ only in case.

```sh
python3 -I tools/rmlui-native/vendor.py check [--archives ARCHIVES]
```

`check` lists notice files that differ from the vendored sources and, given the
archives, vendored files that differ from the pinned archives; it exits with
status 1 when it finds any.

Run the tests with `python3 -m unittest discover -s tools/rmlui-native/tests`.
