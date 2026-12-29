"""Pinned dav1d source acquisition, build recording and the package's dav1d
library and notices."""

import argparse
import json
from pathlib import Path
import re
import shutil

import source_store
from native_dependencies import digest, library_imports, require_notice_values, require_x86_64_elf

ROOT = Path(__file__).resolve().parents[1]
PIN = json.loads((ROOT / "ci/dav1d-source.json").read_text())
WINDOWS = "x86_64-pc-windows-msvc"
LINUX = "x86_64-unknown-linux-gnu"
# The library jinnxd-codec loads, per target, and what it may import.
# dav1d's Windows build names its DLL without the API major.
LIBRARIES = {WINDOWS: "dav1d.dll", LINUX: "libdav1d.so.7"}
IMPORTS = {WINDOWS: {"kernel32.dll"},
           LINUX: {"libc.so.6", "libm.so.6", "libpthread.so.0", "libdl.so.2"}}
NOTICES = ("dav1d-COPYING", "dav1d-x86inc-LICENSE", "dav1d-COPYRIGHTS", "dav1d-build.sh",
           "dav1d-build.json")
# Source directories for other architectures than x86-64: not compiled.
OTHER_ARCHITECTURES = {"arm", "loongarch", "ppc", "riscv"}
SOURCE_SUFFIXES = {".c", ".h", ".asm", ".S"}


def acquire(destination, store):
    if digest(ROOT / "ci/dav1d-release-key.asc") != PIN["key_sha256"]:
        raise ValueError("dav1d release key checksum mismatch")
    destination.mkdir(parents=True, exist_ok=True)
    for source in source_store.dav1d_sources():
        output = destination / source.name
        if not output.exists():
            store.install(source.sha256, output)
        if digest(output) != source.sha256:
            raise ValueError("cached dav1d source checksum mismatch")


def copyrights(source):
    """The distinct copyright lines of the sources compiled for x86-64."""
    files = [path for path in (source / "src").rglob("*") if path.suffix in SOURCE_SUFFIXES
             and path.relative_to(source / "src").parts[0] not in OTHER_ARCHITECTURES]
    files += (source / "include").rglob("*.h")
    pattern = re.compile(r"Copyright .*?(?=\s*\*?$)", re.M)
    return sorted({line for path in files for line in pattern.findall(path.read_text(errors="replace"))})


def x86inc_notice(source):
    """The x264 project's ISC notice heading x86inc.asm, which the assembly
    code is built on."""
    header = []
    for line in (source / "src/ext/x86/x86inc.asm").read_text().splitlines():
        if not line.startswith(";"):
            break
        header.append(line.lstrip(";*").removeprefix(" ").rstrip("*"))
    text = "\n".join(header).strip() + "\n"
    if "Permission to use, copy, modify, and/or distribute" not in text:
        raise ValueError("x86inc.asm no longer carries its ISC notice; review the dav1d notices")
    return text


def record(base, target):
    if target not in LIBRARIES:
        raise ValueError("unsupported dav1d target")
    require_notice_values(ROOT / "third-party/dav1d/NOTICE.md",
                          (PIN["version"], PIN["url"], PIN["sha256"], PIN["signer"], PIN["meson"]["version"]))
    windows = target == WINDOWS
    source = base / "source" / ("dav1d-" + PIN["version"])
    path = base / target / "prefix" / ("bin" if windows else "lib") / LIBRARIES[target]
    needed = library_imports(path, windows)
    unexpected = {name for name in needed if (name.casefold() if windows else name) not in IMPORTS[target]
                  and not re.fullmatch(r"(?:api|ext)-ms-[a-z0-9-]+\.dll", name.casefold())}
    if unexpected:
        raise ValueError("unexpected dav1d native dependency; review before bundling: " + repr(unexpected))
    if not windows:
        require_x86_64_elf(path)
    notices = base / target / "notices"
    if notices.exists():
        shutil.rmtree(notices)
    notices.mkdir()
    shutil.copy2(source / "COPYING", notices / "dav1d-COPYING")
    (notices / "dav1d-x86inc-LICENSE").write_text(x86inc_notice(source))
    (notices / "dav1d-COPYRIGHTS").write_text("\n".join(copyrights(source)) + "\n")
    shutil.copy2(ROOT / "ci/prepare-native-dav1d.sh", notices / "dav1d-build.sh")
    manifest = {"target": target, "source": PIN, "library": {
        "name": path.name, "path": str(path.relative_to(base)), "sha256": digest(path), "imports": needed}}
    (notices / "dav1d-build.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (base / target / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


def package_inputs(base, target):
    """The recorded library and its notices, checked against the pin and
    the recording: `(libraries, notices)`."""
    manifest = json.loads((base / target / "manifest.json").read_text())
    if manifest["target"] != target or manifest["source"] != PIN:
        raise ValueError("dav1d manifest target/source mismatch")
    library = manifest["library"]
    if library["name"] != LIBRARIES[target]:
        raise ValueError("dav1d manifest names another library")
    path = base / library["path"]
    if digest(path) != library["sha256"]:
        raise ValueError("dav1d library changed after native-output recording")
    notices = [base / target / "notices" / name for name in NOTICES]
    missing = [notice.name for notice in notices if not notice.is_file()]
    if missing:
        raise ValueError("dav1d bundle is missing notices: " + ", ".join(missing))
    return [path], notices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("acquire", "record", "pin"))
    parser.add_argument("base", type=Path, nargs="?")
    parser.add_argument("target", nargs="?")
    args = parser.parse_args()
    if args.action == "pin":
        # For ci/prepare-native-dav1d.sh.
        print(PIN["version"], PIN["meson"]["version"], PIN["signer"])
    elif args.action == "acquire":
        acquire(args.base, source_store.from_environment())
    else:
        record(args.base, args.target)


if __name__ == "__main__":
    main()
