"""Stage native UI distributions; validate payloads before creating an output, never replace one."""

import argparse
from collections.abc import Mapping, Sequence
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
BRAND = ROOT / "assets/brand"
# Notices of the runtimes linked statically into each platform's binary; the
# build environment supplies them.
RUST_NOTICES = ("Rust-COPYRIGHT-library.html", "Rust-MIT.txt", "Rust-Apache-2.0.txt")
RUNTIME_NOTICES = {"linux": ("GCC-copyright", *RUST_NOTICES),
                   "windows": ("Microsoft-CRT-LICENSE", "LLVM-LICENSE", *RUST_NOTICES)}
# The crate licences ci/crate_notices.py generates for the package's target,
# beside the hand-kept notices of third-party/.
CRATE_NOTICES = "third-party/crate-licenses.txt"


def ui_files() -> tuple[str, ...]:
    """All packaged UI files; startup checks only the manifest's runtime section."""
    lines = (ROOT / "assets/ui/required-files.txt").read_text(encoding="utf-8").splitlines()
    if "[runtime]" not in (line.strip() for line in lines):
        raise ValueError("UI required-files manifest has no runtime section")
    return tuple(line.strip() for line in lines
                 if line.strip() and not line.lstrip().startswith(("#", "[")))


UI_FILES = ui_files()


def validate_inputs(binary: Path, version: str) -> None:
    if not re.fullmatch(r"[0-9][A-Za-z0-9.+-]*", version):
        raise ValueError("version must be a filename-safe version beginning with a digit")
    if not binary.is_file() or binary.is_symlink():
        raise FileNotFoundError(binary)


def validate_native(libraries: Sequence[Path], notices: Sequence[Path], *, windows=False) -> None:
    reserved_windows = {"jinnxd.exe", "readme.md", "license.txt", "notice", "assets", "third-party", "build-info.json", "sha256sums"}
    for sources, reserved in ((libraries, reserved_windows if windows else set()), (notices, set())):
        names = set(reserved)
        for source in sources:
            if not source.is_file():
                raise FileNotFoundError(source)
            name = source.name.casefold() if windows else source.name
            if name in names:
                raise ValueError("native package name collision: " + source.name)
            names.add(name)


def validate_tree(root: Path, required: Sequence[str]) -> None:
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"Payload must be a real directory: {root}")
    for name in required:
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(path)
    seen = set()
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        if path.is_symlink() or any(c in relative for c in ("\\", ":", "\n", "\r")):
            raise ValueError(f"Unsafe payload path: {path}")
        if relative.casefold() in seen:
            raise ValueError(f"Case-insensitive payload collision: {path}")
        seen.add(relative.casefold())
        if path.is_file():
            with path.open("rb") as source:
                source.read(1)
        elif not path.is_dir():
            raise ValueError(f"Unsupported payload entry: {path}")


def parse_runtime_notices(entries: Sequence[str]) -> dict[str, Path]:
    """NAME=PATH arguments as package file name -> notice file."""
    notices = {}
    for entry in entries:
        name, separator, path = entry.partition("=")
        if not separator or not re.fullmatch(r"[A-Za-z0-9_.-]+", name) \
                or name.casefold() in {other.casefold() for other in notices}:
            raise ValueError("Runtime notices must be distinct NAME=PATH entries")
        notices[name] = Path(path)
    return notices


def validate_runtime(notices: Mapping[str, Path], platform: str) -> None:
    missing = [name for name in RUNTIME_NOTICES[platform] if name not in notices]
    if missing:
        raise ValueError("Missing static runtime notices: " + ", ".join(missing))
    for path in notices.values():
        if not path.is_file() or path.is_symlink():
            raise FileNotFoundError(path)
        if not path.stat().st_size:
            raise ValueError(f"Static runtime notice is empty: {path}")


def validate_crate_notices(path: Path) -> None:
    if not path.is_file() or path.is_symlink():
        raise FileNotFoundError(path)
    if not path.stat().st_size:
        raise ValueError(f"Crate notices are empty: {path}")


def copy_notices(destination: Path, crate_notices: Path, runtime_notices: Mapping[str, Path]) -> None:
    """The hand-kept notices, the generated crate notices and the static runtimes' notices."""
    shutil.copytree(ROOT / "third-party", destination / "third-party")
    shutil.copyfile(crate_notices, destination / CRATE_NOTICES)
    copy_runtime_notices(runtime_notices, destination / "third-party/runtime")


def copy_runtime_notices(notices: Mapping[str, Path], destination: Path) -> None:
    destination.mkdir(parents=True)
    for name, path in notices.items():
        shutil.copyfile(path, destination / name)


def build_info(version: str, source_commit: str | None) -> dict:
    dirty = None
    if source_commit is None:
        result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True)
        source_commit = result.stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, capture_output=True, text=True, check=True).stdout != ""
    if not re.fullmatch(r"[a-f0-9]{40,64}", source_commit):
        raise ValueError("Package provenance needs a full source commit")
    return {"version": version, "source_commit": source_commit, "source_dirty": dirty,
            "native_provenance": "third-party/NATIVE-UI.md"}


def provenance(documents: Path, information: dict) -> None:
    (documents / "build-info.json").write_text(json.dumps(information, indent=2) + "\n", encoding="utf-8")


def checksums(root: Path, output: Path) -> None:
    lines = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path != output:
            with path.open("rb") as source:
                digest = hashlib.file_digest(source, "sha256").hexdigest()
            lines.append(f"{digest}  {path.relative_to(root).as_posix()}\n")
    output.write_text("".join(lines), encoding="utf-8")


def stage_appdir(binary: Path, output: Path, version: str,
                 libraries: Sequence[Path] = (), library_notices: Sequence[Path] = (),
                 *, ui_assets: Path, crate_notices: Path, runtime_notices: Mapping[str, Path],
                 source_commit: str | None = None) -> None:
    validate_inputs(binary, version)
    validate_native(libraries, library_notices)
    validate_tree(ui_assets, UI_FILES)
    validate_crate_notices(crate_notices)
    validate_runtime(runtime_notices, "linux")
    information = build_info(version, source_commit)
    output.mkdir(parents=True, exist_ok=False)
    (output / "usr/bin").mkdir(parents=True)
    (output / "usr/lib").mkdir()
    documents = output / "usr/share/doc/jinnxd"
    documents.mkdir(parents=True)
    shutil.copy2(binary, output / "usr/bin/jinnxd")
    (output / "usr/bin/jinnxd").chmod(0o755)
    shutil.copytree(ui_assets, output / "usr/bin/assets/ui")
    for name in ("AppRun", "jinnxd.desktop"):
        shutil.copy2(ROOT / "distribution" / name, output / name)
    (output / "AppRun").chmod(0o755)
    stage_icons(output)
    for name in ("LICENSE.txt", "NOTICE", "README.md"):
        shutil.copy2(ROOT / name, documents / name)
    copy_notices(documents, crate_notices, runtime_notices)
    for library in libraries:
        shutil.copy2(library, output / "usr/lib" / library.name)
    if library_notices:
        native_notices = documents / "third-party/native"
        native_notices.mkdir(parents=True, exist_ok=True)
        for notice in library_notices:
            shutil.copy2(notice, native_notices / notice.name)
    provenance(documents, information)
    checksums(output, documents / "SHA256SUMS")


def stage_icons(appdir: Path) -> None:
    """The application icon: the scalable tile at the AppDir root, where
    AppImage tools read it, the tile with its rasters in the hicolor theme
    for desktop integration, and the 256-pixel raster as .DirIcon, which
    thumbnailers read as PNG."""
    icons = appdir / "usr/share/icons/hicolor"
    shutil.copytree(BRAND / "hicolor", icons)
    (icons / "scalable/apps").mkdir(parents=True)
    shutil.copy2(BRAND / "mark-tile.svg", icons / "scalable/apps/jinnxd.svg")
    shutil.copy2(BRAND / "mark-tile.svg", appdir / "jinnxd.svg")
    (appdir / ".DirIcon").symlink_to("usr/share/icons/hicolor/256x256/apps/jinnxd.png")


def windows_zip(binary: Path, output: Path, version: str,
                libraries: Sequence[Path] = (), library_notices: Sequence[Path] = (),
                *, ui_assets: Path, crate_notices: Path, runtime_notices: Mapping[str, Path],
                source_commit: str | None = None) -> None:
    validate_inputs(binary, version)
    validate_native(libraries, library_notices, windows=True)
    validate_tree(ui_assets, UI_FILES)
    validate_crate_notices(crate_notices)
    validate_runtime(runtime_notices, "windows")
    information = build_info(version, source_commit)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="windows-package-", dir=output.parent) as temporary:
        stage = Path(temporary) / "jinnxd"
        stage.mkdir()
        shutil.copy2(binary, stage / "jinnxd.exe")
        shutil.copytree(ui_assets, stage / "assets/ui")
        for library in libraries:
            shutil.copy2(library, stage / library.name)
        for name in ("LICENSE.txt", "NOTICE", "README.md"):
            shutil.copy2(ROOT / name, stage / name)
        copy_notices(stage, crate_notices, runtime_notices)
        if library_notices:
            native_notices = stage / "third-party/native"
            native_notices.mkdir(exist_ok=True)
            for notice in library_notices:
                shutil.copy2(notice, native_notices / notice.name)
        provenance(stage, information)
        checksums(stage, stage / "SHA256SUMS")
        with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(stage.rglob("*")):
                if path.is_file():
                    archive.write(path, "jinnxd/" + path.relative_to(stage).as_posix())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("appdir", "windows"))
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--source-commit", help="Full source revision when packaging outside a Git checkout")
    parser.add_argument("--ui-assets", type=Path, default=ROOT / "assets/ui")
    parser.add_argument("--crate-notices", type=Path, required=True, help="ci/crate_notices.py output")
    parser.add_argument("--runtime-notice", action="append", default=[], metavar="NAME=PATH")
    parser.add_argument("--library", type=Path, action="append", default=[])
    parser.add_argument("--library-notice", type=Path, action="append", default=[])
    args = parser.parse_args()
    payload = dict(ui_assets=args.ui_assets, crate_notices=args.crate_notices,
                   runtime_notices=parse_runtime_notices(args.runtime_notice), source_commit=args.source_commit)
    if args.kind == "appdir":
        stage_appdir(args.binary, args.output, args.version, args.library, args.library_notice, **payload)
    else:
        windows_zip(args.binary, args.output, args.version, args.library, args.library_notice, **payload)


if __name__ == "__main__":
    main()
