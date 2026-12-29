"""Pinned FFmpeg source acquisition and actual native-output accounting."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import zipfile

import package
import native_dependencies
from native_dependencies import digest, library_imports
import release_assets
import source_store

ROOT = Path(__file__).resolve().parents[1]
PIN = json.loads((ROOT / "ci/ffmpeg-source.json").read_text())
WINDOWS = "x86_64-pc-windows-msvc"
LINUX = "x86_64-unknown-linux-gnu"
# Decoder runtimes loaded by the shipping executable, per target.
FFMPEG_LIBRARIES = {WINDOWS: ("avcodec-60.dll", "avutil-58.dll"),
                    LINUX: ("libavcodec.so.60", "libavutil.so.58")}
LINUX_SYSTEM = {"libc.so.6", "libm.so.6", "libpthread.so.0", "libdl.so.2", "librt.so.1"}
WINDOWS_SYSTEM = {"kernel32.dll", "user32.dll", "advapi32.dll", "bcrypt.dll",
                  "ws2_32.dll", "ntdll.dll", "ole32.dll", "shell32.dll", "secur32.dll", "psapi.dll"}

# Imports of the shipping Windows executable, in addition to the decoder DLLs.
# check_native.py and the package step both check against this one list.
WINDOWS_APPLICATION_SYSTEM = WINDOWS_SYSTEM | {
    "combase.dll", "mmdevapi.dll",
    "oleaut32.dll", "pdh.dll", "powrprof.dll", "userenv.dll", "winmm.dll",
    "bcryptprimitives.dll", "crypt32.dll", "iphlpapi.dll", "gdi32.dll",
    "imm32.dll", "setupapi.dll", "version.dll",
}
# Libraries the shipping Linux executable imports from the host besides the C
# runtime. ALSA stays the host's: its configuration and plugins, which route
# sound to the host's sound server, are found through the library's own build
# paths, so a library from another distribution finds no output device.
LINUX_APPLICATION_HOST = ("libasound.so.2",)


def linux_application_baseline(bundled):
    """Imports the shipping Linux executable may have: the C runtime, the host
    libraries above and the `bundled` libraries in the package's usr/lib.
    check_native.py and the package step both check against it."""
    names = (*LINUX_APPLICATION_HOST, *bundled)
    return re.compile(r"(?:" + native_dependencies.LINUX_BASELINE.pattern.removesuffix(r"\Z")
                      + "".join("|" + re.escape(name) for name in names) + r")\Z")


def acquire(destination, store):
    if digest(ROOT / "ci/ffmpeg-release-key.asc") != PIN["key_sha256"]:
        raise ValueError("FFmpeg release key checksum mismatch")
    destination.mkdir(parents=True, exist_ok=True)
    for source in source_store.ffmpeg_sources():
        output = destination / source.name
        if not output.exists():
            store.install(source.sha256, output)
        if digest(output) != source.sha256:
            raise ValueError("cached FFmpeg source checksum mismatch")


def record(base, target):
    windows = target == WINDOWS
    if target not in FFMPEG_LIBRARIES:
        raise ValueError("unsupported FFmpeg target")
    native_dependencies.require_notice_values(ROOT / "third-party/ffmpeg/NOTICE.md",
                                              (PIN["version"], PIN["url"], PIN["sha256"], PIN["signer"]))
    build = base / target / "build"
    prefix = base / target / "prefix"
    source = base / "source" / ("ffmpeg-" + PIN["version"])
    directory = prefix / ("bin" if windows else "lib")
    names = list(FFMPEG_LIBRARIES[target])
    system = WINDOWS_SYSTEM if windows else LINUX_SYSTEM
    notice_dir = base / target / "notices"
    if notice_dir.exists():
        shutil.rmtree(notice_dir)
    notice_dir.mkdir()
    libraries = []
    for name in names:
        path = directory / name
        needed = library_imports(path, windows)
        unknown = {item.casefold() if windows else item for item in needed
                   if (item.casefold() if windows else item) not in system | {n.casefold() for n in names}}
        if unknown:
            raise ValueError("unexpected FFmpeg native dependency; review before bundling: " + repr(unknown))
        if not windows:
            native_dependencies.require_x86_64_elf(path)
        libraries.append({"name": name, "path": str(path.relative_to(base)), "sha256": digest(path), "imports": needed})
    config = (build / "config.h").read_text()
    license_match = re.search(r'^#define FFMPEG_LICENSE "([^"]+)"', config, re.M)
    if not license_match or license_match[1] != "LGPL version 2.1 or later":
        raise ValueError("unexpected actual FFmpeg configuration license; review output")
    for name in ("LICENSE.md", "COPYING.LGPLv2.1", "COPYING.LGPLv3", "COPYING.GPLv2", "COPYING.GPLv3"):
        shutil.copy2(source / name, notice_dir / ("FFmpeg-" + name))
    for src, name in ((build / "config.h", "FFmpeg-config.h"),
                      (build / "ffbuild/config.mak", "FFmpeg-config.mak"),
                      (ROOT / "ci/prepare-native-ffmpeg.sh", "FFmpeg-build.sh")):
        shutil.copy2(src, notice_dir / name)
    manifest = {"target": target, "source": PIN, "configuration_license": license_match[1],
                "libraries": libraries, "source_archive": "source/ffmpeg-" + PIN["version"] + ".tar.xz"}
    (notice_dir / "FFmpeg-build.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (base / target / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


def package_bundle(base, target, binary, output, version, source_output=None,
                   *, ui_assets, crate_notices, runtime_notices, other_libraries=(), other_notices=()):
    """Packages the binary with the recorded FFmpeg libraries and the
    `other_libraries` and `other_notices` of other native components, and
    writes the FFmpeg source sidecar."""
    manifest = json.loads((base / target / "manifest.json").read_text())
    if manifest["target"] != target or manifest["source"] != PIN:
        raise ValueError("FFmpeg manifest target/source mismatch")
    expected = set(FFMPEG_LIBRARIES[target])
    if {entry["name"] for entry in manifest["libraries"]} != expected:
        raise ValueError("FFmpeg manifest omits a required runtime library")
    libraries = []
    for entry in manifest["libraries"]:
        path = base / entry["path"]
        if digest(path) != entry["sha256"]:
            raise ValueError("FFmpeg binary changed after native-output recording")
        libraries.append(path)
    notices = base / target / "notices"
    required = {"FFmpeg-LICENSE.md", "FFmpeg-COPYING.LGPLv2.1", "FFmpeg-build.json",
                "FFmpeg-config.h", "FFmpeg-config.mak", "FFmpeg-build.sh"}
    if not required <= {path.name for path in notices.iterdir() if path.is_file()}:
        raise ValueError("FFmpeg bundle is missing source/configuration/license notices")
    archive = base / manifest["source_archive"]
    if digest(archive) != PIN["sha256"]:
        raise ValueError("FFmpeg source sidecar checksum mismatch")
    if output.exists():
        raise FileExistsError(output)
    notice_files = [*sorted(notices.iterdir()), *other_notices]
    libraries += other_libraries
    package.validate_inputs(binary, version)
    windows = target == WINDOWS
    package.validate_native(libraries, notice_files, windows=windows)
    platform = "windows" if windows else "linux"
    source_name = release_assets.sidecar_name(platform)
    sidecar = source_output or output.parent / source_name
    if sidecar.name != source_name:
        raise ValueError("source sidecar filename does not identify the package platform")
    recipe = ["ci/prepare-native-ffmpeg.sh", "ci/ffmpeg_bundle.py", "ci/package.py",
              "ci/source_store.py", "ci/native_dependencies.py", "ci/release_assets.py",
              "ci/cpu-variants.toml", "assets/ui/required-files.txt",
              "ci/ffmpeg-source.json", "ci/ffmpeg-release-key.asc"]
    members = {"source/" + archive.name: archive, "source/" + archive.name + ".asc": archive.with_name(archive.name + ".asc"),
               **{name: ROOT / name for name in recipe}}
    # Check every input before creating either final output, including cached source bundles.
    input_paths = [binary, *libraries, *notice_files, *members.values()]
    destinations = [output.resolve(), sidecar.resolve()]
    if destinations[0] == destinations[1] or any(
            first in second.parents for first, second in (destinations, destinations[::-1])):
        raise ValueError("package and source sidecar destinations collide")
    for path in input_paths:
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.resolve() in destinations or any(
                destination.exists() and destination.samefile(path) for destination in (output, sidecar)):
            raise ValueError("package destination collides with an input")
    expected_members = {name: digest(path) for name, path in members.items()}
    if expected_members["source/" + archive.name + ".asc"] != PIN["signature_sha256"]:
        raise ValueError("FFmpeg source signature checksum mismatch")
    if expected_members["ci/ffmpeg-release-key.asc"] != PIN["key_sha256"]:
        raise ValueError("FFmpeg release key checksum mismatch")
    existing_sidecar = sidecar.exists()
    if existing_sidecar:
        with zipfile.ZipFile(sidecar) as source:
            if set(source.namelist()) != set(members) or len(source.namelist()) != len(members):
                raise ValueError("existing source sidecar has incomplete or duplicate membership")
            for name, expected_digest in expected_members.items():
                with source.open(name) as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != expected_digest:
                        raise ValueError("existing source sidecar does not match this build recipe")
    output.parent.mkdir(parents=True, exist_ok=True)
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    # Stage both artifacts first. A copy/ZIP failure must leave the final names retryable.
    with tempfile.TemporaryDirectory(prefix=".native-package-", dir=output.parent) as package_temp, \
         tempfile.TemporaryDirectory(prefix=".native-source-", dir=sidecar.parent) as source_temp:
        staged_package = Path(package_temp) / output.name
        staged_source = Path(source_temp) / sidecar.name
        # The same allow-lists and rules as check_native.py.
        native_dependencies.inspect_dependencies(
            binary, target, windows_baseline=WINDOWS_APPLICATION_SYSTEM | {path.name.casefold() for path in libraries},
            linux_baseline=linux_application_baseline(path.name for path in libraries))
        record = {"target": target, "binary_sha256": digest(binary), "imports": library_imports(binary, windows)}
        if not windows:
            versions = subprocess.check_output(["readelf", "--version-info", str(binary)], text=True)
            record["symbol_version_needs"] = versions.partition("Version needs section")[2]
        application_notice = Path(package_temp) / "jinnxd-native.json"
        application_notice.write_text(json.dumps(record, indent=2) + "\n")
        package_notices = [*notice_files, application_notice]
        if windows:
            package.windows_zip(binary, staged_package, version, libraries, package_notices,
                                ui_assets=ui_assets, crate_notices=crate_notices, runtime_notices=runtime_notices)
        else:
            package.stage_appdir(binary, staged_package, version, libraries, package_notices,
                                 ui_assets=ui_assets, crate_notices=crate_notices, runtime_notices=runtime_notices)
        if not existing_sidecar:
            with zipfile.ZipFile(staged_source, "x", compression=zipfile.ZIP_STORED) as source:
                for name, path in members.items():
                    source.write(path, name)
        published_source = False
        reserved_directory = False
        try:
            if not existing_sidecar:
                os.link(staged_source, sidecar)  # Atomic and refuses to replace an existing file.
                published_source = True
            if staged_package.is_file():
                os.link(staged_package, output)
            else:
                output.mkdir(exist_ok=False)
                reserved_directory = True
                staged_package.replace(output)
                reserved_directory = False
        except BaseException:
            if published_source:
                sidecar.unlink()
            if reserved_directory:
                output.rmdir()
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("acquire", "record", "package"))
    parser.add_argument("base", type=Path)
    parser.add_argument("target", nargs="?")
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--version")
    parser.add_argument("--source-output", type=Path)
    parser.add_argument("--ui-assets", type=Path, default=ROOT / "assets/ui")
    parser.add_argument("--crate-notices", type=Path, help="ci/crate_notices.py output")
    parser.add_argument("--dav1d", type=Path, help="ci/prepare-native-dav1d.sh output")
    parser.add_argument("--runtime-notice", action="append", default=[], metavar="NAME=PATH")
    args = parser.parse_args()
    if args.action == "acquire":
        acquire(args.base, source_store.from_environment())
    elif args.action == "record":
        record(args.base, args.target)
    else:
        if None in (args.binary, args.output, args.version, args.crate_notices, args.dav1d):
            parser.error("package requires --binary, --output, --version, --crate-notices and --dav1d")
        # Imported here: the FFmpeg source sidecar's recipe rebuilds FFmpeg
        # without dav1d's files.
        import dav1d_bundle
        dav1d_libraries, dav1d_notices = dav1d_bundle.package_inputs(args.dav1d, args.target)
        package_bundle(args.base, args.target, args.binary, args.output, args.version,
                       args.source_output,
                       ui_assets=args.ui_assets, crate_notices=args.crate_notices,
                       runtime_notices=package.parse_runtime_notices(args.runtime_notice),
                       other_libraries=dav1d_libraries, other_notices=dav1d_notices)


if __name__ == "__main__":
    main()
