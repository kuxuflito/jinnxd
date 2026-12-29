#!/usr/bin/env python3
"""Vendor the pinned RmlUi, FreeType, LunaSVG and PlutoVG sources and their notices.

`update ARCHIVES` replaces each source's vendor directory with the kept files of
its verified archive, then writes its notice directory under third-party/.
`check [--archives ARCHIVES]` reports notice directories that differ from the
vendored sources and, given the archives, vendored files that differ from them.
The archives are the files named in sources.json, downloaded from their pinned
URLs. Python standard library only.
"""

import argparse
import fnmatch
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = Path(__file__).resolve().parent / "sources.json"


class VendorError(RuntimeError):
    pass


def safe_relative(name):
    """Reject names that can escape or alias paths across platforms."""
    path = PurePosixPath(name)
    if (not name or path.is_absolute() or "\\" in name or ":" in name
            or "\x00" in name or ".." in path.parts or not path.parts):
        raise VendorError(f"Unsafe relative path: {name!r}")
    return path


def load_manifest():
    manifest = json.loads(MANIFEST.read_text())
    if manifest.get("schema") != 2:
        raise VendorError("Expected source manifest schema 2")
    for name, source in manifest["sources"].items():
        if not source["url"].startswith("https://") or not re.fullmatch(r"[0-9a-f]{64}", source["sha256"]):
            raise VendorError(f"Source {name} needs a pinned HTTPS URL and SHA256")
        if len(safe_relative(source["archive"]).parts) != 1:
            raise VendorError(f"Archive name must be a filename: {name}")
        for key, parent in (("vendor", "vendor"), ("notices", "third-party")):
            path = safe_relative(source[key])
            if len(path.parts) != 2 or path.parts[0] != parent:
                raise VendorError(f"Source {name} {key} must be a directory directly under {parent}/")
        for path in [*source["keep"], *source["licenses"], *(e["path"] for e in source.get("license_excerpts", []))]:
            safe_relative(path)
        outputs = {path.casefold() for path in source["licenses"]}
        for excerpt in source.get("license_excerpts", []):
            first, last = excerpt["lines"]
            if not isinstance(first, int) or not isinstance(last, int) or first < 1 or last < first:
                raise VendorError(f"Invalid license excerpt line bounds for {name}")
            output = str(safe_relative(excerpt["output"])).casefold()
            if output in outputs:
                raise VendorError(f"Duplicate notice output for {name}: {output}")
            outputs.add(output)
    return manifest


def verify_archive(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise VendorError(f"SHA256 mismatch for {path}: expected {expected}, got {digest.hexdigest()}")


def extract_archive(archive, destination):
    """Extract one archive root, rejecting links, special files and collisions."""
    with tarfile.open(archive, "r:*") as source:
        members = source.getmembers()
        if not members:
            raise VendorError(f"Empty source archive: {archive}")
        root = None
        seen = set()
        validated = []
        for member in members:
            path = safe_relative(member.name)
            root = root or path.parts[0]
            if path.parts[0] != root:
                raise VendorError(f"Source archive has multiple roots: {archive}")
            if not member.isdir() and not member.isfile():
                raise VendorError(f"Unsupported archive member: {member.name}")
            if len(path.parts) == 1:
                if not member.isdir():
                    raise VendorError(f"Archive root must be a directory: {member.name}")
                continue
            relative = PurePosixPath(*path.parts[1:])
            if str(relative).casefold() in seen:
                raise VendorError(f"Duplicate archive path: {relative}")
            seen.add(str(relative).casefold())
            validated.append((member, relative))
        destination.mkdir(parents=True, exist_ok=False)
        for member, relative in validated:
            output = destination.joinpath(*relative.parts)
            if member.isdir():
                output.mkdir(parents=True, exist_ok=True)
            else:
                output.parent.mkdir(parents=True, exist_ok=True)
                with source.extractfile(member) as input_file, output.open("wb") as output_file:
                    shutil.copyfileobj(input_file, output_file)


def kept_files(tree, source, omit):
    """Relative path -> file for the kept paths of an extracted tree; build-system
    files named by `omit` are left out of kept directories."""
    files = {}
    for kept in source["keep"]:
        path = tree / kept
        if path.is_file():
            files[kept] = path
        elif path.is_dir():
            for file in sorted(path.rglob("*")):
                if file.is_file() and not any(fnmatch.fnmatchcase(file.name, pattern) for pattern in omit):
                    files[file.relative_to(tree).as_posix()] = file
        else:
            raise VendorError(f"Kept path missing from the archive: {kept}")
    return files


def notices(vendored, source):
    """Relative path -> bytes of a source's license files and notice excerpts."""
    result = {}
    for license_path in source["licenses"]:
        path = vendored / license_path
        if not path.is_file():
            raise VendorError(f"License file missing from the vendored source: {path}")
        result[license_path] = path.read_bytes()
    for excerpt in source.get("license_excerpts", []):
        path = vendored / excerpt["path"]
        if not path.is_file():
            raise VendorError(f"Notice source missing from the vendored source: {path}")
        lines = path.read_bytes().splitlines(keepends=True)
        first, last = excerpt["lines"]
        if last > len(lines):
            raise VendorError(f"License excerpt outside source line bounds: {path}")
        notice = b"".join(lines[first - 1:last])
        if not notice.strip():
            raise VendorError(f"Empty license excerpt: {path}")
        result[excerpt["output"]] = notice
    return result


def tree_contents(directory):
    if not directory.is_dir():
        return {}
    return {path.relative_to(directory).as_posix(): path.read_bytes()
            for path in sorted(directory.rglob("*")) if path.is_file()}


def write_tree(directory, contents):
    if directory.exists():
        shutil.rmtree(directory)
    for relative, data in contents.items():
        path = directory / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def differences(directory, expected):
    actual = tree_contents(directory)
    return sorted(f"{directory}/{name}" for name in actual.keys() | expected.keys()
                  if actual.get(name) != expected.get(name))


def archive_contents(archives, name, source, omit, temporary):
    archive = archives / source["archive"]
    if not archive.is_file():
        raise VendorError(f"Missing archive {archive}; download {source['url']}")
    verify_archive(archive, source["sha256"])
    tree = Path(temporary) / name
    extract_archive(archive, tree)
    return {relative: path.read_bytes() for relative, path in kept_files(tree, source, omit).items()}


def update(root, manifest, archives):
    with tempfile.TemporaryDirectory(prefix="rmlui-vendor-") as temporary:
        # Verify and select every source before replacing any vendored tree.
        contents = {name: archive_contents(archives, name, source, manifest["omit"], temporary)
                    for name, source in manifest["sources"].items()}
    for name, source in manifest["sources"].items():
        write_tree(root / source["vendor"], contents[name])
        write_tree(root / source["notices"], notices(root / source["vendor"], source))


def check(root, manifest, archives=None):
    found = []
    with tempfile.TemporaryDirectory(prefix="rmlui-vendor-") as temporary:
        for name, source in manifest["sources"].items():
            if archives is not None:
                expected = archive_contents(archives, name, source, manifest["omit"], temporary)
                found += differences(root / source["vendor"], expected)
            found += differences(root / source["notices"], notices(root / source["vendor"], source))
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("update").add_argument("archives", type=Path)
    actions.add_parser("check").add_argument("--archives", type=Path)
    args = parser.parse_args()
    manifest = load_manifest()
    if args.action == "update":
        update(ROOT, manifest, args.archives)
        return 0
    found = check(ROOT, manifest, args.archives)
    for path in found:
        print(f"differs: {path}", file=sys.stderr)
    return 1 if found else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (VendorError, OSError, ValueError, KeyError, tarfile.TarError) as error:
        print(f"error: {error}", file=sys.stderr)
        sys.exit(2)
