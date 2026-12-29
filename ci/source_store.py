"""Content-addressed store for the upstream files CI uses.

Each pinned file is kept once, at sha256/DIGEST below the store root, whatever
cache key or job needs it. `python3 ci/source_store.py fetch` is the only step
that contacts upstream; every build installs from the store offline.
"""

import argparse
import errno
import fcntl
import glob
import hashlib
import http.client
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from typing import NamedTuple
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = Path("/cache/sources")
DEFAULT_NATIVE_CACHE = Path("/cache/native")
# Two attempts with a pause between them: enough for a dropped connection,
# too few to hammer an upstream that is refusing us.
ATTEMPTS = 2
RETRY_DELAY_SECONDS = 30
DOWNLOAD_TIMEOUT_SECONDS = 60
# Per-key folders of ci/prepare-native.sh whose files are adopted into the
# store, relative to its native cache.
LEGACY_FOLDERS = ("*/*/native-ffmpeg/source", "*/*/packaging-tools")


class Source(NamedTuple):
    """A pinned upstream file: the name it is installed under, where it comes
    from, its digest and the permissions of its store entry."""
    name: str
    url: str
    sha256: str
    mode: int


class SourceUnavailable(RuntimeError):
    """The pinned file is not in the store and could not be put there."""


def ffmpeg_sources():
    pin = json.loads((ROOT / "ci/ffmpeg-source.json").read_text())
    archive = "ffmpeg-" + pin["version"] + ".tar.xz"
    return [Source(archive, pin["url"], pin["sha256"], 0o644),
            Source(archive + ".asc", pin["signature_url"], pin["signature_sha256"], 0o644)]


def dav1d_sources():
    """The dav1d release, its signature and the Meson release that builds it."""
    pin = json.loads((ROOT / "ci/dav1d-source.json").read_text())
    archive = "dav1d-" + pin["version"] + ".tar.xz"
    meson = pin["meson"]
    return [Source(archive, pin["url"], pin["sha256"], 0o644),
            Source(archive + ".asc", pin["signature_url"], pin["signature_sha256"], 0o644),
            Source("meson-" + meson["version"] + ".tar.gz", meson["url"], meson["sha256"], 0o644)]


def tool_sources():
    tools = json.loads((ROOT / "ci/tools.json").read_text())
    return [Source(name, tool["url"], tool["sha256"], 0o755) for name, tool in tools.items()]


def file_sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(url, stream):
    with urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response:
        shutil.copyfileobj(response, stream)


def seed_hint(entry):
    return f"To seed the store by hand, copy a file with that SHA-256 to {entry}"


class SourceStore:
    """`fetcher(url, stream)` writes the file at `url` into `stream`.
    `legacy_folders` lists glob patterns of directories whose files, matched
    by name, are adopted into the store before anything is downloaded."""

    def __init__(self, root, *, fetcher=download, legacy_folders=(),
                 retry_delay=RETRY_DELAY_SECONDS):
        self.root = Path(root)
        self.fetcher = fetcher
        self.legacy_folders = tuple(str(folder) for folder in legacy_folders)
        self.retry_delay = retry_delay

    def entry(self, sha256):
        return self.root / "sha256" / sha256

    def fetch(self, source):
        """Puts `source` in the store unless a verified entry is there:
        adopted from a legacy folder if one holds it, else downloaded."""
        entry = self.entry(source.sha256)
        entry.parent.mkdir(parents=True, exist_ok=True)
        with open(entry.with_name(source.sha256 + ".lock"), "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            # Only the lock holder writes partial files; any left are from a killed job.
            for partial in entry.parent.glob(source.sha256 + ".*.partial"):
                partial.unlink(missing_ok=True)
            if entry.exists() and file_sha256(entry) != source.sha256:
                entry.unlink()
            if not entry.exists() and not self._adopt(source):
                self._download(source)
            if entry.stat().st_mode & 0o777 != source.mode:
                entry.chmod(source.mode)

    def install(self, sha256, destination):
        """Places the store's entry for `sha256` at `destination`, which must
        not exist, without contacting upstream."""
        entry = self.entry(sha256)
        if not entry.exists():
            raise SourceUnavailable(
                f"sha256 {sha256} is missing from the source store; "
                f"python3 ci/source_store.py fetch fills it. {seed_hint(entry)}")
        if file_sha256(entry) != sha256:
            raise SourceUnavailable(f"the source store entry {entry} does not have its SHA-256; "
                                    "python3 ci/source_store.py fetch replaces it")
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(entry, destination)
        except OSError as error:
            if error.errno not in (errno.EXDEV, errno.EPERM, errno.EMLINK):
                raise
            shutil.copy2(entry, destination)

    def _adopt(self, source):
        for folder in self.legacy_folders:
            for candidate in sorted(glob.glob(os.path.join(folder, glob.escape(source.name)))):
                try:
                    with open(candidate, "rb") as stream:
                        self._fill(source, lambda partial: shutil.copyfileobj(stream, partial))
                except (OSError, ValueError):
                    continue
                print("Adopted", candidate, "into the source store as", source.sha256)
                return True
        return False

    def _download(self, source):
        for attempt in range(ATTEMPTS):
            if attempt:
                time.sleep(self.retry_delay)
            try:
                self._fill(source, lambda stream: self.fetcher(source.url, stream))
                print("Downloaded", source.url, "into the source store as", source.sha256)
                return
            except (OSError, http.client.HTTPException) as error:
                reason = f"{ATTEMPTS} attempts failed, the last with {error!r}"
            except ValueError as error:
                reason = str(error)
                break
        raise SourceUnavailable(f"could not download {source.url} (sha256 {source.sha256}): "
                                f"{reason}. {seed_hint(self.entry(source.sha256))}")

    def _fill(self, source, write):
        """Writes through `write` into a temporary file and moves it into place
        only when its digest is the pinned one."""
        entry = self.entry(source.sha256)
        descriptor, name = tempfile.mkstemp(dir=entry.parent, prefix=source.sha256 + ".",
                                            suffix=".partial")
        partial = Path(name)
        try:
            with os.fdopen(descriptor, "wb") as stream:
                write(stream)
            if file_sha256(partial) != source.sha256:
                raise ValueError("the file does not have the pinned SHA-256")
            partial.chmod(source.mode)
            partial.replace(entry)
        finally:
            partial.unlink(missing_ok=True)


def from_environment():
    """The store at JINNXD_CI_SOURCES, adopting legacy copies from the native
    cache at JINNXD_NATIVE_CACHE. The store must lie outside the native cache,
    whose cleanup removes whole folders."""
    root = Path(os.environ.get("JINNXD_CI_SOURCES") or DEFAULT_ROOT).resolve()
    native_cache = Path(os.environ.get("JINNXD_NATIVE_CACHE") or DEFAULT_NATIVE_CACHE).resolve()
    if root == native_cache or native_cache in root.parents:
        raise ValueError(f"the source store {root} must lie outside the native cache {native_cache}")
    return SourceStore(root, legacy_folders=[native_cache / folder for folder in LEGACY_FOLDERS])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fetch",))
    parser.parse_args()
    try:
        store = from_environment()
        for source in ffmpeg_sources() + dav1d_sources() + tool_sources():
            store.fetch(source)
            print("Verified", source.name)
    except (SourceUnavailable, ValueError, OSError) as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
