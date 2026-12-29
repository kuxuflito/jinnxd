#!/usr/bin/env python3
"""Compile pinned IANA data into the guest's 64-bit TZif format."""

import argparse
import hashlib
from pathlib import Path
import struct
import shutil
import subprocess
import tarfile
import urllib.request

VERSION = "2026f"
SOURCES = {
    "tzcode": "5a18da01393679ef2559214dc687563f7f3d05691f6f58b7fbc0166f3e796cd6",
    "tzdata": "01b4a91cec5167ed48c11e8ab78f2048cead78ce94b0cafcad0ae8c5a3044d3d",
}
REGIONS = (
    "africa", "antarctica", "asia", "australasia", "europe", "northamerica",
    "southamerica", "etcetera", "backward", "factory",
)
ROOT = Path(__file__).resolve().parents[2]


def compile_zones(directory: Path, fetch: bool) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    build = directory / "build"
    build.mkdir(exist_ok=True)
    for kind, digest in SOURCES.items():
        filename = f"{kind}{VERSION}.tar.gz"
        source = directory / filename
        if not source.exists() and fetch:
            url = f"https://data.iana.org/time-zones/releases/{filename}"
            with urllib.request.urlopen(url, timeout=60) as response:
                source.write_bytes(response.read(4 * 1024 * 1024))
        if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
            raise ValueError(f"source checksum differs: {filename}")
        with tarfile.open(source) as archive:
            archive.extractall(build, filter="data")
    subprocess.run(["make", "-B", "-C", str(build), "-j2", "zic"], check=True)
    output = directory / "zoneinfo"
    if output.exists():
        shutil.rmtree(output)
    subprocess.run(
        [str(build / "zic"), "-b", "slim", "-d", str(output),
         *(str(build / region) for region in REGIONS)], check=True,
    )
    return output


def guest_rule(path: Path) -> bytes:
    data = path.read_bytes()
    if data[:4] != b"TZif" or data[4:5] not in (b"2", b"3", b"4"):
        raise ValueError(f"not a 64-bit TZif file: {path}")
    gmt, std, leaps, times, types, chars = struct.unpack_from(">6I", data, 20)
    offset = 44 + times * 5 + types * 6 + chars + leaps * 8 + std + gmt
    data = data[offset:]
    if data[:4] != b"TZif":
        raise ValueError(f"missing 64-bit header: {path}")
    gmt, std, leaps, times, types, chars = struct.unpack_from(">6I", data, 20)
    if not (leaps == 0 and times < 1000 and 0 < types < 128 and 0 < chars < 50
            and std == gmt and std in (0, types)):
        raise ValueError(f"rule exceeds guest limits: {path}")
    end = 44 + times * 9 + types * 6 + chars + std + gmt
    if not (end <= len(data) and len(data) - end <= 256):
        raise ValueError(f"invalid rule or footer length: {path}")
    return data


def partition(files: list[tuple[str, bytes]]) -> bytes:
    names = bytearray()
    entries = bytearray()
    payload = bytearray()
    for name, data in files:
        entries.extend(struct.pack("<QQII", len(payload), len(data), len(names), 0))
        names.extend(name.encode("ascii") + b"\0")
        payload.extend(data)
    return struct.pack("<4sIII", b"PFS0", len(files), len(names), 0) + entries + names + payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, default=ROOT / "target/timezone-source")
    parser.add_argument("--output", type=Path, default=ROOT / "assets/timezone/timezones.pfs")
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    zones = compile_zones(args.sources.resolve(), args.fetch)
    names = sorted(path.relative_to(zones).as_posix() for path in zones.rglob("*") if path.is_file())
    names.remove("UTC")
    names.insert(0, "UTC")
    if any(len(name.encode("ascii")) >= 36 for name in names):
        raise ValueError("location exceeds the guest LocationName field")
    files = [("binaryList.txt", ("\n".join(names) + "\n").encode("ascii"))]
    files.append(("version.dat", f"IANA-{VERSION}".encode("ascii").ljust(16, b"\0")))
    files.extend((f"zoneinfo/{name}", guest_rule(zones / name)) for name in names)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(partition(files))
    print(f"IANA {VERSION}: {len(names)} locations, {args.output.stat().st_size} bytes")


if __name__ == "__main__":
    main()
