"""The release distribution: one package per platform and CPU variant
(cpu-variants.toml), one FFmpeg source sidecar per platform, and SHA256SUMS."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tomllib
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]
PACKAGE_SUFFIXES = {"linux": ".AppImage", "windows": ".zip"}


class Variant(NamedTuple):
    cpu: str
    fits: str


VARIANTS = tuple(Variant(**entry) for entry in
                 tomllib.loads((ROOT / "ci/cpu-variants.toml").read_text())["variant"])
DEFAULT_CPU = "x86-64-v3"
DEFAULT_VARIANTS = tuple(variant for variant in VARIANTS if variant.cpu == DEFAULT_CPU)
if len(DEFAULT_VARIANTS) != 1:
    raise ValueError(f"ci/cpu-variants.toml must list {DEFAULT_CPU} exactly once")
TARGET_SCOPES = {"default": DEFAULT_VARIANTS, "release": VARIANTS}


def variants_for(scope: str) -> tuple[Variant, ...]:
    if scope not in TARGET_SCOPES:
        raise ValueError(f"unsupported target scope: {scope}")
    return TARGET_SCOPES[scope]


def workspace_version() -> str:
    return tomllib.loads((ROOT / "Cargo.toml").read_text())["workspace"]["package"]["version"]


def package_name(version: str, platform: str, cpu: str) -> str:
    return f"jinnxd-{version}-{platform}-{cpu}{PACKAGE_SUFFIXES[platform]}"


def sidecar_name(platform: str) -> str:
    ffmpeg = json.loads((ROOT / "ci/ffmpeg-source.json").read_text())["version"]
    return f"ffmpeg-{ffmpeg}-{platform}-x86_64-source.zip"


def package_targets(scope: str = "default") -> list[dict[str, str | bool]]:
    """One job per platform/CPU; the first CPU owns its platform's source upload."""
    variants = variants_for(scope)
    return [{"platform": platform, "cpu": variant.cpu, "sidecar": variant == variants[0]}
            for platform in PACKAGE_SUFFIXES for variant in variants]


def asset_names(version: str, scope: str = "default") -> list[str]:
    """Every file a distribution carries besides SHA256SUMS."""
    variants = variants_for(scope)
    return [*(package_name(version, platform, variant.cpu) for platform in PACKAGE_SUFFIXES for variant in variants),
            *(sidecar_name(platform) for platform in PACKAGE_SUFFIXES)]


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def collect(artifacts: Path, prefix: str, directory: Path, version: str, scope: str = "default") -> None:
    """Collect every target package and exactly one source sidecar per platform."""
    directory.mkdir(parents=True, exist_ok=True)
    for target in package_targets(scope):
        platform = target["platform"]
        source = artifacts / f"{prefix}-{platform}-{target['cpu']}"
        package, sidecar = package_name(version, platform, target["cpu"]), sidecar_name(platform)
        present = {path.name for path in source.iterdir()} if source.is_dir() else set()
        expected = {package, sidecar} if target["sidecar"] else {package}
        if present != expected:
            raise ValueError(f"artifact {source.name} holds {sorted(present)}, expected {sorted(expected)}")
        shutil.move(source / package, directory / package)
        if target["sidecar"]:
            shutil.move(source / sidecar, directory / sidecar)


def write_checksums(directory: Path, version: str, scope: str = "default") -> None:
    """Write DIRECTORY/SHA256SUMS only when it holds exactly the expected distribution assets."""
    expected = asset_names(version, scope)
    present = {path.name for path in directory.iterdir()}
    if present != set(expected):
        raise ValueError(f"release assets missing: {sorted(set(expected) - present)}, "
                         f"unexpected: {sorted(present - set(expected))}")
    (directory / "SHA256SUMS").write_text(
        "".join(f"{digest(directory / name)}  {name}\n" for name in expected), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    name = commands.add_parser("package-name", help="the file name of one package")
    name.add_argument("platform", choices=PACKAGE_SUFFIXES)
    name.add_argument("cpu", choices=[variant.cpu for variant in VARIANTS])
    targets = commands.add_parser("package-targets", help="the package jobs' platform and CPU pairs as JSON")
    targets.add_argument("--scope", choices=tuple(TARGET_SCOPES), default="default")
    commands.add_parser("version", help="the workspace release version")
    sidecar = commands.add_parser("sidecar-name", help="the platform's FFmpeg source filename")
    sidecar.add_argument("platform", choices=PACKAGE_SUFFIXES)
    gather = commands.add_parser("collect", help="move every target's package out of its downloaded artifact")
    gather.add_argument("--scope", choices=tuple(TARGET_SCOPES), default="default")
    gather.add_argument("artifacts", type=Path, help="directory holding one subdirectory per artifact")
    gather.add_argument("prefix", help="artifact name before -PLATFORM-CPU")
    gather.add_argument("directory", type=Path)
    checksums = commands.add_parser("checksums", help="write SHA256SUMS for a complete distribution")
    checksums.add_argument("--scope", choices=tuple(TARGET_SCOPES), default="default")
    checksums.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.command == "package-name":
        print(package_name(workspace_version(), args.platform, args.cpu))
    elif args.command == "package-targets":
        print(json.dumps(package_targets(args.scope), separators=(",", ":")))
    elif args.command == "version":
        print(workspace_version())
    elif args.command == "sidecar-name":
        print(sidecar_name(args.platform))
    elif args.command == "collect":
        collect(args.artifacts, args.prefix, args.directory, workspace_version(), args.scope)
    else:
        write_checksums(args.directory, workspace_version(), args.scope)


if __name__ == "__main__":
    main()
