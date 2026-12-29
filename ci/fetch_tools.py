"""Install the checksum-pinned AppImage tools from the source store."""

import argparse
import hashlib
from pathlib import Path

import source_store


def install_tool(expected_sha256: str, destination: Path, store, *, offline=False) -> None:
    if destination.exists():
        with destination.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected_sha256:
            raise ValueError("cached tool checksum mismatch: " + destination.name)
        return
    if offline:
        raise FileNotFoundError("Missing verified offline tool: " + str(destination))
    store.install(expected_sha256, destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--directory", type=Path, default=root / "target/packaging-tools")
    args = parser.parse_args()
    store = source_store.from_environment()
    for tool in source_store.tool_sources():
        install_tool(tool.sha256, args.directory / tool.name, store, offline=args.offline)
        print("Verified", tool.name)


if __name__ == "__main__":
    main()
