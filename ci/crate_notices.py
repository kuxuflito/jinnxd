"""Generate the crate licence notices of one package target with cargo-about,
then check them against the crates Cargo resolves for that target."""

import argparse
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
APPLICATION = "jinnxd"
# The crate list under "Applies to:" in about.hbs, one indented
# "name version" line per crate, closed by a rule.
CRATE_LIST = re.compile(r"^Applies to:\n((?:    \S+ \S+\n)+)-+$", re.MULTILINE)
# A package line of `cargo tree --format {p}`: name, version, then an optional
# source path and duplicate marker.
TREE_LINE = re.compile(r"^(\S+) v(\S+)", re.MULTILINE)
# Upstream crate archives omit these copyright notices from their licence files.
# Version keys require a new notice review when either dependency is upgraded.
SUPPLEMENTAL_NOTICES = {
    ("bcdec_rs", "0.2.0"): "third-party/bcdec_rs-0.2.0/LICENSE",
    ("oozextract", "0.5.7"): "third-party/oozextract-0.5.7/NOTICE.txt",
    ("texture2ddecoder", "0.1.2"): "third-party/texture2ddecoder-0.1.2-FP16.txt",
}


def generate(target: str, output: Path) -> None:
    """Render about.hbs for the application's default features on TARGET.
    Cargo stays offline: the build fetched every crate before packaging."""
    subprocess.run(["cargo", "about", "generate", "--frozen", "--fail",
                    "--config", str(ROOT / "about.toml"),
                    "--manifest-path", str(ROOT / "apps" / APPLICATION / "Cargo.toml"),
                    "--target", target, "--output-file", str(output), str(ROOT / "about.hbs")],
                   check=True, cwd=ROOT)


def shipped_crates(target: str) -> dict[tuple[str, str], Path]:
    """Every crate the application's release build compiles for TARGET, by
    (name, version), with its source directory. Build dependencies count,
    since build scripts can compile bundled code into the binary; workspace
    members are the project's own. cargo tree resolves features the way the
    build does; cargo metadata's graph also holds optional crates that only
    a weak dependency feature names, which the build never compiles."""
    tree = subprocess.run(["cargo", "tree", "--frozen", "--package", APPLICATION, "--target", target,
                           "--edges", "normal,build", "--prefix", "none", "--format", "{p}"],
                          check=True, cwd=ROOT, capture_output=True, text=True).stdout
    built = set(TREE_LINE.findall(tree))
    graph = json.loads(subprocess.run(["cargo", "metadata", "--format-version", "1", "--frozen"],
                                      check=True, cwd=ROOT, capture_output=True, text=True).stdout)
    members = set(graph["workspace_members"])
    directories = {(package["name"], package["version"]): Path(package["manifest_path"]).parent
                   for package in graph["packages"] if package["id"] not in members}
    own = {(package["name"], package["version"]) for package in graph["packages"] if package["id"] in members}
    return {crate: directories[crate] for crate in built - own}


def normalized(text: str) -> str:
    return " ".join(text.split())


def problems(notices: str, crates: dict[tuple[str, str], Path]) -> list[str]:
    """Shipped crates the notices do not name, and NOTICE files of shipped
    crates (Apache-2.0 section 4(d)) whose text the notices do not carry."""
    listed = {tuple(line.split()) for block in CRATE_LIST.findall(notices) for line in block.splitlines()}
    found = [f"no licence text names {name} {version}" for name, version in sorted(crates.keys() - listed)]
    carried = normalized(notices)
    for (name, version), directory in sorted(crates.items()):
        for path in sorted(directory.iterdir()):
            if path.is_file() and path.name.upper().startswith("NOTICE") \
                    and normalized(path.read_text(encoding="utf-8", errors="replace")) not in carried:
                found.append(f"{name} {version} has {path.name}, which the notices lack; "
                             "add it to the crate's clarification in about.toml")
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    generate(args.target, args.output)
    crates = shipped_crates(args.target)
    for name, version in crates:
        if any(name == reviewed_name for reviewed_name, _ in SUPPLEMENTAL_NOTICES) \
                and (name, version) not in SUPPLEMENTAL_NOTICES:
            raise ValueError(f"review supplemental copyright notices for {name} {version}")
    with args.output.open("a", encoding="utf-8") as output:
        for (name, version), notice in SUPPLEMENTAL_NOTICES.items():
            if (name, version) in crates:
                output.write(f"\nAdditional notice for {name} {version}:\n")
                output.write((ROOT / notice).read_text(encoding="utf-8") + "\n")
    if found := problems(args.output.read_text(encoding="utf-8"), crates):
        raise SystemExit("Crate notices are incomplete:\n" + "\n".join(found))
    print(f"Crate notices for {args.target} name all {len(crates)} shipped crates")


if __name__ == "__main__":
    main()
