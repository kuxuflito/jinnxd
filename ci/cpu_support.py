"""What the toolchain and this machine support for a package's target CPU.

The package step executes a Linux build only on a runner whose CPU has every
target feature rustc enables for that build's `-C target-cpu`."""

import argparse
from pathlib import Path
import re
import subprocess
import sys

# rustc target features that /proc/cpuinfo spells differently; the rest match.
CPUINFO_FLAGS = {
    "avx512bf16": "avx512_bf16", "avx512bitalg": "avx512_bitalg", "avx512vbmi2": "avx512_vbmi2",
    "avx512vnni": "avx512_vnni", "avx512vpopcntdq": "avx512_vpopcntdq", "cmpxchg16b": "cx16",
    "lzcnt": "abm", "sha": "sha_ni", "sse3": "pni", "sse4.1": "sse4_1", "sse4.2": "sse4_2",
}


def require_known(cpu: str, triple: str) -> None:
    """rustc only warns about an unknown `-C target-cpu` and then builds for the
    baseline, which would ship a generic build under a CPU family's name."""
    listed = subprocess.check_output(["rustc", "--print", "target-cpus", "--target", triple], text=True)
    if cpu not in {line.split()[0] for line in listed.splitlines()[1:] if line.strip()}:
        raise ValueError(f"rustc does not know the target CPU {cpu} for {triple}")


def target_features(cpu: str, triple: str) -> set[str]:
    require_known(cpu, triple)
    configuration = subprocess.check_output(
        ["rustc", "--print", "cfg", "-C", "target-cpu=" + cpu, "--target", triple], text=True)
    return set(re.findall(r'^target_feature="([^"]+)"$', configuration, re.M))


def host_flags(cpuinfo: Path = Path("/proc/cpuinfo")) -> set[str]:
    for line in cpuinfo.read_text().splitlines():
        name, _, value = line.partition(":")
        if name.strip() == "flags":
            return set(value.split())
    raise ValueError("no CPU flags in " + str(cpuinfo))


def missing_features(cpu: str, triple: str, flags: set[str]) -> list[str]:
    """The target features of CPU that a machine with FLAGS lacks. A feature
    whose cpuinfo name is not known counts as missing."""
    return sorted(feature for feature in target_features(cpu, triple)
                  if CPUINFO_FLAGS.get(feature, feature) not in flags)


def main():
    parser = argparse.ArgumentParser(
        description="Print yes when this machine runs code built for CPU, no otherwise; the reason goes to stderr.")
    parser.add_argument("cpu")
    parser.add_argument("triple")
    args = parser.parse_args()
    missing = missing_features(args.cpu, args.triple, host_flags())
    if missing:
        print(f"This machine lacks {', '.join(missing)} for {args.cpu}.", file=sys.stderr)
    print("no" if missing else "yes")


if __name__ == "__main__":
    main()
