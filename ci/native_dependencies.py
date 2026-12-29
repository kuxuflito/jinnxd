"""Direct dynamic dependencies of shipped executables and libraries, for
ci/check_native.py, ci/ffmpeg_bundle.py and ci/dav1d_bundle.py. Python standard
library only."""

import hashlib
import os
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]

TARGETS = ("x86_64-unknown-linux-gnu", "x86_64-pc-windows-msvc")
LINUX_BASELINE = re.compile(r"(?:libc\.so\.6|libm\.so\.6|libpthread\.so\.0|libdl\.so\.2|librt\.so\.1|ld-linux-x86-64\.so\.2)\Z")


class BuildError(RuntimeError):
    pass


def run(command):
    print("+ " + " ".join(map(str, command)), flush=True)
    return subprocess.run(list(map(str, command)), cwd=ROOT, check=True, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT).stdout


def pe_imports(executable):
    """Names of the DLLs an x86-64 PE image imports, including delay-loaded ones."""
    report = run([os.environ.get("JINNXD_LLVM_READOBJ", "llvm-readobj"), "--file-header", "--coff-imports", executable])
    if "Format: COFF-x86-64" not in report or "IMAGE_FILE_EXECUTABLE_IMAGE" not in report:
        raise BuildError("Expected an x86-64 PE executable")
    # LLVM reports both Import and DelayImport blocks with a Name field.
    names = re.findall(r"^\s*Name:\s*(\S+)", report, re.MULTILINE)
    if not names:
        raise BuildError("PE dependency inspection found no import table")
    return names


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def library_imports(library, windows):
    """The libraries an ELF image or x86-64 PE image imports."""
    if windows:
        # Also rejects anything but an x86-64 PE image.
        return sorted(pe_imports(library))
    output = subprocess.check_output(["readelf", "-d", str(library)], text=True)
    return sorted(re.findall(r"\(NEEDED\).*?\[(.*?)\]", output))


def require_x86_64_elf(library):
    if "Advanced Micro Devices X86-64" not in subprocess.check_output(["readelf", "-h", str(library)], text=True):
        raise BuildError(f"{library.name} is not an x86-64 ELF library")


def require_notice_values(notice, values):
    """Fails unless the hand-kept `notice` states each pinned value, so a
    new pin cannot ship with the old notice."""
    text = notice.read_text()
    missing = [value for value in values if value not in text]
    if missing:
        raise BuildError(f"{notice.relative_to(ROOT)} does not state the pinned " + ", ".join(missing))


def inspect_dependencies(executable, target, *, linux_baseline=LINUX_BASELINE, windows_baseline=frozenset()):
    """Report direct imports; reject any outside the baseline. Windows API sets always pass."""
    if target.endswith("windows-msvc"):
        names = pe_imports(executable)
        unwanted = [name for name in names if name.casefold() not in windows_baseline
                    and not re.fullmatch(r"(?:api|ext)-ms-[a-z0-9-]+\.dll", name.casefold())]
        report = "PE imports: " + ", ".join(names) + "\n"
    else:
        report = run(["readelf", "--wide", "--dynamic", executable])
        names = re.findall(r"\(NEEDED\).*?\[([^]]+)\]", report)
        if not names:
            raise BuildError("ELF dependency inspection found no dynamic dependencies")
        unwanted = [name for name in names if not linux_baseline.fullmatch(name)]
        if re.search(r"\((?:RPATH|RUNPATH)\)", report):
            raise BuildError("Shipped ELF executables must not embed an RPATH or RUNPATH")
    if unwanted:
        raise BuildError("Non-baseline dynamic dependencies: " + ", ".join(unwanted))
    return "Target: " + target + "\nDirect imports: " + ", ".join(names) + "\n\n" + report
