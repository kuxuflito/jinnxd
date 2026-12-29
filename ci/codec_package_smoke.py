"""Check package decoder priority with host FFmpeg and libdav1d present, then decode in isolation."""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from ffmpeg_bundle import LINUX_APPLICATION_HOST
from dav1d_bundle import PIN as DAV1D_PIN

SYSTEM = {"libc.so.6", "libm.so.6", "libdl.so.2", "libpthread.so.0", "librt.so.1",
          "libtinfo.so.6", "libgcc_s.so.1", "libstdc++.so.6", "libatomic.so.1", "libutil.so.1", "libresolv.so.2",
          "libselinux.so.1", "libpcre2-8.so.0", "libcap.so.2", "libacl.so.1", "libattr.so.1",
          "ld-linux-x86-64.so.2", *LINUX_APPLICATION_HOST}


def elf_dependencies(path):
    return re.findall(r"\(NEEDED\).*?\[(.*?)\]",
                      subprocess.check_output(["readelf", "-d", str(path)], text=True))


def system_files(executables, packaged):
    cache = subprocess.check_output(["ldconfig", "-p"], text=True)
    available = {}
    for line in cache.splitlines():
        match = re.match(r"\s*(\S+)\s+\([^)]*x86-64[^)]*\)\s+=>\s+(\S+)", line)
        if match:
            available.setdefault(match[1], Path(match[2]))
    mounts, pending = {}, list(executables)
    for executable in executables:
        header = subprocess.check_output(["readelf", "-l", str(executable)], text=True)
        for interpreter in re.findall(r"Requesting program interpreter: (.*?)\]", header):
            if Path(interpreter).name not in SYSTEM:
                raise ValueError("unexpected ELF interpreter: " + interpreter)
            mounts[interpreter] = Path(interpreter).resolve()
            pending.append(Path(interpreter))
    visited = set()
    while pending:
        path = pending.pop()
        if path.resolve() in visited:
            continue
        visited.add(path.resolve())
        for name in elf_dependencies(path):
            if name in packaged:
                pending.append(packaged[name])
                continue
            if name not in SYSTEM:
                raise ValueError("unexpected unbundled native import: " + name)
            native = available[name]
            mounts[str(native)] = native.resolve()
            pending.append(native)
    return mounts


def namespace_command(payload, executable, arguments, application):
    utilities = {"/bin/sh": Path("/bin/sh").resolve(),
                 "/usr/bin/dirname": Path(shutil.which("dirname")).resolve(),
                 "/usr/bin/readlink": Path(shutil.which("readlink")).resolve()}
    libraries = {path.name: path for path in (application / "usr/lib").iterdir() if path.is_file()}
    files = system_files([application / "usr/bin/jinnxd", payload, *utilities.values()], libraries)
    files.update(utilities)
    directories = {"/input", "/application", "/tmp", "/work", "/home/probe", "/proc", "/dev"}
    for name in files:
        directories.update(str(parent) for parent in Path(name).parents if str(parent) != "/")
    command = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv"]
    for directory in sorted(directories, key=lambda name: (name.count("/"), name)):
        command.extend(["--dir", directory])
    for destination, source in sorted(files.items()):
        command.extend(["--ro-bind", str(source), destination])
    # The container's /proc is bound read-only: the kernel refuses a new procfs while
    # Docker's masked paths cover parts of it, and the CI runner cannot unmask them.
    # /proc is not on the loader's soname search path; no host library directory
    # or ld.so.cache is mounted for that search.
    command.extend(["--ro-bind", str(payload), "/input/package.AppImage",
                    "--ro-bind", str(application), "/application", "--ro-bind", "/proc", "/proc", "--dev", "/dev",
                    "--tmpfs", "/tmp", "--chdir", "/work", "--setenv", "PATH", "/usr/bin:/bin",
                    "--setenv", "HOME", "/home/probe", "--setenv", "TMPDIR", "/tmp",
                    "--setenv", "LC_ALL", "C", executable, *arguments])
    # The evidence lists every host file mount; no host library directory/cache is exposed.
    print(json.dumps({"host_files": {name: str(path) for name, path in sorted(files.items())}}), flush=True)
    return command


def capture_probe(command, *, env=None):
    result = subprocess.run(command, capture_output=True, text=True, env=env)
    print(json.dumps({"command": command, "status": result.returncode,
                      "stdout": result.stdout, "stderr": result.stderr}), flush=True)
    return result


def run_probe(command, success, *, env=None, bundle=None):
    """Runs a codec probe that must succeed or fail. A success must have
    loaded libdav1d from a package directory, `bundle` when it is given."""
    result = capture_probe(command, env=env)
    if not success:
        if result.returncode == 0 or "FFmpeg libraries unavailable" not in result.stderr:
            raise ValueError("missing bundled FFmpeg did not fail through the normal codec loader")
        return
    if result.returncode != 0:
        raise ValueError("isolated package failed to decode; namespace/setup errors are not a pass")
    decoded = json.loads(result.stdout)
    if (decoded["avcodec"], decoded["avutil"]) != (60, 58):
        raise ValueError("smoke used an unexpected FFmpeg ABI pair")
    # FrameDecoder does not report which FFmpeg decoder it opened, so VP9 is
    # checked by its picture count alone.
    if decoded["h264"] != {"decoder": "h264", "frames": 6} or decoded["vp8"] != {
        "decoder": "vp8", "frames": 18, "visible_frames": 16, "hidden_frames": 2,
    } or decoded["vp9"] != {"frames": 4}:
        raise ValueError("smoke did not decode the complete frozen successful samples")
    # The loader returns an absolute path only for a library found in a
    # package directory; the platform's search path yields a bare name.
    av1 = decoded["av1"]
    library = Path(av1["library"])
    if (av1["dav1d"], av1["frames"]) != (DAV1D_PIN["version"], 4) or not library.is_absolute() \
            or library.name != "libdav1d.so.7" \
            or (bundle is not None and library.resolve().parent != bundle.resolve()):
        raise ValueError("smoke did not decode the AV1 sample with the bundled libdav1d")


def fallback_result(result):
    error = None
    if result.returncode != 0:
        errors = [line for line in result.stderr.splitlines() if line.startswith("jinnxd: ")]
        if result.returncode != 1 or len(errors) != 1:
            raise ValueError("system fallback probe did not return a finite application error")
        error = errors[0]
        if error.startswith("jinnxd: FFmpeg libraries unavailable:"):
            # Loader details include each attempted bundle path. Preserve the
            # failure category while allowing that candidate list to differ.
            error = "jinnxd: FFmpeg libraries unavailable"
    else:
        json.loads(result.stdout)
    return result.returncode, result.stdout, error


def host_runtime_priority(application, work):
    # Host codec libraries remain visible. AppRun's search path alone cannot
    # prioritize bundled avcodec60 over a system avcodec62.
    env = os.environ.copy()
    env.pop("LD_LIBRARY_PATH", None)
    run_probe([str(application / "AppRun"), "codec-probe"], True, env=env, bundle=application / "usr/lib")
    run_probe([str(application / "usr/bin/jinnxd"), "codec-probe"], True, env=env,
              bundle=application / "usr/lib")

    flat = work / "flat runtime with spaces"
    flat.mkdir()
    shutil.copy2(application / "usr/bin/jinnxd", flat / "jinnxd")
    for library in (application / "usr/lib").glob("lib*.so*"):
        shutil.copy2(library, flat / library.name)
    run_probe([str(flat / "jinnxd"), "codec-probe"], True, env=env, bundle=flat)

    fallback = work / "system runtime"
    fallback.mkdir()
    shutil.copy2(flat / "jinnxd", fallback / "jinnxd")
    baseline = capture_probe([str(fallback / "jinnxd"), "codec-probe"], env=env)
    expected = fallback_result(baseline)

    def check_fallback(result):
        if fallback_result(result) != expected:
            raise ValueError("incomplete/unusable bundle changed system-only decoder fallback")

    for name in ("libavcodec.so.60", "libavutil.so.58"):
        partial = work / f"partial-{name}"
        partial.mkdir()
        shutil.copy2(flat / "jinnxd", partial / "jinnxd")
        shutil.copy2(flat / name, partial / name)
        result = capture_probe([str(partial / "jinnxd"), "codec-probe"], env=env)
        check_fallback(result)
    # A complete pair can still be unusable; loading must continue to the
    # supported system candidates after a bundled library fails to open.
    for name in ("libavcodec.so.60", "libavutil.so.58"):
        (fallback / name).write_bytes(b"invalid shared library")
    result = capture_probe([str(fallback / "jinnxd"), "codec-probe"], env=env)
    check_fallback(result)
    print("Host-visible package priority, flat layout, partial/unusable fallback verified", flush=True)


def smoke(artifact):
    artifact = artifact.resolve()
    with tempfile.TemporaryDirectory(prefix="codec-package-") as temporary:
        work = Path(temporary)
        subprocess.run([str(artifact), "--appimage-extract"], cwd=work, check=True, stdout=subprocess.DEVNULL)
        appdir = work / "squashfs-root"
        host_runtime_priority(appdir, work)
        run_probe(namespace_command(artifact, "/input/package.AppImage",
                                   ["--appimage-extract-and-run", "codec-probe"], appdir), True)
        for name in ("libavcodec.so.60", "libavutil.so.58"):
            # Bind all dependency metadata from the intact artifact, but expose the damaged copy.
            damaged = work / name
            shutil.copytree(appdir, damaged, symlinks=True)
            for path in (damaged / "usr/lib").glob(name.split(".so.")[0] + ".so*"):
                path.unlink()
            command = namespace_command(artifact, "/application/AppRun", ["codec-probe"], appdir)
            position = command.index(str(appdir))
            command[position] = str(damaged)
            run_probe(command, False)
        run_probe(namespace_command(artifact, "/application/AppRun", ["codec-probe"], appdir), True)
    print("Isolated package: intact, missing avcodec, missing avutil, restored all verified", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    args = parser.parse_args()
    smoke(args.artifact)


if __name__ == "__main__":
    main()
