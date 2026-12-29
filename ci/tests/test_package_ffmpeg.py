"""Native package behavior; sample bytes test copying, not decoder availability.

Actual ELF/PE import closure and decode are covered by the real artifact smoke.
"""

import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile

from package_payload import write_package_payload

MODULE = Path(__file__).resolve().parents[1] / "package.py"


class NativePackageTests(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location("package", MODULE)
        self.package = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.package)
        self.temp = tempfile.TemporaryDirectory(prefix="native package ")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.binary = self.file("jinnxd.exe", b"shipping executable")
        self.ui_assets, self.crate_notices, self.runtime_notices = write_package_payload(self.root)

    def file(self, name, content):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        return path

    def command(self, kind, output, libraries=(), notices=()):
        args = [sys.executable, str(MODULE), kind, "--binary", str(self.binary),
                "--output", str(output), "--version", "0.0.0-dev",
                "--ui-assets", str(self.ui_assets), "--crate-notices", str(self.crate_notices)]
        for name, path in self.runtime_notices.items():
            args.extend(["--runtime-notice", f"{name}={path}"])
        for path in libraries:
            args.extend(["--library", str(path)])
        for path in notices:
            args.extend(["--library-notice", str(path)])
        return subprocess.run(args, text=True, capture_output=True)

    def test_windows_zip_places_ffmpeg_dlls_beside_executable_and_retains_notices(self):
        # Dropping native arguments on Windows must not yield a successful ZIP.
        codec = self.file("native/avcodec-60.dll", b"codec payload")
        util = self.file("native/avutil-58.dll", b"utility payload")
        notice = self.file("native/FFmpeg-LICENSE.txt", b"upstream license text")
        config = self.file("native/FFmpeg-build.json", b'{"source":"pinned release"}')
        output = self.root / "release with spaces.zip"
        result = self.command("windows", output, [codec, util], [notice, config])
        self.assertEqual(result.returncode, 0, result.stderr)
        with zipfile.ZipFile(output) as archive:
            self.assertEqual(archive.read("jinnxd/jinnxd.exe"), b"shipping executable")
            self.assertEqual(archive.read("jinnxd/avcodec-60.dll"), b"codec payload")
            self.assertEqual(archive.read("jinnxd/avutil-58.dll"), b"utility payload")
            self.assertEqual(archive.read("jinnxd/third-party/native/FFmpeg-LICENSE.txt"),
                             b"upstream license text")
            self.assertEqual(archive.read("jinnxd/third-party/native/FFmpeg-build.json"),
                             b'{"source":"pinned release"}')

    def test_windows_missing_native_input_leaves_no_archive(self):
        for missing in ("library", "notice"):
            with self.subTest(missing=missing):
                output = self.root / f"missing-{missing}.zip"
                codec = self.file("native/avcodec-60.dll", b"codec")
                util = self.file("native/avutil-58.dll", b"utility")
                notice = self.file("native/FFmpeg-COPYING", b"upstream text")
                absent = self.root / "absent"
                libraries = [absent, util] if missing == "library" else [codec, util]
                notices = [absent] if missing == "notice" else [notice]
                result = self.command("windows", output, libraries, notices)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(output.exists(), "preflight failure created a partial ZIP")

    def test_appdir_rejects_native_notice_collision_before_creating_output(self):
        # Two upstream files called COPYING must not silently replace attribution.
        first = self.file("codec/COPYING", b"codec attribution")
        second = self.file("utility/COPYING", b"utility attribution")
        output = self.root / "collision.AppDir"
        with self.assertRaises(ValueError):
            self.package.stage_appdir(self.binary, output, "0.0.0-dev", [], [first, second],
                                      ui_assets=self.ui_assets, crate_notices=self.crate_notices,
                                      runtime_notices=self.runtime_notices)
        self.assertFalse(output.exists())

    def test_appdir_rejects_native_library_collision_before_creating_output(self):
        # A second source may not silently replace a selected runtime library.
        first = self.file("one/libexample.so.3", b"selected payload")
        second = self.file("two/libexample.so.3", b"different payload")
        output = self.root / "collision.AppDir"
        with self.assertRaises(ValueError):
            self.package.stage_appdir(self.binary, output, "0.0.0-dev", [first, second],
                                      ui_assets=self.ui_assets, crate_notices=self.crate_notices,
                                      runtime_notices=self.runtime_notices)
        self.assertFalse(output.exists())

    def test_windows_rejects_case_insensitive_runtime_collision_before_writing(self):
        first = self.file("one/avcodec-60.dll", b"selected payload")
        second = self.file("two/AVCODEC-60.DLL", b"different payload")
        output = self.root / "collision.zip"
        result = self.command("windows", output, [first, second])
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(output.exists())

    def test_windows_native_input_cannot_replace_project_documents(self):
        for name in ("README.md", "LICENSE.txt"):
            with self.subTest(name=name):
                library = self.file("native/" + name, b"not the project document")
                output = self.root / (name + ".zip")
                result = self.command("windows", output, [library])
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(output.exists())

    def test_windows_native_input_cannot_replace_shipping_executable(self):
        library = self.file("native/JINNXD.EXE", b"not the shipping executable")
        output = self.root / "replacement.zip"
        result = self.command("windows", output, [library])
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
