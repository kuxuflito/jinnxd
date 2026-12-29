import importlib.util
import os
import functools
from pathlib import Path
import subprocess
import tempfile
import unittest
import zipfile

from package_payload import write_package_payload

MODULE = Path(__file__).resolve().parents[1] / "package.py"


class PackagingTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue(MODULE.is_file(), "packaging implementation is missing")
        spec = importlib.util.spec_from_file_location("package", MODULE)
        self.package = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.package)
        (MODULE.parents[1] / "target/tmp").mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=MODULE.parents[1] / "target/tmp")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.binary = self.root / "program"
        self.binary.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
        self.binary.chmod(0o755)
        self.assets, self.crate_notices, self.notices = write_package_payload(self.root)
        payload = dict(ui_assets=self.assets, crate_notices=self.crate_notices, runtime_notices=self.notices)
        self.package.stage_appdir = functools.partial(self.package.stage_appdir, **payload)
        self.package.windows_zip = functools.partial(self.package.windows_zip, **payload)

    def test_msvc_package_requires_and_copies_microsoft_and_llvm_notices(self):
        output = self.root / "msvc.zip"
        linux_only = {"GCC-copyright": self.notices["GCC-copyright"]}
        with self.assertRaises(ValueError):
            self.package.windows_zip(self.binary, output, "1.0.0", runtime_notices=linux_only)
        self.assertFalse(output.exists())
        self.package.windows_zip(self.binary, output, "1.0.0")
        with zipfile.ZipFile(output) as archive:
            self.assertIn("jinnxd/third-party/runtime/Microsoft-CRT-LICENSE", archive.namelist())
            self.assertIn("jinnxd/third-party/runtime/LLVM-LICENSE", archive.namelist())

    def test_apprun_preserves_spaced_arguments_from_another_directory(self):
        appdir = self.root / "with spaces.AppDir"
        self.package.stage_appdir(self.binary, appdir, "0.0.0-dev")
        output = subprocess.check_output(
            [appdir / "AppRun", "a game.nro", "--config", "path with spaces.json"],
            cwd="/tmp", text=True,
        )
        self.assertEqual(output.splitlines(), ["a game.nro", "--config", "path with spaces.json"])
        self.assertTrue((appdir / "jinnxd.desktop").is_file())
        self.assertTrue((appdir / "jinnxd.svg").is_file())
        self.assertTrue(os.access(appdir / "AppRun", os.X_OK))

    def test_zip_preserves_binary_and_project_documents(self):
        output = self.root / "jinnxd.zip"
        self.package.windows_zip(self.binary, output, "0.0.0-dev")
        with zipfile.ZipFile(output) as archive:
            self.assertEqual(archive.read("jinnxd/jinnxd.exe"), self.binary.read_bytes())
            for name in ("LICENSE.txt", "NOTICE", "README.md"):
                self.assertEqual(archive.read("jinnxd/" + name), (MODULE.parents[1] / name).read_bytes())

    def test_appdir_copies_library_target_under_its_runtime_name(self):
        native = self.root / "native"
        native.mkdir()
        real_library = native / "libexample.so.3.5.0"
        real_library.write_bytes(b"runtime library")
        library = native / "libexample.so.3"
        library.symlink_to(real_library.name)
        notice = native / "copyright"
        notice.write_text("native library attribution")
        appdir = self.root / "libraries.AppDir"
        self.package.stage_appdir(self.binary, appdir, "0.0.0-dev", [library], [notice])
        staged = appdir / "usr/lib/libexample.so.3"
        self.assertFalse(staged.is_symlink())
        self.assertEqual(staged.read_bytes(), real_library.read_bytes())
        self.assertEqual(
            (appdir / "usr/share/doc/jinnxd/third-party/native/copyright").read_text(),
            "native library attribution",
        )

    def test_missing_native_library_fails_before_creating_package(self):
        appdir = self.root / "missing-library.AppDir"
        with self.assertRaises(FileNotFoundError):
            self.package.stage_appdir(self.binary, appdir, "0.0.0-dev", [self.root / "missing.so"])
        self.assertFalse(appdir.exists())

    def test_packages_include_hand_kept_and_generated_crate_notices(self):
        project = self.root / "project"
        (project / "distribution").mkdir(parents=True)
        for name in ("LICENSE.txt", "NOTICE", "README.md"):
            (project / name).write_text("project documentation")
        for name in ("AppRun", "jinnxd.desktop"):
            (project / "distribution" / name).write_text("package metadata")
        notice = project / "third-party" / "dependency" / "LICENSE.txt"
        notice.parent.mkdir(parents=True)
        notice.write_text("dependency license and source attribution")
        (project / "apps/jinnxd").mkdir(parents=True)
        (project / "apps/jinnxd/Cargo.toml").write_bytes((MODULE.parents[1] / "apps/jinnxd/Cargo.toml").read_bytes())
        self.package.ROOT = project

        appdir = self.root / "notices.AppDir"
        archive_path = self.root / "notices.zip"
        self.package.stage_appdir(self.binary, appdir, "0.0.0-dev")
        self.package.windows_zip(self.binary, archive_path, "0.0.0-dev")

        self.assertEqual(
            (appdir / "usr/share/doc/jinnxd/third-party/dependency/LICENSE.txt").read_bytes(),
            notice.read_bytes(),
        )
        self.assertEqual((appdir / "usr/share/doc/jinnxd" / self.package.CRATE_NOTICES).read_bytes(),
                         self.crate_notices.read_bytes())
        with zipfile.ZipFile(archive_path) as archive:
            self.assertEqual(
                archive.read("jinnxd/third-party/dependency/LICENSE.txt"),
                notice.read_bytes(),
            )
            self.assertEqual(archive.read("jinnxd/" + self.package.CRATE_NOTICES), self.crate_notices.read_bytes())

    def test_ui_assets_notices_and_checksums_are_executable_relative(self):
        appdir = self.root / "ui.AppDir"
        output = self.root / "ui.zip"
        self.package.stage_appdir(self.binary, appdir, "1.0.0")
        self.package.windows_zip(self.binary, output, "1.0.0")
        self.assertEqual((appdir / "usr/bin/assets/ui/shell.rml").read_text(), "asset shell.rml")
        self.assertTrue((appdir / "usr/share/doc/jinnxd/third-party/runtime/GCC-copyright").is_file())
        sums = (appdir / "usr/share/doc/jinnxd/SHA256SUMS").read_text()
        self.assertIn("usr/bin/assets/ui/shell.rml", sums)
        with zipfile.ZipFile(output) as archive:
            self.assertEqual(archive.read("jinnxd/assets/ui/cjk.otf"), b"asset cjk.otf")
            self.assertIn("jinnxd/third-party/runtime/Microsoft-CRT-LICENSE", archive.namelist())
            self.assertIn("assets/ui/shell.rml", archive.read("jinnxd/SHA256SUMS").decode())

    def test_missing_or_unsafe_ui_payload_fails_before_output_creation(self):
        for name in ("shell.rml", "OFL.txt"):
            path = self.assets / name
            saved = path.read_bytes()
            path.unlink()
            with self.assertRaises((ValueError, FileNotFoundError)):
                self.package.stage_appdir(self.binary, self.root / "missing.AppDir", "1.0.0")
            self.assertFalse((self.root / "missing.AppDir").exists())
            path.write_bytes(saved)
        (self.assets / "outside").symlink_to(self.binary)
        with self.assertRaises(ValueError):
            self.package.windows_zip(self.binary, self.root / "unsafe.zip", "1.0.0")
        self.assertFalse((self.root / "unsafe.zip").exists())

    def test_missing_runtime_notice_rejects_both_packages_before_creation(self):
        self.notices["GCC-copyright"].unlink()
        with self.assertRaises(FileNotFoundError):
            self.package.stage_appdir(self.binary, self.root / "missing.AppDir", "1.0.0")
        with self.assertRaises(FileNotFoundError):
            self.package.windows_zip(self.binary, self.root / "missing.zip", "1.0.0")
        self.assertFalse((self.root / "missing.zip").exists())

    def test_rejects_path_in_version_before_writing(self):
        for version in ("../escape", "1/2", "", "v1;touch bad"):
            with self.subTest(version=version), self.assertRaises(ValueError):
                self.package.stage_appdir(self.binary, self.root / "app", version)
        self.assertFalse((self.root / "app").exists())

    def test_existing_outputs_are_not_overwritten(self):
        appdir = self.root / "app"
        appdir.mkdir()
        sentinel = appdir / "keep"
        sentinel.write_text("user data")
        with self.assertRaises(FileExistsError):
            self.package.stage_appdir(self.binary, appdir, "1.0.0")
        self.assertEqual(sentinel.read_text(), "user data")
        output = self.root / "existing.zip"
        output.write_bytes(b"user data")
        with self.assertRaises(FileExistsError):
            self.package.windows_zip(self.binary, output, "1.0.0")
        self.assertEqual(output.read_bytes(), b"user data")


if __name__ == "__main__":
    unittest.main()
