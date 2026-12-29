"""Package preflight on inert payloads; native imports/decode use actual artifacts."""

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from package_payload import write_package_payload

CI = Path(__file__).resolve().parents[1]

class BundleFixture(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, str(CI))
        self.addCleanup(lambda: sys.path.remove(str(CI)))
        spec = importlib.util.spec_from_file_location("ffmpeg_bundle", CI / "ffmpeg_bundle.py")
        self.bundle = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.bundle)
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.target = "x86_64-pc-windows-msvc"
        self.output = self.base / "release/package.zip"
        self.binary = self.base / "jinnxd.exe"
        self.binary.write_bytes(b"application")
        self.native = self.base / self.target
        (self.native / "prefix/bin").mkdir(parents=True)
        self.manifest = {"target": self.target, "source": self.bundle.PIN, "libraries": []}
        for name in ("avcodec-60.dll", "avutil-58.dll"):
            path = self.native / "prefix/bin" / name
            path.write_bytes(name.encode())
            self.manifest["libraries"].append({"name": name, "path": str(path.relative_to(self.base)),
                "sha256": hashlib.sha256(name.encode()).hexdigest()})
        (self.native / "manifest.json").write_text(json.dumps(self.manifest))
        self.ui_assets, self.crate_notices, self.runtime_notices = write_package_payload(self.base)

    def package(self):
        self.bundle.package_bundle(self.base, self.target, self.binary, self.output, "0.0.0-dev",
                                   ui_assets=self.ui_assets, crate_notices=self.crate_notices,
                                   runtime_notices=self.runtime_notices)


class FfmpegBundlePreflightTests(BundleFixture):
    def test_missing_decoder_library_refuses_before_any_package_output(self):
        (self.native / "prefix/bin/avutil-58.dll").unlink()
        with self.assertRaises(FileNotFoundError):
            self.package()
        self.assertFalse(self.output.parent.exists())

    def test_runtime_changed_after_recording_refuses_before_any_package_output(self):
        (self.native / "prefix/bin/avcodec-60.dll").write_bytes(b"different DLL")
        with self.assertRaisesRegex(ValueError, "binary changed"):
            self.package()
        self.assertFalse(self.output.parent.exists())

    def test_incomplete_ffmpeg_pair_refuses_before_any_package_output(self):
        self.manifest["libraries"] = [entry for entry in self.manifest["libraries"] if entry["name"] != "avutil-58.dll"]
        (self.native / "manifest.json").write_text(json.dumps(self.manifest))
        with self.assertRaisesRegex(ValueError, "required runtime"):
            self.package()
        self.assertFalse(self.output.parent.exists())

    def test_source_or_configuration_notices_are_required_before_packaging(self):
        (self.native / "notices").mkdir()
        with self.assertRaisesRegex(ValueError, "source/configuration/license"):
            self.package()
        self.assertFalse(self.output.parent.exists())

class SourceSidecarPreflightTests(BundleFixture):
    def setUp(self):
        super().setUp()
        # Inert source/recipe bytes exercise file transactions, not signatures or codecs.
        self.recipe = self.base / "recipe"
        for name in ("ci/prepare-native-ffmpeg.sh", "ci/ffmpeg_bundle.py", "ci/package.py",
                     "ci/source_store.py", "ci/native_dependencies.py", "ci/release_assets.py",
                     "ci/cpu-variants.toml", "assets/ui/required-files.txt",
                     "ci/ffmpeg-source.json", "ci/ffmpeg-release-key.asc"):
            path = self.recipe / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"recipe input")
        self.archive = self.base / "source/ffmpeg-6.1.6.tar.xz"
        self.archive.parent.mkdir()
        self.archive.write_bytes(b"archive input")
        self.signature = self.archive.with_name(self.archive.name + ".asc")
        self.signature.write_bytes(b"signature input")
        pin = {**self.bundle.PIN, "sha256": hashlib.sha256(b"archive input").hexdigest(),
               "signature_sha256": hashlib.sha256(b"signature input").hexdigest(),
               "key_sha256": hashlib.sha256(b"recipe input").hexdigest()}
        self.enterContext(patch.object(self.bundle, "PIN", pin))
        self.enterContext(patch.object(self.bundle, "ROOT", self.recipe))
        self.manifest.update({"source": pin, "source_archive": str(self.archive.relative_to(self.base))})
        (self.native / "manifest.json").write_text(json.dumps(self.manifest))
        notices = self.native / "notices"
        notices.mkdir()
        for name in ("FFmpeg-LICENSE.md", "FFmpeg-COPYING.LGPLv2.1", "FFmpeg-build.json",
                     "FFmpeg-config.h", "FFmpeg-config.mak", "FFmpeg-build.sh"):
            (notices / name).write_bytes(b"notice input")
        self.sidecar = self.output.parent / "ffmpeg-6.1.6-windows-x86_64-source.zip"
        self.enterContext(patch.object(self.bundle.native_dependencies, "pe_imports", return_value=["KERNEL32.dll"]))

    def test_missing_signature_leaves_neither_final_output(self):
        self.signature.unlink()
        with self.assertRaises(FileNotFoundError):
            self.package()
        self.assertFalse(self.output.exists())
        self.assertFalse(self.sidecar.exists())

    def test_missing_recipe_or_component_notice_leaves_neither_final_output(self):
        for name in ("ci/package.py", "ci/ffmpeg-source.json"):
            path = self.recipe / name
            content = path.read_bytes()
            path.unlink()
            with self.subTest(name=name), self.assertRaises(FileNotFoundError):
                self.package()
            self.assertFalse(self.output.exists())
            self.assertFalse(self.sidecar.exists())
            path.write_bytes(content)

    def test_source_sidecar_cannot_occupy_the_package_output(self):
        self.output = self.sidecar
        with self.assertRaises(ValueError):
            self.package()
        self.assertFalse(self.output.exists())

    def test_source_sidecar_cannot_be_nested_under_the_package_output(self):
        sidecar = self.output / self.sidecar.name
        with self.assertRaises(ValueError):
            self.bundle.package_bundle(self.base, self.target, self.binary, self.output,
                                       "0.0.0-dev", source_output=sidecar,
                                       ui_assets=self.ui_assets, crate_notices=self.crate_notices,
                                       runtime_notices=self.runtime_notices)
        self.assertFalse(self.output.exists())
        self.assertFalse(sidecar.exists())

    def test_unaccounted_application_runtime_refuses_before_either_output(self):
        with patch.object(self.bundle.native_dependencies, "pe_imports", return_value=["libstdc++-6.dll"]):
            with self.assertRaises(self.bundle.native_dependencies.BuildError):
                self.package()
        self.assertFalse(self.output.exists())
        self.assertFalse(self.sidecar.exists())

    def test_linux_package_import_policy_preserves_host_alsa(self):
        self.target = self.bundle.LINUX
        linux_native = self.base / self.target
        self.native.rename(linux_native)
        self.native = linux_native
        self.manifest["target"] = self.target
        for entry, name in zip(self.manifest["libraries"], self.bundle.FFMPEG_LIBRARIES[self.target]):
            old = self.native / "prefix/bin" / entry["name"]
            path = old.with_name(name)
            old.rename(path)
            entry.update(name=name, path=str(path.relative_to(self.base)))
        (self.native / "manifest.json").write_text(json.dumps(self.manifest))
        self.output = self.base / "release/package.AppDir"
        self.sidecar = self.output.parent / self.bundle.release_assets.sidecar_name("linux")
        needed = ["libc.so.6", "libasound.so.2", *self.bundle.FFMPEG_LIBRARIES[self.target]]
        report = "".join(f"(NEEDED) Shared library: [{name}]\n" for name in needed)
        for name in ("libstdc++.so.6", "libfreetype.so.6"):
            with self.subTest(imported=name), \
                 patch.object(self.bundle.native_dependencies, "run",
                              return_value=report + f"(NEEDED) Shared library: [{name}]\n"):
                with self.assertRaises(self.bundle.native_dependencies.BuildError):
                    self.package()
                self.assertFalse(self.output.exists())
                self.assertFalse(self.sidecar.exists())
        with patch.object(self.bundle.native_dependencies, "run", return_value=report), \
             patch.object(self.bundle.subprocess, "check_output", return_value=report):
            self.package()
        self.assertTrue((self.output / "usr/bin/jinnxd").is_file())
        self.assertTrue(self.sidecar.is_file())

    def test_partial_native_package_failure_cleans_both_outputs_and_allows_retry(self):
        original = zipfile.ZipFile.write

        def failing_write(archive, path, arcname=None, *args, **kwargs):
            if arcname == "jinnxd/avutil-58.dll":
                raise OSError("injected native copy failure")
            return original(archive, path, arcname, *args, **kwargs)

        with patch.object(zipfile.ZipFile, "write", failing_write):
            with self.assertRaises(OSError):
                self.package()
        self.assertFalse(self.output.exists())
        self.assertFalse(self.sidecar.exists())
        self.package()
        self.assertTrue(self.output.is_file())
        self.assertTrue(self.sidecar.is_file())


if __name__ == "__main__":
    unittest.main()
