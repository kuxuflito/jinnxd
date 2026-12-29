"""Vendoring checks on small archives; no downloads or compilers."""

import hashlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest

TOOL = Path(__file__).resolve().parents[1] / "vendor.py"
SPEC = importlib.util.spec_from_file_location("vendor", TOOL)
vendor = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(vendor)


def write_archive(path, members):
    with tarfile.open(path, "w:gz") as archive:
        for name, payload, kind in members:
            member = tarfile.TarInfo(name)
            member.type = kind
            if kind == tarfile.REGTYPE:
                member.size = len(payload)
                archive.addfile(member, io.BytesIO(payload))
            else:
                member.linkname = payload.decode()
                archive.addfile(member)


class VendorTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        tool = self.root / "tools/rmlui-native"
        tool.mkdir(parents=True)
        shutil.copyfile(TOOL, tool / "vendor.py")
        self.manifest = tool / "sources.json"
        self.archives = self.root / "archives"
        self.archives.mkdir()
        write_archive(self.archives / "lib.tar.gz", [
            ("lib-1.0/LICENSE", b"license text\n", tarfile.REGTYPE),
            ("lib-1.0/src/lib.c", b"/* Copyright Example */\n/* Permission granted. */\nint lib;\n", tarfile.REGTYPE),
            ("lib-1.0/src/CMakeLists.txt", b"add_library(lib)\n", tarfile.REGTYPE),
            ("lib-1.0/src/detail/lib.h", b"int lib;\n", tarfile.REGTYPE),
            ("lib-1.0/docs/manual.txt", b"manual\n", tarfile.REGTYPE),
        ])
        self.write_manifest(hashlib.sha256((self.archives / "lib.tar.gz").read_bytes()).hexdigest())

    def write_manifest(self, sha256):
        self.manifest.write_text(json.dumps({"schema": 2, "omit": ["CMakeLists.txt"], "sources": {"lib": {
            "url": "https://example.invalid/lib.tar.gz", "sha256": sha256, "archive": "lib.tar.gz",
            "vendor": "vendor/lib", "notices": "third-party/lib-1.0", "keep": ["LICENSE", "src"],
            "licenses": ["LICENSE"],
            "license_excerpts": [{"path": "src/lib.c", "lines": [1, 2], "output": "lib-notice.txt"}]}}}))

    def vendor(self, *arguments):
        """Exit status of the tool copied into this test's repository."""
        command = [sys.executable, "-I", str(self.root / "tools/rmlui-native/vendor.py"), *arguments]
        return subprocess.run(command, capture_output=True).returncode

    def test_update_keeps_listed_sources_and_check_reports_drift(self):
        self.assertEqual(self.vendor("update", str(self.archives)), 0)
        self.assertEqual(sorted(vendor.tree_contents(self.root / "vendor/lib")),
                         ["LICENSE", "src/detail/lib.h", "src/lib.c"])
        self.assertEqual(vendor.tree_contents(self.root / "third-party/lib-1.0"), {
            "LICENSE": b"license text\n",
            "lib-notice.txt": b"/* Copyright Example */\n/* Permission granted. */\n"})
        self.assertEqual(self.vendor("check", "--archives", str(self.archives)), 0)
        (self.root / "vendor/lib/src/detail/lib.h").write_bytes(b"int changed;\n")
        self.assertEqual(self.vendor("check"), 0)
        self.assertEqual(self.vendor("check", "--archives", str(self.archives)), 1)
        (self.root / "vendor/lib/LICENSE").write_bytes(b"other license\n")
        self.assertEqual(self.vendor("check"), 1)

    def test_archive_with_another_hash_leaves_vendored_sources_alone(self):
        self.vendor("update", str(self.archives))
        vendored = vendor.tree_contents(self.root / "vendor/lib")
        self.write_manifest("0" * 64)
        self.assertEqual(self.vendor("update", str(self.archives)), 2)
        self.assertEqual(vendor.tree_contents(self.root / "vendor/lib"), vendored)

    def test_unsafe_archive_members_are_rejected_before_writing(self):
        for members, message in (
                ([("lib/../../escaped", b"bad", tarfile.REGTYPE)], "Unsafe relative path"),
                ([("lib/link", b"../../outside", tarfile.SYMTYPE)], "Unsupported archive member"),
                ([("lib/File", b"one", tarfile.REGTYPE), ("lib/file", b"two", tarfile.REGTYPE)], "Duplicate archive path")):
            with self.subTest(message=message):
                archive = self.root / "unsafe.tar.gz"
                write_archive(archive, members)
                output = self.root / "output"
                with self.assertRaisesRegex(vendor.VendorError, message):
                    vendor.extract_archive(archive, output)
                self.assertFalse(output.exists())
                self.assertFalse((self.root / "escaped").exists())

    def test_license_excerpt_must_lie_within_its_source(self):
        source = self.root / "source"
        (source / "src").mkdir(parents=True)
        (source / "src/lib.c").write_bytes(b"\n\nint lib;\n")
        for lines, message in (([1, 20], "outside source line bounds"), ([1, 2], "Empty license excerpt")):
            with self.subTest(lines=lines):
                excerpt = {"path": "src/lib.c", "lines": lines, "output": "notice.txt"}
                with self.assertRaisesRegex(vendor.VendorError, message):
                    vendor.notices(source, {"licenses": [], "license_excerpts": [excerpt]})


if __name__ == "__main__":
    unittest.main()
