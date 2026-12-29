import hashlib
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

CI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CI))
import source_store  # noqa: E402
sys.path.remove(str(CI))

CONTENT = b"pinned upstream file"
SOURCE = source_store.Source("file", "https://upstream.invalid/file",
                             hashlib.sha256(CONTENT).hexdigest(), 0o644)


class FakeFetcher:
    """Serves `content` for every URL, or raises `error`, and counts requests."""

    def __init__(self, content=CONTENT, delay=0.0, error=None):
        self.content = content
        self.delay = delay
        self.error = error
        self.requests = 0
        self.lock = threading.Lock()

    def __call__(self, url, stream):
        with self.lock:
            self.requests += 1
        time.sleep(self.delay)
        if self.error:
            raise self.error
        stream.write(self.content)


class SourceStoreTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def store(self, fetcher, legacy_folders=()):
        return source_store.SourceStore(self.root / "store", fetcher=fetcher,
                                        legacy_folders=legacy_folders, retry_delay=0)

    def store_files(self):
        return {path.name for path in (self.root / "store/sha256").iterdir()}

    def test_concurrent_fetches_share_one_download(self):
        fetcher = FakeFetcher(delay=0.2)
        errors = []

        def fetch():
            try:
                self.store(fetcher).fetch(SOURCE)
            except Exception as error:  # Surfaced by the assertion below.
                errors.append(error)

        threads = [threading.Thread(target=fetch) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(errors, [])
        self.assertEqual(fetcher.requests, 1)
        self.assertEqual(self.store(fetcher).entry(SOURCE.sha256).read_bytes(), CONTENT)

    def test_failing_upstream_gets_exactly_two_requests(self):
        fetcher = FakeFetcher(error=ConnectionResetError())
        with self.assertRaises(source_store.SourceUnavailable):
            self.store(fetcher).fetch(SOURCE)
        self.assertEqual(fetcher.requests, 2)
        self.assertEqual(self.store_files(), {SOURCE.sha256 + ".lock"})

    def test_digest_mismatch_is_rejected_and_leaves_no_file(self):
        fetcher = FakeFetcher(content=b"tampered")
        with self.assertRaises(source_store.SourceUnavailable):
            self.store(fetcher).fetch(SOURCE)
        self.assertEqual(fetcher.requests, 1)
        self.assertEqual(self.store_files(), {SOURCE.sha256 + ".lock"})

    def test_partial_file_of_a_killed_fetch_is_removed(self):
        store = self.store(FakeFetcher())
        store.entry(SOURCE.sha256).parent.mkdir(parents=True)
        killed = store.entry(SOURCE.sha256).with_name(SOURCE.sha256 + ".abc.partial")
        killed.write_bytes(CONTENT[:4])
        store.fetch(SOURCE)
        self.assertFalse(killed.exists())

    def test_copy_in_an_existing_key_folder_is_adopted_without_download(self):
        legacy = self.root / "native/linux/oldkey/source"
        legacy.mkdir(parents=True)
        (legacy / "file").write_bytes(b"other bytes under the same name")
        (self.root / "native/windows/oldkey/source").mkdir(parents=True)
        (self.root / "native/windows/oldkey/source/file").write_bytes(CONTENT)
        fetcher = FakeFetcher()
        store = self.store(fetcher, [self.root / "native/*/*/source"])
        store.fetch(SOURCE)
        self.assertEqual(fetcher.requests, 0)
        self.assertEqual(store.entry(SOURCE.sha256).read_bytes(), CONTENT)

    def test_install_never_downloads(self):
        fetcher = FakeFetcher()
        store = self.store(fetcher)
        with self.assertRaises(source_store.SourceUnavailable):
            store.install(SOURCE.sha256, self.root / "key/file")
        self.assertEqual(fetcher.requests, 0)
        self.assertFalse((self.root / "key/file").exists())

    def test_installed_tool_keeps_executable_mode(self):
        store = self.store(FakeFetcher())
        tool = SOURCE._replace(mode=0o755)
        store.fetch(tool)
        destination = self.root / "tools/tool"
        store.install(tool.sha256, destination)
        self.assertEqual(destination.read_bytes(), CONTENT)
        self.assertEqual(destination.stat().st_mode & 0o777, 0o755)

    def test_cli_handles_nested_store_and_unusable_store_directory(self):
        native = self.root / "native"
        unusable = self.root / "file"
        unusable.write_bytes(b"not a directory")
        for root in (native / "sources", unusable):
            with self.subTest(root=root), \
                 patch.dict(source_store.os.environ, {"JINNXD_NATIVE_CACHE": str(native),
                                                      "JINNXD_CI_SOURCES": str(root)}), \
                 patch.object(sys, "argv", ["source_store.py", "fetch"]), \
                 patch.object(source_store, "ffmpeg_sources", return_value=[SOURCE]), \
                 patch.object(source_store, "tool_sources", return_value=[]):
                with self.assertRaises(SystemExit) as failure:
                    source_store.main()
                self.assertIsInstance(failure.exception.code, str)

    def test_removing_a_failed_key_folder_keeps_the_store_entry(self):
        # ci/prepare-native.sh deletes an unfinished key folder before rebuilding it.
        store = self.store(FakeFetcher())
        store.fetch(SOURCE)
        key_folder = self.root / "native/linux/key"
        store.install(SOURCE.sha256, key_folder / "source/file")
        shutil.rmtree(key_folder)
        store.install(SOURCE.sha256, key_folder / "source/file")
        self.assertEqual((key_folder / "source/file").read_bytes(), CONTENT)


if __name__ == "__main__":
    unittest.main()
