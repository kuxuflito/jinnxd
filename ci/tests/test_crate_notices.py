import importlib.util
from pathlib import Path
import tempfile
import unittest

MODULE = Path(__file__).resolve().parents[1] / "crate_notices.py"


class CrateNoticeTests(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location("crate_notices", MODULE)
        self.notices = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.notices)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_notices_must_name_every_shipped_crate_and_carry_its_notice_file(self):
        for name in ("plain", "noticed"):
            (self.root / name).mkdir()
        (self.root / "noticed/NOTICE").write_text("Noticed\n  Copyright 2026 Example")
        crates = {("plain", "1.0.0"): self.root / "plain", ("noticed", "2.0.0"): self.root / "noticed"}
        licence = "MIT License\nApplies to:\n    plain 1.0.0\n----\nPermission is hereby granted\n"
        found = self.notices.problems(licence, crates)
        self.assertEqual(len(found), 2)
        complete = licence.replace("    plain 1.0.0\n", "    plain 1.0.0\n    noticed 2.0.0\n") \
            + "Noticed Copyright 2026 Example\n"
        membership_only = licence.replace("    plain 1.0.0\n", "    plain 1.0.0\n    noticed 2.0.0\n")
        self.assertEqual(len(self.notices.problems(membership_only, crates)), 1)
        notice_only = licence + "Noticed Copyright 2026 Example\n"
        self.assertEqual(len(self.notices.problems(notice_only, crates)), 1)
        self.assertEqual(self.notices.problems(complete, crates), [])


if __name__ == "__main__":
    unittest.main()
