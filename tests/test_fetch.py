"""fetch-data uses only files whose SHA-256 matches the package, and never re-extracts over a deposit unasked."""

from __future__ import annotations

import hashlib
import tempfile
import unittest
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from unittest import mock

from simventurebench import cli, fetch, paths


class TestFetchDeposit(unittest.TestCase):

    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        root = Path(scratch.name)
        self.source, self.results = root / "source", root / "results"
        self.source.mkdir()
        with zipfile.ZipFile(self.source / "family.zip", "w") as bundle:
            bundle.writestr("run_folder/run_co2.csv", "day,co2\n0,415\n")
        (self.source / "MANIFEST.sha256").write_text("listing\n")
        self.archive_list = root / "deposit_archives.sha256"
        self.write_list()
        for patcher in (mock.patch.object(paths, "RESULTS", self.results),
                        mock.patch.object(fetch, "ARCHIVE_LIST", self.archive_list)):
            patcher.start()
            self.addCleanup(patcher.stop)

    def write_list(self, corrupt: str | None = None):
        lines = []
        for path in sorted(self.source.iterdir()):
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            lines.append(f"{'0' * 64 if path.name == corrupt else digest}  {path.name}\n")
        self.archive_list.write_text("".join(lines))

    def test_extracts_checked_archives_and_the_manifest(self):
        fetch.fetch_deposit(record=None, sandbox=False, local=self.source, force=False)
        self.assertEqual((self.results / "run_folder" / "run_co2.csv").read_text(), "day,co2\n0,415\n")
        self.assertTrue((self.results / "MANIFEST.sha256").exists())

    def test_a_file_that_differs_is_not_used(self):
        self.write_list(corrupt="family.zip")
        with self.assertRaises(SystemExit):
            fetch.fetch_deposit(record=None, sandbox=False, local=self.source, force=False)
        self.assertFalse((self.results / "run_folder").exists())

    def test_a_source_missing_a_file_extracts_nothing(self):
        (self.source / "MANIFEST.sha256").unlink()
        with self.assertRaises(SystemExit) as stop:
            fetch.fetch_deposit(record=None, sandbox=False, local=self.source, force=False)
        self.assertIn("MANIFEST.sha256", str(stop.exception.code))
        self.assertFalse(self.results.exists())

    def test_a_fetched_deposit_is_kept_unless_forced(self):
        fetch.fetch_deposit(record=None, sandbox=False, local=self.source, force=False)
        with self.assertRaises(SystemExit):
            fetch.fetch_deposit(record=None, sandbox=False, local=self.source, force=False)
        fetch.fetch_deposit(record=None, sandbox=False, local=self.source, force=True)

    def test_a_failed_download_stops_with_a_message_and_extracts_nothing(self):
        not_found = urllib.error.HTTPError("https://zenodo.org/x", 404, "NOT FOUND", None, None)
        with mock.patch.object(urllib.request, "urlopen", side_effect=not_found), \
                self.assertRaises(SystemExit) as stop:
            fetch.fetch_deposit(record=1, sandbox=False, local=None, force=False)
        self.assertIn("HTTP Error 404", str(stop.exception.code))
        self.assertFalse(self.results.exists())


class TestPublishedDeposit(unittest.TestCase):

    def test_every_manifest_family_has_an_archive(self):
        families = {row["family"] for row in cli.manifest_rows()}
        self.assertEqual(set(fetch.archive_list()), {f"{family}.zip" for family in families} | {"MANIFEST.sha256"})


if __name__ == "__main__":
    unittest.main()
