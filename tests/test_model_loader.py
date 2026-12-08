"""Tests for model_loader: pinned URL, checksum verification, retries (no network needed)."""
import hashlib
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

import conftest_paths  # noqa: F401
import model_loader as ml


class LoaderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.payload = b"not-a-real-model"
        self.src = self.dir / "src.bin"
        self.src.write_bytes(self.payload)
        self.sha = hashlib.sha256(self.payload).hexdigest()

    def tearDown(self):
        self.tmp.cleanup()

    def test_url_is_pinned_to_release_tag_and_avoids_the_api(self):
        self.assertEqual(ml.ASSET_URL, "https://github.com/lamarmohammed2024/CyberMed-ClinicFlow-AI/releases/download/v1.0.0/clinicflow_random_forest.joblib")
        self.assertNotIn("api.github.com", ml.ASSET_URL)
        self.assertEqual(len(ml.EXPECTED_SHA256), 64)

    def test_download_with_valid_checksum(self):
        dest = self.dir / "cache" / "m.joblib"
        with mock.patch.object(ml, "EXPECTED_SHA256", self.sha), mock.patch.object(ml, "LOCAL_CANDIDATES", []):
            path = ml.ensure_model_downloaded(self.src.as_uri(), dest, attempts=1, backoff=0)
        self.assertEqual(path.read_bytes(), self.payload)
        self.assertEqual(list(dest.parent.glob("*.part")), [])

    def test_checksum_mismatch_is_rejected_and_cleaned_up(self):
        dest = self.dir / "cache" / "m.joblib"
        with mock.patch.object(ml, "LOCAL_CANDIDATES", []):  # real EXPECTED_SHA256 != payload hash
            with self.assertRaises(ml.ModelUnavailableError):
                ml.ensure_model_downloaded(self.src.as_uri(), dest, attempts=3, backoff=0)
        self.assertFalse(dest.exists())
        self.assertEqual(list(dest.parent.glob("*.part")), [])

    def test_corrupt_cache_is_replaced(self):
        dest = self.dir / "cache" / "m.joblib"
        dest.parent.mkdir(parents=True)
        dest.write_bytes(b"corrupt")
        with mock.patch.object(ml, "EXPECTED_SHA256", self.sha), mock.patch.object(ml, "LOCAL_CANDIDATES", []):
            path = ml.ensure_model_downloaded(self.src.as_uri(), dest, attempts=1, backoff=0)
        self.assertEqual(path.read_bytes(), self.payload)

    def test_retries_then_succeeds(self):
        dest = self.dir / "cache" / "m.joblib"
        calls = {"n": 0}

        def flaky(url, destination):
            calls["n"] += 1
            if calls["n"] < 3:
                raise urllib.error.URLError("temporary failure")
            destination.write_bytes(self.payload)

        with mock.patch.object(ml, "_download", flaky), mock.patch.object(ml, "EXPECTED_SHA256", self.sha), \
                mock.patch.object(ml, "LOCAL_CANDIDATES", []):
            path = ml.ensure_model_downloaded("https://example.invalid/x", dest, attempts=3, backoff=0)
        self.assertEqual(calls["n"], 3)
        self.assertTrue(path.exists())

    def test_gives_up_with_clear_error_after_all_attempts(self):
        dest = self.dir / "cache" / "m.joblib"
        calls = {"n": 0}

        def always_fail(url, destination):
            calls["n"] += 1
            raise urllib.error.URLError("offline")

        with mock.patch.object(ml, "_download", always_fail), mock.patch.object(ml, "LOCAL_CANDIDATES", []):
            with self.assertRaises(ml.ModelUnavailableError) as ctx:
                ml.ensure_model_downloaded("https://example.invalid/x", dest, attempts=3, backoff=0)
        self.assertEqual(calls["n"], 3)
        self.assertIn("3 attempts", str(ctx.exception))

    def test_local_copy_is_used_only_when_checksum_matches(self):
        with mock.patch.object(ml, "EXPECTED_SHA256", self.sha), mock.patch.object(ml, "LOCAL_CANDIDATES", [self.src]):
            self.assertEqual(ml.ensure_model_downloaded("https://example.invalid/x", self.dir / "c" / "m"), self.src)
        with mock.patch.object(ml, "LOCAL_CANDIDATES", [self.src]), mock.patch.object(ml, "_download", side_effect=urllib.error.URLError("x")):
            with self.assertRaises(ml.ModelUnavailableError):
                ml.ensure_model_downloaded("https://example.invalid/x", self.dir / "c2" / "m", attempts=1, backoff=0)


if __name__ == "__main__":
    unittest.main()
