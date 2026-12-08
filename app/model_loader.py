"""Load the trusted ClinicFlow Random Forest model.

The 87 MB model is kept out of the Git repository and published as an asset of
GitHub Release ``v1.0.0``. This loader:

* downloads the asset from a URL pinned to that release tag (no GitHub API call,
  so no API rate limit),
* verifies the SHA-256 checksum before the file is ever unpickled,
* retries transient network failures,
* caches the file on the instance (lost when Streamlit Cloud reboots, in which
  case it is simply downloaded again),
* optionally uses a local copy (``CLINICFLOW_MODEL_PATH`` or
  ``models/clinicflow_random_forest.joblib``) for offline local runs, with the same
  checksum verification.

Only load model files you trust: joblib/pickle files can execute code when loaded.
"""
from __future__ import annotations

import hashlib
import logging
import os
import tempfile
import time
import urllib.error
import urllib.request
import warnings
from pathlib import Path

import sklearn.compose._column_transformer as _ct

# Compatibility for the serialized scikit-learn 1.6.1 pipeline when it is
# unpickled under a different scikit-learn release.
if not hasattr(_ct, "_RemainderColsList"):
    class _RemainderColsList(list):
        pass
    _ct._RemainderColsList = _RemainderColsList

import joblib  # noqa: E402  (must follow the compatibility shim above)

LOGGER = logging.getLogger("clinicflow.model_loader")

REPOSITORY = "lamarmohammed2024/CyberMed-ClinicFlow-AI"
RELEASE_TAG = "v1.0.0"
ASSET_NAME = "clinicflow_random_forest.joblib"
ASSET_URL = f"https://github.com/{REPOSITORY}/releases/download/{RELEASE_TAG}/{ASSET_NAME}"
# SHA-256 and size of the v1.0.0 release asset, verified against the actual download.
EXPECTED_SHA256 = "aaf64b20c8a7a53d80746c67925d4a8171d68e5184310ea754672073835627bc"
EXPECTED_SIZE_BYTES = 90_713_314

CACHE_DIR = Path(os.environ.get("CLINICFLOW_MODEL_CACHE", Path(tempfile.gettempdir()) / "clinicflow_model_cache"))
MODEL_PATH = CACHE_DIR / ASSET_NAME
LOCAL_CANDIDATES = [
    Path(os.environ["CLINICFLOW_MODEL_PATH"]) if os.environ.get("CLINICFLOW_MODEL_PATH") else None,
    Path(__file__).resolve().parent.parent / "models" / ASSET_NAME,
]

DOWNLOAD_ATTEMPTS = 3
RETRY_BACKOFF_SECONDS = 3
TIMEOUT_SECONDS = 120


class ModelUnavailableError(RuntimeError):
    """Raised when the model cannot be obtained or fails verification."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_valid(path: Path) -> bool:
    return path.is_file() and _sha256(path) == EXPECTED_SHA256


def _download(url: str, destination: Path) -> None:
    """Download ``url`` to ``destination`` and verify its checksum. Raises on failure."""
    temp_path = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "ClinicFlow-AI-Hackathon-App"})
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response, open(temp_path, "wb") as output:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                output.write(chunk)
        actual = _sha256(temp_path)
        if actual != EXPECTED_SHA256:
            raise ModelUnavailableError(f"Checksum mismatch for downloaded model (got {actual}).")
        temp_path.replace(destination)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def ensure_model_downloaded(url: str = ASSET_URL, destination: Path | None = None,
                            attempts: int = DOWNLOAD_ATTEMPTS, backoff: float = RETRY_BACKOFF_SECONDS) -> Path:
    """Return a path to a checksum-verified model file, downloading it if needed."""
    for candidate in LOCAL_CANDIDATES:
        if candidate is not None and _is_valid(candidate):
            return candidate

    destination = destination or MODEL_PATH
    destination.parent.mkdir(parents=True, exist_ok=True)
    if _is_valid(destination):
        return destination
    if destination.exists():
        destination.unlink()  # corrupt or partial cache

    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            _download(url, destination)
            return destination
        except ModelUnavailableError as exc:  # a wrong checksum will not fix itself on retry
            LOGGER.error("Model verification failed: %s", exc)
            raise
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            last_error = exc
            LOGGER.warning("Model download attempt %d/%d failed: %s", attempt, attempts, exc)
            if attempt < attempts:
                time.sleep(backoff * attempt)
    raise ModelUnavailableError(
        f"The model file could not be downloaded after {attempts} attempts ({last_error})."
    )


def load_trusted_model(path):
    """Load a local trusted model file (used by validation scripts and tests)."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Trying to unpickle estimator")
        return joblib.load(path)


def load_model_from_release():
    """Download (if needed), verify and load the Random Forest pipeline."""
    return load_trusted_model(ensure_model_downloaded())
