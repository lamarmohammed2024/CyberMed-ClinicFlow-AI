"""Load the trusted ClinicFlow Random Forest model from the public GitHub Release.

The large model is intentionally kept out of the Git repository and downloaded
on first app startup. The downloaded file is cached on the Streamlit instance.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import urllib.request
from pathlib import Path

import warnings
import sklearn.compose._column_transformer as _ct

# Compatibility for the serialized scikit-learn 1.6.1 pipeline.
if not hasattr(_ct, "_RemainderColsList"):
    class _RemainderColsList(list):
        pass
    _ct._RemainderColsList = _RemainderColsList

import joblib

REPOSITORY = "lamarmohammed2024/CyberMed-ClinicFlow-AI"
ASSET_NAME = "clinicflow_random_forest.joblib"
EXPECTED_SHA256 = "aaf64b20c8a7a53d80746c67925d4a8171d68e5184310ea754672073835627bc"
CACHE_DIR = Path(os.environ.get("CLINICFLOW_MODEL_CACHE", Path(tempfile.gettempdir()) / "clinicflow_model_cache"))
MODEL_PATH = CACHE_DIR / ASSET_NAME


def _download_url() -> str:
    api_url = f"https://api.github.com/repos/{REPOSITORY}/releases/latest"
    request = urllib.request.Request(api_url, headers={"User-Agent": "ClinicFlow-AI-Hackathon-App", "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(request, timeout=30) as response:
        release = json.loads(response.read().decode("utf-8"))
    for asset in release.get("assets", []):
        if asset.get("name") == ASSET_NAME:
            return asset["browser_download_url"]
    raise FileNotFoundError(
        f"The latest GitHub Release for {REPOSITORY} does not contain {ASSET_NAME}. "
        "Please verify the release asset name and visibility."
    )


def ensure_model_downloaded() -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if MODEL_PATH.exists() and _sha256(MODEL_PATH) == EXPECTED_SHA256:
        return MODEL_PATH
    if MODEL_PATH.exists():
        MODEL_PATH.unlink()

    url = _download_url()
    temp_path = MODEL_PATH.with_suffix(MODEL_PATH.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "ClinicFlow-AI-Hackathon-App"})
    try:
        with urllib.request.urlopen(request, timeout=120) as response, open(temp_path, "wb") as output:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                output.write(chunk)
        actual = _sha256(temp_path)
        if actual != EXPECTED_SHA256:
            raise ValueError(f"Downloaded model checksum mismatch: {actual}")
        temp_path.replace(MODEL_PATH)
    finally:
        if temp_path.exists():
            temp_path.unlink()
    return MODEL_PATH


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_model_from_release():
    path = ensure_model_downloaded()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Trying to unpickle estimator")
        return joblib.load(path)


def load_trusted_model(path):
    """Load a local trusted model file (used by local validation)."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Trying to unpickle estimator")
        return joblib.load(path)
