"""Shared path setup for the test modules (no third-party test runner needed)."""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
APP = REPO / "app"
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))
