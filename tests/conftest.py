"""Hermetic test configuration: never connect to the production DB or data dir."""
import os
import tempfile


_ROOT = os.path.join(tempfile.gettempdir(), f"avtodrom-tests-{os.getpid()}")
os.environ["DATABASE_URL"] = f"sqlite:///{_ROOT}.sqlite"
os.environ["DATA_DIR"] = _ROOT
os.environ["AUTH_ENABLED"] = "false"
os.environ["TIMESTAMP_OCR_ENABLED"] = "false"

