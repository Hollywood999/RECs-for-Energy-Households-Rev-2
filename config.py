"""Central configuration for the project.

Loads environment variables from a local ``.env`` file and exposes canonical
filesystem paths so that modules, notebooks, and tests all refer to the same
locations rather than hard-coding relative paths.

Usage
-----
>>> import config
>>> config.RAW_DATA_DIR
PosixPath('.../data/raw')
>>> config.CENSUS_API_KEY  # None if unset
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Project root = the directory containing this file.
BASE_DIR = Path(__file__).resolve().parent

# Load variables from .env (if present) into os.environ. Existing real
# environment variables take precedence and are not overwritten.
load_dotenv(BASE_DIR / ".env")

# ---------------------------------------------------------------------------
# Filesystem layout
# ---------------------------------------------------------------------------
DATA_DIR = BASE_DIR / os.getenv("DATA_DIR", "data")
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EXTERNAL_DATA_DIR = DATA_DIR / "external"

OUTPUT_DIR = BASE_DIR / os.getenv("OUTPUT_DIR", "outputs")
FIGURES_DIR = OUTPUT_DIR / "figures"
TABLES_DIR = OUTPUT_DIR / "tables"

NOTEBOOKS_DIR = BASE_DIR / "notebooks"
SRC_DIR = BASE_DIR / "src"

# ---------------------------------------------------------------------------
# Secrets / API keys (read from environment; may be None if unset)
# ---------------------------------------------------------------------------
CENSUS_API_KEY = os.getenv("CENSUS_API_KEY")


def get_env(name: str, default: str | None = None) -> str | None:
    """Return an environment variable, falling back to ``default``."""
    return os.getenv(name, default)


def ensure_dirs() -> None:
    """Create the standard project directories if they do not already exist."""
    for path in (
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        EXTERNAL_DATA_DIR,
        FIGURES_DIR,
        TABLES_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    ensure_dirs()
    print(f"BASE_DIR           = {BASE_DIR}")
    print(f"RAW_DATA_DIR       = {RAW_DATA_DIR}")
    print(f"PROCESSED_DATA_DIR = {PROCESSED_DATA_DIR}")
    print(f"EXTERNAL_DATA_DIR  = {EXTERNAL_DATA_DIR}")
    print(f"FIGURES_DIR        = {FIGURES_DIR}")
    print(f"TABLES_DIR         = {TABLES_DIR}")
    print(f"CENSUS_API_KEY set = {CENSUS_API_KEY is not None}")
