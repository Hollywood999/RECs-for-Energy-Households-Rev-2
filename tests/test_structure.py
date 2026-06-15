"""Smoke test: verify the expected project directory structure exists."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

EXPECTED_DIRS = [
    "data/raw",
    "data/processed",
    "data/external",
    "src",
    "notebooks",
    "outputs/figures",
    "outputs/tables",
    "tests",
]


def test_expected_directories_exist():
    for rel in EXPECTED_DIRS:
        assert (ROOT / rel).is_dir(), f"Missing directory: {rel}"
