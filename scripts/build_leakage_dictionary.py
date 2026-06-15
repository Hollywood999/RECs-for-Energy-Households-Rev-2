"""Regenerate the embedded inventory in ``src/leakage_dictionary.py``.

Reads the vendored RECS 2020 codebook extract and injects every variable
(grouped by codebook section, in codebook order) into the module's
``CANDIDATE_PREDICTORS_BY_SECTION`` constant, then rebuilds the markdown table.

Usage:  py -3 scripts/build_leakage_dictionary.py
"""
from __future__ import annotations

import csv
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CODEBOOK_CSV = ROOT / "data" / "external" / "recs2020" / "codebook_extract.csv"
MODULE = ROOT / "src" / "leakage_dictionary.py"
PLACEHOLDER = "CANDIDATE_PREDICTORS_BY_SECTION: dict[str, list[str]] = {}"


def load_inventory() -> dict[str, list[str]]:
    """Group variables by section, preserving codebook order."""
    by_section: dict[str, list[str]] = {}
    with open(CODEBOOK_CSV, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            var = (row["variable"] or "").strip()
            sec = (row["section"] or "").strip()
            if var:
                by_section.setdefault(sec, []).append(var)
    return by_section


def render_literal(by_section: dict[str, list[str]]) -> str:
    lines = ["CANDIDATE_PREDICTORS_BY_SECTION: dict[str, list[str]] = {"]
    for sec, names in by_section.items():
        lines.append(f"    {sec!r}: [")
        for chunk_line in textwrap.wrap(
            ", ".join(f"{n!r}" for n in names), width=92,
            break_long_words=False, break_on_hyphens=False,
        ):
            lines.append(f"        {chunk_line}")
        lines.append("    ],")
    lines.append("}")
    return "\n".join(lines)


def main() -> None:
    by_section = load_inventory()
    total = sum(len(v) for v in by_section.values())
    literal = render_literal(by_section)

    text = MODULE.read_text(encoding="utf-8")
    if PLACEHOLDER not in text:
        raise SystemExit(
            f"Placeholder not found in {MODULE}. Already injected? "
            "Reset the constant to an empty dict to regenerate."
        )
    text = text.replace(PLACEHOLDER, literal)
    MODULE.write_text(text, encoding="utf-8")

    print(f"Injected {total} variables across {len(by_section)} sections into {MODULE.name}")
    for sec, names in by_section.items():
        print(f"  {sec:<28} {len(names)}")


if __name__ == "__main__":
    main()
