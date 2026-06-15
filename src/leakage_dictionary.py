"""Leakage dictionary for RECS 2020 predictive modeling.

This module classifies every candidate predictor in the EIA *Residential Energy
Consumption Survey (RECS) 2020* public-use microdata file as one of:

    SAFE                Usable as a predictor. A household/building/demographic/
                        climate/equipment characteristic that is known
                        independently of the metered energy outcome.
    OUTCOME-COMPONENT   A sub-total that *mechanically sums into* the target
                        (e.g. cooling kWh -> total kWh). Using it to predict the
                        target is circular. NEVER use to predict its total.
    POST-HOC            Derived from, measured concurrently with, or a
                        consequence of the outcome (the fuel's dollar cost, other
                        fuels' consumption, unit-conversion factors, billing
                        periods, derived "fuel used" flags, imputation flags, and
                        — for energy burden — affordability/hardship indicators).
    TARGET              The variable(s) that *define* the prediction target.
    NON-PREDICTOR       Survey identifiers and replicate weights. Not features.

Classification is **target-dependent**: the same variable can be a TARGET for one
model and POST-HOC for another (e.g. ``KWH`` is the target for total electricity
but POST-HOC when predicting total expenditure). The four supported targets are:

    (i)   total_electricity   -> KWH        (total site electricity, kWh)
    (ii)  total_gas           -> BTUNG / CUFEETNG (total natural gas)
    (iii) annual_expenditure  -> TOTALDOL   (total energy cost, all fuels, $)
    (iv)  energy_burden       -> TOTALDOL / MONEYPY (cost as a share of income)

THE CRITICAL RULE
-----------------
End-use consumption components (e.g. ``KWHCOL`` cooling, ``KWHSPH`` space
heating) are EXCLUDED from the feature set used to predict the corresponding
total. ``KWH = KWHSPH + KWHCOL + KWHWTH + ... + KWHOTH`` by construction, so any
end use is a perfect partial leak of the total. The same holds for natural gas
(``BTUNG*`` / ``CUFEETNG*``), for expenditure (``DOL*`` cost breakdowns sum into
``TOTALDOL``), and — because cost = consumption x price — *all* consumption is
also excluded when the target is expenditure or burden.

DESIGN
------
Classification is rule-based on the variable *name* (plus the codebook section as
an optional aid), not a hand-maintained per-variable list. This makes it robust:
any future/unknown variable matching a metered-quantity pattern is caught even if
it was never enumerated. The embedded :data:`CANDIDATE_PREDICTORS_BY_SECTION`
inventory lets the SAFE-set functions and the markdown table run standalone.

Grounded in: ``RECS 2020 Codebook for Public File - v7`` (EIA, released Jan 2024),
799 variables. See ``data/external/recs2020/`` for the vendored codebook.

Typical use::

    import pandas as pd
    from src.leakage_dictionary import safe_features, assert_no_leakage

    df = pd.read_csv("data/raw/recs2020_public_v7.csv")
    feats = safe_features("total_electricity", df.columns)
    assert_no_leakage("total_electricity", feats)   # defensive guard
    X, y = df[feats], df["KWH"]
"""
from __future__ import annotations

import csv
import re
from enum import Enum
from pathlib import Path
from typing import Iterable, Optional


# ---------------------------------------------------------------------------
# Taxonomy
# ---------------------------------------------------------------------------
class Classification(str, Enum):
    SAFE = "SAFE"
    OUTCOME_COMPONENT = "OUTCOME-COMPONENT"
    POST_HOC = "POST-HOC"
    TARGET = "TARGET"
    NON_PREDICTOR = "NON-PREDICTOR"


class Target(str, Enum):
    TOTAL_ELECTRICITY = "total_electricity"
    TOTAL_GAS = "total_gas"
    ANNUAL_EXPENDITURE = "annual_expenditure"
    ENERGY_BURDEN = "energy_burden"


_TARGET_ALIASES = {
    "total_electricity": Target.TOTAL_ELECTRICITY,
    "electricity": Target.TOTAL_ELECTRICITY,
    "elec": Target.TOTAL_ELECTRICITY,
    "kwh": Target.TOTAL_ELECTRICITY,
    "total_gas": Target.TOTAL_GAS,
    "gas": Target.TOTAL_GAS,
    "natural_gas": Target.TOTAL_GAS,
    "ng": Target.TOTAL_GAS,
    "btung": Target.TOTAL_GAS,
    "cufeetng": Target.TOTAL_GAS,
    "annual_expenditure": Target.ANNUAL_EXPENDITURE,
    "expenditure": Target.ANNUAL_EXPENDITURE,
    "expense": Target.ANNUAL_EXPENDITURE,
    "cost": Target.ANNUAL_EXPENDITURE,
    "spend": Target.ANNUAL_EXPENDITURE,
    "totaldol": Target.ANNUAL_EXPENDITURE,
    "energy_burden": Target.ENERGY_BURDEN,
    "burden": Target.ENERGY_BURDEN,
}


def resolve_target(target) -> Target:
    """Coerce a :class:`Target`, enum value, or alias string to a :class:`Target`."""
    if isinstance(target, Target):
        return target
    key = str(target).strip().lower()
    if key in _TARGET_ALIASES:
        return _TARGET_ALIASES[key]
    raise ValueError(
        f"Unknown target {target!r}. Use one of {[t.value for t in Target]} "
        f"or an alias ({sorted(_TARGET_ALIASES)})."
    )


# ---------------------------------------------------------------------------
# What defines each target
# ---------------------------------------------------------------------------
# BTUEL is total electricity re-expressed in Btu (= KWH x ELXBTU); BTUNG and
# CUFEETNG are the same physical natural-gas quantity in different units. Energy
# burden = TOTALDOL / household income, so both are target-construction inputs.
TARGET_DEFINITION: dict[Target, frozenset[str]] = {
    Target.TOTAL_ELECTRICITY: frozenset({"KWH", "BTUEL"}),
    Target.TOTAL_GAS: frozenset({"BTUNG", "CUFEETNG"}),
    Target.ANNUAL_EXPENDITURE: frozenset({"TOTALDOL"}),
    Target.ENERGY_BURDEN: frozenset({"TOTALDOL", "MONEYPY"}),
}

# ---------------------------------------------------------------------------
# Energy-quantity recognition (name-based)
# ---------------------------------------------------------------------------
# Exact whole-fuel and grand totals.
PHYSICAL_TOTALS = frozenset(
    {"KWH", "BTUEL", "CUFEETNG", "BTUNG", "GALLONLP", "BTULP", "GALLONFO",
     "BTUFO", "BTUWD", "TOTALBTU"}
)
COST_TOTALS = frozenset({"DOLLAREL", "DOLLARNG", "DOLLARLP", "DOLLARFO", "TOTALDOL"})

# Prefixes that, beyond the exact totals above, denote an end-use *component*.
_CONSUMPTION_PREFIXES = (
    "KWH", "BTUEL", "CUFEETNG", "BTUNG", "GALLONLP", "BTULP",
    "GALLONFO", "BTUFO", "BTUWD", "TOTALBTU",
)
_COST_PREFIXES = ("DOLEL", "DOLNG", "DOLLP", "DOLFO", "DOLLAR", "TOTALDOL")

CONVERSION_FACTORS = frozenset({"ELXBTU", "NGXBTU", "LPXBTU", "FOXBTU"})
BILLING_PERIODS = frozenset({"PERIODEL", "PERIODNG", "PERIODLP", "PERIODFO"})

# ---------------------------------------------------------------------------
# Named judgment-call sets (documented overrides)
# ---------------------------------------------------------------------------
IDENTIFIERS = frozenset({"DOEID"})

# Derived 0/1 "<fuel> used [for <end use>]" flags (codebook: "...; a derived
# variable"). They can encode the consumption outcome -- the whole-fuel flags
# track "fuel used at all" (e.g. USENG ~ BTUNG > 0) and the per-end-use flags are
# binarized end-use components (e.g. ELWARM ~ KWHSPH > 0, a partial leak of KWH).
# All are treated as POST-HOC for every target rather than as characteristics.
# NB: membership is by exact name (not a regex) so look-alike characteristics
# that are also "a derived variable" -- TOTROOMS, STUDIO, OUTGRILL, DNTHEAT,
# EQUIPAUX, TOTSQFT_EN, TOTHSQFT, TOTCSQFT -- correctly stay SAFE.
DERIVED_USE_FLAGS = frozenset(
    {
        # whole-fuel "used" flags + residual "used for other end uses"
        "USEEL", "USENG", "USELP", "USEFO", "USESOLAR", "USEWOOD",
        "ELOTHER", "UGOTH", "LPOTHER", "FOOTHER", "ALLELEC",
        # per-end-use "<fuel> used for <end use>" flags (binarized end uses)
        "ELWARM", "UGWARM", "LPWARM", "FOWARM", "WDWARM",   # space heating
        "ELCOOL",                                           # air conditioning
        "ELWATER", "UGWATER", "LPWATER", "FOWATER", "SOLWATER", "WDWATER",  # water heating
        "ELFOOD", "UGCOOK", "LPCOOK",                       # cooking
    }
)

# Income (denominator of energy burden).
INCOME_VARS = frozenset({"MONEYPY"})

# Affordability / energy-insecurity / assistance indicators. These are genuine
# survey responses (SAFE for consumption & expenditure targets) but are
# downstream *consequences of* unaffordable energy, so they are POST-HOC when the
# target is energy burden.
AFFORDABILITY_HARDSHIP = frozenset(
    {"SCALEB", "SCALEG", "SCALEE", "PAYHELP",
     "NOHEATEL", "NOHEATNG", "NOHEATBULK", "NOHEATHELP",
     "NOACEL", "NOACHELP",
     # equipment-could-not-afford, days-without, and medical consequences
     "NOHEATBROKE", "NOACBROKE", "NOHEATDAYS", "NOACDAYS", "COLDMA", "HOTMA",
     "ENERGYASST", "ENERGYASST20", "ENERGYASST19", "ENERGYASST18",
     "ENERGYASST17", "ENERGYASST16", "ENERGYASSTOTH"}
)

# Imputation-flag prefix (every "Z<VAR>" is "Imputation indicator for <VAR>").
_IMPUTATION_FLAG_RE = re.compile(r"^Z[A-Z0-9_]")
_WEIGHT_RE = re.compile(r"^NWEIGHT")

# Codebook sections that contain only characteristics (all SAFE except their
# imputation flags / overrides above).
SAFE_SECTIONS = frozenset(
    {"GEOGRAPHY", "WEATHER", "HOUSEHOLD CHARACTERISTICS", "YOUR HOME",
     "SPACE HEATING", "AIR CONDITIONING", "WATER HEATING", "APPLIANCES",
     "ELECTRONICS", "LIGHTING", "THERMOSTAT", "ENERGY ASSISTANCE"}
)

# Short notes for notable judgment calls, surfaced in the markdown table.
NOTES: dict[str, str] = {
    "KWH": "Target (i). BTUEL is the same quantity in Btu.",
    "BTUEL": "Total electricity in Btu (= KWH x ELXBTU); equivalent to target (i).",
    "BTUNG": "Target (ii), natural gas in Btu.",
    "CUFEETNG": "Target (ii), natural gas in hundred cubic feet (same quantity as BTUNG).",
    "TOTALDOL": "Target (iii) expenditure; numerator of target (iv) burden.",
    "MONEYPY": "Income: denominator of energy burden -> excluded for that target only.",
    "SOLAR": "On-site solar (yes/no): a characteristic, SAFE. KWH already nets self-generation.",
    "ELECVEH": "Owns/leases an EV: SAFE characteristic. The kWh it draws (KWHEVCHRG) is a component.",
    "ALLELEC": "Derived all-electric flag (a function of which fuels are used) -> POST-HOC.",
    "TOTALBTU": "Sum of all fuels' site energy -> contains every consumption target.",
}

_HARDSHIP_NOTE = (
    "Affordability/insecurity indicator: SAFE for consumption & expenditure, "
    "but POST-HOC for burden (a consequence of it)."
)
_USEFLAG_NOTE = "Derived fuel-use indicator that can encode the outcome -> POST-HOC."


# ---------------------------------------------------------------------------
# Energy-quantity helpers
# ---------------------------------------------------------------------------
def energy_kind(variable: str) -> Optional[str]:
    """Return the metered-quantity kind of ``variable`` or ``None``.

    One of: ``conversion``, ``period``, ``cost_total``, ``consumption_total``,
    ``cost_comp`` (end-use cost), ``consumption_comp`` (end-use consumption).
    """
    v = variable
    if v in CONVERSION_FACTORS:
        return "conversion"
    if v in BILLING_PERIODS:
        return "period"
    if v in COST_TOTALS:
        return "cost_total"
    if v in PHYSICAL_TOTALS:
        return "consumption_total"
    if v.startswith(_COST_PREFIXES):
        return "cost_comp"
    if v.startswith(_CONSUMPTION_PREFIXES):
        return "consumption_comp"
    return None


def energy_fuel(variable: str) -> Optional[str]:
    """Return the fuel a metered quantity belongs to.

    ``EL``, ``NG``, ``LP``, ``FO``, ``WD``, ``ALL`` (cross-fuel total), or ``None``.
    """
    v = variable
    if v.startswith(("KWH", "BTUEL", "DOLEL")) or v in {"DOLLAREL", "ELXBTU", "PERIODEL"}:
        return "EL"
    if v.startswith(("CUFEETNG", "BTUNG", "DOLNG")) or v in {"DOLLARNG", "NGXBTU", "PERIODNG"}:
        return "NG"
    if v.startswith(("GALLONLP", "BTULP", "DOLLP")) or v in {"DOLLARLP", "LPXBTU", "PERIODLP"}:
        return "LP"
    if v.startswith(("GALLONFO", "BTUFO", "DOLFO")) or v in {"DOLLARFO", "FOXBTU", "PERIODFO"}:
        return "FO"
    if v.startswith("BTUWD"):
        return "WD"
    if v.startswith(("TOTALBTU", "TOTALDOL")):
        return "ALL"
    return None


def is_energy_quantity(variable: str) -> bool:
    """True if ``variable`` is any metered/derived energy quantity (never SAFE)."""
    return energy_kind(variable) is not None


# ---------------------------------------------------------------------------
# Core classifier
# ---------------------------------------------------------------------------
def classify(variable: str, target, section: Optional[str] = None) -> Classification:
    """Classify ``variable`` for predicting ``target``.

    ``section`` is the codebook section (optional; only used to recognise survey
    weights when the name does not). Classification is otherwise name-driven.
    """
    t = resolve_target(target)
    v = variable

    # Non-predictors: identifiers and survey/replicate weights.
    if v in IDENTIFIERS:
        return Classification.NON_PREDICTOR
    if _WEIGHT_RE.match(v) or section == "WEIGHTS":
        return Classification.NON_PREDICTOR
    # Imputation flags ("Z<VAR>"): metadata about a value, not a characteristic.
    if _IMPUTATION_FLAG_RE.match(v):
        return Classification.POST_HOC

    kind = energy_kind(v)
    fuel = energy_fuel(v)
    defn = TARGET_DEFINITION[t]

    if t in (Target.TOTAL_ELECTRICITY, Target.TOTAL_GAS):
        target_fuel = "EL" if t is Target.TOTAL_ELECTRICITY else "NG"
        if v in defn:
            return Classification.TARGET
        # End-use consumption of the target fuel sums into the total.
        if fuel == target_fuel and kind == "consumption_comp":
            return Classification.OUTCOME_COMPONENT
        # Any other metered quantity (this fuel's cost, other fuels, totals,
        # conversions, periods) is observed alongside the outcome -> post-hoc.
        if kind is not None:
            return Classification.POST_HOC
        if v in DERIVED_USE_FLAGS:
            return Classification.POST_HOC
        return Classification.SAFE

    if t is Target.ANNUAL_EXPENDITURE:
        if v in defn:
            return Classification.TARGET
        # Every dollar amount sums into total expenditure.
        if kind in ("cost_total", "cost_comp"):
            return Classification.OUTCOME_COMPONENT
        # Consumption mechanically determines cost (cost = consumption x price).
        if kind in ("consumption_total", "consumption_comp", "conversion", "period"):
            return Classification.POST_HOC
        if v in DERIVED_USE_FLAGS:
            return Classification.POST_HOC
        return Classification.SAFE

    # Energy burden = TOTALDOL / MONEYPY
    if v in defn:
        return Classification.TARGET
    if kind in ("cost_total", "cost_comp"):
        return Classification.OUTCOME_COMPONENT
    if kind in ("consumption_total", "consumption_comp", "conversion", "period"):
        return Classification.POST_HOC
    if v in DERIVED_USE_FLAGS:
        return Classification.POST_HOC
    if v in AFFORDABILITY_HARDSHIP:
        return Classification.POST_HOC
    return Classification.SAFE


def note_for(variable: str, target) -> str:
    """Human-readable rationale note for a variable/target (may be empty)."""
    t = resolve_target(target)
    if variable in NOTES:
        return NOTES[variable]
    if variable in DERIVED_USE_FLAGS:
        return _USEFLAG_NOTE
    if variable in AFFORDABILITY_HARDSHIP:
        return _HARDSHIP_NOTE if t is Target.ENERGY_BURDEN else ""
    return ""


# ---------------------------------------------------------------------------
# Feature-set API
# ---------------------------------------------------------------------------
def _inventory_items(
    candidates: Optional[Iterable[str]] = None,
    sections: Optional[dict[str, str]] = None,
):
    """Yield (variable, section) pairs for the requested candidates."""
    if candidates is None:
        for sec, names in CANDIDATE_PREDICTORS_BY_SECTION.items():
            for name in names:
                yield name, sec
    else:
        sections = sections or {}
        for name in candidates:
            yield name, sections.get(name)


def safe_features(
    target,
    candidates: Optional[Iterable[str]] = None,
    sections: Optional[dict[str, str]] = None,
) -> list[str]:
    """Return the SAFE feature names for predicting ``target``.

    ``candidates`` defaults to the full embedded RECS 2020 inventory; pass
    ``df.columns`` to filter your actual data. ``sections`` optionally maps a
    variable name to its codebook section.
    """
    t = resolve_target(target)
    out = [v for v, sec in _inventory_items(candidates, sections)
           if classify(v, t, sec) is Classification.SAFE]
    # de-dup while preserving order
    seen: set[str] = set()
    return [v for v in out if not (v in seen or seen.add(v))]


def classify_all(
    target,
    candidates: Optional[Iterable[str]] = None,
    sections: Optional[dict[str, str]] = None,
) -> dict[str, Classification]:
    """Return ``{variable: Classification}`` for ``target`` over the candidates."""
    t = resolve_target(target)
    return {v: classify(v, t, sec) for v, sec in _inventory_items(candidates, sections)}


def excluded_features(target, candidates=None, sections=None) -> dict[str, list[str]]:
    """Return excluded variables grouped by their non-SAFE classification."""
    groups: dict[str, list[str]] = {}
    for v, c in classify_all(target, candidates, sections).items():
        if c is not Classification.SAFE:
            groups.setdefault(c.value, []).append(v)
    return groups


def assert_no_leakage(target, features: Iterable[str], sections=None) -> None:
    """Raise ``ValueError`` if any of ``features`` is not SAFE for ``target``.

    Use as a defensive guard immediately before fitting a model.
    """
    t = resolve_target(target)
    sections = sections or {}
    bad = {}
    for v in features:
        c = classify(v, t, sections.get(v))
        if c is not Classification.SAFE:
            bad[v] = c.value
    if bad:
        listing = ", ".join(f"{k} ({v})" for k, v in sorted(bad.items()))
        raise ValueError(
            f"Leakage guard failed for target {t.value!r}: "
            f"{len(bad)} non-SAFE feature(s): {listing}"
        )


# ---------------------------------------------------------------------------
# Markdown table generation
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CODEBOOK_CSV = _PROJECT_ROOT / "data" / "external" / "recs2020" / "codebook_extract.csv"
DEFAULT_TABLE_PATH = _PROJECT_ROOT / "outputs" / "tables" / "leakage_dictionary.md"

_CODE = {  # compact column codes for the wide table
    Classification.SAFE: "SAFE",
    Classification.OUTCOME_COMPONENT: "COMP",
    Classification.POST_HOC: "POST",
    Classification.TARGET: "TGT",
    Classification.NON_PREDICTOR: "—",
}
_TABLE_TARGETS = [
    (Target.TOTAL_ELECTRICITY, "Elec"),
    (Target.TOTAL_GAS, "Gas"),
    (Target.ANNUAL_EXPENDITURE, "Expend"),
    (Target.ENERGY_BURDEN, "Burden"),
]


def _load_descriptions(codebook_csv: Optional[Path]) -> dict[str, str]:
    path = Path(codebook_csv) if codebook_csv else DEFAULT_CODEBOOK_CSV
    if not path.exists():
        return {}
    out: dict[str, str] = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            out[row["variable"]] = (row.get("description") or "").strip()
    return out


def build_markdown_table(
    path: Optional[Path] = None, codebook_csv: Optional[Path] = None
) -> Path:
    """Write the full variable-classification table to ``path`` and return it."""
    path = Path(path) if path else DEFAULT_TABLE_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptions = _load_descriptions(codebook_csv)

    inventory = [(v, sec) for sec, names in CANDIDATE_PREDICTORS_BY_SECTION.items()
                 for v in names]

    # Per-target summary counts.
    summary: dict[str, dict[str, int]] = {}
    for tgt, label in _TABLE_TARGETS:
        counts: dict[str, int] = {}
        for v, sec in inventory:
            counts[classify(v, tgt, sec).value] = counts.get(classify(v, tgt, sec).value, 0) + 1
        summary[label] = counts

    lines: list[str] = []
    lines.append("# RECS 2020 leakage dictionary")
    lines.append("")
    lines.append(
        "Classification of every RECS 2020 public-use variable as a predictor for "
        "each modeling target. Generated by `src/leakage_dictionary.py` from the "
        "EIA *RECS 2020 Codebook for Public File (v7)*."
    )
    lines.append("")
    lines.append("## The critical rule")
    lines.append("")
    lines.append(
        "End-use consumption components (`KWHCOL`, `KWHSPH`, ...) sum into their "
        "total (`KWH = KWHSPH + KWHCOL + ... + KWHOTH`) and are therefore **never** "
        "used to predict that total. Costs sum into `TOTALDOL`; consumption "
        "determines cost; income defines burden. All such variables are excluded "
        "per target below."
    )
    lines.append("")
    lines.append("## Legend")
    lines.append("")
    lines.append("| Code | Meaning |")
    lines.append("| --- | --- |")
    lines.append("| `SAFE` | Usable predictor (characteristic known independent of the meter) |")
    lines.append("| `COMP` | OUTCOME-COMPONENT — sums into the target; exclude |")
    lines.append("| `POST` | POST-HOC — derived from / concurrent with / consequence of the outcome; exclude |")
    lines.append("| `TGT` | TARGET — defines the prediction target |")
    lines.append("| `—` | NON-PREDICTOR — identifier or survey weight |")
    lines.append("")
    lines.append("## Per-target counts")
    lines.append("")
    lines.append("| Target | SAFE | COMP | POST | TGT | NON-PRED |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for _, label in _TABLE_TARGETS:
        c = summary[label]
        lines.append(
            f"| {label} | {c.get('SAFE',0)} | {c.get('OUTCOME-COMPONENT',0)} | "
            f"{c.get('POST-HOC',0)} | {c.get('TARGET',0)} | {c.get('NON-PREDICTOR',0)} |"
        )
    lines.append("")
    lines.append(f"Total variables classified: **{len(inventory)}**.")
    lines.append("")
    lines.append("## Full classification")
    lines.append("")
    lines.append("| Variable | Section | Elec | Gas | Expend | Burden | Description | Notes |")
    lines.append("| --- | --- | :--: | :--: | :--: | :--: | --- | --- |")
    for v, sec in inventory:
        cells = [_CODE[classify(v, tgt, sec)] for tgt, _ in _TABLE_TARGETS]
        desc = descriptions.get(v, "").replace("|", "\\|")
        if len(desc) > 90:
            desc = desc[:87] + "..."
        # show the most informative note across targets
        note = note_for(v, Target.ENERGY_BURDEN) or note_for(v, Target.TOTAL_ELECTRICITY)
        note = note.replace("|", "\\|")
        lines.append(
            f"| `{v}` | {sec} | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} "
            f"| {desc} | {note} |"
        )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Embedded inventory of every RECS 2020 public-use variable, grouped by codebook
# section, in codebook order. Generated from the EIA codebook; see the module
# docstring. (Injected by scripts/build_leakage_dictionary.py.)
# ---------------------------------------------------------------------------
CANDIDATE_PREDICTORS_BY_SECTION: dict[str, list[str]] = {
    'ADMIN': [
        'DOEID', 'BA_climate', 'IECC_climate_code', 'UATYP10'
    ],
    'GEOGRAPHY': [
        'REGIONC', 'DIVISION', 'STATE_FIPS', 'state_postal', 'state_name'
    ],
    'WEATHER': [
        'HDD65', 'CDD65', 'HDD30YR_PUB', 'CDD30YR_PUB', 'DBT1', 'DBT99', 'GWT'
    ],
    'YOUR HOME': [
        'TYPEHUQ', 'CELLAR', 'CRAWL', 'CONCRETE', 'BASEOTH', 'BASEFIN', 'ATTIC', 'ATTICFIN',
        'STORIES', 'PRKGPLC1', 'SIZEOFGARAGE', 'KOWNRENT', 'YEARMADERANGE', 'BEDROOMS', 'NCOMBATH',
        'NHAFBATH', 'OTHROOMS', 'TOTROOMS', 'STUDIO', 'WALLTYPE', 'ROOFTYPE', 'HIGHCEIL',
        'DOOR1SUM', 'WINDOWS', 'TYPEGLASS', 'ORIGWIN', 'WINFRAME', 'TREESHAD', 'ADQINSUL', 'DRAFTY',
        'UGASHERE', 'SWIMPOOL', 'MONPOOL', 'POOLPUMP', 'FUELPOOL', 'RECBATH', 'MONTUB', 'FUELTUB',
        'SQFTEST', 'SQFTRANGE', 'SQFTINCB', 'SQFTINCA', 'SQFTINCG', 'TOTSQFT_EN', 'TOTHSQFT',
        'TOTCSQFT', 'ZADQINSUL', 'ZATTIC', 'ZATTICFIN', 'ZBASEFIN', 'ZBASEOTH', 'ZBEDROOMS',
        'ZCELLAR', 'ZCONCRETE', 'ZCRAWL', 'ZDOOR1SUM', 'ZDRAFTY', 'ZFUELPOOL', 'ZFUELTUB',
        'ZHIGHCEIL', 'ZKOWNRENT', 'ZMONPOOL', 'ZMONTUB', 'ZNCOMBATH', 'ZNHAFBATH', 'ZORIGWIN',
        'ZOTHROOMS', 'ZPOOLPUMP', 'ZPRKGPLC1', 'ZRECBATH', 'ZROOFTYPE', 'ZSIZEOFGARAGE', 'ZSQFTEST',
        'ZSQFTINCA', 'ZSQFTINCB', 'ZSQFTINCG', 'ZSQFTRANGE', 'ZSTORIES', 'ZSWIMPOOL', 'ZTREESHAD',
        'ZTYPEGLASS', 'ZUGASHERE', 'ZWALLTYPE', 'ZWINDOWS', 'ZWINFRAME', 'ZYEARMADERANGE',
        'ZTOTROOMS', 'ZTYPEHUQ', 'ZSTUDIO'
    ],
    'APPLIANCES': [
        'NUMFRIG', 'SIZRFRI1', 'TYPERFR1', 'AGERFRI1', 'ICE', 'SIZRFRI2', 'TYPERFR2', 'AGERFRI2',
        'LOCRFRI2', 'WINECHILL', 'NUMFREEZ', 'UPRTFRZR', 'SIZFREEZ', 'FREEZER', 'AGEFRZR', 'RANGE',
        'COOKTOP', 'OVEN', 'RANGEFUEL', 'RANGEINDT', 'RCOOKUSE', 'ROVENUSE', 'COOKTOPFUEL',
        'COOKTOPINDT', 'COOKTOPUSE', 'OVENFUEL', 'OVENUSE', 'MICRO', 'AMTMICRO', 'OUTGRILLFUEL',
        'OUTGRILL', 'NUMMEAL', 'USECOFFEE', 'TOAST', 'TOASTOVN', 'CROCKPOT', 'PRSSCOOK', 'RICECOOK',
        'BLENDER', 'APPOTHER', 'ELFOOD', 'LPCOOK', 'UGCOOK', 'DISHWASH', 'DWASHUSE', 'DWCYCLE',
        'AGEDW', 'CWASHER', 'TOPFRONT', 'WASHLOAD', 'WASHTEMP', 'AGECWASH', 'DRYER', 'DRYRFUEL',
        'DRYRUSE', 'AGECDRYER', 'ZAGECDRYER', 'ZAGECWASH', 'ZAGEDW', 'ZAGEFRZR', 'ZAGERFRI1',
        'ZAGERFRI2', 'ZAMTMICRO', 'ZBLENDER', 'ZCOOKTOP', 'ZCOOKTOPFUEL', 'ZCOOKTOPINDT',
        'ZCOOKTOPUSE', 'ZCROCKPOT', 'ZCWASHER', 'ZDISHWASH', 'ZDRYER', 'ZDRYRFUEL', 'ZDRYRUSE',
        'ZDWASHUSE', 'ZDWCYCLE', 'ZFREEZER', 'ZICE', 'ZLOCRFRI2', 'ZMICRO', 'ZNUMFREEZ', 'ZNUMFRIG',
        'ZNUMMEAL', 'ZOUTGRILLFUEL', 'ZOVEN', 'ZOVENFUEL', 'ZOVENUSE', 'ZPRSSCOOK', 'ZRANGE',
        'ZRANGEFUEL', 'ZRANGEINDT', 'ZRCOOKUSE', 'ZRICECOOK', 'ZROVENUSE', 'ZSIZFREEZ', 'ZSIZRFRI1',
        'ZSIZRFRI2', 'ZTOAST', 'ZTOASTOVN', 'ZTOPFRONT', 'ZTYPERFR1', 'ZTYPERFR2', 'ZUPRTFRZR',
        'ZUSECOFFEE', 'ZWASHLOAD', 'ZWASHTEMP', 'ZWINECHILL', 'ZOUTGRILL'
    ],
    'ELECTRONICS': [
        'TVCOLOR', 'TVSIZE1', 'TVTYPE1', 'TVUSE1', 'TVONWD1', 'TVONWE1', 'TVSIZE2', 'TVTYPE2',
        'TVUSE2', 'TVONWD2', 'TVONWE2', 'TVSIZE3', 'TVTYPE3', 'TVUSE3', 'TVONWD3', 'TVONWE3',
        'CABLESAT', 'COMBODVR', 'SEPDVR', 'INTSTREAM', 'PLAYSTA', 'DVD', 'VCR', 'TVAUDIOSYS',
        'DESKTOP', 'NUMLAPTOP', 'NUMTABLET', 'ELPERIPH', 'NUMSMPHONE', 'CELLPHONE', 'TELLWORK',
        'TELLDAYS', 'TLDESKTOP', 'TLLAPTOP', 'TLTABLET', 'TLMONITOR', 'TLOTHER', 'ONLNEDUC',
        'INTERNET', 'INTYPECELL', 'INTYPEBROAD', 'INTYPEOTH', 'SMARTSPK', 'SSLIGHT', 'SSTEMP',
        'SSSECURE', 'SSTV', 'SSOTHER', 'ZCABLESAT', 'ZCELLPHONE', 'ZCOMBODVR', 'ZDESKTOP', 'ZDVD',
        'ZELPERIPH', 'ZINTERNET', 'ZINTSTREAM', 'ZINTYPEBROAD', 'ZINTYPECELL', 'ZINTYPEOTH',
        'ZNUMLAPTOP', 'ZNUMSMPHONE', 'ZNUMTABLET', 'ZONLNEDUC', 'ZPLAYSTA', 'ZSEPDVR', 'ZSMARTSPK',
        'ZSSLIGHT', 'ZSSOTHER', 'ZSSSECURE', 'ZSSTEMP', 'ZSSTV', 'ZTELLDAYS', 'ZTELLWORK',
        'ZTLDESKTOP', 'ZTLLAPTOP', 'ZTLMONITOR', 'ZTLOTHER', 'ZTLTABLET', 'ZTVAUDIOSYS', 'ZTVCOLOR',
        'ZTVONWD1', 'ZTVONWD2', 'ZTVONWD3', 'ZTVONWE1', 'ZTVONWE2', 'ZTVONWE3', 'ZTVSIZE1',
        'ZTVSIZE2', 'ZTVSIZE3', 'ZTVTYPE1', 'ZTVTYPE2', 'ZTVTYPE3', 'ZTVUSE1', 'ZTVUSE2', 'ZTVUSE3',
        'ZVCR'
    ],
    'SPACE HEATING': [
        'HEATHOME', 'DNTHEAT', 'HEATAPT', 'EQUIPM', 'FUELHEAT', 'EQUIPAGE', 'GEOHP', 'EQUIPAUXTYPE',
        'EQUIPAUX', 'FUELAUX', 'USEEQUIPAUX', 'NUMPORTEL', 'NUMFIREPLC', 'NUMDLHP', 'BASEHEAT',
        'ATTCHEAT', 'GARGHEAT', 'HUMIDTYPE', 'NUMPORTHUM', 'USEHUMID', 'ELWARM', 'UGWARM', 'LPWARM',
        'FOWARM', 'WDWARM', 'ZATTCHEAT', 'ZBASEHEAT', 'ZEQUIPAGE', 'ZEQUIPAUXTYPE', 'ZEQUIPM',
        'ZFUELAUX', 'ZFUELHEAT', 'ZGARGHEAT', 'ZHEATAPT', 'ZHEATHOME', 'ZHUMIDTYPE', 'ZNUMDLHP',
        'ZNUMFIREPLC', 'ZNUMPORTEL', 'ZNUMPORTHUM', 'ZUSEEQUIPAUX', 'ZUSEHUMID', 'ZDNTHEAT',
        'WOODTYPE'
    ],
    'AIR CONDITIONING': [
        'AIRCOND', 'COOLAPT', 'ACEQUIPM_PUB', 'ACEQUIPAGE', 'ACEQUIPAUXTYPE_PUB', 'NUMDLHPAC',
        'NUMWWAC', 'NUMPORTAC', 'BASECOOL', 'ATTCCOOL', 'GARGCOOL', 'NUMCFAN', 'NUMFLOORFAN',
        'USECFAN', 'HOUSEFAN', 'ATTICFAN', 'DEHUMTYPE', 'NUMPORTDEHUM', 'USEDEHUM', 'ELCOOL',
        'ZACEQUIPAGE', 'ZAIRCOND', 'ZATTCCOOL', 'ZATTICFAN', 'ZBASECOOL', 'ZCOOLAPT', 'ZCOOLCNTL',
        'ZDEHUMTYPE', 'ZGARGCOOL', 'ZHOUSEFAN', 'ZNUMCFAN', 'ZNUMDLHPAC', 'ZNUMFLOORFAN',
        'ZNUMPORTAC', 'ZNUMPORTDEHUM', 'ZNUMWWAC', 'ZUSECFAN', 'ZUSEDEHUM', 'ZACEQUIPM_PUB',
        'ZACEQUIPAUXTYPE_PUB'
    ],
    'THERMOSTAT': [
        'TYPETHERM', 'HEATCNTL', 'TEMPHOME', 'TEMPGONE', 'TEMPNITE', 'COOLCNTL', 'TEMPHOMEAC',
        'TEMPGONEAC', 'TEMPNITEAC', 'ZHEATCNTL', 'ZTEMPGONE', 'ZTEMPGONEAC', 'ZTEMPHOME',
        'ZTEMPHOMEAC', 'ZTEMPNITE', 'ZTEMPNITEAC', 'ZTYPETHERM'
    ],
    'WATER HEATING': [
        'H2OAPT', 'H2OMAIN', 'WHEATSIZ', 'WHEATBKT', 'WHEATAGE', 'FUELH2O', 'MORETHAN1H2O',
        'FUELH2O2', 'ELWATER', 'FOWATER', 'LPWATER', 'SOLWATER', 'WDWATER', 'UGWATER', 'ZFUELH2O',
        'ZFUELH2O2', 'ZH2OAPT', 'ZH2OMAIN', 'ZMORETHAN1H2O', 'ZWHEATAGE', 'ZWHEATBKT', 'ZWHEATSIZ'
    ],
    'LIGHTING': [
        'LGTIN1TO4', 'LGTIN4TO8', 'LGTINMORE8', 'LGTINLED', 'LGTINCFL', 'LGTINCAN', 'LGTOUTANY',
        'LGTOUTNITE', 'LGTOUTLED', 'LGTOUTCFL', 'LGTOUTCAN', 'ZLGTIN1TO4', 'ZLGTIN4TO8',
        'ZLGTINCAN', 'ZLGTINCFL', 'ZLGTINLED', 'ZLGTINMORE8', 'ZLGTOUTANY', 'ZLGTOUTCAN',
        'ZLGTOUTCFL', 'ZLGTOUTLED', 'ZLGTOUTNITE'
    ],
    'ENERGY BILLS': [
        'ELPAY', 'NGPAY', 'LPGPAY', 'FOPAY', 'SMARTMETER', 'INTDATAACC', 'MEDICALDEV', 'POWEROUT',
        'WHYPOWEROUT', 'BACKUP', 'SOLAR', 'ELOTHER', 'UGOTH', 'LPOTHER', 'FOOTHER', 'USEEL',
        'USENG', 'USELP', 'USEFO', 'USESOLAR', 'USEWOOD', 'ALLELEC', 'ZBACKUP', 'ZELPAY', 'ZFOPAY',
        'ZLPGPAY', 'ZNGPAY', 'ZOUTLET', 'ZPOWEROUT', 'ZWHYPOWEROUT', 'OUTLET', 'ELECVEH',
        'EVCHRGHOME', 'EVCHRGAPT', 'EVCHRGWKS', 'EVCHRGBUS', 'EVCHRGMUNI', 'EVCHRGDLR', 'EVCHRGHWY',
        'EVCHRGOTH', 'EVHOMEAMT', 'EVCHRGTYPE'
    ],
    'HOUSEHOLD CHARACTERISTICS': [
        'HHSEX', 'HHAGE', 'EMPLOYHH', 'EDUCATION', 'SDESCENT', 'HOUSEHOLDER_RACE', 'NHSLDMEM',
        'NUMCHILD', 'NUMADULT1', 'NUMADULT2', 'ATHOME', 'MONEYPY', 'ZATHOME', 'ZEDUCATION',
        'ZEMPLOYHH', 'ZHHAGE', 'ZHHSEX', 'ZMONEYPY', 'ZNHSLDMEM', 'ZNUMADULT1', 'ZNUMADULT2',
        'ZNUMCHILD', 'ZSDESCENT', 'ZHOUSEHOLDER_RACE'
    ],
    'ENERGY ASSISTANCE': [
        'SCALEB', 'SCALEG', 'SCALEE', 'PAYHELP', 'NOHEATBROKE', 'NOHEATEL', 'NOHEATNG',
        'NOHEATBULK', 'NOHEATDAYS', 'NOHEATHELP', 'COLDMA', 'NOACBROKE', 'NOACEL', 'NOACDAYS',
        'NOACHELP', 'HOTMA', 'ENERGYASST', 'ENERGYASST20', 'ENERGYASST19', 'ENERGYASST18',
        'ENERGYASST17', 'ENERGYASST16', 'ENERGYASSTOTH', 'ZCOLDMA', 'ZENERGYASST', 'ZENERGYASST16',
        'ZENERGYASST17', 'ZENERGYASST18', 'ZENERGYASST19', 'ZENERGYASST20', 'ZENERGYASSTOTH',
        'ZHOTMA', 'ZNOACBROKE', 'ZNOACDAYS', 'ZNOACEL', 'ZNOACHELP', 'ZNOHEATBROKE', 'ZNOHEATBULK',
        'ZNOHEATDAYS', 'ZNOHEATEL', 'ZNOHEATHELP', 'ZNOHEATNG', 'ZPAYHELP', 'ZSCALEB', 'ZSCALEE',
        'ZSCALEG'
    ],
    'WEIGHTS': [
        'NWEIGHT', 'NWEIGHT1', 'NWEIGHT2', 'NWEIGHT3', 'NWEIGHT4', 'NWEIGHT5', 'NWEIGHT6',
        'NWEIGHT7', 'NWEIGHT8', 'NWEIGHT9', 'NWEIGHT10', 'NWEIGHT11', 'NWEIGHT12', 'NWEIGHT13',
        'NWEIGHT14', 'NWEIGHT15', 'NWEIGHT16', 'NWEIGHT17', 'NWEIGHT18', 'NWEIGHT19', 'NWEIGHT20',
        'NWEIGHT21', 'NWEIGHT22', 'NWEIGHT23', 'NWEIGHT24', 'NWEIGHT25', 'NWEIGHT26', 'NWEIGHT27',
        'NWEIGHT28', 'NWEIGHT29', 'NWEIGHT30', 'NWEIGHT31', 'NWEIGHT32', 'NWEIGHT33', 'NWEIGHT34',
        'NWEIGHT35', 'NWEIGHT36', 'NWEIGHT37', 'NWEIGHT38', 'NWEIGHT39', 'NWEIGHT40', 'NWEIGHT41',
        'NWEIGHT42', 'NWEIGHT43', 'NWEIGHT44', 'NWEIGHT45', 'NWEIGHT46', 'NWEIGHT47', 'NWEIGHT48',
        'NWEIGHT49', 'NWEIGHT50', 'NWEIGHT51', 'NWEIGHT52', 'NWEIGHT53', 'NWEIGHT54', 'NWEIGHT55',
        'NWEIGHT56', 'NWEIGHT57', 'NWEIGHT58', 'NWEIGHT59', 'NWEIGHT60'
    ],
    'End-use Model': [
        'KWH', 'BTUEL', 'DOLLAREL', 'ELXBTU', 'PERIODEL', 'ZELAMOUNT', 'KWHSPH', 'KWHCOL', 'KWHWTH',
        'KWHRFG', 'KWHRFG1', 'KWHRFG2', 'KWHFRZ', 'KWHCOK', 'KWHMICRO', 'KWHCW', 'KWHCDR', 'KWHDWH',
        'KWHLGT', 'KWHTVREL', 'KWHTV1', 'KWHTV2', 'KWHTV3', 'KWHAHUHEAT', 'KWHAHUCOL', 'KWHCFAN',
        'KWHDHUM', 'KWHHUM', 'KWHPLPMP', 'KWHHTBPMP', 'KWHHTBHEAT', 'KWHEVCHRG', 'KWHNEC', 'KWHOTH',
        'BTUELSPH', 'BTUELCOL', 'BTUELWTH', 'BTUELRFG', 'BTUELRFG1', 'BTUELRFG2', 'BTUELFRZ',
        'BTUELCOK', 'BTUELMICRO', 'BTUELCW', 'BTUELCDR', 'BTUELDWH', 'BTUELLGT', 'BTUELTVREL',
        'BTUELTV1', 'BTUELTV2', 'BTUELTV3', 'BTUELAHUHEAT', 'BTUELAHUCOL', 'BTUELCFAN', 'BTUELDHUM',
        'BTUELHUM', 'BTUELPLPMP', 'BTUELHTBPMP', 'BTUELHTBHEAT', 'BTUELEVCHRG', 'BTUELNEC',
        'BTUELOTH', 'DOLELSPH', 'DOLELCOL', 'DOLELWTH', 'DOLELRFG', 'DOLELRFG1', 'DOLELRFG2',
        'DOLELFRZ', 'DOLELCOK', 'DOLELMICRO', 'DOLELCW', 'DOLELCDR', 'DOLELDWH', 'DOLELLGT',
        'DOLELTVREL', 'DOLELTV1', 'DOLELTV2', 'DOLELTV3', 'DOLELAHUHEAT', 'DOLELAHUCOL',
        'DOLELCFAN', 'DOLELDHUM', 'DOLELHUM', 'DOLELPLPMP', 'DOLELHTBPMP', 'DOLELHTBHEAT',
        'DOLELEVCHRG', 'DOLELNEC', 'DOLELOTH', 'CUFEETNG', 'BTUNG', 'DOLLARNG', 'NGXBTU',
        'PERIODNG', 'ZNGAMOUNT', 'BTUNGSPH', 'BTUNGWTH', 'BTUNGCOK', 'BTUNGCDR', 'BTUNGPLHEAT',
        'BTUNGHTBHEAT', 'BTUNGNEC', 'BTUNGOTH', 'CUFEETNGSPH', 'CUFEETNGWTH', 'CUFEETNGCOK',
        'CUFEETNGCDR', 'CUFEETNGPLHEAT', 'CUFEETNGHTBHEAT', 'CUFEETNGNEC', 'CUFEETNGOTH',
        'DOLNGSPH', 'DOLNGWTH', 'DOLNGCOK', 'DOLNGCDR', 'DOLNGPLHEAT', 'DOLNGHTBHEAT', 'DOLNGNEC',
        'DOLNGOTH', 'GALLONLP', 'BTULP', 'DOLLARLP', 'LPXBTU', 'PERIODLP', 'ZLPAMOUNT', 'BTULPSPH',
        'BTULPWTH', 'BTULPCOK', 'BTULPCDR', 'BTULPNEC', 'BTULPOTH', 'GALLONLPSPH', 'GALLONLPWTH',
        'GALLONLPCOK', 'GALLONLPCDR', 'GALLONLPNEC', 'GALLONLPOTH', 'DOLLPSPH', 'DOLLPWTH',
        'DOLLPCOK', 'DOLLPCDR', 'DOLLPNEC', 'DOLLPOTH', 'GALLONFO', 'BTUFO', 'DOLLARFO', 'FOXBTU',
        'PERIODFO', 'ZFOAMOUNT', 'BTUFOSPH', 'BTUFOWTH', 'BTUFONEC', 'BTUFOOTH', 'GALLONFOSPH',
        'GALLONFOWTH', 'GALLONFONEC', 'GALLONFOOTH', 'DOLFOSPH', 'DOLFOWTH', 'DOLFONEC', 'DOLFOOTH',
        'BTUWD', 'ZWDAMOUNT', 'TOTALBTUSPH', 'TOTALDOLSPH', 'TOTALBTUWTH', 'TOTALDOLWTH',
        'TOTALBTUOTH', 'TOTALDOLOTH', 'TOTALBTU', 'TOTALDOL'
    ],
}


if __name__ == "__main__":
    out = build_markdown_table()
    inv = sum(len(v) for v in CANDIDATE_PREDICTORS_BY_SECTION.values())
    print(f"Classified {inv} variables across {len(CANDIDATE_PREDICTORS_BY_SECTION)} sections.")
    for tgt, label in _TABLE_TARGETS:
        feats = safe_features(tgt)
        print(f"  {label:>7}: {len(feats):>3} SAFE features")
    print(f"Wrote {out}")
