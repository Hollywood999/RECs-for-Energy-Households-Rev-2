"""Invariant tests for the RECS 2020 leakage dictionary.

The most important property: no end-use component (or any metered/derived energy
quantity) ever appears in a target's SAFE feature set.
"""
import pytest

from src.leakage_dictionary import (
    Classification as C,
    Target,
    classify,
    safe_features,
    assert_no_leakage,
    is_energy_quantity,
    CANDIDATE_PREDICTORS_BY_SECTION as INVENTORY,
    DERIVED_USE_FLAGS,
    AFFORDABILITY_HARDSHIP,
    INCOME_VARS,
)

ALL_VARS = [v for names in INVENTORY.values() for v in names]


def test_inventory_is_complete():
    assert len(ALL_VARS) == 799
    assert len(set(ALL_VARS)) == 799  # no duplicates


@pytest.mark.parametrize("target", list(Target))
def test_no_energy_quantity_is_safe(target):
    """The cardinal rule: no consumption/cost/derived energy quantity is SAFE."""
    leaks = [v for v in safe_features(target) if is_energy_quantity(v)]
    assert leaks == [], f"energy quantities leaked into SAFE for {target.value}: {leaks}"


@pytest.mark.parametrize(
    "var", ["KWHCOL", "KWHSPH", "KWHWTH", "KWHRFG", "KWHEVCHRG", "BTUELCOL", "KWHOTH"]
)
def test_electricity_end_uses_are_components(var):
    assert classify(var, "total_electricity") is C.OUTCOME_COMPONENT
    # ...and never safe for any target
    for t in Target:
        assert classify(var, t) is not C.SAFE


@pytest.mark.parametrize("var", ["BTUNGSPH", "CUFEETNGSPH", "BTUNGWTH", "CUFEETNGCOK"])
def test_gas_end_uses_are_components(var):
    assert classify(var, "total_gas") is C.OUTCOME_COMPONENT
    assert classify(var, "total_electricity") is C.POST_HOC


def test_targets():
    assert classify("KWH", "total_electricity") is C.TARGET
    assert classify("BTUEL", "total_electricity") is C.TARGET
    assert classify("BTUNG", "total_gas") is C.TARGET
    assert classify("CUFEETNG", "total_gas") is C.TARGET
    assert classify("TOTALDOL", "annual_expenditure") is C.TARGET
    assert classify("TOTALDOL", "energy_burden") is C.TARGET
    assert classify("MONEYPY", "energy_burden") is C.TARGET


def test_expenditure_excludes_costs_and_consumption():
    for cost in ["DOLLAREL", "DOLLARNG", "DOLELSPH", "TOTALDOLSPH", "DOLFOWTH"]:
        assert classify(cost, "annual_expenditure") is C.OUTCOME_COMPONENT
    for cons in ["KWH", "BTUNG", "KWHCOL", "TOTALBTU", "GALLONLP"]:
        assert classify(cons, "annual_expenditure") is C.POST_HOC


def test_income_safe_except_for_burden():
    assert classify("MONEYPY", "total_electricity") is C.SAFE
    assert classify("MONEYPY", "annual_expenditure") is C.SAFE
    assert classify("MONEYPY", "energy_burden") is C.TARGET


def test_affordability_safe_except_for_burden():
    for var in ["SCALEB", "SCALEE", "ENERGYASST", "NOHEATEL", "PAYHELP"]:
        assert classify(var, "total_electricity") is C.SAFE
        assert classify(var, "energy_burden") is C.POST_HOC


def test_imputation_flags_and_nonpredictors():
    for v in ALL_VARS:
        if v.startswith("Z"):
            assert classify(v, "total_electricity") is C.POST_HOC
        if v.startswith("NWEIGHT"):
            assert classify(v, "total_electricity") is C.NON_PREDICTOR
    assert classify("DOEID", "total_electricity") is C.NON_PREDICTOR


def test_derived_use_flags_always_post_hoc():
    for v in ["USEEL", "USENG", "ALLELEC", "ELOTHER"]:
        for t in Target:
            assert classify(v, t) is C.POST_HOC


def test_safe_sets_relationship():
    se = set(safe_features("total_electricity"))
    sg = set(safe_features("total_gas"))
    sx = set(safe_features("annual_expenditure"))
    sb = set(safe_features("energy_burden"))
    assert se == sg == sx  # consumption/expenditure share the characteristic universe
    assert sb < se  # burden additionally drops income + hardship consequences
    assert sb == se - INCOME_VARS - AFFORDABILITY_HARDSHIP
    assert "MONEYPY" not in sb


def test_derived_fuel_use_flags_never_safe():
    """Whole-fuel and per-end-use derived "fuel used" flags must never be SAFE."""
    per_end_use = {
        "ELWARM", "UGWARM", "LPWARM", "FOWARM", "WDWARM", "ELCOOL",
        "ELWATER", "UGWATER", "LPWATER", "FOWATER", "SOLWATER", "WDWATER",
        "ELFOOD", "UGCOOK", "LPCOOK",
    }
    assert per_end_use <= DERIVED_USE_FLAGS  # regression guard against the audit gap
    for v in DERIVED_USE_FLAGS:
        for t in Target:
            assert classify(v, t) is C.POST_HOC


def test_benign_derived_characteristics_stay_safe():
    """Variables that are "a derived variable" but not fuel-use flags stay SAFE."""
    for v in ["TOTROOMS", "STUDIO", "OUTGRILL", "DNTHEAT", "EQUIPAUX",
              "TOTSQFT_EN", "TOTHSQFT", "TOTCSQFT"]:
        if v in ALL_VARS:
            assert classify(v, "total_electricity") is C.SAFE


def test_hardship_consequences_post_hoc_for_burden_only():
    for v in ["NOHEATBROKE", "NOACBROKE", "NOHEATDAYS", "NOACDAYS", "COLDMA", "HOTMA"]:
        assert classify(v, "energy_burden") is C.POST_HOC
        assert classify(v, "total_electricity") is C.SAFE
        assert classify(v, "annual_expenditure") is C.SAFE


def test_assert_no_leakage_guard():
    # passes on the canonical safe set
    assert_no_leakage("total_electricity", safe_features("total_electricity"))
    # raises on an obvious leak
    with pytest.raises(ValueError):
        assert_no_leakage("total_electricity", ["BEDROOMS", "KWHCOL"])
    with pytest.raises(ValueError):
        assert_no_leakage("energy_burden", ["BEDROOMS", "MONEYPY"])


def test_every_variable_classifiable_for_every_target():
    for sec, names in INVENTORY.items():
        for v in names:
            for t in Target:
                assert isinstance(classify(v, t, sec), C)
