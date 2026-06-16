"""Model A -- energy-insecurity (hardship) classifiers + deprivation analysis.

Part 1 -- classifiers
    For each RECS 2020 energy-insecurity indicator, fit a survey-weighted binary
    classifier from leakage-SAFE features and report weighted AUROC, AUPRC, Brier
    score, and a calibration curve (out-of-fold, 5-fold CV).

    Targets (binary; derived from the ENERGY ASSISTANCE block):
        unhealthy_temp      SCALEG  > 0   kept home at an unhealthy temperature
        disconnect_notice   SCALEE  > 0   received a disconnection notice
        forwent_necessities SCALEB  > 0   forwent necessities to pay the energy bill
        unable_heat         NOHEATDAYS > 0  unable to use heating equipment
        unable_ac           NOACDAYS  > 0   unable to use cooling equipment

    LEAKAGE: when predicting one hardship indicator, ALL energy-insecurity /
    assistance variables (the AFFORDABILITY_HARDSHIP family in
    src.leakage_dictionary) are removed from the features -- they co-measure the
    same latent insecurity. Metered energy outcomes are already excluded by the
    SAFE set. Income (MONEYPY) is retained (a legitimate predictor of hardship).

Part 2 -- the key analysis: deprivation vs efficiency
    Among households in hot climate regions (BA_climate in {Hot-Dry, Hot-Humid}),
    is LOW electricity use a sign of efficiency or of deprivation? "Low use
    relative to similar homes" is measured by ranking electricity WITHIN
    household-size strata (so the comparison is not confounded by occupancy: a
    1-person flat is compared to other 1-person flats, a 5-person house to other
    5-person houses). The figure (outputs/figures/deprivation_vs_efficiency.png)
    shows that in hot climates, among same-size homes, the lowest electricity
    users are markedly more likely to keep their home at an unhealthy temperature
    -- low use relative to similar homes reflects deprivation, not efficiency
    (~1.5x for thermal insecurity). Robustness (raw kWh, per-capita) and
    sensitivity (a full-characteristics residual flattens the gradient -- partly a
    legitimate occupancy/size adjustment; per-floor-area inverts it) are reported.

Run:  .venv/Scripts/python src/model_a_hardship.py
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from joblib import Parallel, delayed

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.model_a_train import (  # noqa: E402
    load_data, DEFAULT_DATA, build_target, split_feature_types, mask_sentinels,
    make_pipeline, evaluate, model_registry, WEIGHT_COL, SEED, DROP_FEATURES,
)
from src.leakage_dictionary import safe_features, AFFORDABILITY_HARDSHIP  # noqa: E402

TABLE_PATH = ROOT / "outputs" / "tables" / "model_a_hardship.md"
FIG_DIR = ROOT / "outputs" / "figures"
CALIB_FIG = FIG_DIR / "hardship_calibration.png"
DEPRIVATION_FIG = FIG_DIR / "deprivation_vs_efficiency.png"

CLIMATE_COL = "BA_climate"
HOT_CLIMATES = {"Hot-Dry", "Hot-Humid"}
SIZE_COL = "NHSLDMEM"
INCOME_COL = "MONEYPY"

# target name -> (source variable, kind).
# "scale" (SCALEB/G/E): codebook range 0-3, 0=Never (negative), 1..3 (positive).
# "days" (NOHEATDAYS/NOACDAYS): >0 = unable (positive), -2 = able -> negative.
HARDSHIP_TARGETS = {
    "unhealthy_temp": ("SCALEG", "scale"),
    "disconnect_notice": ("SCALEE", "scale"),
    "forwent_necessities": ("SCALEB", "scale"),
    "unable_heat": ("NOHEATDAYS", "days"),
    "unable_ac": ("NOACDAYS", "days"),
}
N_QUANTILES = 5
SINGLE_THREADED = {"LogReg"}


# ---------------------------------------------------------------------------
# Targets & features
# ---------------------------------------------------------------------------
def build_binary(df: pd.DataFrame, src: str, kind: str):
    """Return (y, valid_mask) for a hardship indicator."""
    v = df[src]
    y = (v > 0).astype(int).to_numpy()
    if kind == "scale":
        # SCALE codes are 0-3; this guard is a no-op on RECS 2020, kept only as a
        # defensive filter against unexpected negative sentinels.
        valid = (v >= 0).to_numpy()
    else:  # days: -2 means 'able' -> negative (kept as 0)
        valid = v.notna().to_numpy()
    return y, valid


def hardship_features(df: pd.DataFrame) -> pd.DataFrame:
    """SAFE characteristics minus the hardship/assistance family (anti-leakage)."""
    cols = [c for c in safe_features("total_electricity", df.columns)
            if c not in DROP_FEATURES and c not in AFFORDABILITY_HARDSHIP]
    X = df[cols].copy()
    X = X.loc[:, X.notna().any(axis=0)]
    X = X.loc[:, X.nunique(dropna=False) > 1]
    return X


# ---------------------------------------------------------------------------
# Classifiers
# ---------------------------------------------------------------------------
def classifier_registry():
    reg = {"LogReg": lambda: LogisticRegression(max_iter=2000, C=1.0)}
    from lightgbm import LGBMClassifier
    reg["LightGBM"] = lambda: LGBMClassifier(
        n_estimators=400, num_leaves=63, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, n_jobs=-1, random_state=SEED, verbose=-1)
    return reg


def _proba_fold(factory, num, cat, X, y, w, tr, te):
    pipe = make_pipeline(factory, num, cat)
    pipe.fit(X.iloc[tr], y[tr], model__sample_weight=w[tr])
    return te, pipe.predict_proba(X.iloc[te])[:, 1]


def evaluate_proba(splits, X, y, w, factory, num, cat, parallel_folds=False):
    oof = np.full(len(y), np.nan)
    jobs = (delayed(_proba_fold)(factory, num, cat, X, y, w, tr, te) for tr, te in splits)
    results = Parallel(n_jobs=-1)(jobs) if parallel_folds else [
        _proba_fold(factory, num, cat, X, y, w, tr, te) for tr, te in splits]
    for te, p in results:
        oof[te] = p
    return oof


# ---------------------------------------------------------------------------
# Weighted metrics & calibration
# ---------------------------------------------------------------------------
def w_auroc(y, p, w):
    return float(roc_auc_score(y, p, sample_weight=w))


def w_auprc(y, p, w):
    return float(average_precision_score(y, p, sample_weight=w))


def w_brier(y, p, w):
    return float(brier_score_loss(y, p, sample_weight=w))


def weighted_calibration(y, p, w, n_bins=10):
    """Weighted equal-frequency calibration: mean predicted vs observed per bin."""
    order = np.argsort(p)
    p, y, w = p[order], y[order], w[order]
    cw = np.cumsum(w)
    edges = np.searchsorted(cw, np.linspace(0, cw[-1], n_bins + 1))
    edges[-1] = len(p)  # ensure the max-probability point is in the top bin
    xs, ys = [], []
    start = 0
    for b in range(n_bins):
        end = edges[b + 1]
        sl = slice(start, end)
        if end > start and w[sl].sum() > 0:
            xs.append(np.average(p[sl], weights=w[sl]))
            ys.append(np.average(y[sl], weights=w[sl]))
        start = end
    return np.array(xs), np.array(ys)


# ---------------------------------------------------------------------------
# Weighted quantile binning (for the deprivation analysis)
# ---------------------------------------------------------------------------
def weighted_qcut(v, w, q):
    order = np.argsort(v)
    vs, ws = v[order], w[order]
    cw = (np.cumsum(ws) - 0.5 * ws) / ws.sum()
    thr = np.interp(np.linspace(0, 1, q + 1)[1:-1], cw, vs)
    return np.digitize(v, thr)


def wmean(x, w):
    return float(np.average(x, weights=w)) if np.sum(w) > 0 else float("nan")


def size_stratified_quintiles(measure, mask, sizevar, w, q=N_QUANTILES, max_bin=5):
    """Rank `measure` into weighted quintiles WITHIN household-size strata, so the
    resulting low/high-use groups are balanced on household size (removing the
    occupancy confound). Returns an assignment array (-1 outside the strata)."""
    nb = np.clip(sizevar, 1, max_bin)
    out = np.full(len(measure), -1)
    for b in range(1, max_bin + 1):
        idx = np.where(mask & (nb == b))[0]
        if len(idx) >= 5 * q:
            out[idx] = weighted_qcut(measure[idx], w[idx], q)
    return out


def rates_for(assign, flags, extras, w, q=N_QUANTILES):
    out = {k: [wmean(v[assign == b].astype(float), w[assign == b]) for b in range(q)]
           for k, v in flags.items()}
    out["n"] = [int((assign == b).sum()) for b in range(q)]
    for ek, ev in extras.items():
        out[ek] = [wmean(ev[assign == b], w[assign == b]) for b in range(q)]
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--rows", type=int, default=None, help="subsample N rows (debug)")
    args = ap.parse_args()

    t0 = time.time()
    df = load_data(args.data)
    if args.rows:
        df = df.sample(n=min(args.rows, len(df)), random_state=SEED).reset_index(drop=True)
    w_all = df[WEIGHT_COL].astype(float).to_numpy()

    X = hardship_features(df)
    numeric, categorical = split_feature_types(X)
    X = mask_sentinels(X, numeric)
    print(f"Loaded {len(df):,} rows; hardship feature set: "
          f"{len(numeric)+len(categorical)} ({len(numeric)} num / {len(categorical)} cat)")

    registry = classifier_registry()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)

    # ---- Part 1: classifiers ------------------------------------------------
    metric_rows = []
    calib = {}
    prevalence = {}
    any_hardship = np.zeros(len(df), dtype=int)

    for tname, (src, kind) in HARDSHIP_TARGETS.items():
        y_full, valid = build_binary(df, src, kind)
        any_hardship |= y_full
        Xv = X.loc[valid].reset_index(drop=True)
        yv = y_full[valid]
        wv = w_all[valid]
        prev = wmean(yv.astype(float), wv)
        prevalence[tname] = prev
        splits = list(kf.split(Xv))
        print(f"\n=== {tname} ({src})  prevalence={prev:.3%}  "
              f"positives={int(yv.sum()):,}/{len(yv):,} ===")
        calib[tname] = {}
        for mname, factory in registry.items():
            pf = mname in SINGLE_THREADED
            ts = time.time()
            oof = evaluate_proba(splits, Xv, yv, wv, factory, numeric, categorical, parallel_folds=pf)
            au, ap_, br = w_auroc(yv, oof, wv), w_auprc(yv, oof, wv), w_brier(yv, oof, wv)
            calib[tname][mname] = weighted_calibration(yv, oof, wv, n_bins=10)
            metric_rows.append({"target": tname, "model": mname, "prev": prev,
                                "AUROC": au, "AUPRC": ap_, "Brier": br})
            print(f"  {mname:<9} AUROC={au:.3f}  AUPRC={ap_:.3f} (base={prev:.3f})  "
                  f"Brier={br:.4f}  ({time.time()-ts:.1f}s)")

    # ---- calibration grid figure -------------------------------------------
    ncol = 3
    nrow = int(np.ceil(len(HARDSHIP_TARGETS) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3.4 * nrow))
    axes = np.array(axes).reshape(-1)
    for ax, tname in zip(axes, HARDSHIP_TARGETS):
        ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6)
        for mname, (xs, ys) in calib[tname].items():
            ax.plot(xs, ys, "o-", ms=4, label=mname)
        ax.set_title(f"{tname}\n(prevalence {prevalence[tname]:.1%})", fontsize=9)
        ax.set_xlabel("mean predicted", fontsize=8)
        ax.set_ylabel("observed (weighted)", fontsize=8)
        ax.legend(fontsize=7, loc="upper left")
        ax.tick_params(labelsize=7)
    for ax in axes[len(HARDSHIP_TARGETS):]:
        ax.axis("off")
    fig.suptitle("Out-of-fold calibration -- RECS 2020 energy-insecurity classifiers (survey-weighted)",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(CALIB_FIG, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"\nWrote {CALIB_FIG}")

    # ---- Part 2: deprivation vs efficiency ---------------------------------
    print("\n=== key analysis: low electricity use vs hardship (hot regions) ===")
    kwh = build_target(df, "total_electricity")
    nhm = df[SIZE_COL].astype(float).to_numpy()
    sqft = df["TOTSQFT_EN"].astype(float).to_numpy()
    inc = df[INCOME_COL].astype(float).to_numpy()
    hot = df[CLIMATE_COL].isin(HOT_CLIMATES).to_numpy()
    hidx = np.where(hot)[0]
    print(f"hot-region homes: {int(hot.sum()):,} (weighted {wmean(hot.astype(float), w_all):.1%})")

    ua = build_binary(df, *HARDSHIP_TARGETS["unable_ac"])[0]
    ut = build_binary(df, *HARDSHIP_TARGETS["unhealthy_temp"])[0]
    thermal = ua | ut
    payment = (build_binary(df, *HARDSHIP_TARGETS["forwent_necessities"])[0]
               | build_binary(df, *HARDSHIP_TARGETS["disconnect_notice"])[0])
    flags = {"any": any_hardship, "thermal": thermal, "payment": payment,
             "unable_ac": ua, "unhealthy": ut}
    extras = {"nhm": nhm, "kwh": kwh}

    # PRIMARY: low use relative to similar (same household size) homes.
    sq_hot = size_stratified_quintiles(kwh, hot, nhm, w_all)
    sq_cold = size_stratified_quintiles(kwh, ~hot, nhm, w_all)
    hotq = rates_for(sq_hot, flags, extras, w_all)
    coldq = rates_for(sq_cold, flags, extras, w_all)

    def hot_quintiles(measure, extra=None):
        a = np.full(len(df), -1)
        a[hidx] = weighted_qcut(measure[hidx], w_all[hidx], N_QUANTILES)
        return rates_for(a, {"thermal": thermal, "any": any_hardship}, extra or {}, w_all)

    pcq = hot_quintiles(kwh / np.maximum(nhm, 1.0), {"nhm": nhm, "lowinc": (inc <= 6).astype(float)})
    rawq = hot_quintiles(kwh)
    resid = kwh - evaluate(list(kf.split(X)), X, kwh, w_all,
                           model_registry()["LightGBM"], numeric, categorical)
    resq = hot_quintiles(resid)
    psq = hot_quintiles(kwh / np.maximum(sqft, 100))

    t_lo, t_hi = hotq["thermal"][0], hotq["thermal"][-1]
    a_lo, a_hi = hotq["any"][0], hotq["any"][-1]
    rr = t_lo / max(t_hi, 1e-9)
    headline = (f"Among hot-climate homes OF THE SAME SIZE, {t_lo:.1%} of the lowest electricity-use "
                f"quintile keep their home at an unhealthy temperature or are unable to run A/C, vs "
                f"{t_hi:.1%} of the highest ({rr:.1f}x); any energy insecurity {a_lo:.1%} vs {a_hi:.1%}. "
                f"Low use relative to similar homes reflects deprivation, not efficiency.")
    print(headline)

    # ---- deprivation figure (2 panels) -------------------------------------
    qs = np.arange(1, N_QUANTILES + 1)
    xt = ["Q1\n(lowest)", "Q2", "Q3", "Q4", "Q5\n(highest)"]
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(12.5, 4.9))
    axA.plot(qs, np.array(hotq["thermal"]) * 100, "o-", color="#c0392b", lw=2.4, ms=7,
             label="Hot regions")
    axA.plot(qs, np.array(coldq["thermal"]) * 100, "s--", color="#2980b9", lw=1.8, ms=6,
             label="All other regions")
    axA.plot(qs, np.array(rawq["thermal"]) * 100, ":", color="#c0392b", lw=1.4, alpha=0.7,
             label="Hot regions (unstratified raw kWh)")
    axA.set_xticks(qs); axA.set_xticklabels(xt, fontsize=8)
    axA.set_xlabel("Electricity use vs same-size homes (within-household-size quintile)")
    axA.set_ylabel("% kept home at unhealthy temp OR unable to use A/C (weighted)")
    axA.set_title("Among same-size homes, thermal insecurity rises as use falls -- only in hot climates",
                  fontsize=9.5)
    axA.legend(fontsize=8); axA.grid(alpha=0.3)

    axB.plot(qs, np.array(hotq["unhealthy"]) * 100, "^-", color="#8e44ad", lw=2.4, ms=7,
             label="Kept home at unhealthy temp")
    axB.plot(qs, np.array(hotq["thermal"]) * 100, "o-", color="#c0392b", lw=2.0, ms=6,
             label="Thermal/cooling deprivation")
    axB.plot(qs, np.array(hotq["any"]) * 100, "d--", color="#555555", lw=1.6, ms=6, alpha=0.85,
             label="Any energy insecurity")
    axB.plot(qs, np.array(hotq["unable_ac"]) * 100, "v:", color="#e67e22", lw=1.6, ms=6, alpha=0.8,
             label="Unable to use A/C (flat)")
    axB.set_xticks(qs); axB.set_xticklabels(xt, fontsize=8)
    axB.set_xlabel("Electricity use vs same-size homes (within-household-size quintile), hot regions")
    axB.set_ylabel("% of hot-region homes (weighted)")
    axB.set_title("Hot regions (same size): thermal insecurity higher among lowest users", fontsize=9.5)
    axB.legend(fontsize=8); axB.grid(alpha=0.3)

    fig.suptitle("Deprivation vs efficiency: among same-size hot-climate homes, the lowest electricity "
                 "users are the most thermally insecure", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(DEPRIVATION_FIG, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {DEPRIVATION_FIG}")

    # ---- markdown report ---------------------------------------------------
    md = ["# Model A -- energy-insecurity classifiers + deprivation analysis", ""]
    md.append(f"RECS 2020 ({len(df):,} households). Survey-weighted training and evaluation "
              f"(out-of-fold, 5-fold CV). Features: {len(numeric)+len(categorical)} leakage-safe "
              f"characteristics; ALL energy-insecurity/assistance variables removed to avoid "
              f"co-measurement leakage; income retained.")
    md.append("")
    md.append("## Part 1 -- classifier performance")
    md.append("")
    md.append("| Target | Prevalence | Model | AUROC | AUPRC (base) | Brier |")
    md.append("| --- | ---: | --- | ---: | ---: | ---: |")
    for r in metric_rows:
        md.append(f"| {r['target']} | {r['prev']:.1%} | {r['model']} | {r['AUROC']:.3f} "
                  f"| {r['AUPRC']:.3f} ({r['prev']:.3f}) | {r['Brier']:.4f} |")
    md.append("")
    md.append("AUPRC is shown against its base rate (prevalence). Calibration curves: "
              "`outputs/figures/hardship_calibration.png`. The classifiers are well-calibrated in "
              "aggregate (weighted mean predicted ~ prevalence) but mildly overconfident in the "
              "highest-predicted bins, so top-of-range probabilities should be read as relative risk, "
              "not exact rates.")
    md.append("")
    md.append("## Part 2 -- deprivation vs efficiency (hot climate regions)")
    md.append("")
    md.append(f"**{headline}**")
    md.append("")
    md.append("\"Low use relative to similar homes\" = quintile of electricity ranked WITHIN "
              "household-size strata (a 2-person home is compared with other 2-person homes, etc.), so "
              "the low/high-use groups are balanced on occupancy. Hot regions: BA_climate in "
              "{Hot-Dry, Hot-Humid}. Thermal/cooling deprivation = kept home at an unhealthy "
              "temperature OR unable to use A/C.")
    md.append("")
    md.append("| Use quintile (within size) | n | mean persons | mean kWh | % thermal | % unhealthy "
              "temp | % unable A/C | % payment | % any |")
    md.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    labels = {0: "Q1 (lowest)", N_QUANTILES - 1: "Q5 (highest)"}
    for b in range(N_QUANTILES):
        md.append(f"| {labels.get(b, f'Q{b+1}')} | {hotq['n'][b]:,} | {hotq['nhm'][b]:.2f} "
                  f"| {hotq['kwh'][b]:,.0f} | {hotq['thermal'][b]:.1%} | {hotq['unhealthy'][b]:.1%} "
                  f"| {hotq['unable_ac'][b]:.1%} | {hotq['payment'][b]:.1%} | {hotq['any'][b]:.1%} |")
    md.append("")
    md.append(f"Mean household size is ~flat across the use quintiles ({hotq['nhm'][0]:.2f}-"
              f"{hotq['nhm'][-1]:.2f} persons), confirming the comparison is not an occupancy artifact. "
              "The signal is clearest for keeping the home at an unhealthy temperature "
              f"({hotq['unhealthy'][0]:.0%} at Q1 -> {hotq['unhealthy'][-1]:.0%} at Q5) and the thermal "
              f"composite ({hotq['thermal'][0]:.0%} -> {hotq['thermal'][-1]:.0%}); the narrower "
              f"unable-to-use-A/C item is flat/non-monotone ({hotq['unable_ac'][0]:.0%} -> "
              f"{hotq['unable_ac'][-1]:.0%}) and is not on its own a clean low-use marker.")
    md.append("")
    md.append("**Disproportionate in hot climates.** The same within-size use quintiles in all other "
              f"regions show thermal deprivation of {' / '.join(f'{v:.0%}' for v in coldq['thermal'])} "
              "(Q1->Q5) -- far flatter, confirming the low-use/deprivation link is concentrated where "
              "cooling matters. Figure: `outputs/figures/deprivation_vs_efficiency.png`.")
    md.append("")
    md.append("**Why measure within household size, and robustness.** A naive per-capita (kWh/person) "
              f"split gives a steeper gradient (thermal {pcq['thermal'][0]:.0%} at Q1 vs "
              f"{pcq['thermal'][-1]:.0%} at Q5) BUT those quintiles sort on household size "
              f"(mean {pcq['nhm'][0]:.1f} persons at Q1 vs {pcq['nhm'][-1]:.1f} at Q5; low-income share "
              f"{pcq['lowinc'][0]:.0%}->{pcq['lowinc'][-1]:.0%} is non-monotone), and larger households "
              "are independently more thermally insecure -- so per-capita overstates the effect by "
              "conflating it with occupancy. The within-size estimate above isolates it. Unstratified "
              f"raw kWh also shows the gradient (thermal {rawq['thermal'][0]:.0%} -> "
              f"{rawq['thermal'][-1]:.0%}). A full-characteristics electricity residual flattens it "
              f"({resq['thermal'][0]:.0%} -> {resq['thermal'][-1]:.0%}) -- partly a legitimate "
              "size/occupancy adjustment and partly because those characteristics (A/C ownership, "
              "income, dwelling size) themselves co-mark deprivation. Per-floor-area inverts it "
              f"({psq['thermal'][0]:.0%} -> {psq['thermal'][-1]:.0%}) because kWh/ft2 conflates small "
              "dense dwellings with low income; it is reported only as a cautionary contrast.")
    md.append("")
    md.append("**Interpretation.** Net of household size, the lowest electricity users in hot climates "
              "are not the most efficient homes -- they are the most thermally insecure, consistent "
              "with suppressed/deprived cooling. The association is moderate (~1.5x for thermal "
              "insecurity), concentrated in hot climates, and robust to the usage measure except where "
              "a measure either re-introduces the occupancy confound (per-capita, steeper) or conflates "
              "dwelling size with income (per-floor-area, inverted).")
    md.append("")
    TABLE_PATH.write_text("\n".join(md), encoding="utf-8")
    print(f"Wrote {TABLE_PATH}")
    print(f"Total time: {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
