"""Model A -- baseline supervised models for RECS 2020 energy outcomes.

Predicts four targets using ONLY leakage-safe features (from
``src.leakage_dictionary``):

    (i)   total_electricity   y = KWH        (site electricity, kWh)
    (ii)  total_gas           y = BTUNG      (natural gas, thousand Btu; 0 for non-gas homes)
    (iii) annual_expenditure  y = TOTALDOL   (total energy cost, all fuels, $)
    (iv)  energy_burden       y = TOTALDOL / income  (cost as a share of income)

For energy burden the categorical income variable ``MONEYPY`` is mapped to a
bracket midpoint (``MONEYPY_MIDPOINT``); the top open bracket ($150k+) uses
$200,000. ``MONEYPY`` itself is NOT a feature for burden (it defines the target).

Six models are compared -- Ridge, ElasticNet, RandomForest, XGBoost, LightGBM,
CatBoost -- as untuned baselines. RECS survey weights (``NWEIGHT``) are used both
in training (``sample_weight``) and in evaluation (weighted MAE / RMSE / R2).

Validation:
    (a) random 5-fold CV (pooled out-of-fold metrics)
    (b) leave-one-Census-division-out (10 folds, generalization to unseen geography)
    (c) best-model out-of-fold error broken out by income bracket and by tenure

Outputs:
    outputs/tables/model_a_performance.md   -- all metrics + breakdowns
    outputs/figures/shap_<target>_*.png     -- SHAP feature importance (best model)

Run:
    .venv/Scripts/python src/model_a_train.py            # full run
    python src/model_a_train.py --quick --rows 3000      # fast smoke run
"""
from __future__ import annotations

import argparse
import sys
import time
import urllib.request
import warnings
from pathlib import Path

# Benign: LightGBM/sklearn feature-name notice and linear-model convergence chatter.
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message=".*valid feature names.*")
try:
    from sklearn.exceptions import ConvergenceWarning
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
except Exception:
    pass

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.leakage_dictionary import safe_features, assert_no_leakage  # noqa: E402

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SEED = 42
DATA_URL = "https://www.eia.gov/consumption/residential/data/2020/csv/recs2020_public_v7.csv"
DEFAULT_DATA = ROOT / "data" / "raw" / "recs2020_public_v7.csv"
TABLE_PATH = ROOT / "outputs" / "tables" / "model_a_performance.md"
FIG_DIR = ROOT / "outputs" / "figures"

WEIGHT_COL = "NWEIGHT"
DIVISION_COL = "DIVISION"
INCOME_COL = "MONEYPY"
TENURE_COL = "KOWNRENT"
# Geographic string duplicates of STATE_FIPS -- drop to avoid 3x redundancy.
DROP_FEATURES = {"state_name", "state_postal"}

TARGETS = {
    "total_electricity": "KWH",
    "total_gas": "BTUNG",
    "annual_expenditure": "TOTALDOL",
    "energy_burden": "__BURDEN__",  # derived below
}
TARGET_UNITS = {
    "total_electricity": "kWh",
    "total_gas": "thousand Btu",
    "annual_expenditure": "USD",
    "energy_burden": "fraction of income",
}

MONEYPY_MIDPOINT = {
    1: 2_500, 2: 6_250, 3: 8_750, 4: 11_250, 5: 13_750, 6: 17_500, 7: 22_500,
    8: 27_500, 9: 32_500, 10: 37_500, 11: 45_000, 12: 55_000, 13: 67_500,
    14: 87_500, 15: 125_000, 16: 200_000,
}
MONEYPY_LABEL = {
    1: "<$5k", 2: "$5-7.5k", 3: "$7.5-10k", 4: "$10-12.5k", 5: "$12.5-15k",
    6: "$15-20k", 7: "$20-25k", 8: "$25-30k", 9: "$30-35k", 10: "$35-40k",
    11: "$40-50k", 12: "$50-60k", 13: "$60-75k", 14: "$75-100k",
    15: "$100-150k", 16: "$150k+",
}
TENURE_LABEL = {1: "Owner", 2: "Renter", 3: "Occupied without rent"}

CAT_MAX_CARDINALITY = 15  # numeric cols with <= this many uniques are treated categorical
# High-cardinality nominal codes that must NOT be modeled as a continuous axis.
CATEGORICAL_OVERRIDE = {"STATE_FIPS"}  # 51 FIPS codes (codebook type 'Char')
# RECS reserved "Not applicable" code. Masked to NaN on numeric columns where it
# is the *only* negative value, so genuine negatives (e.g. DBT99 design temps
# down to -45F) are preserved while sentinels are imputed rather than scaled.
NA_SENTINEL = -2


# ---------------------------------------------------------------------------
# Model registry (fresh estimator per fold)
# ---------------------------------------------------------------------------
def model_registry(quick: bool = False, gpu: bool = False) -> dict:
    rf_trees = 60 if quick else 150
    boost = 150 if quick else 400
    cat_iters = 120 if quick else 300
    reg: dict = {}
    reg["Ridge"] = lambda: Ridge(alpha=10.0, random_state=SEED)
    # alpha/tol/selection tuned for fast convergence on the wide (~1.1k col)
    # one-hot design: alpha=0.5 converges in ~35 iters vs ~135 at alpha=0.1.
    reg["ElasticNet"] = lambda: ElasticNet(
        alpha=0.5, l1_ratio=0.5, max_iter=1000, tol=1e-2,
        selection="random", random_state=SEED)
    reg["RandomForest"] = lambda: RandomForestRegressor(
        n_estimators=rf_trees, min_samples_leaf=5, n_jobs=-1, random_state=SEED)
    try:
        from xgboost import XGBRegressor
        xgb_kw = dict(n_estimators=boost, max_depth=6, learning_rate=0.05, subsample=0.8,
                      colsample_bytree=0.8, tree_method="hist", random_state=SEED)
        xgb_kw["device"] = "cuda" if gpu else "cpu"
        if not gpu:
            xgb_kw["n_jobs"] = -1
        reg["XGBoost"] = lambda kw=xgb_kw: XGBRegressor(**kw)
    except Exception as e:  # pragma: no cover
        print(f"  [skip XGBoost: {e}]")
    try:
        from lightgbm import LGBMRegressor
        # NB: the LightGBM pip wheel is CPU-only; GPU needs a custom build.
        reg["LightGBM"] = lambda: LGBMRegressor(
            n_estimators=boost, num_leaves=63, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, n_jobs=-1, random_state=SEED, verbose=-1)
    except Exception as e:  # pragma: no cover
        print(f"  [skip LightGBM: {e}]")
    try:
        from catboost import CatBoostRegressor
        cat_kw = dict(iterations=cat_iters, depth=6, learning_rate=0.05, random_seed=SEED,
                      verbose=0, allow_writing_files=False)
        if gpu:
            cat_kw["task_type"] = "GPU"
            cat_kw["devices"] = "0"
        else:
            cat_kw["thread_count"] = -1
        reg["CatBoost"] = lambda kw=cat_kw: CatBoostRegressor(**kw)
    except Exception as e:  # pragma: no cover
        print(f"  [skip CatBoost: {e}]")
    return reg


TREE_MODELS = {"RandomForest", "XGBoost", "LightGBM", "CatBoost"}
# Single-threaded estimators: fit their CV/LODO folds concurrently to use idle cores.
SINGLE_THREADED_MODELS = {"Ridge", "ElasticNet"}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading RECS 2020 microdata -> {path} ...")
        req = urllib.request.Request(DATA_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req) as r, open(path, "wb") as f:
            f.write(r.read())
    df = pd.read_csv(path)
    print(f"Loaded {len(df):,} rows x {df.shape[1]} cols from {path.name}")
    return df


def build_target(df: pd.DataFrame, target: str) -> np.ndarray:
    if target == "energy_burden":
        income = df[INCOME_COL].map(MONEYPY_MIDPOINT).astype(float)
        return (df["TOTALDOL"].astype(float) / income).to_numpy()
    return df[TARGETS[target]].astype(float).to_numpy()


def feature_frame(df: pd.DataFrame, target: str) -> pd.DataFrame:
    cols = [c for c in safe_features(target, df.columns) if c not in DROP_FEATURES]
    assert_no_leakage(target, cols)  # defensive guard before modeling
    X = df[cols].copy()
    # drop all-NaN / constant columns
    X = X.loc[:, X.notna().any(axis=0)]
    X = X.loc[:, X.nunique(dropna=False) > 1]
    return X


def split_feature_types(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    categorical, numeric = [], []
    for c in X.columns:
        # Explicit nominal overrides, non-numeric dtypes (incl. pandas 3.0 string
        # columns like "3A"), and low-cardinality coded integers -> categorical.
        if (c in CATEGORICAL_OVERRIDE or not is_numeric_dtype(X[c])
                or X[c].nunique(dropna=True) <= CAT_MAX_CARDINALITY):
            categorical.append(c)
        else:
            numeric.append(c)
    return numeric, categorical


def mask_sentinels(X: pd.DataFrame, numeric_cols: list[str]) -> pd.DataFrame:
    """Replace the RECS ``-2`` 'Not applicable' sentinel with NaN on numeric
    columns where it is the only negative value, so the per-fold imputer handles
    it as missing instead of the scaler treating it as a real low measurement.
    Columns with a range of genuine negatives (e.g. DBT99) are left untouched.
    """
    X = X.copy()
    for c in numeric_cols:
        neg = X[c] < 0
        if neg.any() and bool((X[c][neg] == NA_SENTINEL).all()):
            X[c] = X[c].mask(X[c] == NA_SENTINEL)
    return X


def make_pipeline(model_factory, numeric: list[str], categorical: list[str]) -> Pipeline:
    num = Pipeline([("impute", SimpleImputer(strategy="median")),
                    ("scale", StandardScaler())])
    cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                             min_frequency=50, sparse_output=False,
                                             dtype=np.float32))])
    pre = ColumnTransformer([("num", num, numeric), ("cat", cat, categorical)],
                            remainder="drop")
    return Pipeline([("pre", pre), ("model", model_factory())])


# ---------------------------------------------------------------------------
# Weighted metrics
# ---------------------------------------------------------------------------
def w_mae(y, p, w):
    return float(np.average(np.abs(y - p), weights=w))


def w_rmse(y, p, w):
    return float(np.sqrt(np.average((y - p) ** 2, weights=w)))


def w_r2(y, p, w):
    ybar = np.average(y, weights=w)
    ss_res = np.sum(w * (y - p) ** 2)
    ss_tot = np.sum(w * (y - ybar) ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")


def weighted_metrics(y, p, w) -> dict:
    return {"MAE": w_mae(y, p, w), "RMSE": w_rmse(y, p, w), "R2": w_r2(y, p, w)}


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def _fit_fold(model_factory, numeric, categorical, X, y, w, tr, te):
    pipe = make_pipeline(model_factory, numeric, categorical)
    pipe.fit(X.iloc[tr], y[tr], model__sample_weight=w[tr])
    return te, pipe.predict(X.iloc[te])


def evaluate(splits, X, y, w, model_factory, numeric, categorical,
             parallel_folds: bool = False) -> np.ndarray:
    """Return pooled out-of-fold predictions across the given splits.

    ``parallel_folds=True`` fits the folds concurrently across all CPU cores --
    used for single-threaded estimators (linear models) so the otherwise-idle
    cores are put to work. Tree models parallelize internally, so they keep
    folds sequential to avoid oversubscription. Results are identical either way
    (folds are independent and each estimator is seeded).
    """
    oof = np.full(len(y), np.nan)
    splits = list(splits)
    if parallel_folds:
        results = Parallel(n_jobs=-1)(
            delayed(_fit_fold)(model_factory, numeric, categorical, X, y, w, tr, te)
            for tr, te in splits)
    else:
        results = [_fit_fold(model_factory, numeric, categorical, X, y, w, tr, te)
                   for tr, te in splits]
    for te, pred in results:
        oof[te] = pred
    return oof


def breakdown(y, p, w, grp_codes, labels) -> pd.DataFrame:
    rows = []
    for code in sorted(pd.unique(grp_codes[~pd.isna(grp_codes)])):
        m = grp_codes == code
        if m.sum() == 0:
            continue
        rows.append({
            "group": labels.get(int(code), str(code)),
            "n": int(m.sum()),
            "wMAE": w_mae(y[m], p[m], w[m]),
            "wRMSE": w_rmse(y[m], p[m], w[m]),
            "wR2": w_r2(y[m], p[m], w[m]),
            "mean_actual": float(np.average(y[m], weights=w[m])),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# SHAP
# ---------------------------------------------------------------------------
def shap_figures(name, model_name, pipe, X, target, fig_dir, n_sample=2000):
    try:
        import shap
    except Exception as e:  # pragma: no cover
        print(f"  [SHAP unavailable: {e}]")
        return
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(X), size=min(n_sample, len(X)), replace=False)
    pre = pipe[:-1]
    model = pipe[-1]
    Xt = pre.transform(X.iloc[idx])
    feat_names = list(pre.get_feature_names_out())
    try:
        if model_name in TREE_MODELS:
            explainer = shap.TreeExplainer(model)
            sv = explainer.shap_values(Xt)
        else:
            bg = shap.sample(Xt, min(200, len(Xt)), random_state=SEED)
            explainer = shap.LinearExplainer(model, bg)
            sv = explainer.shap_values(Xt)
    except Exception as e:
        print(f"  [SHAP failed for {target}/{model_name}: {e}]")
        return
    for kind in ("bar", "dot"):
        plt.figure()
        shap.summary_plot(sv, Xt, feature_names=feat_names, plot_type=kind,
                          max_display=20, show=False)
        plt.title(f"SHAP ({kind}) -- {target} -- {model_name}")
        out = fig_dir / f"shap_{target}_{kind}.png"
        plt.savefig(out, bbox_inches="tight", dpi=120)
        plt.close()
        print(f"  wrote {out.name}")


# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------
def fmt(x, target):
    if pd.isna(x):
        return "n/a"
    if target == "energy_burden":
        return f"{x:.4f}"
    return f"{x:,.1f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--rows", type=int, default=None, help="subsample N rows (debug)")
    ap.add_argument("--quick", action="store_true", help="fewer trees (faster)")
    ap.add_argument("--no-shap", action="store_true")
    ap.add_argument("--gpu", action="store_true",
                    help="run XGBoost/CatBoost on the GPU (CUDA); LightGBM stays CPU")
    ap.add_argument("--targets", nargs="*", default=list(TARGETS))
    ap.add_argument("--models", nargs="*", default=None)
    args = ap.parse_args()

    t0 = time.time()
    df = load_data(args.data)
    if args.rows:
        df = df.sample(n=min(args.rows, len(df)), random_state=SEED).reset_index(drop=True)
    w_all = df[WEIGHT_COL].astype(float).to_numpy()
    registry = model_registry(quick=args.quick, gpu=args.gpu)
    if args.models:
        registry = {k: v for k, v in registry.items() if k in args.models}
    model_names = list(registry)
    print(f"Models: {model_names}  (GPU boosters: {args.gpu})")

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_PATH.parent.mkdir(parents=True, exist_ok=True)

    md = ["# Model A -- performance (leakage-safe features)", ""]
    md.append(f"RECS 2020 ({len(df):,} households). Survey-weighted training "
              f"(`sample_weight=NWEIGHT`) and evaluation (weighted MAE/RMSE/R2). "
              f"Models are untuned baselines. Validation: random 5-fold CV and "
              f"leave-one-Census-division-out (LODO, 10 folds). "
              f"Boosters on GPU: {args.gpu}.")
    md.append("")
    md.append("| Target | y | SAFE features | n |")
    md.append("| --- | --- | ---: | ---: |")

    target_results = {}
    for target in args.targets:
        y = build_target(df, target)
        X = feature_frame(df, target)
        numeric, categorical = split_feature_types(X)
        X = mask_sentinels(X, numeric)  # -2 'Not applicable' -> NaN on numeric cols
        n_feat = len(numeric) + len(categorical)
        ok = np.isfinite(y)
        md.append(f"| {target} | {TARGETS[target] if target!='energy_burden' else 'TOTALDOL/income'} "
                  f"| {n_feat} ({len(numeric)} num / {len(categorical)} cat) | {int(ok.sum()):,} |")
        target_results[target] = dict(y=y, X=X, numeric=numeric, categorical=categorical, ok=ok)
    md.append("")

    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    logo = LeaveOneGroupOut()

    for target in args.targets:
        R = target_results[target]
        y, X, numeric, categorical, ok = R["y"], R["X"], R["numeric"], R["categorical"], R["ok"]
        Xv = X.loc[ok].reset_index(drop=True)
        yv = y[ok]
        wv = w_all[ok]
        groups = df.loc[ok, DIVISION_COL].to_numpy()
        unit = TARGET_UNITS[target]
        print(f"\n=== {target}  (n={len(yv):,}, {len(numeric)} num / {len(categorical)} cat feats) ===")

        cv_splits_idx = list(kf.split(Xv))
        lodo_splits_idx = list(logo.split(Xv, yv, groups))

        rows, cv_oof_store = [], {}
        for mname in model_names:
            factory = registry[mname]
            pf = mname in SINGLE_THREADED_MODELS  # parallelize folds for linear models
            ts = time.time()
            cv_oof = evaluate(cv_splits_idx, Xv, yv, wv, factory, numeric, categorical, parallel_folds=pf)
            lodo_oof = evaluate(lodo_splits_idx, Xv, yv, wv, factory, numeric, categorical, parallel_folds=pf)
            cv_m = weighted_metrics(yv, cv_oof, wv)
            lodo_m = weighted_metrics(yv, lodo_oof, wv)
            cv_oof_store[mname] = cv_oof
            rows.append({"model": mname, "cv": cv_m, "lodo": lodo_m})
            print(f"  {mname:<13} CV R2={cv_m['R2']:.3f}  LODO R2={lodo_m['R2']:.3f}  "
                  f"({time.time()-ts:.1f}s)")

        best = max(rows, key=lambda r: (r["lodo"]["R2"] if np.isfinite(r["lodo"]["R2"]) else -1e9))
        best_name = best["model"]

        # ---- write model comparison table
        md.append(f"## {target}  (target unit: {unit})")
        md.append("")
        md.append("| Model | CV wMAE | CV wRMSE | CV wR2 | LODO wMAE | LODO wRMSE | LODO wR2 |")
        md.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for r in rows:
            star = " **<- best**" if r["model"] == best_name else ""
            md.append(f"| {r['model']}{star} | {fmt(r['cv']['MAE'],target)} | "
                      f"{fmt(r['cv']['RMSE'],target)} | {r['cv']['R2']:.3f} | "
                      f"{fmt(r['lodo']['MAE'],target)} | {fmt(r['lodo']['RMSE'],target)} | "
                      f"{r['lodo']['R2']:.3f} |")
        md.append("")
        md.append(f"Best by LODO wR2: **{best_name}**. Breakdowns below use its random-5-fold "
                  f"out-of-fold predictions.")
        md.append("")

        # ---- breakdowns (c)
        best_oof = cv_oof_store[best_name]
        inc = df.loc[ok, INCOME_COL].to_numpy()
        ten = df.loc[ok, TENURE_COL].to_numpy()

        bi = breakdown(yv, best_oof, wv, inc, MONEYPY_LABEL)
        md.append(f"### {target} -- error by income bracket ({best_name})")
        md.append("")
        md.append("| Income bracket | n | wMAE | wRMSE | wR2 | mean actual |")
        md.append("| --- | ---: | ---: | ---: | ---: | ---: |")
        for _, rr in bi.iterrows():
            md.append(f"| {rr['group']} | {int(rr['n']):,} | {fmt(rr['wMAE'],target)} | "
                      f"{fmt(rr['wRMSE'],target)} | {rr['wR2']:.3f} | {fmt(rr['mean_actual'],target)} |")
        md.append("")

        bt = breakdown(yv, best_oof, wv, ten, TENURE_LABEL)
        md.append(f"### {target} -- error by tenure ({best_name})")
        md.append("")
        md.append("| Tenure | n | wMAE | wRMSE | wR2 | mean actual |")
        md.append("| --- | ---: | ---: | ---: | ---: | ---: |")
        for _, rr in bt.iterrows():
            md.append(f"| {rr['group']} | {int(rr['n']):,} | {fmt(rr['wMAE'],target)} | "
                      f"{fmt(rr['wRMSE'],target)} | {rr['wR2']:.3f} | {fmt(rr['mean_actual'],target)} |")
        md.append("")

        # ---- SHAP for best model (refit on full data)
        if not args.no_shap:
            print(f"  SHAP for best model ({best_name}) ...")
            pipe = make_pipeline(registry[best_name], numeric, categorical)
            pipe.fit(Xv, yv, model__sample_weight=wv)
            shap_figures(target, best_name, pipe, Xv, target, FIG_DIR)
            md.append(f"SHAP feature importance (best model): "
                      f"`outputs/figures/shap_{target}_bar.png`, `shap_{target}_dot.png`.")
            md.append("")

    md.append("---")
    md.append("")
    md.append("**Notes.** Features are imputed (median / most-frequent) and one-hot "
              "encoded with rare levels grouped (min_frequency=50); STATE_FIPS is "
              "treated as categorical, and the RECS -2 'Not applicable' code is set "
              "to missing on numeric columns (genuine negatives such as design "
              "temperatures are preserved). Energy burden uses MONEYPY bracket "
              "midpoints ($150k+ -> $200,000). Total gas includes non-gas homes (y=0). "
              "Targets are modeled in natural units (no log transform), so MAE/RMSE "
              "are in those units. Linear models can predict slightly negative "
              "consumption; metrics use raw predictions. Within-stratum R2 in the "
              "income/tenure tables can be strongly negative where the stratum's "
              "outcome variance is small (notably the high-income energy-burden "
              "brackets); weighted MAE/RMSE are the reliable within-group metrics "
              "there. Survey replicate weights (NWEIGHT1-60) are available for proper "
              "variance/CIs but are not used for these point estimates.")
    md.append("")
    TABLE_PATH.write_text("\n".join(md), encoding="utf-8")
    print(f"\nWrote {TABLE_PATH}")
    print(f"Total time: {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
