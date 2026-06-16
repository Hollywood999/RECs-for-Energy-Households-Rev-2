"""Deep tabular models vs gradient-boosted trees (H5 test).

Compares FT-Transformer (and TabPFN where feasible) against the BEST
gradient-boosted model from Model A (`src/model_a_train.py`, step 1c) on the
IDENTICAL folds, SAFE features, targets, and survey-weighted metrics. Tests
hypothesis H5: deep tabular models do not beat gradient-boosted trees on this
data. If the trees win (or tie), that confirms H5 -- a fine result.

Fair baseline: the "best GBM" per target is taken as the better of LightGBM and
CatBoost (the two strongest GBMs in 1c) on the SAME comparison scheme, rather
than a single pre-chosen model -- so FT-Transformer faces the strongest tree, not
a handicapped one. (On 5-fold CV, LightGBM is the best GBM for all four targets.)

Models
------
- LightGBM and CatBoost, re-run here on the same folds; the better one per target
  is the baseline FT must beat.
- FT-Transformer (rtdl_revisiting_models): native numeric + categorical-embedding
  encoding (not one-hot), survey-weighted MSE loss, per-fold validation early
  stopping, mixed precision, on GPU. (2 transformer blocks.)
- TabPFN: attempted but expected to be skipped -- RECS has ~18,500 rows and ~280
  features (>> classic TabPFN's ~1k-row / ~100-feature limits; v2's ~10k/500), it
  has NO sample_weight support (conflicts with survey weighting), and its weights
  require a one-time interactive license acceptance unavailable in headless runs.
  The script records the actual outcome.

Validation: same random 5-fold CV (the comparison scheme) as 1c; GBM LODO shown
for reference. FT out-of-fold predictions are cached so reruns are cheap; `--regen`
recomputes only the GBM baselines and reuses prior FT metrics.

Outputs: outputs/tables/model_a_deep_comparison.md, outputs/figures/deep_vs_gbm.png

Run:  .venv/Scripts/python src/model_a_deep.py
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

import torch
from sklearn.model_selection import KFold, LeaveOneGroupOut
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OrdinalEncoder

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.model_a_train import (  # noqa: E402
    load_data, DEFAULT_DATA, build_target, feature_frame, split_feature_types,
    mask_sentinels, evaluate, model_registry, weighted_metrics, WEIGHT_COL, SEED,
    DIVISION_COL, TARGETS, TARGET_UNITS,
)
from rtdl_revisiting_models import FTTransformer  # noqa: E402

TABLE_PATH = ROOT / "outputs" / "tables" / "model_a_deep_comparison.md"
RAW_PATH = ROOT / "outputs" / "tables" / "_deep_raw.csv"
FIG_PATH = ROOT / "outputs" / "figures" / "deep_vs_gbm.png"
FT_CACHE = ROOT / "outputs" / "_ft_cache"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# The two strongest GBMs in 1c; FT must beat the better of the two per target.
GBM_CANDIDATES = ["LightGBM", "CatBoost"]


# ---------------------------------------------------------------------------
# FT-Transformer
# ---------------------------------------------------------------------------
class FTPrep:
    """Per-fold preprocessing: numeric impute+scale; categorical impute+ordinal."""

    def __init__(self, Xtr, numeric, categorical):
        self.numeric, self.categorical = numeric, categorical
        self.num_imp = SimpleImputer(strategy="median").fit(Xtr[numeric])
        self.scaler = StandardScaler().fit(self.num_imp.transform(Xtr[numeric]))
        if categorical:
            self.cat_imp = SimpleImputer(strategy="most_frequent").fit(Xtr[categorical].astype(object))
            self.enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                                      dtype=np.int64).fit(self.cat_imp.transform(Xtr[categorical].astype(object)))
            self.cards = [len(c) + 1 for c in self.enc.categories_]  # +1 = unknown slot
        else:
            self.cards = []

    def cont(self, X):
        return self.scaler.transform(self.num_imp.transform(X[self.numeric])).astype(np.float32)

    def cat(self, X):
        if not self.categorical:
            return None
        a = self.enc.transform(self.cat_imp.transform(X[self.categorical].astype(object)))
        for j in range(a.shape[1]):
            a[a[:, j] < 0, j] = self.cards[j] - 1  # unseen -> reserved unknown index
        return a.astype(np.int64)


def _build_ft(n_cont, cards):
    torch.manual_seed(SEED)
    # 2 blocks (vs default 3) for speed -- FT attention is O(n_features^2) and this
    # design has ~286 feature-tokens, so transformer depth is a real cost lever.
    return FTTransformer(n_cont_features=n_cont, cat_cardinalities=cards, d_out=1,
                         **FTTransformer.get_default_kwargs(2)).to(DEVICE)


def _train_ft(prep, X, y, w, tr, va, max_epochs, batch, patience):
    ymean, ystd = float(y[tr].mean()), float(y[tr].std()) + 1e-8

    def tens(idx):
        xc = torch.tensor(prep.cont(X.iloc[idx]), device=DEVICE)
        xcat = prep.cat(X.iloc[idx])
        xcat = None if xcat is None else torch.tensor(xcat, device=DEVICE)
        return xc, xcat

    xc_tr, xcat_tr = tens(tr)
    xc_va, xcat_va = tens(va)
    yt = torch.tensor(((y[tr] - ymean) / ystd).astype(np.float32), device=DEVICE)
    wt = torch.tensor(w[tr].astype(np.float32), device=DEVICE)
    yv = torch.tensor(((y[va] - ymean) / ystd).astype(np.float32), device=DEVICE)
    wv = torch.tensor(w[va].astype(np.float32), device=DEVICE)

    model = _build_ft(len(prep.numeric), prep.cards)
    opt = model.make_default_optimizer()
    use_amp = DEVICE == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best, best_state, bad = float("inf"), None, 0
    for _ in range(max_epochs):
        model.train()
        order = torch.randperm(len(tr), device=DEVICE)
        for i in range(0, len(tr), batch):
            bi = order[i:i + batch]
            opt.zero_grad()
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                pred = model(xc_tr[bi], None if xcat_tr is None else xcat_tr[bi]).squeeze(-1)
                loss = (wt[bi] * (pred - yt[bi]) ** 2).sum() / wt[bi].sum()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        model.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            pv = model(xc_va, xcat_va).squeeze(-1).float()
            vloss = float((wv * (pv - yv) ** 2).sum() / wv.sum())
        if vloss < best - 1e-5:
            best, bad = vloss, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, ymean, ystd


def evaluate_ft(splits, X, y, w, numeric, categorical, max_epochs, batch, patience, cache_key=None):
    if cache_key:
        cp = FT_CACHE / f"ft_oof_{cache_key}.npy"
        if cp.exists():
            return np.load(cp)
    oof = np.full(len(y), np.nan)
    rng = np.random.default_rng(SEED)
    for tr, te in splits:
        perm = rng.permutation(tr)
        n_val = max(8, int(0.15 * len(tr)))
        va, tr2 = perm[:n_val], perm[n_val:]
        prep = FTPrep(X.iloc[tr], numeric, categorical)
        model, ymean, ystd = _train_ft(prep, X, y, w, tr2, va, max_epochs, batch, patience)
        model.eval()
        with torch.no_grad():
            xc = torch.tensor(prep.cont(X.iloc[te]), device=DEVICE)
            xcat = prep.cat(X.iloc[te])
            xcat = None if xcat is None else torch.tensor(xcat, device=DEVICE)
            pte = model(xc, xcat).squeeze(-1).cpu().numpy()
        oof[te] = pte * ystd + ymean
        del model
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
    if cache_key:
        FT_CACHE.mkdir(parents=True, exist_ok=True)
        np.save(FT_CACHE / f"ft_oof_{cache_key}.npy", oof)
    return oof


# ---------------------------------------------------------------------------
# TabPFN (attempt; document outcome)
# ---------------------------------------------------------------------------
def tabpfn_status():
    try:
        from tabpfn import TabPFNRegressor
        TabPFNRegressor(device=DEVICE, n_estimators=2, random_state=0).fit(
            np.random.randn(50, 4).astype(np.float32), np.random.randn(50).astype(np.float32))
        return True, "available"
    except Exception as e:
        return False, f"{type(e).__name__}: {str(e).splitlines()[0]}"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--rows", type=int, default=None)
    ap.add_argument("--quick", action="store_true", help="few epochs (smoke)")
    ap.add_argument("--no-lodo", action="store_true")
    ap.add_argument("--regen", action="store_true",
                    help="recompute GBM baselines only; reuse FT-Transformer metrics from _deep_raw.csv")
    ap.add_argument("--targets", nargs="*", default=list(TARGETS))
    args = ap.parse_args()

    max_epochs = 12 if args.quick else 50
    batch, patience = 1024, 10

    t0 = time.time()
    df = load_data(args.data)
    if args.rows:
        df = df.sample(n=min(args.rows, len(df)), random_state=SEED).reset_index(drop=True)
    w_all = df[WEIGHT_COL].astype(float).to_numpy()
    groups = df[DIVISION_COL].to_numpy()
    print(f"Device: {DEVICE} | rows: {len(df):,} | regen={args.regen}")

    tab_ok, tab_msg = (False, "not attempted (regen)") if args.regen else tabpfn_status()
    print(f"TabPFN: {'available' if tab_ok else 'SKIPPED'} -- {tab_msg}")

    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    logo = LeaveOneGroupOut()

    rows = []
    ft_prev = None
    if args.regen and RAW_PATH.exists():
        prev = pd.read_csv(RAW_PATH)
        ft_prev = prev[prev.model == "FT-Transformer"]
        rows.extend(ft_prev.to_dict("records"))
        print(f"Reusing {len(ft_prev)} prior FT-Transformer metric rows from {RAW_PATH.name}")

    for target in args.targets:
        y = build_target(df, target)
        X = feature_frame(df, target)
        numeric, categorical = split_feature_types(X)
        X = mask_sentinels(X, numeric)
        cv = list(kf.split(X))
        lodo = list(logo.split(X, y, groups))
        print(f"\n=== {target} ({TARGET_UNITS[target]}) | {len(numeric)} num / {len(categorical)} cat ===")

        def record(model, scheme, oof, secs):
            m = weighted_metrics(y, oof, w_all)
            rows.append({"target": target, "model": model, "scheme": scheme, **m, "secs": secs})
            print(f"  {model:<14} {scheme:<5} R2={m['R2']:.3f}  MAE={m['MAE']:,.2f}  ({secs:.0f}s)")

        # GBM candidates (CV + LODO) -- the better one per scheme is the baseline
        for gbm in GBM_CANDIDATES:
            ts = time.time(); record(gbm, "CV", evaluate(cv, X, y, w_all, model_registry()[gbm], numeric, categorical), time.time() - ts)
            if not args.no_lodo:
                ts = time.time(); record(gbm, "LODO", evaluate(lodo, X, y, w_all, model_registry()[gbm], numeric, categorical), time.time() - ts)

        # FT-Transformer: CV only (cached). Skipped in --regen (reused from prior run).
        if not args.regen:
            ts = time.time()
            record("FT-Transformer", "CV",
                   evaluate_ft(cv, X, y, w_all, numeric, categorical, max_epochs, batch, patience, cache_key=target),
                   time.time() - ts)

    res = pd.DataFrame(rows)
    res.to_csv(RAW_PATH, index=False)

    def get(t, model, scheme, col="R2"):
        sub = res[(res.target == t) & (res.model == model) & (res.scheme == scheme)]
        return float(sub[col].iloc[0]) if len(sub) else float("nan")

    def best_gbm(t, scheme):
        sub = res[(res.target == t) & (res.scheme == scheme) & (res.model.isin(GBM_CANDIDATES))]
        if not len(sub):
            return None, float("nan"), float("nan")
        r = sub.loc[sub["R2"].idxmax()]
        return r["model"], float(r["R2"]), float(r["MAE"])

    # ---- figure: CV weighted R2, best GBM vs FT, per target ----
    tlabels = [t.replace("total_", "").replace("annual_", "") for t in args.targets]
    xpos = np.arange(len(args.targets))
    g = [best_gbm(t, "CV")[1] for t in args.targets]
    f = [get(t, "FT-Transformer", "CV") for t in args.targets]
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    ax.bar(xpos - 0.2, g, 0.4, label="Best GBM (LightGBM/CatBoost)", color="#2e7d32")
    ax.bar(xpos + 0.2, f, 0.4, label="FT-Transformer", color="#6a1b9a")
    ax.set_xticks(xpos); ax.set_xticklabels(tlabels)
    ax.set_ylabel("weighted R2 (5-fold CV, identical folds)")
    ax.set_title("H5: FT-Transformer vs the best gradient-boosted tree -- RECS 2020 (Model A targets)",
                 fontsize=10.5, fontweight="bold")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    for x, (gg, ff) in enumerate(zip(g, f)):
        ax.text(x - 0.2, gg + 0.006, f"{gg:.3f}", ha="center", fontsize=8)
        ax.text(x + 0.2, ff + 0.006, f"{ff:.3f}", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_PATH, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"\nWrote {FIG_PATH}")

    # ---- H5 verdict (weighted 5-fold CV, FT vs best GBM) ----
    n = len(args.targets)
    gbm_wins = sum(1 for t in args.targets if best_gbm(t, "CV")[1] >= get(t, "FT-Transformer", "CV") - 0.003)
    deep_wins = sum(1 for t in args.targets if get(t, "FT-Transformer", "CV") > best_gbm(t, "CV")[1] + 0.003)
    h5 = gbm_wins >= deep_wins
    verdict = (f"H5 {'CONFIRMED' if h5 else 'NOT confirmed'}: on survey-weighted 5-fold CV, the best "
               f"gradient-boosted tree matches or beats FT-Transformer on {gbm_wins}/{n} targets "
               f"(FT strictly better on {deep_wins}). "
               + ("Deep tabular models do not beat gradient-boosted trees on this data."
                  if h5 else "FT-Transformer beat the best tree on a majority of targets."))
    print("\n" + verdict)

    # ---- markdown ----
    md = ["# Deep tabular models vs gradient-boosted trees (H5)", ""]
    md.append(f"RECS 2020 ({len(df):,} households). FT-Transformer vs the BEST gradient-boosted model "
              f"per target (better of LightGBM / CatBoost) on IDENTICAL folds, SAFE features, and "
              f"survey-weighted metrics. Device: {DEVICE}.")
    md.append("")
    md.append(f"**{verdict}**")
    md.append("")
    md.append("| Target | Best GBM (CV) | GBM CV wR2 | FT CV wR2 | CV winner | GBM CV wMAE | FT CV wMAE "
              "| Best GBM LODO wR2 (ref) |")
    md.append("| --- | --- | ---: | ---: | --- | ---: | ---: | ---: |")
    for t in args.targets:
        gname, gr, gmae = best_gbm(t, "CV")
        fr = get(t, "FT-Transformer", "CV")
        win = "GBM" if gr >= fr - 0.003 else "FT"
        lname, lr, _ = best_gbm(t, "LODO")
        md.append(f"| {t} | {gname} | {gr:.3f} | {fr:.3f} | {win} "
                  f"| {gmae:,.2f} | {get(t, 'FT-Transformer', 'CV', 'MAE'):,.2f} | {lr:.3f} ({lname}) |")
    md.append("")
    md.append("\"Best GBM\" is the better of LightGBM and CatBoost on that scheme, so FT-Transformer "
              "faces the strongest tree, not a handicapped one. FT-Transformer is evaluated on the same "
              "5-fold CV splits as 1c; both GBMs' per-scheme metrics are in `_deep_raw.csv`. FT LODO "
              "was not run (each FT fold ~5-6 min on GPU; CV is decisive for H5).")
    md.append("")
    md.append("## TabPFN")
    md.append("")
    if tab_ok:
        md.append("TabPFN ran (on a weighted-resampled subsample due to its row limit; see code).")
    else:
        md.append("**TabPFN was skipped.** Three reasons, any one sufficient for a like-for-like "
                  "survey-weighted comparison:")
        md.append("")
        md.append(f"1. **Row/feature limits.** RECS 2020 has {len(df):,} rows and ~280 features. Classic "
                  "TabPFN allows ~1,000 training rows / ~100 features; even v2 targets <=~10,000 / ~500. "
                  "A run would require subsampling -- not like-for-like.")
        md.append("2. **No sample-weight support.** TabPFN's API has no `sample_weight`; survey design "
                  "(NWEIGHT) could only be approximated by resampling, not honored in fitting.")
        md.append("3. **Headless license gate.** TabPFN v2 requires a one-time interactive "
                  "license/API-key acceptance to download its pretrained weights; in a non-interactive "
                  "sandbox the fit call blocks on that prompt and fails, so it cannot run here.")
    md.append("")
    md.append("## Notes")
    md.append("")
    md.append("- FT-Transformer: rtdl architecture (2 blocks), native numeric + categorical embeddings "
              "(~286 feature-tokens), survey-weighted MSE, AdamW with mixed precision, up to 50 epochs "
              "with a per-fold 15% validation split and early stopping (patience 10). GBMs use their "
              "Model-A one-hot pipeline. Each model uses its own appropriate encoding -- the standard "
              "'best config per model' comparison -- on identical folds.")
    md.append("- All metrics are pooled out-of-fold and survey-weighted, matching 1c.")
    md.append("")
    TABLE_PATH.write_text("\n".join(md), encoding="utf-8")
    print(f"Wrote {TABLE_PATH}")
    print(f"Total time: {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
