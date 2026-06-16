# Deep tabular models vs gradient-boosted trees (H5)

RECS 2020 (18,496 households). FT-Transformer vs the BEST gradient-boosted model per target (better of LightGBM / CatBoost) on IDENTICAL folds, SAFE features, and survey-weighted metrics. Device: cuda.

**H5 CONFIRMED: on survey-weighted 5-fold CV, the best gradient-boosted tree matches or beats FT-Transformer on 3/4 targets (FT strictly better on 1). Deep tabular models do not beat gradient-boosted trees on this data.**

| Target | Best GBM (CV) | GBM CV wR2 | FT CV wR2 | CV winner | GBM CV wMAE | FT CV wMAE | Best GBM LODO wR2 (ref) |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: |
| total_electricity | LightGBM | 0.639 | 0.633 | GBM | 2,801.55 | 2,818.73 | 0.604 (LightGBM) |
| total_gas | LightGBM | 0.789 | 0.778 | GBM | 9,867.49 | 10,106.87 | 0.764 (LightGBM) |
| annual_expenditure | LightGBM | 0.596 | 0.579 | GBM | 453.68 | 462.83 | 0.506 (LightGBM) |
| energy_burden | LightGBM | 0.174 | 0.183 | FT | 0.05 | 0.05 | 0.156 (CatBoost) |

"Best GBM" is the better of LightGBM and CatBoost on that scheme, so FT-Transformer faces the strongest tree, not a handicapped one. FT-Transformer is evaluated on the same 5-fold CV splits as 1c; both GBMs' per-scheme metrics are in `_deep_raw.csv`. FT LODO was not run (each FT fold ~5-6 min on GPU; CV is decisive for H5).

## TabPFN

**TabPFN was skipped.** Three reasons, any one sufficient for a like-for-like survey-weighted comparison:

1. **Row/feature limits.** RECS 2020 has 18,496 rows and ~280 features. Classic TabPFN allows ~1,000 training rows / ~100 features; even v2 targets <=~10,000 / ~500. A run would require subsampling -- not like-for-like.
2. **No sample-weight support.** TabPFN's API has no `sample_weight`; survey design (NWEIGHT) could only be approximated by resampling, not honored in fitting.
3. **Headless license gate.** TabPFN v2 requires a one-time interactive license/API-key acceptance to download its pretrained weights; in a non-interactive sandbox the fit call blocks on that prompt and fails, so it cannot run here.

## Notes

- FT-Transformer: rtdl architecture (2 blocks), native numeric + categorical embeddings (~286 feature-tokens), survey-weighted MSE, AdamW with mixed precision, up to 50 epochs with a per-fold 15% validation split and early stopping (patience 10). GBMs use their Model-A one-hot pipeline. Each model uses its own appropriate encoding -- the standard 'best config per model' comparison -- on identical folds.
- All metrics are pooled out-of-fold and survey-weighted, matching 1c.
