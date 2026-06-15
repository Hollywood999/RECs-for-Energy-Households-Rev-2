# Model A -- performance (leakage-safe features)

RECS 2020 (18,496 households). Survey-weighted training (`sample_weight=NWEIGHT`) and evaluation (weighted MAE/RMSE/R2). Models are untuned baselines. Validation: random 5-fold CV and leave-one-Census-division-out (LODO, 10 folds). Boosters on GPU: True.

| Target | y | SAFE features | n |
| --- | --- | ---: | ---: |
| total_electricity | KWH | 286 (39 num / 247 cat) | 18,496 |
| total_gas | BTUNG | 286 (39 num / 247 cat) | 18,496 |
| annual_expenditure | TOTALDOL | 286 (39 num / 247 cat) | 18,496 |
| energy_burden | TOTALDOL/income | 262 (36 num / 226 cat) | 18,496 |

## total_electricity  (target unit: kWh)

| Model | CV wMAE | CV wRMSE | CV wR2 | LODO wMAE | LODO wRMSE | LODO wR2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ridge | 3,049.8 | 4,413.5 | 0.603 | 3,339.4 | 4,757.6 | 0.539 |
| ElasticNet | 3,041.7 | 4,525.2 | 0.583 | 3,170.6 | 4,644.7 | 0.561 |
| RandomForest | 3,028.7 | 4,503.6 | 0.587 | 3,292.3 | 4,742.7 | 0.542 |
| XGBoost | 2,815.6 | 4,223.9 | 0.637 | 3,138.9 | 4,553.5 | 0.578 |
| LightGBM **<- best** | 2,801.5 | 4,208.1 | 0.639 | 3,027.2 | 4,407.3 | 0.604 |
| CatBoost | 2,833.3 | 4,234.7 | 0.635 | 3,063.6 | 4,451.2 | 0.597 |

Best by LODO wR2: **LightGBM**. Breakdowns below use its random-5-fold out-of-fold predictions.

### total_electricity -- error by income bracket (LightGBM)

| Income bracket | n | wMAE | wRMSE | wR2 | mean actual |
| --- | ---: | ---: | ---: | ---: | ---: |
| <$5k | 545 | 2,983.1 | 4,564.7 | 0.508 | 8,957.6 |
| $5-7.5k | 226 | 2,713.3 | 3,731.2 | 0.639 | 8,486.2 |
| $7.5-10k | 256 | 2,561.9 | 3,682.2 | 0.542 | 7,674.4 |
| $10-12.5k | 421 | 2,585.0 | 3,862.0 | 0.591 | 8,458.3 |
| $12.5-15k | 357 | 2,669.9 | 3,770.2 | 0.528 | 8,110.5 |
| $15-20k | 575 | 2,447.5 | 3,690.5 | 0.612 | 8,548.3 |
| $20-25k | 842 | 2,671.2 | 3,937.8 | 0.589 | 9,247.0 |
| $25-30k | 781 | 2,681.7 | 3,832.1 | 0.560 | 9,327.3 |
| $30-35k | 894 | 2,645.7 | 3,785.1 | 0.595 | 9,369.1 |
| $35-40k | 803 | 2,632.9 | 3,914.5 | 0.614 | 9,890.6 |
| $40-50k | 1,354 | 2,503.8 | 3,597.6 | 0.605 | 9,786.3 |
| $50-60k | 1,506 | 2,683.1 | 3,887.2 | 0.648 | 10,125.6 |
| $60-75k | 2,010 | 2,645.1 | 3,702.4 | 0.650 | 10,566.9 |
| $75-100k | 2,373 | 2,666.6 | 3,759.5 | 0.657 | 10,909.6 |
| $100-150k | 2,735 | 2,987.6 | 4,398.8 | 0.624 | 11,820.6 |
| $150k+ | 2,818 | 3,443.5 | 5,719.4 | 0.628 | 13,660.5 |

### total_electricity -- error by tenure (LightGBM)

| Tenure | n | wMAE | wRMSE | wR2 | mean actual |
| --- | ---: | ---: | ---: | ---: | ---: |
| Owner | 13,450 | 3,029.1 | 4,513.3 | 0.613 | 11,949.2 |
| Renter | 4,864 | 2,317.4 | 3,464.7 | 0.595 | 7,680.0 |
| Occupied without rent | 182 | 2,959.4 | 4,569.7 | 0.436 | 9,690.5 |

SHAP feature importance (best model): `outputs/figures/shap_total_electricity_bar.png`, `shap_total_electricity_dot.png`.

## total_gas  (target unit: thousand Btu)

| Model | CV wMAE | CV wRMSE | CV wR2 | LODO wMAE | LODO wRMSE | LODO wR2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ridge | 16,227.8 | 24,754.9 | 0.680 | 17,366.2 | 26,285.7 | 0.640 |
| ElasticNet | 16,508.1 | 26,130.7 | 0.644 | 17,665.7 | 27,434.9 | 0.608 |
| RandomForest | 10,096.0 | 21,332.8 | 0.763 | 10,654.9 | 22,548.5 | 0.735 |
| XGBoost | 10,093.4 | 20,347.7 | 0.784 | 10,725.1 | 21,397.1 | 0.761 |
| LightGBM **<- best** | 9,867.5 | 20,115.5 | 0.789 | 10,428.7 | 21,287.8 | 0.764 |
| CatBoost | 10,156.0 | 20,605.8 | 0.779 | 10,606.0 | 21,635.2 | 0.756 |

Best by LODO wR2: **LightGBM**. Breakdowns below use its random-5-fold out-of-fold predictions.

### total_gas -- error by income bracket (LightGBM)

| Income bracket | n | wMAE | wRMSE | wR2 | mean actual |
| --- | ---: | ---: | ---: | ---: | ---: |
| <$5k | 545 | 7,001.5 | 14,526.1 | 0.803 | 22,571.3 |
| $5-7.5k | 226 | 6,515.3 | 15,310.1 | 0.770 | 18,671.2 |
| $7.5-10k | 256 | 7,060.7 | 14,824.6 | 0.801 | 22,099.6 |
| $10-12.5k | 421 | 8,047.8 | 19,662.3 | 0.675 | 22,530.9 |
| $12.5-15k | 357 | 7,673.3 | 14,425.7 | 0.813 | 24,544.2 |
| $15-20k | 575 | 7,001.9 | 13,290.0 | 0.842 | 24,258.8 |
| $20-25k | 842 | 7,437.9 | 14,641.6 | 0.815 | 25,326.9 |
| $25-30k | 781 | 8,330.5 | 15,774.0 | 0.797 | 25,845.6 |
| $30-35k | 894 | 8,517.4 | 16,395.1 | 0.819 | 28,757.5 |
| $35-40k | 803 | 8,187.7 | 15,225.8 | 0.839 | 29,936.5 |
| $40-50k | 1,354 | 8,505.8 | 15,992.8 | 0.819 | 29,052.4 |
| $50-60k | 1,506 | 9,316.8 | 20,219.2 | 0.772 | 32,302.2 |
| $60-75k | 2,010 | 9,206.6 | 18,884.0 | 0.788 | 32,891.1 |
| $75-100k | 2,373 | 10,104.2 | 18,612.2 | 0.810 | 36,405.4 |
| $100-150k | 2,735 | 11,183.7 | 19,475.9 | 0.809 | 40,817.5 |
| $150k+ | 2,818 | 15,378.0 | 31,896.0 | 0.712 | 54,029.9 |

### total_gas -- error by tenure (LightGBM)

| Tenure | n | wMAE | wRMSE | wR2 | mean actual |
| --- | ---: | ---: | ---: | ---: | ---: |
| Owner | 13,450 | 11,568.9 | 22,700.0 | 0.776 | 41,340.9 |
| Renter | 4,864 | 6,251.8 | 13,056.8 | 0.787 | 19,676.6 |
| Occupied without rent | 182 | 10,913.4 | 20,980.6 | 0.758 | 30,803.1 |

SHAP feature importance (best model): `outputs/figures/shap_total_gas_bar.png`, `shap_total_gas_dot.png`.

## annual_expenditure  (target unit: USD)

| Model | CV wMAE | CV wRMSE | CV wR2 | LODO wMAE | LODO wRMSE | LODO wR2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ridge | 484.5 | 693.4 | 0.565 | 585.6 | 805.0 | 0.414 |
| ElasticNet | 502.0 | 734.6 | 0.512 | 532.8 | 770.0 | 0.464 |
| RandomForest | 499.5 | 730.1 | 0.518 | 529.1 | 772.3 | 0.461 |
| XGBoost | 455.5 | 668.1 | 0.596 | 514.2 | 746.1 | 0.497 |
| LightGBM | 453.7 | 668.2 | 0.596 | 509.7 | 739.0 | 0.506 |
| CatBoost **<- best** | 467.4 | 680.6 | 0.581 | 506.8 | 736.8 | 0.509 |

Best by LODO wR2: **CatBoost**. Breakdowns below use its random-5-fold out-of-fold predictions.

### annual_expenditure -- error by income bracket (CatBoost)

| Income bracket | n | wMAE | wRMSE | wR2 | mean actual |
| --- | ---: | ---: | ---: | ---: | ---: |
| <$5k | 545 | 440.6 | 634.9 | 0.519 | 1,512.6 |
| $5-7.5k | 226 | 392.0 | 527.7 | 0.500 | 1,375.6 |
| $7.5-10k | 256 | 426.5 | 590.3 | 0.497 | 1,382.4 |
| $10-12.5k | 421 | 405.3 | 554.9 | 0.462 | 1,444.5 |
| $12.5-15k | 357 | 385.5 | 512.8 | 0.523 | 1,403.1 |
| $15-20k | 575 | 403.1 | 561.0 | 0.494 | 1,512.9 |
| $20-25k | 842 | 407.2 | 573.0 | 0.483 | 1,553.3 |
| $25-30k | 781 | 409.8 | 562.1 | 0.527 | 1,602.9 |
| $30-35k | 894 | 418.5 | 589.9 | 0.525 | 1,612.1 |
| $35-40k | 803 | 420.5 | 593.5 | 0.501 | 1,692.4 |
| $40-50k | 1,354 | 394.5 | 540.3 | 0.516 | 1,670.0 |
| $50-60k | 1,506 | 427.2 | 621.6 | 0.524 | 1,773.3 |
| $60-75k | 2,010 | 434.3 | 619.1 | 0.495 | 1,866.4 |
| $75-100k | 2,373 | 467.4 | 666.2 | 0.535 | 1,975.3 |
| $100-150k | 2,735 | 527.9 | 741.0 | 0.492 | 2,146.8 |
| $150k+ | 2,818 | 636.3 | 965.2 | 0.564 | 2,608.7 |

### annual_expenditure -- error by tenure (CatBoost)

| Tenure | n | wMAE | wRMSE | wR2 | mean actual |
| --- | ---: | ---: | ---: | ---: | ---: |
| Owner | 13,450 | 508.3 | 729.8 | 0.528 | 2,135.1 |
| Renter | 4,864 | 381.8 | 565.2 | 0.519 | 1,358.5 |
| Occupied without rent | 182 | 444.7 | 630.3 | 0.463 | 1,812.6 |

SHAP feature importance (best model): `outputs/figures/shap_annual_expenditure_bar.png`, `shap_annual_expenditure_dot.png`.

## energy_burden  (target unit: fraction of income)

| Model | CV wMAE | CV wRMSE | CV wR2 | LODO wMAE | LODO wRMSE | LODO wR2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ridge | 0.0624 | 0.1258 | 0.131 | 0.0638 | 0.1278 | 0.103 |
| ElasticNet | 0.0589 | 0.1349 | -0.000 | 0.0591 | 0.1350 | -0.001 |
| RandomForest | 0.0492 | 0.1230 | 0.169 | 0.0506 | 0.1244 | 0.149 |
| XGBoost | 0.0510 | 0.1239 | 0.157 | 0.0530 | 0.1261 | 0.127 |
| LightGBM | 0.0501 | 0.1226 | 0.174 | 0.0516 | 0.1247 | 0.146 |
| CatBoost **<- best** | 0.0484 | 0.1224 | 0.177 | 0.0492 | 0.1232 | 0.166 |

Best by LODO wR2: **CatBoost**. Breakdowns below use its random-5-fold out-of-fold predictions.

### energy_burden -- error by income bracket (CatBoost)

| Income bracket | n | wMAE | wRMSE | wR2 | mean actual |
| --- | ---: | ---: | ---: | ---: | ---: |
| <$5k | 545 | 0.4530 | 0.5787 | -1.496 | 0.6051 |
| $5-7.5k | 226 | 0.1170 | 0.1524 | -0.628 | 0.2201 |
| $7.5-10k | 256 | 0.0838 | 0.1140 | -0.437 | 0.1580 |
| $10-12.5k | 421 | 0.0645 | 0.0872 | -0.684 | 0.1284 |
| $12.5-15k | 357 | 0.0612 | 0.0817 | -1.290 | 0.1020 |
| $15-20k | 575 | 0.0549 | 0.0698 | -1.399 | 0.0865 |
| $20-25k | 842 | 0.0447 | 0.0629 | -2.151 | 0.0690 |
| $25-30k | 781 | 0.0468 | 0.0695 | -4.466 | 0.0583 |
| $30-35k | 894 | 0.0420 | 0.0604 | -4.259 | 0.0496 |
| $35-40k | 803 | 0.0412 | 0.0617 | -6.583 | 0.0451 |
| $40-50k | 1,354 | 0.0333 | 0.0515 | -7.901 | 0.0371 |
| $50-60k | 1,506 | 0.0320 | 0.0494 | -8.099 | 0.0322 |
| $60-75k | 2,010 | 0.0265 | 0.0429 | -10.059 | 0.0277 |
| $75-100k | 2,373 | 0.0215 | 0.0340 | -8.278 | 0.0226 |
| $100-150k | 2,735 | 0.0192 | 0.0305 | -12.474 | 0.0172 |
| $150k+ | 2,818 | 0.0162 | 0.0261 | -11.791 | 0.0130 |

### energy_burden -- error by tenure (CatBoost)

| Tenure | n | wMAE | wRMSE | wR2 | mean actual |
| --- | ---: | ---: | ---: | ---: | ---: |
| Owner | 13,450 | 0.0364 | 0.0985 | 0.148 | 0.0504 |
| Renter | 4,864 | 0.0716 | 0.1570 | 0.179 | 0.0858 |
| Occupied without rent | 182 | 0.1155 | 0.2484 | 0.073 | 0.1470 |

SHAP feature importance (best model): `outputs/figures/shap_energy_burden_bar.png`, `shap_energy_burden_dot.png`.

---

**Notes.** Features are imputed (median / most-frequent) and one-hot encoded with rare levels grouped (min_frequency=50); STATE_FIPS is treated as categorical, and the RECS -2 'Not applicable' code is set to missing on numeric columns (genuine negatives such as design temperatures are preserved). Energy burden uses MONEYPY bracket midpoints ($150k+ -> $200,000). Total gas includes non-gas homes (y=0). Targets are modeled in natural units (no log transform), so MAE/RMSE are in those units. Linear models can predict slightly negative consumption; metrics use raw predictions. Within-stratum R2 in the income/tenure tables can be strongly negative where the stratum's outcome variance is small (notably the high-income energy-burden brackets); weighted MAE/RMSE are the reliable within-group metrics there. Survey replicate weights (NWEIGHT1-60) are available for proper variance/CIs but are not used for these point estimates.
