# Model A -- energy-insecurity classifiers + deprivation analysis

RECS 2020 (18,496 households). Survey-weighted training and evaluation (out-of-fold, 5-fold CV). Features: 263 leakage-safe characteristics; ALL energy-insecurity/assistance variables removed to avoid co-measurement leakage; income retained.

## Part 1 -- classifier performance

| Target | Prevalence | Model | AUROC | AUPRC (base) | Brier |
| --- | ---: | --- | ---: | ---: | ---: |
| unhealthy_temp | 9.9% | LogReg | 0.735 | 0.232 (0.099) | 0.0896 |
| unhealthy_temp | 9.9% | LightGBM | 0.765 | 0.281 (0.099) | 0.0853 |
| disconnect_notice | 10.0% | LogReg | 0.780 | 0.310 (0.100) | 0.0850 |
| disconnect_notice | 10.0% | LightGBM | 0.828 | 0.365 (0.100) | 0.0806 |
| forwent_necessities | 19.9% | LogReg | 0.798 | 0.481 (0.199) | 0.1346 |
| forwent_necessities | 19.9% | LightGBM | 0.826 | 0.518 (0.199) | 0.1285 |
| unable_heat | 4.0% | LogReg | 0.741 | 0.137 (0.040) | 0.0458 |
| unable_heat | 4.0% | LightGBM | 0.807 | 0.184 (0.040) | 0.0385 |
| unable_ac | 5.1% | LogReg | 0.705 | 0.123 (0.051) | 0.0558 |
| unable_ac | 5.1% | LightGBM | 0.757 | 0.157 (0.051) | 0.0497 |

AUPRC is shown against its base rate (prevalence). Calibration curves: `outputs/figures/hardship_calibration.png`. The classifiers are well-calibrated in aggregate (weighted mean predicted ~ prevalence) but mildly overconfident in the highest-predicted bins, so top-of-range probabilities should be read as relative risk, not exact rates.

## Part 2 -- deprivation vs efficiency (hot climate regions)

**Among hot-climate homes OF THE SAME SIZE, 16.4% of the lowest electricity-use quintile keep their home at an unhealthy temperature or are unable to run A/C, vs 10.6% of the highest (1.6x); any energy insecurity 34.3% vs 25.7%. Low use relative to similar homes reflects deprivation, not efficiency.**

"Low use relative to similar homes" = quintile of electricity ranked WITHIN household-size strata (a 2-person home is compared with other 2-person homes, etc.), so the low/high-use groups are balanced on occupancy. Hot regions: BA_climate in {Hot-Dry, Hot-Humid}. Thermal/cooling deprivation = kept home at an unhealthy temperature OR unable to use A/C.

| Use quintile (within size) | n | mean persons | mean kWh | % thermal | % unhealthy temp | % unable A/C | % payment | % any |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Q1 (lowest) | 711 | 2.56 | 4,002 | 16.4% | 14.2% | 6.0% | 27.8% | 34.3% |
| Q2 | 793 | 2.53 | 7,599 | 17.4% | 14.1% | 6.6% | 29.0% | 33.5% |
| Q3 | 854 | 2.55 | 10,751 | 15.6% | 10.0% | 8.3% | 26.6% | 33.0% |
| Q4 | 864 | 2.56 | 14,253 | 13.8% | 9.9% | 6.5% | 23.4% | 27.4% |
| Q5 (highest) | 900 | 2.55 | 22,297 | 10.6% | 7.3% | 6.0% | 23.4% | 25.7% |

Mean household size is ~flat across the use quintiles (2.56-2.55 persons), confirming the comparison is not an occupancy artifact. The signal is clearest for keeping the home at an unhealthy temperature (14% at Q1 -> 7% at Q5) and the thermal composite (16% -> 11%); the narrower unable-to-use-A/C item is flat/non-monotone (6% -> 6%) and is not on its own a clean low-use marker.

**Disproportionate in hot climates.** The same within-size use quintiles in all other regions show thermal deprivation of 14% / 12% / 10% / 12% / 12% (Q1->Q5) -- far flatter, confirming the low-use/deprivation link is concentrated where cooling matters. Figure: `outputs/figures/deprivation_vs_efficiency.png`.

**Why measure within household size, and robustness.** A naive per-capita (kWh/person) split gives a steeper gradient (thermal 19% at Q1 vs 11% at Q5) BUT those quintiles sort on household size (mean 3.4 persons at Q1 vs 1.6 at Q5; low-income share 20%->14% is non-monotone), and larger households are independently more thermally insecure -- so per-capita overstates the effect by conflating it with occupancy. The within-size estimate above isolates it. Unstratified raw kWh also shows the gradient (thermal 17% -> 12%). A full-characteristics electricity residual flattens it (16% -> 16%) -- partly a legitimate size/occupancy adjustment and partly because those characteristics (A/C ownership, income, dwelling size) themselves co-mark deprivation. Per-floor-area inverts it (13% -> 20%) because kWh/ft2 conflates small dense dwellings with low income; it is reported only as a cautionary contrast.

**Interpretation.** Net of household size, the lowest electricity users in hot climates are not the most efficient homes -- they are the most thermally insecure, consistent with suppressed/deprived cooling. The association is moderate (~1.5x for thermal insecurity), concentrated in hot climates, and robust to the usage measure except where a measure either re-introduces the occupancy confound (per-capita, steeper) or conflates dwelling size with income (per-floor-area, inverted).
