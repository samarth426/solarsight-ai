# Experiments

**Protocol.** 5-fold cross-validation on the training split, with each active region in one fold. A change was adopted only if the 95% interval of its paired improvement, resampling whole regions, excluded zero. The rule was fixed before running. The test split was scored once for version 1 and once for version 2, and never used to choose. Raw numbers: `results/exp_*.json`.

Log error is in decades (powers of ten). Negative changes are better.

## E1. Regression
| Model | Log error | 95% CI of change | MAE (W/m²) | X-class bias | Decision |
|---|---|---|---|---|---|
| Trees, 98 features (v1) | 0.895 | reference | 2.90e-6 | −1.54 | replaced |
| CNN | 0.868 | −0.054 to −0.008 | 3.24e-6 | −1.20 | kept in blend |
| Trees, stronger regularisation | 0.908 | +0.003 to +0.017 | 2.90e-6 | −1.58 | rejected |
| **Trees, 16 extra features** | **0.863** | **−0.050 to −0.021** | 2.87e-6 | −1.49 | **adopted** |
| Extra-trees | 1.044 | +0.129 to +0.162 | 3.00e-6 | −1.70 | rejected |
| Blend, v1 | 0.867 | reference for blends | 2.91e-6 | −1.37 | replaced |
| **Blend + extra features** | **0.852** | **−0.024 to −0.010** | 2.91e-6 | −1.35 | **adopted** |

The extra features are five channel ratios (mean and 99th percentile) plus how central and how bright the activity is in three channels.

## E2. Can extreme-flare underestimation be fixed?
| Attempt | X-class bias | Log error | MAE | Decision |
|---|---|---|---|---|
| Blend, v1 | −1.37 | 0.867 | 2.91e-6 | reference |
| M/X samples weighted ×3 | −1.25 | 0.873 | 2.96e-6 | rejected |
| M/X samples weighted ×10 | −1.14 | 0.909 | 3.12e-6 | rejected |
| Trees, 70th percentile | −1.29 | 1.094 | 3.07e-6 | rejected |
| Trees, expected flux (gamma loss) | −1.23 | 1.128 | 3.13e-6 | rejected |

**Conclusion: not fixable honestly with this data.** Every attempt worsened both error measures. A likely reason is scarcity: 35 X-class samples from 16 regions. A median forecast is also cautious about rare outcomes by design.

## E3. M/X-class detection
Thresholds here were fitted on the other folds.

| Classifier | Average precision | AUC | Recall | Precision | Decision |
|---|---|---|---|---|---|
| Trees (v1) | 0.308 | 0.869 | 78% | 18% | replaced |
| CNN | 0.328 | 0.872 | 79% | 20% | kept in blend |
| Trees, regularised | 0.299 | 0.870 | 74% | 19% | rejected |
| Logistic regression | 0.341 | 0.866 | 80% | 20% | rejected: interval includes zero |
| Extra-trees, balanced | 0.311 | 0.873 | 79% | 19% | rejected |
| **Trees + CNN** | **0.341** | **0.882** | 79% | 22% | **adopted** |

Average precision change: +0.015 to +0.051. Isotonic calibration did not improve the blend's Brier score (0.0477 both ways), so it was left out. Logistic regression's strong showing suggests most of the signal is simple.

A stricter second level was added at the best-F1 threshold: 54% recall and 34% precision in cross-validation.

## E4. Robustness and confounding
| Test (trees, v1 features) | Log error | 95% CI of change | Reading |
|---|---|---|---|
| All inputs | 0.895 | reference | |
| Without 94 Å | 0.914 | +0.006 to +0.027 | Useful, not essential |
| Without magnetograms | 0.919 | +0.007 to +0.035 | Useful, not essential |
| Without 12 h earlier images | 0.898 | −0.007 to +0.007 | No clear log-error benefit |
| Whole years held out | 0.934 | +0.024 to +0.047 | Skill drops a little on unseen years |
| 27-day blocks held out | 0.902 | −0.006 to +0.014 | Same-day overlap does not inflate scores |
| Yearly brightness drift removed | 0.874 | −0.037 to −0.011 | Ageing does hurt; see below |

- **Ageing.** Brightness falls with date most in 304 Å (−0.82) and 335 Å (−0.58), and less in 94 Å (−0.25).
- **Not adopted:** removing yearly drift helped, but it uses whole-year medians, which include images from after each forecast. A real forecast could not know them. Applying the official instrument degradation correction is the proper next step.

## E5. Data audit (`scripts/audit_data.py`)
- No image is later than the opening of its forecast window. 10 of 98,944 training images fall exactly at it; test has none.
- No region is shared between splits or folds. The highest cross-split magnetogram similarity is 0.62 at 32×32 pixels, so there are no near-duplicates.
- 95% of test samples have a training sample from another region within 24 hours. This belongs to the official split; E4 tests its effect.
- 44% of training labels are the 1e-9 placeholder.

## Version 1 to version 2 on the test split
| Measure | v1 | v2 |
|---|---|---|
| MAE (W/m²) | 1.365e-5 | 1.365e-5 |
| Log error | 0.873 | 0.850 |
| AUC | 0.849 | 0.862 |
| M/X caught (sensitive level) | 163 of 176 | 150 of 176 |
| False alarms (sensitive level) | 297 | 215 |
| Flags that were right | 35% | 41%, or 50% at the strict level |
| 80% range coverage | 71% | 72% |
| X-class bias (decades) | −1.33 | −1.31 |

## Settings
Trees: learning rate 0.05, 250 rounds, 15 leaves, at least 40 samples per leaf, L2 1.0, half the features per split. CNN: four blocks (24, 48, 64, 96 channels), dropout 0.3, AdamW, up to 25 epochs, patience 6, batch 64. Seeds are in `models/*.json`.

## Not tried
Longer or repeated CNN training, larger pretrained networks, the 28 unused images per sample, and SHAP. Training time was the main limit. Grouped permutation importance is used because it handles correlated features more simply than SHAP.
