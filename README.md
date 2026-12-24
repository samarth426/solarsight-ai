# SolarSight AI

**Forecasting the strongest solar flare of the next 24 hours from NASA satellite images.**
Computational Science Challenge 2026 · Scientific AI track

![Forecasting view](docs/forecasting.png)

## Question
Can machine learning on historical solar images improve the prediction of maximum flare intensity over the following 24 hours?

**Answer from this prototype:** yes against simple baselines, with clear limits. It separates quiet from dangerous regions well, but underestimates the strongest flares.

## Results on the official test split (886 samples, 91 unseen active regions)

| Model | MAE (W/m²) | Log error (decades) | Rank correlation |
|---|---|---|---|
| Constant, training median | 1.536e-5 | 1.452 | 0 |
| Constant, training mean | 1.543e-5 | 1.399 | 0 |
| Ridge regression | 3.063e-5 | 1.083 | 0.72 |
| Trees, magnetogram only | 1.426e-5 | 1.003 | 0.71 |
| Trees, all inputs | 1.392e-5 | 0.902 | 0.75 |
| CNN | 1.354e-5 | 0.870 | 0.75 |
| **Trees + CNN (final)** | **1.365e-5** | **0.873** | **0.76** |

- **Official MAE:** 11% lower than the median baseline. Difference −1.7e-6 W/m², 95% CI −2.9e-6 to −0.7e-6.
- **Log error:** −0.58 decades against the median baseline, 95% CI −0.75 to −0.42.
- **M/X-class detection:** TSS 0.51 (95% CI 0.41 to 0.60), AUC 0.85. It caught 163 of 176 and raised 297 false alarms on 710 other samples.
- The final model was chosen by cross-validation on training data. The CNN alone is marginally better on the test set; we did not switch after seeing that.

The dataset authors list a fixed-point baseline at 1.53e-5 and their first CNN at 3.6e-5 MAE.

**Why log error too?** Flux spans six orders of magnitude, and 3% of test samples cause 55% of the baseline's MAE. Raw MAE mostly measures a few extreme events.

## How it works
1. **Align.** Images are matched to the metadata observation window. Folder dates in this release are often different from the real window.
2. **Measure.** Each image becomes a few physical features: brightness, structure, and field strength where opposite magnetic polarities touch, a known flare precursor. Missing images stay missing.
3. **Learn.** Gradient-boosted trees use the features. A small CNN (about 97,000 weights, 5 folds) uses the 64×64 images. Their log-flux forecasts are averaged.
4. **Check.** Active regions never cross folds. Confidence intervals resample whole regions.

Training minimises absolute error on log flux. That targets the conditional median, which is also what minimises raw MAE, because the median is unchanged by a log transform.

## Run it
```
python -m venv .venv
.venv\Scripts\activate          # Windows; on Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app/app.py        # works immediately with the included models and examples
python -m pytest -q
```
Reproduce everything (needs git, about 3 GB of disk; no GPU):
```
python scripts/download_data.py   # about 0.9 GB, resumable
python scripts/build_cache.py
python scripts/train_trees.py
python scripts/train_cnn.py       # the slow step on a laptop CPU; skips finished folds, so delete models/cnn_fold* to retrain
python scripts/evaluate.py
python scripts/make_examples.py
```
Built with Python 3.14.

## Limitations
- **Strongest flares are underestimated**, by 1.3 decades on average for X-class (25 samples).
- **Ranking beats exact strength.** Among samples that did flare, a constant guess at the training mean has a lower log error (0.57) than the model (0.83).
- **Alerts are often false.** 35% of alerts were followed by an M or X flare.
- **Quiet labels are placeholders.** The authors assign 1e-9 where no flare was recorded.
- **The test set is more active than training:** 20% against 6% M/X-class.
- **The "80%" range held 71%** of test outcomes.
- CNN cross-validation scores are slightly optimistic, because each fold also decided when to stop training.
- Images are 8-bit, with magnetic field clipped at ±250 gauss, and cover 2012 to 2017 only.
- We used 12 of the 40 images per sample to keep training feasible on a laptop.

This is a research prototype. It does not forecast satellite, GPS or power-grid failures.

## Credits
- **Data:** [SDOBenchmark](https://i4ds.github.io/SDOBenchmark/), Roman Bolzern and Michael Aerni, Institute for Data Science, FHNW. CC0 on Kaggle. Images courtesy of NASA/SDO and the AIA and HMI science teams. A few test images are included in `app/examples`.
- **Science:** Schrijver (2007), ApJ 655; Bobra & Couvidat (2015), ApJ 798; Lemen et al. (2012) and Scherrer et al. (2012), Solar Physics 275.
- **AI disclosure:** code, dashboard and documentation were developed with substantial help from Claude Code (Anthropic). All results come from running this repository.
