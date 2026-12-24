# SolarSight AI

**Forecasting the strongest solar flare of the next 24 hours from NASA satellite images.**
Computational Science Challenge 2026 · Scientific AI track

### [Open the live website: solarsight-ai.web.app](https://solarsight-ai.web.app)

![SolarSight home page](docs/website.png)

New here? Start with the website. Technical readers can go to [ARCHITECTURE](docs/ARCHITECTURE.md), [EXPERIMENTS](docs/EXPERIMENTS.md) or the [learning guide](docs/LEARNING_GUIDE.md).

## Question
Can machine learning on historical solar images improve the prediction of maximum flare intensity over the following 24 hours?

**Answer from this prototype:** yes against simple baselines, with clear limits. It separates quiet from dangerous regions well, but underestimates the strongest flares.

## Results on the official test split (886 samples, 91 unseen active regions)

| Model | MAE (W/m²) | Log error (decades) | Rank correlation |
|---|---|---|---|
| Constant, training median | 1.536e-5 | 1.452 | 0 |
| Constant, training mean | 1.543e-5 | 1.399 | 0 |
| Ridge regression | 2.746e-5 | 1.046 | 0.73 |
| Trees, magnetogram only | 1.421e-5 | 0.933 | 0.73 |
| Trees, all inputs | 1.387e-5 | 0.855 | 0.75 |
| CNN | 1.354e-5 | 0.870 | 0.75 |
| **Trees + CNN (final)** | **1.365e-5** | **0.850** | **0.76** |

- **Official MAE:** 11% lower than the median baseline. Difference −1.7e-6 W/m², 95% CI −3.0e-6 to −0.7e-6.
- **Log error:** −0.60 decades against the median baseline, 95% CI −0.77 to −0.44.
- **M/X-class detection**, AUC 0.86, with two risk levels:
  - *Elevated*: caught 150 of 176, 215 false alarms on 710 other samples, TSS 0.55 (95% CI 0.44 to 0.65)
  - *High*: caught 114 of 176, 115 false alarms, TSS 0.49 (95% CI 0.29 to 0.63)
- The final model was chosen by cross-validation on training data. The CNN alone has a slightly lower test MAE; we did not switch after seeing that.
- The test split was scored twice, for version 1 and this version. It never chose a model or setting. See [EXPERIMENTS.md](docs/EXPERIMENTS.md).

The dataset authors list a fixed-point baseline at 1.53e-5 and their first CNN at 3.6e-5 MAE.

**Why log error too?** Flux spans six orders of magnitude, and 3% of test samples cause 55% of the baseline's MAE. Raw MAE mostly measures a few extreme events.

## How it works
1. **Align.** Images are matched to the metadata observation window. Folder dates in this release are often different from the real window.
2. **Measure.** Each image becomes a few physical features: brightness, structure, and field strength where opposite magnetic polarities touch, a known flare precursor. Channel ratios and the location of activity are added. Missing images stay missing.
3. **Learn.** Gradient-boosted trees use the features. A small CNN (about 97,000 weights, 5 folds) uses the 64×64 images. Their log-flux forecasts are averaged.
4. **Calibrate.** Risk thresholds and the uncertainty range are set on held-out training predictions.
5. **Check.** Active regions never cross folds. Confidence intervals resample whole regions.

Training minimises absolute error on log flux. That targets the conditional median, which is also what minimises raw MAE, because the median is unchanged by a log transform.

## Run it
The website needs no installation. To run the research dashboard on your computer:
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
python scripts/calibrate.py
python scripts/evaluate.py
python scripts/make_examples.py
```
`scripts/audit_data.py` repeats the leakage checks. `scripts/experiments.py regression|alerts|robustness` repeats the experiments.

Built with Python 3.14. On a 6-core laptop CPU, a forecast takes about 0.1 s and the model process uses under 500 MB.

To run the website and API locally, use two terminals:
```
uvicorn api.main:app --port 8000
cd web && npm install && npm run dev      # set VITE_API_URL=http://127.0.0.1:8000 first
```
`python scripts/export_site.py` refreshes the website's saved results from `results/`.

**Host the live model:** [deploy the API to Render](https://render.com/deploy?repo=https://github.com/samarth426/solarsight-ai) (free plan; settings are in `render.yaml`).

## Limitations
- **Strongest flares are underestimated**, by 1.3 decades on average for X-class (25 samples).
- **Ranking beats exact strength.** Among samples that did flare, a constant guess at the training mean has a lower log error (0.57) than the model (0.82).
- **Risk flags are often false.** 41% of Elevated and 50% of High flags had an M or X flare.
- **Few extreme examples.** X flares come from 16 training regions and 5 test regions.
- **Quiet labels are placeholders.** The authors assign 1e-9 where no flare was recorded.
- **The test set is more active than training:** 20% against 6% M/X-class.
- **The "80%" range held 72%** of test outcomes, and only 44% of those with an M or X flare.
- **Risk scores are not probabilities.** They run low on the test set, which is more active than training.
- CNN cross-validation scores are slightly optimistic, because each fold also decided when to stop training.
- Images are 8-bit, with magnetic field clipped at ±250 gauss, and cover 2012 to 2017 only.
- We used 12 of the 40 images per sample to keep training feasible on a laptop.

This is a research prototype. It does not forecast satellite, GPS or power-grid failures.

## Credits
- **Data:** [SDOBenchmark](https://i4ds.github.io/SDOBenchmark/), Roman Bolzern and Michael Aerni, Institute for Data Science, FHNW. CC0 on Kaggle. Images courtesy of NASA/SDO and the AIA and HMI science teams. A few test images are included in `app/examples`.
- **Science:** Schrijver (2007), ApJ 655; Bobra & Couvidat (2015), ApJ 798; Lemen et al. (2012) and Scherrer et al. (2012), Solar Physics 275.
- **AI disclosure:** code, dashboard and documentation were developed with substantial help from Claude Code (Anthropic). All results come from running this repository.
