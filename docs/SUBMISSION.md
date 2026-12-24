# Devpost submission text

**Title:** SolarSight AI: 24-hour solar flare forecasting from NASA images

**Tagline:** Reads satellite images of sunspot regions to estimate the next day's strongest flare, and shows where it is wrong.

## Problem
Solar flares can disrupt radio communication, and predicting their strength remains an open scientific problem. Flux spans six orders of magnitude, and the largest events are rare.

## What it does
SolarSight analyses 12 images of an active region and gives a peak-flux forecast, an uncertainty range and an M/X-class risk flag. The dashboard runs the trained models live on historical cases or uploaded SDOBenchmark images, and includes the model's worst failures.

## How we built it
Python, PyTorch, scikit-learn and Streamlit. We combine gradient-boosted trees on physics-based features, including field strength along magnetic polarity boundaries, with a small CNN. It trains on a laptop CPU with free, open tools.

## Results
On the official SDOBenchmark test split of 886 samples:
- MAE 1.365e-5 W/m², against 1.536e-5 for the median baseline (95% CI of the difference excludes zero)
- Log error 0.85 decades, against 1.45
- M/X-class detection: the sensitive flag caught 150 of 176 with 215 false alarms (TSS 0.55); the strict flag caught 114 with 115 false alarms

## Challenges
- Folder dates did not match observation times, so we rebuilt the alignment from metadata.
- Every constant guess scores nearly the same MAE, so we added log error and TSS.
- "Quiet" labels turned out to be placeholders, not measurements.
- X-class flares come from only 16 training regions. We tested four fixes for underestimating them and rejected all, because each made overall error worse.

## Scientific contribution
- An independent audit of SDOBenchmark: unreliable folder dates, placeholder labels and same-day overlap between splits
- Evidence that raw MAE barely separates models on this benchmark
- An honest, reproducible baseline with region-level confidence intervals

## Limitations
It underestimates X-class flares by about 20 times, raises many false alarms, and covers 2012 to 2017. It is a research prototype, not an operational forecast.

## Potential impact
A ranking of which regions deserve attention could help researchers prioritise observations. It would need calibrated, current data and independent validation before real use.

## What's next
All four time steps, calibrated magnetic data and testing on the current solar cycle.

## Credits and AI disclosure
Data: SDOBenchmark by Roman Bolzern and Michael Aerni, FHNW (CC0). Images courtesy of NASA/SDO and the AIA and HMI science teams. Developed with substantial help from Claude Code (Anthropic).

---

# Demo video plan (about 2.5 minutes)
Start the app first and open each tab once so everything is loaded.

| Time | Show | Say |
|---|---|---|
| 0:00 | Overview | "This sunspot region was about to produce one of the strongest flares of the decade. Could a model have seen it coming?" |
| 0:20 | Overview, inputs | "We use 12 images from NASA's Solar Dynamics Observatory and predict the strongest flare in the next 24 hours." |
| 0:40 | Forecasting, largest flare | "The model runs live. It raises a High risk flag. It predicts M2, but the real flare was X11, so it saw danger and underestimated the size." |
| 1:05 | Orange map | "Hiding these areas lowers the CNN's forecast most. This shows what the model uses, not what causes flares." |
| 1:20 | Forecasting, "M: worst forecast" | "We show failures too. Here it missed a real M-class flare." |
| 1:35 | Model performance | "On unseen regions, log error falls from 1.45 to 0.85. The official error falls 11%, and the interval excludes zero." |
| 2:00 | Scientific analysis | "We checked that it isn't just learning the date, and we list what it can't do." |
| 2:20 | About | "It's open, reproducible and trains on a laptop. Thank you." |
