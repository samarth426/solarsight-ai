# Devpost submission text

**Title:** SolarSight AI: 24-hour solar flare forecasting from NASA images

**Tagline:** Reads satellite images of sunspot regions to estimate the next day's strongest flare, and shows where it is wrong.

## Problem
Solar flares can disrupt radio communication, and predicting their strength remains an open scientific problem. Flux spans six orders of magnitude, and the largest events are rare.

**Try it:** https://solarsight-ai.web.app (no installation) and https://github.com/samarth426/solarsight-ai

## What it does
The website lets anyone study real sunspot images, make their own call, and then see what the AI said and what the Sun did. It also has a flare simulator, a step-by-step tour of the model, and an open results page.

SolarSight analyses 12 images of an active region and gives a peak-flux forecast, an uncertainty range and an M/X-class risk flag. The dashboard runs the trained models live on historical cases or uploaded SDOBenchmark images, and includes the model's worst failures.

## How we built it
Python, PyTorch and scikit-learn for the model; FastAPI for live inference; React, TypeScript and Recharts for the website; Streamlit for the research view. We combine gradient-boosted trees on physics-based features, including field strength along magnetic polarity boundaries, with a small CNN. It trains on a laptop CPU with free, open tools.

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
Record https://solarsight-ai.web.app. Open each page once first. If the live model is deployed, press "Run the model live" a few minutes before recording to wake it.

| Time | Show | Say |
|---|---|---|
| 0:00 | Home, "Glowing loops" | "This is the real Sun on 5 September 2017. See the small bright region at lower right." |
| 0:12 | Press "One day later" | "A day later it released a flare so bright that it overloaded the camera. Could AI have seen it coming?" |
| 0:25 | Explore the Sun, slider | "Flares are ranked by letter. Each letter is ten times stronger, and strong ones disrupt radio." |
| 0:45 | Try the AI, case 1 | "Now you try. Study the images and make your call." Pick a class. |
| 1:00 | The answer | "The AI raised its highest risk flag, but it forecast M1.9, and the real flare was X10.9. It saw danger and underestimated the size." |
| 1:15 | "Where did the neural network look?" | "Hiding the orange areas changed its answer most. That shows what it uses, not what causes flares." |
| 1:30 | How it works, steps 1 to 5 | "Twelve images, 114 measurements, two models, one forecast, and an honest check." |
| 1:55 | Results | "On regions it never saw, typical error fell from about 28 times off to about 7. But only 41% of its flags were right, and it underestimates every X-class flare." |
| 2:20 | Why it matters, then About | "It can't predict blackouts or satellite failures. It's an open, repeatable experiment, and you can try it now." |
