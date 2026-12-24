# Judge guide: explain SolarSight in your own words

## 30-second version
"Solar flares can disrupt radio. We take satellite images of a sunspot region and predict the strongest flare in the next 24 hours. On regions the model never saw, it cuts typical error from about 28 times off to about 7 times off, and flags 150 of 176 major flares. The price is false alarms, and it underestimates the very biggest flares."

## Two-minute technical version
"Each sample is a sunspot region photographed by NASA's Solar Dynamics Observatory. We use 12 images: ten types from ten minutes before the forecast window, and two from twelve hours before.

Two models look at them. Boosted trees read 114 measurements we designed from physics, such as how much magnetic field sits where north and south polarity touch. A small neural network reads the pictures directly. We average them, because they make different mistakes.

Both learn absolute error on log flux, which targets the median. That is also the best target for the official metric.

The hard part is fair testing. Samples from one region look alike, so a region is never in both training and checking. We chose every setting on training data. On 91 unseen regions, log error falls from 1.45 to 0.85 and the official error falls 11%.

It has clear limits. X-class flares come out about 20 times too weak. We tried four fixes and none was worth its cost, because there are only 16 regions with such flares to learn from."

## The pieces
| Piece | What and why | Alternative | Know this |
|---|---|---|---|
| **Data** | 9,222 samples of sunspot regions, each labelled with the peak X-ray flux of the next 24 h | Live NASA data: much more cleaning | Train and test share no active region |
| **Alignment** | Match image times to the metadata, because folder dates are unreliable | Trust folder names: would misplace images | We checked that no image comes from after the observation window |
| **Features** | Brightness, texture and magnetic complexity | Raw pixels only | Flares release energy stored in twisted magnetic fields, often where + and − polarity touch |
| **Trees** | Many small decision trees, each fixing the last one's errors. Handle missing images naturally | Random forest | Trained to predict the median |
| **CNN** | Learns visual patterns that we did not hand-design | Large pretrained network: too slow here, and trained on ordinary photos | Small on purpose: 8,336 samples is not many |
| **Calibration** | Turns scores into two risk levels and a range | One fixed cut-off | Set on training data only |
| **Blend** | Average of trees and CNN | CNN alone: slightly worse in cross-validation | Chosen by cross-validation, not by test score |
| **Evaluation** | MAE, log error, and TSS for detection | Accuracy: "never a big flare" would score 80% | TSS = hit rate − false-alarm rate |

## Likely questions
**What happens when I press "Run the model live"?** The website asks our Python server to load 12 images and run both models again. It then checks the answer against the saved one. If the free server is asleep, this can take a minute or more.

**Is the simulator your model?** No. It is a teaching tool based on NOAA's radio blackout scale, and the page says so.

**Why React and not only Streamlit?** To let anyone explore without installing anything or knowing machine learning. The model is still Python.

**Why use a log scale?** The biggest flare is a million times the quiet level. On a plain scale, only a few giants count.

**Isn't the official metric MAE? Why train on logs?** The best guess for MAE is the median. The median of the logs is the log of the median, so both have the same target.

**Your MAE gain is only 11%. Is it real?** The 95% interval excludes zero, even when we resample whole sunspot regions. MAE is dominated by a few huge flares, which are the hardest to predict.

**Did you leak test data?** The models and alert threshold used training data only. We looked at about 36 test samples early on to check that features were computed sensibly, and changed nothing because of them. The test set was scored twice, for version 1 and the final version. Every change between them was chosen on training data.

**Other regions were seen at the same time in both splits. Is that a leak?** 95% of test samples have a training sample from a different region within 24 hours. We held out whole 27-day blocks of training data and accuracy did not change significantly.

**How do you know it isn't just learning the date?** The instrument dims with age, so we checked. Date alone has 0.08 rank correlation with flare strength. The model gets 0.54 to 0.86 within each year.

**Why so many false alarms?** Major flares are rare and hard to separate from near misses. So we give two levels: Elevated catches 85% with 41% of flags right, High catches 65% with 50% right. The definition of a flare never changed.

**Can you fix the X-class underestimation?** Not honestly with this data. Extra weight on big flares, higher quantiles and expected-flux training each moved it only slightly and made overall errors worse. See EXPERIMENTS.md.

**Where does it fail?** X-class flares come out about 20 times too weak. Among regions that did flare, a constant average guess has a lower log error than our model. Our strength is telling quiet from active and ranking the risk.

**What does the orange map show?** We hide one patch at a time and see how far the CNN's forecast falls. It shows what the model uses, not what causes flares.

**What next?** Use all four time steps, calibrated magnetic data without clipping, and data from the current solar cycle.

**Did you use AI?** Yes, Claude Code helped substantially, and the rules allow it. Say so directly, then explain a decision such as grouping by region.

## Words to know
**Active region:** a magnetic area, often with sunspots. **Magnetogram:** map of magnetic polarity. **Decade:** one power of ten. **Cross-validation:** repeatedly train on some regions and test on others. **Overfitting:** memorising instead of learning; we stop each CNN when its held-out error stops improving.
