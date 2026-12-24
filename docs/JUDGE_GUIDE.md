# Judge guide: explain SolarSight in your own words

## 30-second version
"Solar flares can disrupt radio. We take satellite images of a sunspot region and predict the strongest flare in the next 24 hours. On regions the model never saw, it cuts typical error from about 28 times off to about 7 times off, and catches 163 of 176 major flares. The price is many false alarms, and it underestimates the very biggest flares."

## The pieces
| Piece | What and why | Alternative | Know this |
|---|---|---|---|
| **Data** | 9,222 samples of sunspot regions, each labelled with the peak X-ray flux of the next 24 h | Live NASA data: much more cleaning | Train and test share no active region |
| **Alignment** | Match image times to the metadata, because folder dates are unreliable | Trust folder names: would misplace images | We checked that no image comes from after the observation window |
| **Features** | Brightness, texture and magnetic complexity | Raw pixels only | Flares release energy stored in twisted magnetic fields, often where + and − polarity touch |
| **Trees** | Many small decision trees, each fixing the last one's errors. Handle missing images naturally | Random forest | Trained to predict the median |
| **CNN** | Learns visual patterns that we did not hand-design | Large pretrained network: too slow here, and trained on ordinary photos | Small on purpose: 8,336 samples is not many |
| **Blend** | Average of trees and CNN | CNN alone: practically tied | Chosen by cross-validation, not by test score |
| **Evaluation** | MAE, log error, and TSS for detection | Accuracy: "never a big flare" would score 80% | TSS = hit rate − false-alarm rate |

## Likely questions
**Why use a log scale?** The biggest flare is a million times the quiet level. On a plain scale, only a few giants count.

**Isn't the official metric MAE? Why train on logs?** The best guess for MAE is the median. The median of the logs is the log of the median, so both have the same target.

**Your MAE gain is only 11%. Is it real?** The 95% interval excludes zero, even when we resample whole sunspot regions. MAE is dominated by a few huge flares, which are the hardest to predict.

**Did you leak test data?** The models and alert threshold used training data only. We looked at about 36 test samples early on to check that features were computed sensibly, and changed no features or settings afterwards.

**How do you know it isn't just learning the date?** The instrument dims with age, so we checked. Date alone has 0.08 rank correlation with flare strength. The model gets 0.54 to 0.86 within each year.

**Why so many false alarms?** We chose the threshold that maximises TSS, which favours catching flares. It can be raised for fewer alarms and more misses.

**Where does it fail?** X-class flares come out about 20 times too weak. Among regions that did flare, a constant average guess has a lower log error than our model. Our strength is telling quiet from active and ranking the risk.

**What does the orange map show?** We hide one patch at a time and see how far the CNN's forecast falls. It shows what the model uses, not what causes flares.

**What next?** Use all four time steps, calibrated magnetic data without clipping, and data from the current solar cycle.

**Did you use AI?** Yes, Claude Code helped substantially. Say so directly, then explain a decision such as grouping by region.

## Words to know
**Active region:** a magnetic area, often with sunspots. **Magnetogram:** map of magnetic polarity. **Decade:** one power of ten. **Cross-validation:** repeatedly train on some regions and test on others. **Overfitting:** memorising instead of learning; we stop each CNN when its held-out error stops improving.
