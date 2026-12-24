"""How raw model outputs become a forecast, an uncertainty range and an alert level."""
import numpy as np

LEVELS = [-7.0, -5.8]  # log10 flux: splits forecasts into low, middle and high activity


def blend_probability(tree, cnn):
    """Average two probabilities on the log-odds scale."""
    lo = lambda p: np.log(np.clip(p, 1e-5, 1 - 1e-5) / (1 - np.clip(p, 1e-5, 1 - 1e-5)))
    return 1 / (1 + np.exp(-(lo(np.asarray(tree)) + lo(np.asarray(cnn))) / 2))


def fit_interval(y, center, q10, q90) -> list:
    """Per activity level, shift each bound so 10% of outcomes fall beyond it (conformal)."""
    g = np.digitize(center, LEVELS)
    return [[float(np.quantile((q10 - y)[g == k], 0.9)), float(np.quantile((y - q90)[g == k], 0.9))] for k in range(3)]


def interval(center, q10, q90, shifts):
    g, s = np.digitize(center, LEVELS), np.asarray(shifts)
    low = np.minimum(q10 - s[g, 0], center).clip(-9)
    return low, np.maximum(q90 + s[g, 1], center)


def alert_level(p, cuts) -> np.ndarray:
    """0 = low, 1 = elevated (key "watch"), 2 = high (key "warning"). The dashboard
    avoids the words watch and warning because NOAA uses them officially."""
    return (np.asarray(p) >= cuts["watch"]).astype(int) + (np.asarray(p) >= cuts["warning"])
