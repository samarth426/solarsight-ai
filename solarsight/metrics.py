"""Forecast metrics. Flux spans six orders of magnitude, so raw MAE is not enough."""
import numpy as np
from scipy.stats import rankdata

M_CLASS = 1e-5


def goes_class(flux: float) -> str:
    """GOES label such as 'M2.3'. Below A1 is 'Quiet'."""
    if flux < 1e-8:
        return "Quiet"
    letter, base = next((l, b) for l, b in [("X", 1e-4), ("M", 1e-5), ("C", 1e-6), ("B", 1e-7), ("A", 1e-8)] if flux >= b)
    return f"{letter}{flux / base:.1f}"


def tss(event, forecast) -> float:
    """True Skill Statistic: hit rate minus false-alarm rate. 0 = no skill, 1 = perfect."""
    event, forecast = np.asarray(event, bool), np.asarray(forecast, bool)
    if event.all() or not event.any():
        return float("nan")
    return float(forecast[event].mean() - forecast[~event].mean())


def hss(event, forecast) -> float:
    """Heidke Skill Score: accuracy relative to chance."""
    e, f = np.asarray(event, bool), np.asarray(forecast, bool)
    a, b, c, d = (e & f).sum(), (~e & f).sum(), (e & ~f).sum(), (~e & ~f).sum()
    den = (a + c) * (c + d) + (a + b) * (b + d)
    return float(2 * (a * d - b * c) / den) if den else 0.0


def regression(y, p) -> dict:
    """y, p are fluxes in W/m^2."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    if y.shape != p.shape:
        raise ValueError("shape mismatch")
    flaring = y > 1e-9  # 1e-9 is the dataset's placeholder for 'no recorded flare'
    err = np.abs(np.log10(y) - np.log10(p))
    ry, rp = rankdata(y), rankdata(p)
    return {"mae": float(np.abs(y - p).mean()), "log_mae": float(err.mean()),
            "log_mae_flaring": float(err[flaring].mean()) if flaring.any() else float("nan"),
            "within_10x": float((err <= 1).mean()),
            "rank_corr": float(np.corrcoef(ry, rp)[0, 1]) if np.ptp(p) > 0 else 0.0}


def region_bootstrap(regions, stat, n=1000, seed=0):
    """95% CI of stat(row_index), resampling whole active regions, not single
    samples: samples from one region are correlated and would fake certainty."""
    rng = np.random.default_rng(seed)
    regions = np.asarray(regions)
    groups = [np.flatnonzero(regions == r) for r in np.unique(regions)]
    vals = [stat(np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])) for _ in range(n)]
    return [float(v) for v in np.nanpercentile(vals, [2.5, 97.5])]
