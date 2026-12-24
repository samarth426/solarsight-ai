"""Real inference with the saved models: images in, forecast out."""
import json
from functools import lru_cache
import joblib, numpy as np, pandas as pd, torch
from .calibration import alert_level, blend_probability, interval
from .data import INPUT_NAMES, MODELS
from .features import add_relations, cnn_stack, extract, present_mask
from .models import SolarCNN, cnn_predict

ESSENTIAL = "magnetogram@T-10min"


@lru_cache(maxsize=1)
def load_models():
    trees = joblib.load(MODELS / "trees.joblib")
    cnns = []
    for path in sorted(MODELS.glob("cnn_fold*.pt")):
        m = SolarCNN(); m.load_state_dict(torch.load(path, weights_only=True)); m.eval(); cnns.append(m)
    if not cnns:
        raise FileNotFoundError("no trained CNN in models/: run scripts/train_cnn.py")
    return trees, cnns


@lru_cache(maxsize=1)
def load_calibration():
    return json.loads((MODELS / "calibration.json").read_text())


def forecast(sample: dict) -> dict:
    """sample: {input name: 256x256 uint8 image or None}. Fluxes in W/m^2."""
    unknown = set(sample) - set(INPUT_NAMES)
    if unknown:
        raise ValueError(f"unknown inputs: {sorted(unknown)}")
    for name, img in sample.items():
        if img is not None and (img.shape != (256, 256) or img.dtype != np.uint8):
            raise ValueError(f"{name}: expected a 256x256 uint8 image")
    mask = present_mask(sample)
    if not mask.any():
        raise ValueError("at least one observation image is required")
    trees, cnns = load_models()
    stack = cnn_stack(sample)[None]
    X = add_relations(pd.DataFrame([extract(sample)]), stack, mask[None])[trees["columns"]]
    m, c = trees["models"], load_calibration()
    tree = float(m["Trees, all inputs"].predict(X)[0])
    net = np.array([cnn_predict(k, stack, mask[None])[0] for k in cnns], dtype=float).mean(0)  # plain floats: the web API sends JSON
    log = (tree + net[0]) / 2
    low, high = interval(np.array([log]), m["q10"].predict(X), m["q90"].predict(X), c["interval_shifts"])
    p = float(blend_probability(m["p_mclass"].predict_proba(X)[0, 1], 1 / (1 + np.exp(-net[1]))))
    ranks = {f: float(np.searchsorted(q, X[f].iloc[0])) if np.isfinite(X[f].iloc[0]) else None for f, q in c["training_percentiles"].items()}
    return {"flux": float(10 ** max(log, -9)), "low": float(10 ** low[0]), "high": float(10 ** high[0]), "tree_flux": 10 ** tree, "cnn_flux": float(10 ** net[0]),
            "p_mclass": p, "alert": int(alert_level(p, c["cuts"])), "inputs_present": int(mask.sum()), "percentiles": {k: v if v is None else min(v, 100.0) for k, v in ranks.items()},
            "warning": None if sample.get(ESSENTIAL) is not None else "The latest magnetogram is missing. It is one of the most informative inputs, so treat this forecast with extra caution."}


def occlusion_map(sample: dict, grid: int = 8) -> np.ndarray:
    """How much the CNN forecast (in log10 flux) falls when each patch is hidden.

    Shows what this network is sensitive to. It is not evidence of what causes flares.
    """
    _, cnns = load_models()
    x, mask = cnn_stack(sample), present_mask(sample)
    k = x.shape[1] // grid
    batch = np.repeat(x[None], grid * grid + 1, 0)
    fill = np.median(x, axis=(1, 2)).astype(np.uint8)[:, None, None]
    for i in range(grid * grid):
        r, c = divmod(i, grid)
        batch[i, :, r * k:(r + 1) * k, c * k:(c + 1) * k] = fill
    p = np.mean([cnn_predict(m, batch, np.repeat(mask[None], len(batch), 0))[:, 0] for m in cnns], axis=0)
    return (p[-1] - p[:-1]).reshape(grid, grid)
