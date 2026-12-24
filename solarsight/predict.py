"""Real inference with the saved models: images in, forecast out."""
from functools import lru_cache
import joblib, numpy as np, pandas as pd, torch
from .data import INPUT_NAMES, MODELS
from .features import cnn_stack, extract, present_mask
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
    X = pd.DataFrame([extract(sample)])[trees["columns"]]
    m = trees["models"]
    tree = float(m["Trees, all inputs"].predict(X)[0])
    cnn = float(np.mean([cnn_predict(c, cnn_stack(sample)[None], mask[None])[0, 0] for c in cnns]))
    log = (tree + cnn) / 2
    lo = min(float(m["q10"].predict(X)[0]) - trees["band"], log)
    hi = max(float(m["q90"].predict(X)[0]) + trees["band"], log)
    p = float(m["p_mclass"].predict_proba(X)[0, 1])
    return {"flux": 10 ** max(log, -9), "low": 10 ** max(lo, -9), "high": 10 ** hi, "tree_flux": 10 ** tree, "cnn_flux": 10 ** cnn,
            "p_mclass": p, "m_alert": p >= trees["m_cut"], "inputs_present": int(mask.sum()),
            "warning": None if sample.get(ESSENTIAL) is not None else "The latest magnetogram is missing. It is the most informative input, so treat this forecast with extra caution."}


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
