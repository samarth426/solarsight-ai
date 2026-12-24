"""Turn images into numbers a tree model can use, and small stacks for the CNN.

Every feature has a physical reading. Missing images give NaN, never a guess.
"""
import numpy as np
from .data import CHANNELS, INPUT_NAMES

CNN_SIZE = 64
NEUTRAL = 128.0  # zero magnetic field; 0..255 spans -250..+250 gauss, clipped by the dataset authors


def block_mean(img: np.ndarray, size: int) -> np.ndarray:
    k = img.shape[0] // size
    return img.reshape(size, k, size, k).mean(axis=(1, 3))


def _dilate(mask):
    m = mask.copy()
    m[1:] |= mask[:-1]; m[:-1] |= mask[1:]
    n = m.copy()
    n[:, 1:] |= m[:, :-1]; n[:, :-1] |= m[:, 1:]
    return n


def intensity_features(img) -> dict:
    """Brightness and texture. Hot, bright, structured corona means stored energy."""
    names = ["mean", "std", "p50", "p95", "p99", "bright", "grad"]
    if img is None:
        return dict.fromkeys(names, np.nan)
    x = img.astype(np.float32)
    gy, gx = np.gradient(x)
    p50, p95, p99 = np.percentile(x, [50, 95, 99])
    return dict(zip(names, map(float, (x.mean(), x.std(), p50, p95, p99,
                                       (x > 200).mean(), np.hypot(gx, gy).mean()))))


def magnetic_features(img) -> dict:
    """Magnetic complexity, the best-known flare precursor.

    `pil` sums field strength where strong + and - polarity touch (the polarity
    inversion line). It is inspired by Schrijver's R, but uses 8-bit pixels, so
    it is a proxy and not a calibrated physical quantity.
    """
    names = ["flux", "imbalance", "strong", "grad", "grad99", "pil", "pil_len"]
    if img is None:
        return dict.fromkeys(names, np.nan)
    b = img.astype(np.float32) - NEUTRAL
    b[np.abs(b) < 10] = 0  # suppress JPEG and instrument noise
    mag = np.abs(b)
    gy, gx = np.gradient(b)
    g = np.hypot(gx, gy)
    pil = _dilate(b > 60) & _dilate(b < -60)
    return dict(zip(names, map(float, (mag.mean(), abs(b.mean()), (mag > 60).mean(), g.mean(),
                                       np.percentile(g, 99), np.log1p((mag * pil).sum()), pil.sum()))))


def extract(sample: dict) -> dict:
    """All features for one sample, including 12-hour changes."""
    out = {}
    for name in INPUT_NAMES:
        fn = magnetic_features if name.startswith("magnetogram") else intensity_features
        out.update({f"{name}:{k}": v for k, v in fn(sample.get(name)).items()})
    for ch in ("131", "magnetogram"):
        for key in [k.split(":")[1] for k in out if k.startswith(f"{ch}@T-10min")]:
            out[f"{ch}@change:{key}"] = out[f"{ch}@T-10min:{key}"] - out[f"{ch}@T-12h:{key}"]
    return out


def cnn_stack(sample: dict) -> np.ndarray:
    """(inputs, 64, 64) uint8. Missing images are zero; the CNN also gets a mask."""
    out = np.zeros((len(INPUT_NAMES), CNN_SIZE, CNN_SIZE), np.uint8)
    for i, name in enumerate(INPUT_NAMES):
        if sample.get(name) is not None:
            out[i] = np.round(block_mean(sample[name].astype(np.float32), CNN_SIZE))
    return out


def present_mask(sample: dict) -> np.ndarray:
    return np.array([sample.get(n) is not None for n in INPUT_NAMES])
