"""Combine trees and CNN, then set alert thresholds and uncertainty shifts.
Uses held-out-fold TRAINING predictions only. Run after both training scripts."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd, torch
from solarsight.calibration import blend_probability, fit_interval, interval
from solarsight.data import CACHE, MODELS, RESULTS, load_features, load_meta
from solarsight.metrics import M_CLASS, tss
from solarsight.models import SolarCNN, cnn_predict

meta = load_meta("training"); flux = meta["peak_flux"].to_numpy(); y, event = np.log10(flux), flux >= M_CLASS
fold = np.load(CACHE / "folds.npy"); trees = pd.read_csv(RESULTS / "oof_trees.csv", index_col="id").loc[meta["id"]]
x, m, out = np.load(CACHE / "training_images.npy", mmap_mode="r"), np.load(CACHE / "training_mask.npy"), np.empty((len(y), 2))
for k in range(5):
    net = SolarCNN(); net.load_state_dict(torch.load(MODELS / f"cnn_fold{k}.pt", weights_only=True)); v = np.flatnonzero(fold == k)
    out[v] = np.concatenate([cnn_predict(net, x[i], m[i]) for i in np.array_split(v, 8)])
cnn = pd.DataFrame({"log_flux": out[:, 0], "p_mclass": 1 / (1 + np.exp(-out[:, 1]))}, index=meta["id"]); cnn.to_csv(RESULTS / "oof_cnn.csv")
center = ((trees["Trees, all inputs"] + cnn["log_flux"]) / 2).to_numpy(); p = blend_probability(trees["p_mclass"], cnn["p_mclass"])
q10, q90 = trees["q10"].to_numpy(), trees["q90"].to_numpy()


def cuts(p, e):
    """watch: best TSS (catch most flares). warning: best F1 (balance misses and false alarms)."""
    c = np.quantile(p, np.linspace(.3, .995, 200)); f1 = [2 * (e & (p >= t)).sum() / (e.sum() + (p >= t).sum()) for t in c]
    return {"watch": float(c[np.argmax([tss(e, p >= t) for t in c])]), "warning": float(c[np.argmax(f1)])}


# Honest check: fit on four folds, test on the fifth
cover, w, s = np.empty(len(y), bool), np.empty(len(y), bool), np.empty(len(y), bool)
for k in range(5):
    a, b = fold != k, fold == k
    lo, hi = interval(center[b], q10[b], q90[b], fit_interval(y[a], center[a], q10[a], q90[a])); cover[b] = (y[b] >= lo - 1e-9) & (y[b] <= hi)
    c = cuts(p[a], event[a]); w[b], s[b] = p[b] >= c["watch"], p[b] >= c["warning"]
score = lambda h: {"tss": tss(event, h), "recall": float(h[event].mean()), "precision": float(event[h].mean())}
F = load_features("training"); show = ["magnetogram@T-10min:flux", "magnetogram@T-10min:pil", "94:hot_spot", "131:hot_spot"]
C = {"cuts": cuts(p, event), "interval_shifts": fit_interval(y, center, q10, q90), "training_percentiles": {f: np.nanpercentile(F[f], range(101)).round(4).tolist() for f in show},
     "cv": {"interval_coverage": float(cover.mean()), "coverage_when_M_or_X": float(cover[event].mean()), "watch": score(w), "warning": score(s)}}
(MODELS / "calibration.json").write_text(json.dumps(C, indent=1)); print({k: C[k] for k in ("cuts", "interval_shifts", "cv")})
