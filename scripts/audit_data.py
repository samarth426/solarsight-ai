"""Independent data audit: timing, split separation, near-duplicates, labels.
Reads folder contents directly, not through the pipeline's own alignment code.
Writes results/audit.json. Never uses model predictions."""
import json, os, sys
from datetime import datetime
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd
from solarsight.data import CACHE, INPUT_NAMES, RAW, RESULTS, load_meta

M = {s: load_meta(s) for s in ("training", "test")}
A = {}
for s, m in M.items():  # 1. every image must predate the forecast window (`end`)
    late = n = 0; lead = []
    for i, end in zip(m["id"], m["end"]):
        reg, rest = i.split("_", 1); end = end.to_pydatetime(warn=False).replace(microsecond=0)
        for f in os.scandir(RAW / s / reg / rest):
            gap = (end - datetime.strptime(f.name.split("__")[0], "%Y-%m-%dT%H%M%S")).total_seconds() / 60
            n += 1; late += gap <= 0; lead.append(gap)
    A[f"{s}_timing"] = {"images": n, "at_or_after_window_start": late, "shortest_lead_minutes": round(min(lead), 1), "median_final_lead_minutes": float(np.median([g for g in lead if g < 60]))}
tr, te = M["training"], M["test"]
fold = np.load(CACHE / "folds.npy")
A["regions_in_both_splits"] = len(set(tr["region"]) & set(te["region"]))
A["regions_in_more_than_one_fold"] = int((pd.Series(fold).groupby(tr["region"].to_numpy()).nunique() > 1).sum())

# 2. the same Sun at the same moment: other regions observed while a test sample was observed
t = np.sort(tr["end"].astype("datetime64[s]").astype("int64").to_numpy()); q = te["end"].astype("datetime64[s]").astype("int64").to_numpy()
near = lambda h: np.searchsorted(t, q + h * 3600, "right") - np.searchsorted(t, q - h * 3600, "left") > 0
A["test_samples_with_training_sample_within"] = {f"{h}h": float(near(h).mean()) for h in (1, 24)}

# 3. near-duplicate pictures across splits (magnetogram, 64x64, correlation)
k = INPUT_NAMES.index("magnetogram@T-10min")
def unit(s):
    x = np.load(CACHE / f"{s}_images.npy", mmap_mode="r")[:, k, ::2, ::2].reshape(len(M[s]), -1).astype(np.float32)
    ok = np.load(CACHE / f"{s}_mask.npy")[:, k]; x -= x.mean(1, keepdims=True); x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-6
    return x, ok
(a, oa), (b, ob) = unit("training"), unit("test")
c = b @ a.T; c[:, ~oa] = -1; c = c[ob]; best, arg = c.max(1), c.argmax(1)
A["cross_split_image_match"] = {"max_correlation": float(best.max()), "test_samples_above_0.9": int((best > .9).sum()), "above_0.7": int((best > .7).sum()), "above_0.5": int((best > .5).sum())}
top = np.argsort(-best)[:5]; ti = np.flatnonzero(ob)[top]
A["closest_pairs"] = [[te["id"][i], tr["id"][arg[j]], round(float(best[j]), 3)] for i, j in zip(ti, top)]

# 4. labels
for s, m in M.items():
    y = m["peak_flux"]; A[f"{s}_labels"] = {"n": len(m), "regions": int(m["region"].nunique()), "placeholder_share": float((y <= 1e-9).mean()), "values_between_1e-9_and_1e-7": int(((y > 1e-9) & (y < 1e-7)).sum()), "M_or_X_share": float((y >= 1e-5).mean()), "X_samples": int((y >= 1e-4).sum()), "X_regions": int(m.loc[y >= 1e-4, "region"].nunique())}
(RESULTS / "audit.json").write_text(json.dumps(A, indent=1)); print(json.dumps(A, indent=1))
