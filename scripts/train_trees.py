"""Baselines and gradient-boosted trees. Uses ONLY the training split.

Writes out-of-fold (OOF) training predictions, test predictions (not scored
here) and the fitted models."""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import joblib, numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from solarsight.data import CACHE, MODELS, RESULTS, load_features, load_meta
from solarsight.metrics import M_CLASS
from solarsight.models import SEED, TREE, ridge, tree_mclass, tree_median, tree_quantile

t0 = time.time()
MODELS.mkdir(exist_ok=True); RESULTS.mkdir(exist_ok=True)
tr, te = load_meta("training"), load_meta("test")
X, Xt = load_features("training"), load_features("test")
y = np.log10(tr["peak_flux"].to_numpy()); event = tr["peak_flux"].to_numpy() >= M_CLASS
mag = [c for c in X if c.startswith("magnetogram")]
folds = list(GroupKFold(5, shuffle=True, random_state=SEED).split(X, y, tr["region"]))
np.save(CACHE / "folds.npy", np.select([np.isin(np.arange(len(y)), v) for _, v in folds], range(5)))


def constant(fn):
    class C:
        def fit(self, X, y): self.c = fn(y); return self
        def predict(self, X): return np.full(len(X), self.c)
    return C


specs = {  # name: (builder, feature columns, target)
    "Constant (mean)": (constant(lambda v: np.log10(np.mean(10 ** v))), mag, y),
    "Constant (median)": (constant(np.median), mag, y),
    "Ridge regression": (ridge, list(X), y),
    "Trees, magnetogram only": (tree_median, mag, y),
    "Trees, all inputs": (tree_median, list(X), y),
    "q10": (lambda: tree_quantile(0.1), list(X), y),
    "q90": (lambda: tree_quantile(0.9), list(X), y),
    "p_mclass": (tree_mclass, list(X), event),
}
oof, test, fitted = pd.DataFrame(index=tr["id"]), pd.DataFrame(index=te["id"]), {}
for name, (make, cols, target) in specs.items():
    pred = lambda m, Z: m.predict_proba(Z[cols])[:, 1] if name == "p_mclass" else m.predict(Z[cols])
    p = np.empty(len(y))
    for a, b in folds:
        p[b] = pred(make().fit(X.iloc[a][cols], target[a]), X.iloc[b])
    m = make().fit(X[cols], target)
    oof[name], test[name] = p, pred(m, Xt)
    if name in ("Trees, all inputs", "q10", "q90", "p_mclass"):
        fitted[name] = m
    score = f"OOF log-MAE {np.abs(p - y).mean():.3f}" if target is y and name[0] != "q" else "fitted"
    print(f"{name:26s} {score}  {time.time()-t0:.0f}s", flush=True)

oof.to_csv(RESULTS / "oof_trees.csv"); test.to_csv(RESULTS / "test_trees.csv")
joblib.dump({"models": fitted, "columns": list(X)}, MODELS / "trees.joblib", compress=3)
(MODELS / "trees_config.json").write_text(json.dumps({"seed": SEED, "params": TREE, "features": list(X)}, indent=1))
