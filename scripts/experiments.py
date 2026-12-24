"""Model experiments. TRAINING SPLIT ONLY: this file never loads the test split.

Usage: experiments.py regression|alerts|robustness   -> results/exp_<name>.json
Adoption rule, fixed before running: a change is adopted only if the 95% interval
of its paired improvement (resampling whole regions) excludes zero."""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor, HistGradientBoostingClassifier as HC, HistGradientBoostingRegressor as HR
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from solarsight.data import CACHE, MODELS, RESULTS, load_meta
from solarsight.features import add_relations
from solarsight.metrics import region_bootstrap, tss

what, t0 = sys.argv[1], time.time()
meta = load_meta("training"); flux = meta["peak_flux"].to_numpy(); y = np.log10(flux); reg = meta["region"].to_numpy()
X = pd.read_csv(CACHE / "training_features.csv", index_col="id").loc[meta["id"]].reset_index(drop=True)
fold = np.load(CACHE / "folds.npy"); P = json.loads((MODELS / "trees_config.json").read_text())["params"]
OLD, CNN = (pd.read_csv(RESULTS / f, index_col="id").loc[meta["id"]] for f in ("oof_trees.csv", "oof_cnn.csv"))
# Note: alert experiments were run against the v1 tree classifier, since replaced (git tag v1-baseline).
event, xclass = flux >= 1e-5, flux >= 1e-4
REG = {**P, "learning_rate": .03, "max_iter": 400, "max_leaf_nodes": 8, "min_samples_leaf": 80, "l2_regularization": 10.}


def extra_features():
    return add_relations(X, np.load(CACHE / "training_images.npy", mmap_mode="r"), np.load(CACHE / "training_mask.npy"))


def cv(make, Z, target, proba=False, weight=None, folds=fold):
    out = np.empty(len(y))
    for k in np.unique(folds):
        a, b = folds != k, folds == k
        m = make().fit(Z[a], target[a], **({} if weight is None else {"sample_weight": weight[a]}))
        out[b] = m.predict_proba(Z[b])[:, 1] if proba else m.predict(Z[b])
    return out


def report(name, p, ref=None):
    p = p.clip(-9, -2); e = np.abs(p - y); raw = np.abs(10 ** p - flux)
    d = {"log_mae": e.mean(), "mae": raw.mean(), "M_bias": (p - y)[event & ~xclass].mean(), "X_bias": (p - y)[xclass].mean(), "quiet_log_mae": e[y <= -9].mean()}
    if ref is not None:
        g, h = e - np.abs(ref - y), raw - np.abs(10 ** ref - flux)
        d["log_mae_change_ci"], d["mae_change_ci"] = region_bootstrap(reg, lambda i: g[i].mean(), 400), region_bootstrap(reg, lambda i: h[i].mean(), 400)
    R[name] = {k: ([float(f"{q:.3g}") for q in v] if isinstance(v, list) else float(f"{v:.4g}")) for k, v in d.items()}
    print(f"{name:34s}", R[name], f"{time.time()-t0:.0f}s", flush=True)


R = {}
if what == "regression":
    med = lambda q=P: (lambda: HR(loss="absolute_error", **q)); imp = lambda m: (lambda: make_pipeline(SimpleImputer(strategy="median", add_indicator=True), m()))
    cnn = CNN["log_flux"].to_numpy(); base = cv(med(), X, y); blend = (base + cnn) / 2
    report("trees, 98 features (v1)", base); report("CNN (current)", cnn, base); report("blend (current)", blend)
    Z = extra_features(); reg_ = cv(med(REG), X, y); ext = cv(med(), Z, y)
    report("trees, stronger regularisation", reg_, base); report("trees, 16 extra features", ext, base)
    et = cv(imp(lambda: ExtraTreesRegressor(200, min_samples_leaf=5, max_features=.3, n_jobs=6, random_state=0)), X, y); report("extra-trees (mean of logs)", et, base)
    report("blend + regularised trees", (reg_ + cnn) / 2, blend); report("blend + extra features", (ext + cnn) / 2, blend)
    print("-- trying to fix extreme-flare underestimation", flush=True)
    for w in (3, 10):
        p = cv(med(), X, y, weight=np.where(event, float(w), 1.)); report(f"blend, M/X weighted x{w}", (p + cnn) / 2, blend)
    report("trees, 70th percentile", cv(lambda: HR(loss="quantile", quantile=.7, **P), X, y), blend)
    report("trees, expected flux (gamma loss)", np.log10(cv(lambda: HR(loss="gamma", **P), X, flux * 1e6).clip(1e-3) / 1e6), blend)
elif what == "alerts":
    tree, net = OLD["p_mclass"].to_numpy(), CNN["p_mclass"].to_numpy(); lg = lambda p: np.log(p.clip(1e-5, 1 - 1e-5) / (1 - p.clip(1e-5, 1 - 1e-5)))
    s = {"trees, 98 features (v1)": tree, "CNN": net, "trees, regularised": cv(lambda: HC(**REG), X, event, True),
         "logistic regression": cv(lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=.01, max_iter=500)), X, event, True),
         "extra-trees, balanced": cv(lambda: make_pipeline(SimpleImputer(strategy="median"), ExtraTreesClassifier(300, min_samples_leaf=5, max_features=.3, class_weight="balanced_subsample", n_jobs=6, random_state=0)), X, event, True)}
    s["trees + CNN"] = 1 / (1 + np.exp(-(lg(tree) + lg(net)) / 2)); s["regularised trees + CNN"] = 1 / (1 + np.exp(-(lg(s["trees, regularised"]) + lg(net)) / 2))
    for n, p in s.items():
        cal, hit = np.empty(len(p)), np.empty(len(p), bool)
        for k in range(5):  # calibration and threshold always fitted on the other folds
            a, b = fold != k, fold == k
            cal[b] = IsotonicRegression(out_of_bounds="clip").fit(p[a], event[a]).predict(p[b])
            c = np.quantile(p[a], np.linspace(.3, .99, 70)); hit[b] = p[b] >= c[np.argmax([tss(event[a], p[a] >= q) for q in c])]
        d = {"avg_precision": average_precision_score(event, p), "auc": roc_auc_score(event, p), "tss": tss(event, hit), "recall": hit[event].mean(), "precision": event[hit].mean(),
             "brier_raw": brier_score_loss(event, p), "brier_calibrated": brier_score_loss(event, cal), "brier_climatology": event.mean() * (1 - event.mean())}
        R[n] = {k: round(float(v), 4) for k, v in d.items()}
        if n != "trees, 98 features (v1)":
            for key, f in (("avg_precision", average_precision_score), ("auc", roc_auc_score)):
                R[n][key + "_change_ci"] = [round(v, 3) for v in region_bootstrap(reg, lambda i: f(event[i], p[i]) - f(event[i], tree[i]), 300)]
        print(f"{n:26s}", R[n], f"{time.time()-t0:.0f}s", flush=True)
elif what == "robustness":
    make = lambda: HR(loss="absolute_error", **P); base = cv(make, X, y); report("all inputs", base)
    has = lambda c: [k for k in X if k.startswith(c + "@")]
    for n, cols in (("without 94", has("94")), ("without magnetograms", has("magnetogram")), ("without all 12 h earlier images", [k for k in X if "@T-12h" in k or "@change" in k])):
        report(n, cv(make, X.drop(columns=cols), y), base)
    # instrument ageing: remove each brightness feature's slow drift (yearly medians) and retrain
    yr = meta["end"].dt.year; Z = X.copy(); br = [k for k in X if not k.startswith("magnetogram")]
    Z[br] = X[br] - X[br].groupby(yr).transform("median"); report("yearly drift removed", cv(make, Z, y), base)
    report("whole years held out", cv(make, X, y, folds=yr.to_numpy()), base)
    d = pd.Series(meta["end"].astype("int64")); R["drift"] = {c: round(float(X[f"{c}@T-10min:p50"].corr(d, method="spearman")), 2) for c in ("94", "131", "171", "193", "211", "304", "335", "1700")}
    # contemporaneous regions: hold out 27-day blocks (one solar rotation), dropping rows within 2 days of the block
    day = (meta["end"] - meta["end"].min()).dt.total_seconds().to_numpy() / 86400; blk = (day // 27).astype(int) % 5; out = np.empty(len(y))
    for k in range(5):
        b = blk == k; tb = np.sort(day[b]); j = np.searchsorted(tb, day).clip(1, len(tb) - 1); gap = np.minimum(abs(day - tb[j]), abs(day - tb[j - 1])); a = ~b & (gap > 2) & ~np.isin(reg, reg[b])
        out[b] = make().fit(X[a], y[a]).predict(X[b])
    report("27-day time blocks held out", out, base); print(R["drift"])
(RESULTS / f"exp_{what}.json").write_text(json.dumps(R, indent=1))
