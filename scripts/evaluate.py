"""Score every model on the official test split (never used to choose anything). Writes results/metrics.json
and results/test_predictions.csv, which the dashboard and README read."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import joblib, numpy as np, pandas as pd, torch
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from solarsight.calibration import alert_level, blend_probability, interval
from solarsight.data import CACHE, INPUT_NAMES, MODELS, RESULTS, load_features, load_meta
from solarsight.metrics import M_CLASS, goes_class, hss, region_bootstrap, regression, tss
from solarsight.models import SolarCNN, cnn_predict

tr, te = load_meta("training"), load_meta("test")
fold = np.load(CACHE / "folds.npy")
img = {s: np.load(CACHE / f"{s}_images.npy", mmap_mode="r") for s in ("training", "test")}
mask = {s: np.load(CACHE / f"{s}_mask.npy") for s in img}
oof = pd.read_csv(RESULTS / "oof_trees.csv", index_col="id"); test = pd.read_csv(RESULTS / "test_trees.csv", index_col="id")
assert (oof.index == tr["id"]).all() and (test.index == te["id"]).all()

cnn_oof, cnn_test = np.empty((len(tr), 2)), np.zeros((len(te), 2))
for k in range(5):
    m = SolarCNN(); m.load_state_dict(torch.load(MODELS / f"cnn_fold{k}.pt", weights_only=True))
    v = np.flatnonzero(fold == k)
    cnn_oof[v] = cnn_predict(m, img["training"][v], mask["training"][v])
    cnn_test += cnn_predict(m, img["test"], mask["test"]) / 5
oof["CNN"], test["CNN"] = cnn_oof[:, 0], cnn_test[:, 0]
oof["Trees + CNN"], test["Trees + CNN"] = [(d["Trees, all inputs"] + d["CNN"]) / 2 for d in (oof, test)]

names = ["Constant (mean)", "Constant (median)", "Ridge regression", "Trees, magnetogram only", "Trees, all inputs", "CNN", "Trees + CNN"]
y, Y = te["peak_flux"].to_numpy(), tr["peak_flux"].to_numpy()
flux = {n: 10 ** test[n].to_numpy().clip(-9, -2) for n in names}
flux_oof = {n: 10 ** oof[n].to_numpy().clip(-9, -2) for n in names}
FINAL, BASE = "Trees + CNN", "Constant (median)"
cv = {n: regression(Y, flux_oof[n]) for n in names}
best = min(names, key=lambda n: cv[n]["log_mae"])
print("CV log-MAE", {n: round(v["log_mae"], 3) for n, v in cv.items()}, "raw MAE", {n: float(f"{v['mae']:.3g}") for n, v in cv.items()}, flush=True)
assert best == FINAL, f"cross-validation prefers {best}: update FINAL and predict.py before touching the test set"
R = {"final": FINAL, "baseline": BASE, "n_train": len(tr), "n_test": len(te),
     "cv": cv, "test": {n: regression(y, flux[n]) for n in names}}
reg = te["region"].to_numpy()
for n in names:
    ci = lambda metric: region_bootstrap(reg, lambda i: regression(y[i], flux[n][i])[metric])
    R["test"][n]["mae_ci"], R["test"][n]["log_mae_ci"] = ci("mae"), ci("log_mae")
for key, f in (("mae", lambda v: v), ("log_mae", np.log10)):  # paired: negative = model better
    d = np.abs(f(y) - f(flux[FINAL])) - np.abs(f(y) - f(flux[BASE]))
    R[f"{key}_vs_baseline"] = {"diff": float(d.mean()), "ci": region_bootstrap(reg, lambda i: d[i].mean()), "better_share": float((d < 0).mean())}
top = np.sort(np.abs(y - flux[BASE]))[::-1]
R["share_of_baseline_mae_from_top_3pct"] = float(top[:round(.03 * len(y))].sum() / top.sum())

T, C = joblib.load(MODELS / "trees.joblib"), json.loads((MODELS / "calibration.json").read_text())
p = blend_probability(test["p_mclass"], 1 / (1 + np.exp(-cnn_test[:, 1]))); ev = y >= M_CLASS; level = alert_level(p, C["cuts"])


def alert_stats(al):
    return {"tss": tss(ev, al), "tss_ci": region_bootstrap(reg, lambda i: tss(ev[i], al[i])), "hss": hss(ev, al), "recall": float(al[ev].mean()), "precision": float(ev[al].mean()),
            "hits": int((ev & al).sum()), "misses": int((ev & ~al).sum()), "false_alarms": int((~ev & al).sum()), "correct_quiet": int((~ev & ~al).sum())}


R["m_class"] = {"cuts": C["cuts"], "auc": float(roc_auc_score(ev, p)), "average_precision": float(average_precision_score(ev, p)), "base_rate": float(ev.mean()),
                "watch": alert_stats(level >= 1), "warning": alert_stats(level >= 2), "cv": C["cv"]}
pr, rc, _ = precision_recall_curve(ev, p); keep = np.unique(np.linspace(0, len(pr) - 2, 150).astype(int))
R["pr_curve"] = [[round(float(rc[i]), 3), round(float(pr[i]), 3)] for i in keep]
R["reliability"] = [{"n": int(s.sum()), "predicted": float(p[s].mean()), "observed": float(ev[s].mean())} for lo_, hi_ in ((0, .02), (.02, .05), (.05, .15), (.15, .3), (.3, 1.01)) if (s := (p >= lo_) & (p < hi_)).any()]
lo, hi = interval(test[FINAL].to_numpy(), test["q10"].to_numpy(), test["q90"].to_numpy(), C["interval_shifts"])
inside = (np.log10(y) >= lo - 1e-9) & (np.log10(y) <= hi)
R["interval"] = {"target": 0.8, "test_coverage": float(inside.mean()), "coverage_when_M_or_X": float(inside[ev].mean()), "median_width_decades": float(np.median(hi - lo))}

out = te[["id", "region", "start", "end", "peak_flux"]].copy()
out["class"] = [goes_class(v)[0] if v >= 1e-8 else "Quiet" for v in y]
out["predicted"], out["baseline"], out["low"], out["high"] = flux[FINAL], flux[BASE], 10 ** lo.clip(-9), 10 ** hi
out["tree"], out["cnn"], out["p_mclass"], out["alert"] = flux["Trees, all inputs"], flux["CNN"], p, level
out["log_error"] = np.log10(out["predicted"] / out["peak_flux"]); out["inputs_present"] = mask["test"].sum(1)
out["has_magnetogram"] = mask["test"][:, INPUT_NAMES.index("magnetogram@T-10min")]
out.to_csv(RESULTS / "test_predictions.csv", index=False)
S = lambda g: {"n": len(g), "log_mae": float(g["log_error"].abs().mean()), "bias": float(g["log_error"].mean()),
               "baseline_log_mae": float(np.abs(np.log10(g["baseline"] / g["peak_flux"])).mean()),
               "mae": float((g["predicted"] - g["peak_flux"]).abs().mean()), "baseline_mae": float((g["baseline"] - g["peak_flux"]).abs().mean())}
R["by_class"] = {c: S(out[out["class"] == c]) for c in ("Quiet", "B", "C", "M", "X") if (out["class"] == c).any()}
full = out["inputs_present"] == len(INPUT_NAMES)
R["by_completeness"] = {"all inputs": S(out[full]), "some missing": S(out[~full])}
# Robustness checks: a stricter baseline, skill among real flares only, and skill within single years.
rank = lambda a, b: float(pd.Series(a).corr(pd.Series(b), method="spearman"))
fl, year = y > 1e-9, te["end"].dt.year.to_numpy()
d = np.abs(y - flux[FINAL]) - np.abs(y - flux["Constant (mean)"])
R["mae_vs_constant_mean"] = {"diff": float(d.mean()), "ci": region_bootstrap(reg, lambda i: d[i].mean())}
R["flaring_only"] = {"n": int(fl.sum()), "rank_corr": rank(y[fl], flux[FINAL][fl]), "rank_corr_ci": region_bootstrap(reg[fl], lambda i: rank(y[fl][i], flux[FINAL][fl][i])),
                     "log_mae": R["test"][FINAL]["log_mae_flaring"], "constant_mean_log_mae": R["test"]["Constant (mean)"]["log_mae_flaring"]}
R["by_year"] = {int(v): {"n": int((year == v).sum()), "rank_corr": rank(y[year == v], flux[FINAL][year == v])} for v in np.unique(year)}
R["rank_corr_of_date_alone"] = rank(y, te["end"].astype("int64").to_numpy())
Xt = load_features("test")[T["columns"]]
model, ly, rng = T["models"]["Trees, all inputs"], np.log10(y), np.random.default_rng(0)
base = np.abs(model.predict(Xt) - ly).mean(); imp = {}
for n in INPUT_NAMES:  # shuffle ALL features derived from an image together: they are correlated
    ch, step = n.split("@"); cols = [c for c in Xt if c.startswith(n + ":") or (step == "T-10min" and c.startswith((ch + "/", ch + ":", ch + "@change"))) or (step == "T-10min" and f"/{ch}:" in c) or (step == "T-12h" and c.startswith(ch + "@change"))]; v = []
    for _ in range(5):
        Z = Xt.copy(); Z[cols] = Xt[cols].to_numpy()[rng.permutation(len(Xt))]; v.append(np.abs(model.predict(Z) - ly).mean() - base)
    imp[n] = float(np.mean(v))
R["importance"] = dict(sorted(imp.items(), key=lambda t: -t[1]))
(RESULTS / "metrics.json").write_text(json.dumps(R, indent=1))
for k in ("mae_vs_baseline", "mae_vs_constant_mean", "log_mae_vs_baseline", "flaring_only", "by_year", "rank_corr_of_date_alone", "m_class", "interval"):
    print(k, R[k])
