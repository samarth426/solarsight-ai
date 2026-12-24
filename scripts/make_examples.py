"""Copy a few test samples into app/examples so the demo runs without the full
dataset. Chosen by a fixed rule from the results: per class, the best and the
worst forecast, plus the largest flare. Failures are included on purpose."""
import json, shutil, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd
from solarsight.data import INPUT_NAMES, INPUTS, RESULTS, ROOT, find_images, sample_dir

t = pd.read_csv(RESULTS / "test_predictions.csv", parse_dates=["start", "end"]); t["err"] = t["log_error"].abs()
ok, picks = t[t["inputs_present"] == len(INPUT_NAMES)], {}
picks[ok.loc[ok["peak_flux"].idxmax(), "id"]] = "Largest flare in the test set"
for c in ("X", "M", "C", "Quiet"):
    g = ok[ok["class"] == c]
    picks.setdefault(g.loc[g["err"].idxmin(), "id"], f"{c}: best forecast"); picks.setdefault(g.loc[g["err"].idxmax(), "id"], f"{c}: worst forecast")
dest = ROOT / "app/examples"
for i, note in picks.items():
    r = t[t["id"] == i].iloc[0]; (dest / i).mkdir(parents=True, exist_ok=True)
    found = find_images(sample_dir("test", i), r["start"])
    for n, k in zip(INPUT_NAMES, INPUTS):
        shutil.copy(found[k], dest / i / f"{n}.jpg")
(dest / "index.json").write_text(json.dumps(picks, indent=1)); print(picks)
