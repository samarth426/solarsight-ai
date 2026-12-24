"""Five CNNs, one per region-grouped fold. Their average is the final CNN.
Usage: train_cnn.py [fold ...]   Resumable: finished folds are skipped."""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, torch
from solarsight.data import CACHE, MODELS, load_meta
from solarsight.metrics import M_CLASS
from solarsight.models import SolarCNN, cnn_predict, to_tensor

EPOCHS, PATIENCE, BATCH, LR, WD = 25, 6, 64, 2e-3, 1e-2


def train_fold(k, images, mask, y, event, fold):
    torch.manual_seed(k); rng = np.random.default_rng(k)
    tr, va = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
    model = SolarCNN()
    with torch.no_grad():
        model.head[1].bias[0] = float(np.median(y[tr]))
    opt = torch.optim.AdamW(model.parameters(), LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=EPOCHS * (len(tr) // BATCH))
    Y, E = torch.tensor(y, dtype=torch.float32), torch.tensor(event, dtype=torch.float32)
    best, wait, log = (np.inf, None), 0, []
    for ep in range(EPOCHS):
        model.train(); order, tot, t = rng.permutation(tr), 0.0, time.time()
        n = len(tr) // BATCH
        for b in range(n):
            i = np.sort(order[b * BATCH:(b + 1) * BATCH])
            x, m = to_tensor(images[i], mask[i])
            if rng.random() < 0.5:
                x = x.flip(2)  # up-down only: the dataset authors note other flips alter the physics
            out = model(x, m)
            reg = (out[:, 0] - Y[i]).abs().mean()
            loss = reg + 0.5 * nn_bce(out[:, 1], E[i])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += reg.item()
        val = float(np.abs(cnn_predict(model, images[va], mask[va])[:, 0] - y[va]).mean())
        log.append({"epoch": ep, "train_log_mae": tot / n, "val_log_mae": val})
        print(f"fold {k} epoch {ep:2d} train {tot/n:.3f} val {val:.3f} {time.time()-t:.0f}s", flush=True)
        if val < best[0]:
            best, wait = (val, {a: b.clone() for a, b in model.state_dict().items()}), 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    torch.save(best[1], MODELS / f"cnn_fold{k}.pt")
    (MODELS / f"cnn_fold{k}.json").write_text(json.dumps({"seed": k, "epochs_max": EPOCHS, "patience": PATIENCE, "batch": BATCH, "lr": LR, "weight_decay": WD, "best_val": best[0], "history": log}, indent=1))


nn_bce = torch.nn.functional.binary_cross_entropy_with_logits
if __name__ == "__main__":
    torch.set_num_threads(3)
    MODELS.mkdir(exist_ok=True)
    f = load_meta("training")["peak_flux"].to_numpy()
    images, mask = np.load(CACHE / "training_images.npy", mmap_mode="r"), np.load(CACHE / "training_mask.npy")
    for k in map(int, sys.argv[1:] or range(5)):
        if not (MODELS / f"cnn_fold{k}.json").exists():
            train_fold(k, images, mask, np.log10(f), f >= M_CLASS, np.load(CACHE / "folds.npy"))
