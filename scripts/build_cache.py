"""Raw JPEGs -> data/cache/{split}_{features.csv, images.npy, mask.npy}. Run once.
Optional arguments: training and/or test."""
import os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd
from solarsight.data import CACHE, load_meta, load_sample
from solarsight.features import cnn_stack, extract, present_mask


def one(args):
    s = load_sample(*args)
    return extract(s), cnn_stack(s), present_mask(s)


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(min(8, os.cpu_count())) as pool:  # mostly waits on small-file reads
        for split in sys.argv[1:] or ("test", "training"):
            t, meta = time.time(), load_meta(split)
            rows, stacks, masks = zip(*pool.map(one, [(split, i, s) for i, s in zip(meta["id"], meta["start"])], chunksize=32))
            pd.DataFrame(rows, index=meta["id"]).to_csv(CACHE / f"{split}_features.csv")
            np.save(CACHE / f"{split}_images.npy", np.stack(stacks))
            np.save(CACHE / f"{split}_mask.npy", np.stack(masks))
            print(split, len(rows), "samples,", len(rows[0]), "features, inputs present", np.mean(masks).round(3), f"{time.time()-t:.0f}s", flush=True)
