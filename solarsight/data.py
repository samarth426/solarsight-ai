"""Find, align and load SDOBenchmark images.

Images are aligned with the metadata `start` time, NOT the date in the folder
name: in this release the folder date often differs from the observation window.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
RAW, META, CACHE = ROOT / "data/raw", ROOT / "data/meta", ROOT / "data/cache"
MODELS, RESULTS = ROOT / "models", ROOT / "results"

CHANNELS = ["94", "131", "171", "193", "211", "304", "335", "1700", "continuum", "magnetogram"]
STEP_HOURS = {"T-12h": 0.0, "T-5h": 7.0, "T-1.5h": 10.5, "T-10min": 11 + 5 / 6}  # after `start`
TOLERANCE_H = 0.3
# The (time step, channel) images we use: everything just before the forecast,
# plus two channels 12 h earlier so the model can see how the region is evolving.
INPUTS = [("T-10min", c) for c in CHANNELS] + [("T-12h", "131"), ("T-12h", "magnetogram")]
INPUT_NAMES = [f"{c}@{s}" for s, c in INPUTS]
SIZE = 256


def load_meta(split: str) -> pd.DataFrame:
    """Official labels for 'training' or 'test', with validation."""
    df = pd.read_csv(META / f"{split}.csv", parse_dates=["start", "end"])
    df["region"] = df["id"].str.split("_").str[0]
    if df["id"].duplicated().any():
        raise ValueError("duplicate sample ids")
    if not df["peak_flux"].between(1e-9, 1e-2).all():
        raise ValueError("peak_flux outside the physically expected range")
    if not ((df["end"] - df["start"]) == pd.Timedelta(hours=12)).all():
        raise ValueError("observation window is not 12 h")
    return df


def load_features(split: str) -> pd.DataFrame:
    """Cached feature table in the official sample order."""
    from .features import add_relations
    X = pd.read_csv(CACHE / f"{split}_features.csv", index_col="id").loc[load_meta(split)["id"]]
    return add_relations(X, np.load(CACHE / f"{split}_images.npy", mmap_mode="r"), np.load(CACHE / f"{split}_mask.npy"))


def sample_dir(split: str, sample_id: str) -> Path:
    region, rest = sample_id.split("_", 1)
    return RAW / split / region / rest


def find_images(folder: Path, start: pd.Timestamp) -> dict:
    """Map (time step, channel) -> image path. Missing images are simply absent."""
    found = {}
    if not folder.is_dir():
        return found
    for path in sorted(folder.glob("*.jpg")):
        stamp, channel = path.stem.split("__")
        hours = (pd.to_datetime(stamp, format="%Y-%m-%dT%H%M%S") - start).total_seconds() / 3600
        step = min(STEP_HOURS, key=lambda s: abs(STEP_HOURS[s] - hours))
        if abs(STEP_HOURS[step] - hours) <= TOLERANCE_H:
            found[(step, channel)] = path
    return found


def read_image(source) -> np.ndarray:
    """Read one 256x256 greyscale image as uint8; reject anything else."""
    with Image.open(source) as im:
        if im.size != (SIZE, SIZE):
            raise ValueError(f"expected a 256x256 image, got {im.size[0]}x{im.size[1]}")
        return np.asarray(im.convert("L"))


def load_sample(split: str, sample_id: str, start: pd.Timestamp) -> dict:
    """{input name: uint8 image or None} for the inputs the models use."""
    found = find_images(sample_dir(split, sample_id), start)
    return {n: read_image(found[k]) if k in found else None for n, k in zip(INPUT_NAMES, INPUTS)}
