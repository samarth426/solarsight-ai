"""Turn uploaded files into a model sample. Shared by the dashboard and the web API."""
import re
import pandas as pd
from .data import CHANNELS, INPUT_NAMES, read_image

NAME = re.compile(r"(\d{4}-\d\d-\d\dT\d{6})__(\w+)\.(jpe?g|png)$")


def parse_uploads(files):
    """files: (name, open file) pairs using SDOBenchmark names such as
    2017-09-05T115000__magnetogram.jpg. Returns (sample, files used, latest time)."""
    items, sample = [], {}
    for name, stream in files:
        m = NAME.search(name or "")
        if not m or m[2] not in CHANNELS:
            raise ValueError(f"'{name}' does not follow the pattern 2017-09-05T115000__magnetogram.jpg with a known channel.")
        items.append((pd.to_datetime(m[1], format="%Y-%m-%dT%H%M%S"), m[2], stream))
    if not items:
        raise ValueError("Add at least one image.")
    last, used = max(t for t, _, _ in items), 0
    for t, ch, stream in items:
        h = (last - t).total_seconds() / 3600
        key = f"{ch}@T-10min" if h < 0.5 else f"{ch}@T-12h" if abs(h - 11.83) < 0.5 else None
        if key in INPUT_NAMES:
            sample[key] = read_image(stream); used += 1
    return sample, used, last
