import io
import numpy as np, pandas as pd, pytest, torch
from PIL import Image
from solarsight import calibration, data, features, metrics, models


def fake(names=None, seed=0):
    rng = np.random.default_rng(seed)
    return {n: rng.integers(0, 256, (256, 256), dtype=np.uint8) if names is None or n in names else None for n in data.INPUT_NAMES}


def test_official_split_is_intact():
    tr, te = data.load_meta("training"), data.load_meta("test")
    assert (len(tr), len(te)) == (8336, 886)
    assert not set(tr["region"]) & set(te["region"])  # no active region in both


def test_images_align_by_metadata_not_folder_name(tmp_path):
    for f in ("2012-01-01T000000__131.jpg", "2012-01-01T115000__131.jpg", "2012-01-03T000000__131.jpg"):
        Image.new("L", (256, 256)).save(tmp_path / f)
    found = data.find_images(tmp_path, pd.Timestamp("2012-01-01"))
    assert set(found) == {("T-12h", "131"), ("T-10min", "131")}  # the later image is rejected


def test_wrong_size_and_non_image_rejected():
    buf = io.BytesIO(); Image.new("L", (100, 256)).save(buf, "PNG"); buf.seek(0)
    with pytest.raises(ValueError):
        data.read_image(buf)
    with pytest.raises(Exception):
        data.read_image(io.BytesIO(b"not an image"))


def test_missing_images_become_nan_and_mask():
    s = fake(["131@T-10min"]); f = features.extract(s)
    assert np.isfinite(f["131@T-10min:mean"]) and np.isnan(f["magnetogram@T-10min:flux"])
    assert np.isnan(f["131@change:mean"]) and set(f) == set(features.extract(fake()))
    assert features.present_mask(s).sum() == 1 and features.cnn_stack(s).shape == (12, 64, 64)


def test_polarity_line_detects_touching_opposite_fields():
    touching, apart = np.full((256, 256), 128, np.uint8), np.full((256, 256), 128, np.uint8)
    touching[100:150, 100:125] = 250; touching[100:150, 125:150] = 5
    apart[100:150, 20:45] = 250; apart[100:150, 200:225] = 5
    a, b = features.magnetic_features(touching), features.magnetic_features(apart)
    assert a["pil"] > 5 and b["pil"] == 0 and a["flux"] == pytest.approx(b["flux"])


def test_metrics_by_hand():
    r = metrics.regression([1e-5, 1e-7], [1e-6, 1e-7])
    assert r["mae"] == pytest.approx(4.5e-6) and r["log_mae"] == pytest.approx(0.5)
    assert metrics.tss([1, 1, 0, 0], [1, 0, 0, 0]) == 0.5 and metrics.hss([1, 0], [1, 0]) == 1
    assert [metrics.goes_class(v) for v in (1e-9, 2.3e-5, 1.1e-3)] == ["Quiet", "M2.3", "X11.0"]
    lo, hi = metrics.region_bootstrap(["a", "a", "b"], lambda i: len(i), n=50)
    assert lo >= 2 and hi <= 4


def test_cnn_ignores_pixels_of_missing_inputs_and_round_trips(tmp_path):
    torch.manual_seed(0); m = models.SolarCNN()
    x = np.random.default_rng(0).integers(0, 256, (2, 12, 64, 64), dtype=np.uint8); mask = np.ones((2, 12), bool); mask[:, 3] = False
    y = x.copy(); y[:, 3] = 0
    a = models.cnn_predict(m, x, mask)
    assert a.shape == (2, 2) and np.allclose(a, models.cnn_predict(m, y, mask))
    torch.save(m.state_dict(), tmp_path / "m.pt")
    n = models.SolarCNN(); n.load_state_dict(torch.load(tmp_path / "m.pt", weights_only=True))
    assert np.allclose(a, models.cnn_predict(n, x, mask))


def test_no_image_after_the_forecast_window_opens(tmp_path):
    start = pd.Timestamp("2012-01-01 00:00:00")  # window opens 12 h later
    Image.new("L", (256, 256)).save(tmp_path / "2012-01-01T122000__94.jpg")
    assert data.find_images(tmp_path, start) == {}


def test_interval_and_alert_levels():
    y, c = np.random.default_rng(0).normal(-6, 1, 3000), np.repeat([-8.0, -6.5, -5.0], 1000)
    s = calibration.fit_interval(y, c, c - .1, c + .1); lo, hi = calibration.interval(c, c - .1, c + .1, s)
    assert (lo <= c).all() and (hi >= c).all() and lo.min() >= -9
    assert list(calibration.alert_level([.01, .1, .5], {"watch": .05, "warning": .2})) == [0, 1, 2]
    assert calibration.blend_probability(.3, .3) == pytest.approx(.3)


def test_relations_are_nan_when_a_channel_is_missing():
    s = fake([n for n in data.INPUT_NAMES if not n.startswith("171")])
    Z = features.add_relations(pd.DataFrame([features.extract(s)]), features.cnn_stack(s)[None], features.present_mask(s)[None])
    assert np.isnan(Z["94/171:mean"][0]) and np.isfinite(Z["94:hot_spot"][0]) and Z.shape[1] == 114
