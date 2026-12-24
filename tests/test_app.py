"""End-to-end checks. They need trained models and results, so they skip without them."""
import json
import numpy as np, pytest
from solarsight.data import INPUT_NAMES, MODELS, RESULTS, ROOT, read_image

EX = ROOT / "app/examples"
pytestmark = pytest.mark.skipif(not (EX / "index.json").exists() or not (MODELS / "trees.joblib").exists(), reason="run the pipeline first")


def sample():
    i = next(iter(json.loads((EX / "index.json").read_text())))
    return i, {n: read_image(EX / i / f"{n}.jpg") for n in INPUT_NAMES}


def test_live_forecast_matches_the_evaluated_prediction():
    import pandas as pd
    from solarsight.predict import forecast
    i, s = sample(); r = forecast(s)
    row = pd.read_csv(RESULTS / "test_predictions.csv", index_col="id").loc[i]
    assert np.isclose(np.log10(r["flux"]), np.log10(row["predicted"]), atol=1e-3)
    assert np.isclose(r["p_mclass"], row["p_mclass"], atol=1e-6) and r["low"] <= r["flux"] <= r["high"]
    assert r["alert"] == row["alert"] and np.isclose(np.log10(r["high"]), np.log10(row["high"]), atol=1e-3)


def test_forecast_handles_missing_and_bad_input():
    from solarsight.predict import forecast, occlusion_map
    _, s = sample()
    r = forecast({**s, "magnetogram@T-10min": None})
    assert r["warning"] and np.isfinite(r["flux"]) and r["inputs_present"] == 11
    assert occlusion_map(s).shape == (8, 8)
    for bad in ({}, {"131@T-10min": np.zeros((10, 10), np.uint8)}, {"nonsense": None}):
        with pytest.raises(ValueError):
            forecast(bad)


def test_dashboard_runs_without_errors():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app/app.py"), default_timeout=90).run()
    assert not at.exception and not at.error
    at.selectbox[0].select_index(1).run(); at.toggle[0].set_value(True).run()
    assert not at.exception and not at.error
    at.radio[0].set_value("Upload observations").run()
    assert not at.exception
