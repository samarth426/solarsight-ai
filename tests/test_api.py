"""The web API must return exactly what the Python model returns."""
import json
import numpy as np, pytest
from solarsight.data import MODELS, ROOT

EX = ROOT / "app/examples"
pytestmark = pytest.mark.skipif(not (EX / "index.json").exists() or not (MODELS / "trees.joblib").exists(), reason="run the pipeline first")


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    from api.main import app
    return TestClient(app)


def test_health_and_unknown_example(client):
    assert client.get("/health").json()["service"] == "solarsight"
    assert client.post("/forecast/example/nope").status_code == 404


def test_example_matches_the_evaluated_prediction(client):
    import pandas as pd
    from solarsight.data import RESULTS
    i = next(iter(json.loads((EX / "index.json").read_text())))
    r = client.post(f"/forecast/example/{i}").json(); row = pd.read_csv(RESULTS / "test_predictions.csv", index_col="id").loc[i]
    assert np.isclose(np.log10(r["flux"]), np.log10(row["predicted"]), atol=1e-3) and r["alert"] == row["alert"]


def test_upload_works_and_rejects_bad_files(client):
    i = next(iter(json.loads((EX / "index.json").read_text())))
    up = lambda name, blob: ("files", (name, blob, "image/jpeg")); mag = (EX / i / "magnetogram@T-10min.jpg").read_bytes()
    r = client.post("/forecast/upload", files=[up("2017-09-05T115200__magnetogram.jpg", mag)])
    assert r.status_code == 200 and r.json()["files_used"] == 1
    assert client.post("/forecast/upload", files=[up("holiday.jpg", mag)]).status_code == 422
    assert client.post("/forecast/upload", files=[up("2017-09-05T115200__94.jpg", b"not an image")]).status_code == 422
    assert client.post("/forecast/upload", files=[up("2017-09-05T115200__94.jpg", b"0" * 500_000)]).status_code == 413
