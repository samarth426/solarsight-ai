"""SolarSight web API: a thin layer over the existing PyTorch and scikit-learn code.

Run locally:  uvicorn api.main:app --port 8000
The models load once, on the first forecast, and stay in memory."""
import io, json, os
from pathlib import Path
from threading import Lock

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import UnidentifiedImageError

from solarsight.data import INPUT_NAMES, read_image
from solarsight.predict import forecast
from solarsight.uploads import parse_uploads

torch.set_num_threads(1)  # free servers have one slow core; more threads only cost memory
EXAMPLES = Path(__file__).resolve().parent.parent / "app/examples"
INDEX = json.loads((EXAMPLES / "index.json").read_text())
MAX_FILES, MAX_BYTES = 24, 400_000
ORIGINS = os.environ.get("ALLOWED_ORIGINS", "https://solarsight-ai.web.app,http://localhost:5173,http://127.0.0.1:5173,http://127.0.0.1:4173").split(",")

app = FastAPI(title="SolarSight API", description="Research prototype. Not an operational space-weather forecast.")
app.add_middleware(CORSMiddleware, allow_origins=ORIGINS, allow_methods=["GET", "POST"], allow_headers=["*"])
lock = Lock()  # one forecast at a time keeps memory flat


def run(sample: dict) -> dict:
    with lock:
        return forecast(sample)


@app.get("/health")
def health():
    return {"service": "solarsight", "status": "ok"}


@app.get("/examples")
def examples():
    return INDEX


@app.post("/forecast/example/{case_id}")
def forecast_example(case_id: str):
    if case_id not in INDEX:  # also blocks path tricks: only known names reach the disk
        raise HTTPException(404, "Unknown example.")
    return run({n: read_image(EXAMPLES / case_id / f"{n}.jpg") for n in INPUT_NAMES})


@app.post("/forecast/upload")
def forecast_upload(files: list[UploadFile] = File(...)):
    if len(files) > MAX_FILES:
        raise HTTPException(413, f"Upload at most {MAX_FILES} images.")
    pairs = []
    for f in files:
        blob = f.file.read(MAX_BYTES + 1)
        if len(blob) > MAX_BYTES:
            raise HTTPException(413, f"'{f.filename}' is too large. SDOBenchmark images are under 100 KB.")
        pairs.append((f.filename, io.BytesIO(blob)))
    try:
        sample, used, last = parse_uploads(pairs)
        return {**run(sample), "files_used": used, "latest_image": last.isoformat()}
    except UnidentifiedImageError:
        raise HTTPException(422, "One of the files is not a readable JPEG or PNG image.")
    except ValueError as e:
        raise HTTPException(422, str(e))
