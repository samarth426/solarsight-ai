# Architecture

SolarSight has three parts: the **science** (Python), the **website** (React) and a small **API** that connects them.

```
  TRAINING, on a laptop, once
  ┌───────────────┐   ┌────────────────┐   ┌──────────────────┐   ┌──────────────┐
  │ SDOBenchmark  │──▶│ clean, align,  │──▶│ trees + CNN,     │──▶│ models/      │
  │ images+labels │   │ measure        │   │ then calibration │   │ results/     │
  └───────────────┘   └────────────────┘   └──────────────────┘   └──────┬───────┘
                                                                         │
              scripts/export_site.py saves real results as JSON          │
          ┌──────────────────────────────────────────────────────────────┤
          ▼                                                              ▼
  ┌──────────────────────────┐    "Run the model live"     ┌───────────────────────────┐
  │ WEBSITE  (web/)          │ ──────── HTTPS ───────────▶ │ API  (api/main.py)        │
  │ React on Firebase        │ ◀─── forecast as JSON ───── │ FastAPI on Render         │
  │ solarsight-ai.web.app    │                             │ calls solarsight/predict  │
  └──────────────────────────┘                             └───────────────────────────┘
  RESEARCH VIEW: app/app.py (Streamlit) calls solarsight/predict directly.
```

## Why this design
- **The model stays in Python.** The website and the Streamlit view call the same `forecast()` function, so there is one source of truth.
- **The website works without the API.** Saved forecasts load as plain files. Free servers sleep, and a visitor should never see a blank page because of that.
- **Saved and live are labelled.** The page says which one you are looking at, and a live run is compared with the saved result.

We considered improving only the Streamlit app. It is quick to host, but it cannot give the custom visuals and interaction the site needs, so it stays as the technical view.

## Where things live
| Path | Job |
|---|---|
| `solarsight/` | Load, align, measure, predict, calibrate |
| `scripts/` | Download, train, evaluate, experiment, audit, export |
| `api/main.py` | Web API: `/health`, `/examples`, `/forecast/example/{id}`, `/forecast/upload` |
| `web/src/pages/` | One file per website page |
| `web/src/ui.tsx` | Shared pieces: glossary tooltips, expandable details, the flare ruler |
| `web/src/data.ts` | Loads saved results and calls the API |
| `app/app.py` | Streamlit research view |
| `tests/` | Data, features, metrics, inference, API and dashboard tests |

## Safety and limits
- The API accepts at most 24 images of 400 KB, only 256×256 JPEG or PNG, and does not save them.
- Only the website's address may call the API from a browser.
- There are no secret keys anywhere in the project.
- It runs one forecast at a time to keep memory flat. On a Windows laptop the API peaked at about 380 MB. Render's free plan allows 512 MB, has a slow shared processor, and sleeps after 15 idle minutes, so the first live request can take a minute or more.
