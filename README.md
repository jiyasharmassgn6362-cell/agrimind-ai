# AgriMind AI

AI-powered precision agriculture assistant (Team Elevate). Combines soil/weather readings and crop-health imagery to recommend **when and how much to irrigate**, flag **disease risk**, and highlight **stressed field patches**.

> Status (Milestone 2): working prototype on **simulated** sensor, weather and imagery data. Real hardware, live forecasts and drone imagery are planned for Milestone 3.

## Quick start
```bash
pip install -r requirements.txt
python scripts/train.py        # train models, write models/metrics.json
python scripts/evaluate.py     # compare AgriMind vs calendar vs sensor-threshold
python -m pytest               # 24 tests
python -m agrimind.api         # dashboard at http://localhost:5000
```

## API
| Method | Path | Purpose |
|---|---|---|
| GET | `/api/state` | latest reading + actions for all zones |
| GET | `/api/history/<zone>` | recent readings |
| GET | `/api/ndvi/<zone>` | NDVI raster + stressed patches |
| POST | `/api/readings` | ingest a sensor reading (validated) |
| POST | `/api/simulate/step` | advance the demo farm one day |
| GET | `/api/evaluation` | policy comparison |

Example: `curl -X POST localhost:5000/api/readings -H 'Content-Type: application/json' -d '{"zone_id":"C","soil_moisture":17,"air_temp":34,"humidity":38}'`

## Layout
- `agrimind/` core package: `physics` (water-balance rules), `simulator`, `models` (GBR + RF), `ndvi`, `engine`, `store`, `api`, `evaluation`
- `static/index.html` dashboard · `tests/` · `scripts/`
- `docs/diagrams/` architecture, workflow, sequence, data model, wireframe, deployment
- `docs/evidence/` screenshots, training/test/evaluation output
- `docs/AgriMind_AI_Technical_Report_Milestone2.docx` technical report

## Honest results summary
On 10 unseen simulated 90-day seasons AgriMind used ~45% less water than a fixed calendar schedule and ~7% more than a simple moisture-threshold rule, with no stress days for any policy. Model scores measure recovery of simulator rules, not field accuracy.
