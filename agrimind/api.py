"""Flask REST API + dashboard host.

Endpoints
  GET  /                      dashboard
  GET  /api/state             latest reading + recommendations for every zone
  GET  /api/history/<zone>    recent readings (for charts)
  GET  /api/ndvi/<zone>       NDVI raster + flagged stress patches
  POST /api/readings          ingest a sensor reading (IoT gateway / ESP32)
  POST /api/simulate/step     advance the demo farm by one day
  GET  /api/evaluation        policy comparison (AgriMind vs baselines)
"""
from __future__ import annotations

import json
from pathlib import Path

from flask import Flask, jsonify, request

from . import ndvi as ndvi_mod
from .config import CROPS, ZONE_BY_ID, ZONES
from .engine import Engine
from .simulator import SimFarm, ndvi_curve
from .store import Store

ROOT = Path(__file__).resolve().parent.parent
REQUIRED = {"zone_id": str, "soil_moisture": float, "air_temp": float, "humidity": float}
RANGES = {"soil_moisture": (0, 100), "air_temp": (-10, 60), "humidity": (0, 100), "temp_range": (0, 30),
          "wind": (0, 40), "rain_24h": (0, 300), "forecast_rain_24h": (0, 300),
          "leaf_wetness_hrs": (0, 24), "ndvi": (0, 1), "growth_stage": (0, 1)}
DEFAULTS = {"temp_range": 10.0, "wind": 2.0, "rain_24h": 0.0, "forecast_rain_24h": 0.0,
            "growth_stage": 0.5, "ndvi_drop": 0.0}


def validate_reading(body: dict) -> tuple[dict | None, str | None]:
    """Return (clean_reading, error). Pure function so it is easy to unit-test."""
    if not isinstance(body, dict):
        return None, "JSON object expected"
    r = {}
    for k, typ in REQUIRED.items():
        if k not in body:
            return None, f"missing required field '{k}'"
        try:
            r[k] = typ(body[k])
        except (TypeError, ValueError):
            return None, f"field '{k}' must be {typ.__name__}"
    if r["zone_id"] not in ZONE_BY_ID:
        return None, f"unknown zone '{r['zone_id']}' (valid: {', '.join(ZONE_BY_ID)})"
    for k, (lo, hi) in RANGES.items():
        if k in body or k in DEFAULTS:
            try:
                r[k] = float(body.get(k, DEFAULTS.get(k)))
            except (TypeError, ValueError):
                return None, f"field '{k}' must be a number"
        if k in r and not lo <= r[k] <= hi:
            return None, f"field '{k}'={r[k]} outside plausible range [{lo}, {hi}]"
    r["ndvi_drop"] = float(body.get("ndvi_drop", 0.0))
    r.setdefault("ndvi", ndvi_curve(r["growth_stage"]))
    r.setdefault("leaf_wetness_hrs", max(0.0, min(24.0, (r["humidity"] - 55) / 3 + r["rain_24h"] * 0.5)))
    r["soil_temp"] = float(body.get("soil_temp", r["air_temp"] - 2))
    r["day"] = int(body.get("day", 0))
    return r, None


def create_app(db_path: str = ":memory:", warm_days: int = 30, engine: Engine | None = None) -> Flask:
    app = Flask(__name__, static_folder=str(ROOT / "static"), static_url_path="/static")
    engine = engine or Engine()
    store = Store(db_path)
    farm = SimFarm(season_days=90, seed=7)

    def advance():
        for r in farm.step(engine.irrigation_policy):
            store.add(r, "sim")

    for _ in range(warm_days):
        advance()

    def analyse_zone(zid: str):
        r = store.latest(zid)
        if r is None:
            return None
        return engine.analyse(r, seed=ord(zid) * 1000 + int(r["day"]))

    @app.get("/")
    def index():
        return app.send_static_file("index.html")

    @app.get("/api/state")
    def state():
        zones = [analyse_zone(z.zone_id) for z in ZONES]
        return jsonify(day=farm.day, season_days=farm.season_days,
                       zones=[z for z in zones if z], readings=store.count())

    @app.get("/api/history/<zid>")
    def history(zid):
        if zid not in ZONE_BY_ID:
            return jsonify(error="unknown zone"), 404
        crop = CROPS[ZONE_BY_ID[zid].crop]
        return jsonify(zone_id=zid, target=crop.target_moisture, stress=crop.stress_moisture,
                       history=store.history(zid, int(request.args.get("limit", 60))))

    @app.get("/api/ndvi/<zid>")
    def ndvi_route(zid):
        if zid not in ZONE_BY_ID:
            return jsonify(error="unknown zone"), 404
        a = analyse_zone(zid)
        r = a["reading"]
        stress = min(1.0, max(0.0, 1 - r["ndvi"] / max(a["ndvi"]["expected"], 0.05)) / 0.35)
        grid = ndvi_mod.synth_ndvi_grid(r["ndvi"], stress, a["disease_proba"]["high"] + 0.5 * a["disease_proba"]["medium"],
                                        ord(zid) * 1000 + int(r["day"]))
        return jsonify(zone_id=zid, grid=[[round(float(v), 3) for v in row] for row in grid],
                       patches=a["ndvi"]["patches"], stressed_pct=a["ndvi"]["stressed_pct"])

    @app.post("/api/readings")
    def ingest():
        r, err = validate_reading(request.get_json(silent=True))
        if err:
            return jsonify(error=err), 400
        store.add(r, "iot")
        return jsonify(ok=True, analysis=engine.analyse({**r, "day": r["day"]}, seed=ord(r["zone_id"]) * 1000 + r["day"])), 201

    @app.post("/api/simulate/step")
    def step():
        if farm.day >= farm.season_days:
            return jsonify(error="season finished"), 409
        advance()
        return state()

    @app.get("/api/evaluation")
    def evaluation():
        f = ROOT / "models" / "evaluation.json"
        if f.exists():
            return jsonify(json.loads(f.read_text()))
        from .evaluation import compare
        res = compare(engine=engine)
        f.write_text(json.dumps(res, indent=2))
        return jsonify(res)

    return app


if __name__ == "__main__":
    create_app().run(host="0.0.0.0", port=5000)
