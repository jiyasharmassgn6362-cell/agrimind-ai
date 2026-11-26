import numpy as np
import pytest

from agrimind import ndvi, physics
from agrimind.api import create_app, validate_reading
from agrimind.config import CROPS
from agrimind.engine import Engine
from agrimind.models import ModelBundle
from agrimind.simulator import SimFarm, fixed_schedule_policy, generate_weather, sample_training_data


@pytest.fixture(scope="module")
def engine():
    return Engine(ModelBundle())


def base_features(**kw):
    c = CROPS["wheat"]
    f = dict(soil_moisture=25, air_temp=28, temp_range=11, humidity=60, wind=2, rain_24h=0,
             forecast_rain_24h=0, ndvi=0.6, kc=c.kc, root_depth_mm=c.root_depth_mm,
             target_moisture=c.target_moisture, growth_stage=0.5, leaf_wetness_hrs=3, ndvi_drop=0.0)
    f.update(kw)
    return f


# ---- physics ---------------------------------------------------------------
def test_need_rises_as_soil_dries():
    assert physics.irrigation_need_mm(base_features(soil_moisture=18)) > physics.irrigation_need_mm(base_features(soil_moisture=28))


def test_forecast_rain_reduces_need():
    assert physics.irrigation_need_mm(base_features(forecast_rain_24h=25)) < physics.irrigation_need_mm(base_features())


def test_need_is_bounded():
    assert 0 <= physics.irrigation_need_mm(base_features(soil_moisture=5)) <= 60


def test_disease_risk_higher_when_wet_and_humid():
    wet = physics.disease_risk_score(base_features(humidity=95, leaf_wetness_hrs=14, air_temp=23))
    dry = physics.disease_risk_score(base_features(humidity=40, leaf_wetness_hrs=1, air_temp=35))
    assert wet > dry


# ---- simulator ---------------------------------------------------------------
def test_training_data_shape_and_balance():
    df = sample_training_data(500, seed=1)
    assert len(df) == 500 and df["irrigation_mm"].min() >= 0
    assert set(df["disease_class"].unique()) == {0, 1, 2}


def test_simulator_is_deterministic():
    a, b = SimFarm(20, 5), SimFarm(20, 5)
    for _ in range(20):
        a.step(fixed_schedule_policy()); b.step(fixed_schedule_policy())
    assert a.summary() == b.summary()


def test_weather_ranges():
    w = generate_weather(60, 3)
    assert (w.humidity <= 98).all() and (w.rain >= 0).all()


def test_overirrigation_drains_water():
    farm = SimFarm(10, 1)
    for _ in range(10):
        farm.step(lambda r: 60.0)
    assert farm.summary()["drained_mm_total"] > 0


# ---- models / engine ---------------------------------------------------------
def test_model_tracks_physics(engine):
    dry = engine.models.irrigation_mm(base_features(soil_moisture=16))
    wet = engine.models.irrigation_mm(base_features(soil_moisture=34))
    assert dry > wet + 10


def test_disease_model_flags_wet_humid(engine):
    p = engine.models.disease_proba(base_features(humidity=96, leaf_wetness_hrs=15, air_temp=23, rain_24h=12, ndvi_drop=0.1))
    assert p["high"] > p["low"]
    assert abs(sum(p.values()) - 1) < 1e-6


def test_engine_recommends_irrigation_for_dry_soil(engine):
    r = {**base_features(soil_moisture=15), "zone_id": "A", "day": 3}
    a = engine.analyse(r)
    assert a["actions"][0]["type"] == "irrigate"


def test_engine_skips_when_rain_forecast(engine):
    r = {**base_features(soil_moisture=29, forecast_rain_24h=22), "zone_id": "A", "day": 3}
    assert engine.analyse(r)["actions"][0]["type"] in {"skip", "none"}


def test_ai_uses_less_water_than_calendar(engine):
    def total(policy):
        f = SimFarm(60, 321)
        for _ in range(60):
            f.step(policy)
        return f.summary()
    ai, base = total(engine.irrigation_policy), total(fixed_schedule_policy())
    assert ai["irrigation_mm_total"] < 0.8 * base["irrigation_mm_total"]


# ---- ndvi ---------------------------------------------------------------------
def test_ndvi_flags_stress_patches():
    healthy = ndvi.analyse(ndvi.synth_ndvi_grid(0.7, 0.0, 0.0, 1))
    stressed = ndvi.analyse(ndvi.synth_ndvi_grid(0.7, 1.0, 0.8, 1))
    assert stressed["stressed_pct"] > healthy["stressed_pct"]
    assert healthy["patches"] == []


# ---- API ------------------------------------------------------------------------
@pytest.fixture(scope="module")
def client(engine):
    return create_app(warm_days=5, engine=engine).test_client()


def test_state_endpoint(client):
    s = client.get("/api/state").get_json()
    assert s["day"] == 5 and len(s["zones"]) == 4


def test_ingest_valid_reading(client):
    res = client.post("/api/readings", json={"zone_id": "C", "soil_moisture": 17, "air_temp": 33, "humidity": 40})
    assert res.status_code == 201
    assert res.get_json()["analysis"]["actions"][0]["type"] == "irrigate"


@pytest.mark.parametrize("body,msg", [
    ({"zone_id": "A", "soil_moisture": 20}, "missing"),
    ({"zone_id": "Q", "soil_moisture": 20, "air_temp": 20, "humidity": 50}, "unknown zone"),
    ({"zone_id": "A", "soil_moisture": 140, "air_temp": 20, "humidity": 50}, "outside"),
    ({"zone_id": "A", "soil_moisture": "wet", "air_temp": 20, "humidity": 50}, "must be"),
])
def test_ingest_rejects_bad_input(client, body, msg):
    res = client.post("/api/readings", json=body)
    assert res.status_code == 400 and msg in res.get_json()["error"]


def test_validate_reading_fills_defaults():
    r, err = validate_reading({"zone_id": "B", "soil_moisture": 25, "air_temp": 28, "humidity": 60})
    assert err is None and r["wind"] == 2.0 and 0 <= r["ndvi"] <= 1


def test_step_and_history(client):
    before = client.get("/api/state").get_json()["day"]
    client.post("/api/simulate/step")
    assert client.get("/api/state").get_json()["day"] == before + 1
    h = client.get("/api/history/A").get_json()
    assert len(h["history"]) >= 5 and client.get("/api/history/Z").status_code == 404


def test_ndvi_endpoint(client):
    n = client.get("/api/ndvi/B").get_json()
    assert len(n["grid"]) == 24 and len(n["grid"][0]) == 24


def test_dashboard_served(client):
    assert b"AgriMind AI" in client.get("/").data
