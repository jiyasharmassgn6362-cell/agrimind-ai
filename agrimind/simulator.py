"""Synthetic farm simulator.

Real sensors are not deployed yet (see roadmap), so this module stands in for
the IoT + weather feed. It produces (a) a training table for the ML models and
(b) a day-by-day farm simulation used to compare irrigation policies on
identical weather.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import physics
from .config import (CROPS, FIELD_CAPACITY, WILTING_POINT, ZONES, Zone)


def ndvi_curve(stage: float) -> float:
    """Healthy NDVI for a growth stage in [0, 1]."""
    return 0.22 + 0.62 * math.sin(math.pi * min(max(stage, 0.0), 1.0)) ** 0.8


# --------------------------------------------------------------------------
# 1. Training data
# --------------------------------------------------------------------------
def sample_training_data(n: int = 12000, seed: int = 0) -> pd.DataFrame:
    """Sample plausible field conditions and label them with agronomic rules."""
    rng = np.random.default_rng(seed)
    crops = list(CROPS.values())
    rows = []
    for _ in range(n):
        crop = crops[rng.integers(len(crops))]
        stage = rng.uniform(0.02, 0.98)
        temp = rng.normal(26, 7)
        trange = float(np.clip(rng.normal(10.5, 3), 3, 18))
        humidity = float(np.clip(78 - 2.0 * (trange - 10) + rng.normal(0, 14), 25, 99))
        rain_24 = float(rng.exponential(9) if rng.random() < 0.22 else 0.0)
        fc_rain = float(rng.exponential(10) if rng.random() < 0.22 else 0.0)
        moisture = float(np.clip(rng.normal(27, 8), WILTING_POINT, FIELD_CAPACITY))
        stress = max(0.0, (crop.stress_moisture - moisture) / 12.0)
        ndvi = float(np.clip(ndvi_curve(stage) * (1 - 0.35 * stress) + rng.normal(0, 0.02), 0.05, 0.95))
        ndvi_drop = float(max(0.0, rng.normal(0.02 + 0.08 * stress, 0.04)))
        wetness = float(np.clip((humidity - 55) / 3 + rain_24 * 0.5 + rng.normal(0, 2), 0, 24))
        f = dict(
            crop=crop.name, soil_moisture=moisture, air_temp=float(temp), temp_range=trange,
            humidity=humidity, wind=float(np.clip(rng.gamma(3, 1.0), 0.2, 14)),
            rain_24h=rain_24, forecast_rain_24h=fc_rain, ndvi=ndvi, kc=crop.kc,
            root_depth_mm=crop.root_depth_mm, target_moisture=crop.target_moisture,
            growth_stage=stage, leaf_wetness_hrs=wetness, ndvi_drop=ndvi_drop,
        )
        f["irrigation_mm"] = max(0.0, physics.irrigation_need_mm(f) + rng.normal(0, 1.5))
        score = physics.disease_risk_score(f) + rng.normal(0, 0.03)
        f["disease_class"] = 0 if score < 0.30 else (1 if score < 0.48 else 2)
        rows.append(f)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# 2. Day-by-day farm simulation
# --------------------------------------------------------------------------
def generate_weather(days: int, seed: int) -> pd.DataFrame:
    """Daily weather incl. an imperfect next-day rain forecast."""
    rng = np.random.default_rng(seed)
    d = np.arange(days)
    temp = 26 + 5 * np.sin(2 * math.pi * d / 70) + rng.normal(0, 2.0, days)
    trange = np.clip(rng.normal(10.5, 2.5, days), 4, 17)
    humidity = np.clip(72 - 2.0 * (trange - 10) + rng.normal(0, 12, days), 30, 98)
    wind = np.clip(rng.gamma(3, 1.0, days), 0.3, 12)
    rainy = rng.random(days) < 0.2
    rain = np.where(rainy, rng.exponential(11, days), 0.0)
    forecast = np.where(rainy, rain * rng.uniform(0.6, 1.3, days), 0.0)
    false_alarm = (~rainy) & (rng.random(days) < 0.08)
    forecast = np.where(false_alarm, rng.exponential(6, days), forecast)
    return pd.DataFrame(dict(day=d, air_temp=temp, temp_range=trange, humidity=humidity,
                             wind=wind, rain=rain, forecast=forecast))


@dataclass
class ZoneState:
    zone: Zone
    moisture: float
    stress_level: float = 0.0
    ndvi_hist: list = field(default_factory=list)
    total_irrigation: float = 0.0
    total_drained: float = 0.0
    stress_days: int = 0


class SimFarm:
    """Runs a season for all zones under a pluggable irrigation policy."""

    def __init__(self, season_days: int = 90, seed: int = 100):
        self.season_days = season_days
        self.weather = generate_weather(season_days, seed)
        self.rng = np.random.default_rng(seed + 1)
        self.states = {z.zone_id: ZoneState(z, moisture=float(self.rng.uniform(26, 34))) for z in ZONES}
        self.day = 0
        self.prev_rain = 0.0

    def reading(self, zs: ZoneState) -> dict:
        w = self.weather.iloc[self.day]
        crop = CROPS[zs.zone.crop]
        stage = self.day / self.season_days
        ndvi = ndvi_curve(stage) * (1 - 0.35 * zs.stress_level) + self.rng.normal(0, 0.01)
        zs.ndvi_hist.append(ndvi)
        peak = max(zs.ndvi_hist[-7:])
        wet = float(np.clip((w.humidity - 55) / 3 + self.prev_rain * 0.5 + self.rng.normal(0, 2), 0, 24))
        return dict(
            zone_id=zs.zone.zone_id, day=self.day, soil_moisture=zs.moisture,
            soil_temp=float(w.air_temp - 2), air_temp=float(w.air_temp), temp_range=float(w.temp_range),
            humidity=float(w.humidity), wind=float(w.wind), rain_24h=float(self.prev_rain),
            forecast_rain_24h=float(w.forecast), leaf_wetness_hrs=wet, ndvi=float(ndvi),
            ndvi_drop=float(max(0.0, peak - ndvi)), growth_stage=stage, kc=crop.kc,
            root_depth_mm=crop.root_depth_mm, target_moisture=crop.target_moisture,
            crop=crop.name,
        )

    def step(self, policy) -> list[dict]:
        """Advance one day. `policy(reading) -> mm` decides irrigation."""
        w = self.weather.iloc[self.day]
        out = []
        for zs in self.states.values():
            r = self.reading(zs)
            mm = float(policy(r))
            r["irrigation_mm"] = mm
            crop = CROPS[zs.zone.crop]
            etc = physics.crop_et(w.air_temp, w.temp_range, w.wind, crop.kc, r["growth_stage"])
            gain = physics.effective_rain(w.rain) + mm - etc
            zs.moisture += gain / crop.root_depth_mm * 100.0
            if zs.moisture > FIELD_CAPACITY:
                zs.total_drained += (zs.moisture - FIELD_CAPACITY) / 100.0 * crop.root_depth_mm
                zs.moisture = FIELD_CAPACITY
            zs.moisture = max(WILTING_POINT, zs.moisture)
            zs.total_irrigation += mm
            if zs.moisture < crop.stress_moisture:
                zs.stress_days += 1
                zs.stress_level = min(1.0, zs.stress_level + 0.12)
            else:
                zs.stress_level = max(0.0, zs.stress_level - 0.10)
            out.append(r)
        self.prev_rain = float(w.rain)
        self.day += 1
        return out

    def summary(self) -> dict:
        irrig = sum(s.total_irrigation for s in self.states.values())
        drained = sum(s.total_drained for s in self.states.values())
        stress = sum(s.stress_days for s in self.states.values())
        return dict(irrigation_mm_total=irrig, drained_mm_total=drained, stress_zone_days=stress)


def fixed_schedule_policy(every_days: int = 4, mm: float = 20.0):
    """Baseline: the traditional calendar schedule, blind to weather and soil."""
    def policy(r: dict) -> float:
        return mm if int(r["day"]) % every_days == 0 else 0.0
    return policy


def threshold_policy(r: dict) -> float:
    """Simple sensor rule (no ML, ignores forecast): refill to target when moisture dips low."""
    crop = CROPS[r["crop"]]
    if r["soil_moisture"] < crop.stress_moisture + 4:
        return (crop.target_moisture - r["soil_moisture"]) / 100.0 * crop.root_depth_mm
    return 0.0
