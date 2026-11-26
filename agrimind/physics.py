"""Agronomic ground-truth formulas.

These are the simplified water-balance rules the simulator uses to create
labels for training and to evolve soil moisture. The ML models never see these
formulas, they only see (features -> label) examples, so they have to learn
the relationship from data, exactly as they would from real farm logs.
"""
import math

from .config import RA_MM_DAY


def reference_et(air_temp: float, temp_range: float) -> float:
    """Simplified Hargreaves reference evapotranspiration (mm/day)."""
    return max(0.0, 0.0023 * (air_temp + 17.8) * math.sqrt(max(temp_range, 0.0)) * RA_MM_DAY)


def crop_et(air_temp: float, temp_range: float, wind: float, kc: float,
            growth_stage: float) -> float:
    """Crop evapotranspiration ETc (mm/day). Kc ramps with growth stage."""
    ramp = 0.45 + 0.55 * min(1.0, growth_stage * 2.5) if growth_stage < 0.8 else 1.0 - 0.35 * (growth_stage - 0.8) / 0.2
    wind_factor = 1.0 + 0.03 * max(0.0, wind - 2.0)
    return reference_et(air_temp, temp_range) * kc * ramp * wind_factor


def effective_rain(rain_mm: float) -> float:
    """Portion of rainfall that actually enters the root zone."""
    return 0.0 if rain_mm < 2.0 else min(rain_mm * 0.8, 40.0)


def irrigation_need_mm(f: dict) -> float:
    """Ground-truth irrigation requirement (mm) for the next 24 h."""
    deficit = max(0.0, (f["target_moisture"] - f["soil_moisture"]) / 100.0 * f["root_depth_mm"])
    etc = crop_et(f["air_temp"], f["temp_range"], f["wind"], f["kc"], f["growth_stage"])
    rain = effective_rain(f["forecast_rain_24h"])
    return float(min(60.0, max(0.0, deficit + etc - rain)))


def disease_risk_score(f: dict) -> float:
    """0..1 fungal/blight risk from humidity, temperature and leaf wetness."""
    temp_ok = math.exp(-((f["air_temp"] - 23.0) / 7.0) ** 2)
    humid = min(1.0, max(0.0, (f["humidity"] - 60.0) / 35.0))
    wet = min(1.0, f["leaf_wetness_hrs"] / 12.0)
    rain = min(1.0, f["rain_24h"] / 15.0)
    drop = min(1.0, max(0.0, f["ndvi_drop"]) / 0.15)
    return float(0.35 * humid + 0.30 * wet + 0.10 * rain + 0.10 * drop + 0.15 * temp_ok) * (0.55 + 0.45 * temp_ok)
