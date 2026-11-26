"""Recommendation engine: turns model outputs into plain-language farm actions."""
from __future__ import annotations

from . import ndvi as ndvi_mod
from .config import (CROPS, IRRIGATION_FLOW_MM_PER_HOUR, MIN_IRRIGATION_MM, ZONE_BY_ID)

MAX_EVENT_MM = 30.0
from .models import ModelBundle
from .simulator import ndvi_curve


class Engine:
    def __init__(self, models: ModelBundle | None = None):
        self.models = models or ModelBundle()

    def irrigation_policy(self, reading: dict) -> float:
        """mm to apply today (0 if below the action threshold). Used by the simulator."""
        mm = self.models.irrigation_mm(reading)
        return mm if mm >= MIN_IRRIGATION_MM else 0.0

    def analyse(self, r: dict, seed: int = 0) -> dict:
        zone = ZONE_BY_ID[r["zone_id"]]
        crop = CROPS[zone.crop]
        r = {**dict(crop=crop.name, kc=crop.kc, root_depth_mm=crop.root_depth_mm,
                    target_moisture=crop.target_moisture), **r}
        mm = self.models.irrigation_mm(r)
        dis = self.models.disease_proba(r)
        risk = max(dis, key=dis.get)

        expected = ndvi_curve(r["growth_stage"])
        stress_level = min(1.0, max(0.0, 1 - r["ndvi"] / max(expected, 0.05)) / 0.35)
        high_risk_p = dis["high"] + 0.5 * dis["medium"]
        grid = ndvi_mod.synth_ndvi_grid(r["ndvi"], stress_level, high_risk_p, seed)
        health = ndvi_mod.analyse(grid)

        actions = []
        if mm >= MIN_IRRIGATION_MM:
            note = ""
            if mm > MAX_EVENT_MM:  # avoid waterlogging / runoff: split large deficits
                note = f" Total deficit {mm:.0f} mm: repeat tomorrow."
                mm = MAX_EVENT_MM
            minutes = round(mm / IRRIGATION_FLOW_MM_PER_HOUR * 60)
            urgency = "high" if r["soil_moisture"] < crop.stress_moisture else "normal"
            actions.append(dict(
                type="irrigate", priority=urgency,
                title=f"Irrigate {mm:.0f} mm (~{minutes} min)",
                reason=(f"Soil moisture {r['soil_moisture']:.0f}% vs target {crop.target_moisture:.0f}%; "
                        f"only {r['forecast_rain_24h']:.0f} mm rain forecast.{note}")))
        elif r["forecast_rain_24h"] >= 5 and r["soil_moisture"] < crop.target_moisture + 4:
            actions.append(dict(
                type="skip", priority="normal", title="Skip irrigation today",
                reason=f"{r['forecast_rain_24h']:.0f} mm rain forecast covers crop demand - saves water."))
        else:
            actions.append(dict(type="none", priority="low", title="No irrigation needed",
                                reason=f"Soil moisture {r['soil_moisture']:.0f}% is within the healthy band."))

        if risk == "high":
            actions.append(dict(
                type="disease", priority="high", title="High fungal / blight risk",
                reason=(f"Humidity {r['humidity']:.0f}%, leaf wetness {r['leaf_wetness_hrs']:.0f} h. "
                        "Scout the crop today; avoid evening irrigation; spot-treat only if symptoms confirmed.")))
        elif risk == "medium":
            actions.append(dict(
                type="disease", priority="normal", title="Moderate disease risk",
                reason="Conditions favour disease. Inspect leaves within 2 days; prefer morning irrigation."))

        if health["patches"] and health["stressed_pct"] >= 3:
            actions.append(dict(
                type="scout", priority="normal",
                title=f"Inspect {len(health['patches'])} stressed patch(es) ({health['stressed_pct']:.0f}% of field)",
                reason="Drone/satellite NDVI shows areas well below the field median."))

        return dict(
            zone_id=zone.zone_id, zone_name=zone.name, crop=zone.crop, area_ha=zone.area_ha,
            reading=r, irrigation_mm=round(mm, 1),
            disease_risk=risk, disease_proba={k: round(v, 3) for k, v in dis.items()},
            ndvi=dict(mean=round(health["mean_ndvi"], 3), expected=round(expected, 3),
                      stressed_pct=round(health["stressed_pct"], 1), patches=health["patches"]),
            actions=actions,
        )
