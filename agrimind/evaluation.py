"""Policy comparison: AgriMind AI vs a fixed calendar irrigation schedule."""
from __future__ import annotations

import numpy as np

from .engine import Engine
from .simulator import SimFarm, fixed_schedule_policy, threshold_policy


def run_policy(policy, seed: int, days: int = 90) -> dict:
    farm = SimFarm(days, seed)
    for _ in range(days):
        farm.step(policy)
    return farm.summary()


def compare(seeds=range(200, 210), days: int = 90, engine: Engine | None = None) -> dict:
    """Run all policies on identical simulated seasons (seeds unseen in training)."""
    engine = engine or Engine()
    seeds = list(seeds)
    policies = {"fixed_schedule": fixed_schedule_policy(), "sensor_threshold": threshold_policy,
                "agrimind": engine.irrigation_policy}
    runs = {k: [run_policy(p, s, days) for s in seeds] for k, p in policies.items()}
    out = dict(seasons=len(seeds), days=days)
    for k, rows in runs.items():
        out[k] = dict(irrigation_mm=float(np.mean([r["irrigation_mm_total"] for r in rows])),
                      drained_mm=float(np.mean([r["drained_mm_total"] for r in rows])),
                      stress_zone_days=float(np.mean([r["stress_zone_days"] for r in rows])))
    for k in ("fixed_schedule", "sensor_threshold"):
        out[f"water_saved_vs_{k}_pct"] = 100.0 * (out[k]["irrigation_mm"] - out["agrimind"]["irrigation_mm"]) / out[k]["irrigation_mm"]
    return out
