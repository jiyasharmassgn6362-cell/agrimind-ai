"""SQLite persistence for sensor readings (stdlib only)."""
from __future__ import annotations

import sqlite3
import threading

COLUMNS = ["zone_id", "day", "soil_moisture", "soil_temp", "air_temp", "temp_range", "humidity",
           "wind", "rain_24h", "forecast_rain_24h", "leaf_wetness_hrs", "ndvi", "ndvi_drop",
           "growth_stage", "irrigation_mm", "source"]

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS readings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    zone_id TEXT NOT NULL, day INTEGER NOT NULL,
    soil_moisture REAL, soil_temp REAL, air_temp REAL, temp_range REAL, humidity REAL,
    wind REAL, rain_24h REAL, forecast_rain_24h REAL, leaf_wetness_hrs REAL, ndvi REAL,
    ndvi_drop REAL, growth_stage REAL, irrigation_mm REAL DEFAULT 0, source TEXT DEFAULT 'sim',
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_zone_day ON readings(zone_id, day);
"""


class Store:
    def __init__(self, path: str = ":memory:"):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.lock = threading.Lock()
        self.db.executescript(SCHEMA)

    def add(self, r: dict, source: str = "sim") -> None:
        vals = [r.get(c) for c in COLUMNS[:-1]] + [source]
        with self.lock:
            self.db.execute(
                f"INSERT INTO readings ({','.join(COLUMNS)}) VALUES ({','.join('?' * len(COLUMNS))})", vals)
            self.db.commit()

    def latest(self, zone_id: str) -> dict | None:
        with self.lock:
            row = self.db.execute(
                "SELECT * FROM readings WHERE zone_id=? ORDER BY id DESC LIMIT 1", (zone_id,)).fetchone()
        return dict(row) if row else None

    def history(self, zone_id: str, limit: int = 60) -> list[dict]:
        with self.lock:
            rows = self.db.execute(
                "SELECT * FROM readings WHERE zone_id=? ORDER BY id DESC LIMIT ?", (zone_id, limit)).fetchall()
        return [dict(r) for r in reversed(rows)]

    def count(self) -> int:
        with self.lock:
            return self.db.execute("SELECT COUNT(*) FROM readings").fetchone()[0]
