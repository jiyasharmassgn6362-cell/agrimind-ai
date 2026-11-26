"""Static configuration: crops, zones and agronomic constants for AgriMind AI."""
from dataclasses import dataclass

# Mean daily extraterrestrial radiation expressed in mm/day of evaporation
# (used by the simplified Hargreaves reference-ET formula).
RA_MM_DAY = 14.0


@dataclass(frozen=True)
class Crop:
    name: str
    kc: float             # mid-season crop coefficient (FAO-56 style)
    root_depth_mm: float  # effective root-zone depth
    target_moisture: float  # volumetric soil moisture (%) we try to hold
    stress_moisture: float  # below this the crop is water-stressed (%)


CROPS = {
    "wheat":   Crop("wheat",   1.15, 600.0, 30.0, 20.0),
    "maize":   Crop("maize",   1.20, 700.0, 31.0, 21.0),
    "tomato":  Crop("tomato",  1.15, 450.0, 33.0, 24.0),
    "mustard": Crop("mustard", 1.05, 500.0, 28.0, 19.0),
}

FIELD_CAPACITY = 40.0   # % volumetric; water above this drains away (wasted)
WILTING_POINT = 12.0    # % volumetric
IRRIGATION_FLOW_MM_PER_HOUR = 6.0  # drip/sprinkler application rate
MIN_IRRIGATION_MM = 8.0            # below this we do not bother irrigating


@dataclass(frozen=True)
class Zone:
    zone_id: str
    name: str
    crop: str
    area_ha: float


ZONES = [
    Zone("A", "North Block", "wheat", 1.8),
    Zone("B", "River Strip", "maize", 1.2),
    Zone("C", "Polyhouse Row", "tomato", 0.6),
    Zone("D", "East Plot", "mustard", 1.4),
]
ZONE_BY_ID = {z.zone_id: z for z in ZONES}

FEATURES_IRRIGATION = [
    "soil_moisture", "air_temp", "temp_range", "humidity", "wind",
    "rain_24h", "forecast_rain_24h", "ndvi", "kc", "root_depth_mm",
    "target_moisture", "growth_stage",
]
FEATURES_DISEASE = [
    "humidity", "air_temp", "leaf_wetness_hrs", "rain_24h", "ndvi_drop",
]
DISEASE_LABELS = ["low", "medium", "high"]
