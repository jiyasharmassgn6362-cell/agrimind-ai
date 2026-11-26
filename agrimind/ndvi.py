"""Drone / satellite crop-health layer.

Real drone imagery is a roadmap item. Until then we synthesise a per-zone NDVI
raster whose spatial pattern follows the zone's current stress, and run the same
analysis (threshold + connected components) that will be applied to real
orthomosaics.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

GRID = 24


def synth_ndvi_grid(mean_ndvi: float, stress_level: float, disease_risk: float,
                    seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = ndimage.gaussian_filter(rng.normal(0, 1, (GRID, GRID)), 3)
    base = base / (np.abs(base).max() + 1e-9) * 0.05
    grid = np.full((GRID, GRID), mean_ndvi) + base
    yy, xx = np.mgrid[0:GRID, 0:GRID]
    n_patches = int(round(stress_level * 3 + disease_risk * 3))
    for _ in range(n_patches):
        cy, cx = rng.uniform(2, GRID - 2, 2)
        r = rng.uniform(2.0, 4.5)
        depth = rng.uniform(0.14, 0.26)
        grid -= depth * np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * (r / 1.6) ** 2)))
    return np.clip(grid, 0.0, 0.95)


def analyse(grid: np.ndarray, drop: float = 0.12, min_cells: int = 6) -> dict:
    """Flag stressed patches: cells well below the field median."""
    med = float(np.median(grid))
    mask = grid < (med - drop)
    labelled, n = ndimage.label(mask)
    patches = []
    for i in range(1, n + 1):
        size = int((labelled == i).sum())
        if size >= min_cells:
            cy, cx = ndimage.center_of_mass(labelled == i)
            patches.append(dict(row=round(float(cy), 1), col=round(float(cx), 1), cells=size))
    stressed_pct = 100.0 * sum(p["cells"] for p in patches) / grid.size
    return dict(mean_ndvi=float(grid.mean()), median_ndvi=med,
                stressed_pct=float(stressed_pct), patches=patches)
