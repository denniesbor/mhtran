# utils/geomag.py
# Role: load and interpolate C-SWIM geoelectric field grids.
# Source: Oughton et al. (2026), https://doi.org/10.1029/2026AV002367
# Author: Dennies Bor

from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
from scipy.interpolate import griddata

from configs import GEOMAG_EFIELD_PKL, GEOMAG_SITE_COORDS
from .geom import conus_mask


def load_efield_grid(
    rp: int = 100,
    n_lat: int = 150,
    n_lon: int = 200,
    clip_conus: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (LON_grid, LAT_grid, E_grid) interpolated to a regular CONUS grid.

    E values are the mean across valid bootstrap realisations, in V/km.
    Points outside CONUS are set to NaN when clip_conus=True so pcolormesh
    renders only the land area.
    """
    with open(GEOMAG_EFIELD_PKL, "rb") as fh:
        rp_dict = pickle.load(fh)

    if rp not in rp_dict:
        raise ValueError(f"rp={rp} not in pickle; available: {sorted(rp_dict)}")

    arr    = rp_dict[rp]                         # (1616, n_boot)
    valid  = arr[:, ~np.isnan(arr).any(axis=0)]  # drop NaN columns
    mean_E = valid.mean(axis=1)                  # (1616,)

    coords = pd.read_csv(GEOMAG_SITE_COORDS)
    lons_s = coords["lon"].values
    lats_s = coords["lat"].values

    lon_g = np.linspace(-125, -66, n_lon)
    lat_g = np.linspace(23, 50, n_lat)
    LON, LAT = np.meshgrid(lon_g, lat_g)

    E_grid = griddata((lons_s, lats_s), mean_E, (LON, LAT), method="linear")

    if clip_conus:
        E_grid = np.where(conus_mask(LON, LAT), E_grid, np.nan)

    return LON, LAT, E_grid
