# utils/raster.py
# Role: raster sampling and point-to-point assignment for hazard scripts
# Author: Dennies Bor
# Description: pure compute, no I/O beyond rasterio. Caller handles CRS alignment.

from __future__ import annotations

import sys

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from tqdm import tqdm

from configs import get_logger

log = get_logger(__name__)


def sample_raster_at_points(
    gdf: gpd.GeoDataFrame,
    raster_path,
    col_name: str,
    *,
    nodata=None,
    batch_size: int = 50_000,
) -> gpd.GeoDataFrame:
    """Sample a raster at point geometries; return gdf copy with `col_name` added.

    Caller must ensure gdf is already in the raster's CRS. NoData -> NaN.
    """
    coords = [(g.x, g.y) for g in gdf.geometry]
    vals = []
    with rasterio.open(raster_path) as src:
        nd = nodata if nodata is not None else (src.nodata or 2147483647)
        for i in tqdm(range(0, len(coords), batch_size), desc=col_name):
            vals.extend(v[0] for v in src.sample(coords[i : i + batch_size]))
    arr = np.asarray(vals, dtype=float)
    arr[arr == nd] = np.nan
    out = gdf.copy()
    out[col_name] = arr
    log.info("%s: %d points (%d nan)", col_name, len(arr), int(np.isnan(arr).sum()))
    return out


def nearest_value_from_points(
    target: gpd.GeoDataFrame,
    source: gpd.GeoDataFrame,
    value_col: str,
    out_col: str,
) -> gpd.GeoDataFrame:
    """For each target point take value_col from the nearest source point.

    Both gdfs must share a projected (metric) CRS. BallTree-backed.
    """
    from sklearn.neighbors import BallTree

    if target.crs != source.crs:
        raise ValueError(f"CRS mismatch: target={target.crs} source={source.crs}")

    src_xy = np.array([(g.x, g.y) for g in source.geometry])
    tgt_xy = np.array([(g.x, g.y) for g in target.geometry])
    idx = (
        BallTree(src_xy, metric="euclidean")
        .query(tgt_xy, k=1, return_distance=False)
        .flatten()
    )

    out = target.copy()
    out[out_col] = source[value_col].values[idx]
    log.info("nearest %s -> %s on %d points", value_col, out_col, len(out))
    return out


def aggregate_to_lines(
    nodes: gpd.GeoDataFrame,
    value_col: str,
    *,
    prefix: str | None = None,
) -> pd.DataFrame:
    """Group node values by line_id; return {prefix}_mean/_max/_p95 columns."""
    prefix = prefix or value_col
    return (
        nodes.dropna(subset=[value_col])
        .groupby("line_id")
        .agg(
            **{
                f"{prefix}_mean": (value_col, "mean"),
                f"{prefix}_max": (value_col, "max"),
                f"{prefix}_p95": (value_col, lambda x: np.nanpercentile(x, 95)),
            }
        )
    )


def _main() -> int:
    log.info("raster utils: import from a script; nothing to run standalone")
    return 0


if __name__ == "__main__":
    sys.exit(_main())
