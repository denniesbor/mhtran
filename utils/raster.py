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
    """Sample a raster at point geometries. Return gdf copy with `col_name` added.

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


def nearest_values_from_points(
    target: gpd.GeoDataFrame,
    source: gpd.GeoDataFrame,
    column_map: dict[str, str],
) -> gpd.GeoDataFrame:
    """Assign several columns from each nearest source point in one search."""
    from sklearn.neighbors import BallTree

    if target.crs != source.crs:
        raise ValueError(f"CRS mismatch: target={target.crs} source={source.crs}")
    if not column_map:
        raise ValueError("nearest column map must not be empty")

    missing = sorted(set(column_map) - set(source.columns))
    if missing:
        raise ValueError(f"nearest source missing columns: {missing}")
    output_columns = list(column_map.values())
    if len(output_columns) != len(set(output_columns)):
        raise ValueError("nearest output column names must be unique")
    overlap = sorted(set(output_columns) & set(target.columns))
    if overlap:
        raise ValueError(f"nearest target already has columns: {overlap}")

    src_xy = np.array([(geometry.x, geometry.y) for geometry in source.geometry])
    tgt_xy = np.array([(geometry.x, geometry.y) for geometry in target.geometry])
    indices = (
        BallTree(src_xy, metric="euclidean")
        .query(tgt_xy, k=1, return_distance=False)
        .flatten()
    )

    out = target.copy()
    for source_column, output_column in column_map.items():
        out[output_column] = source[source_column].to_numpy()[indices]
    log.info(
        "nearest assigned %d columns on %d points",
        len(column_map),
        len(out),
    )
    return out


def nearest_value_from_points(
    target: gpd.GeoDataFrame,
    source: gpd.GeoDataFrame,
    value_col: str,
    out_col: str,
) -> gpd.GeoDataFrame:
    """Assign one column from each nearest source point."""
    return nearest_values_from_points(
        target,
        source,
        {value_col: out_col},
    )


def aggregate_to_lines(
    nodes: gpd.GeoDataFrame,
    value_col: str,
    *,
    prefix: str | None = None,
) -> pd.DataFrame:
    """Group node values by line_id and return summary columns."""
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
    log.info("raster utils: import from a script, nothing to run standalone")
    return 0


if __name__ == "__main__":
    sys.exit(_main())
