# utils/geom.py
# Role: geometry ops -- tower<->line spatial join and synthetic tower in-fill
# Author: Dennies Bor
# Description: pure compute; no I/O, no caching. Cached by utils.io wrappers.

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache

import geopandas as gpd
import numpy as np
from shapely.ops import unary_union
from tqdm import tqdm

from configs import get_logger

log = get_logger(__name__)


@lru_cache(maxsize=1)
def conus_polygon():
    """Return a single Shapely polygon for the CONUS land area (cached)."""
    import cartopy.io.shapereader as shpreader
    shp = shpreader.natural_earth(
        resolution="110m", category="cultural",
        name="admin_1_states_provinces_lakes",
    )
    states = [
        rec.geometry
        for rec in shpreader.Reader(shp).records()
        if rec.attributes["admin"] == "United States of America"
        and rec.attributes["name"] not in ("Alaska", "Hawaii")
    ]
    return unary_union(states)


def conus_mask(lon_grid: np.ndarray, lat_grid: np.ndarray) -> np.ndarray:
    """Boolean mask (same shape as grids): True where inside CONUS."""
    from shapely import contains_xy
    flat = contains_xy(conus_polygon(), lon_grid.ravel(), lat_grid.ravel())
    return flat.reshape(lon_grid.shape)


def match_towers_to_lines(
    lines: gpd.GeoDataFrame,
    towers: gpd.GeoDataFrame,
    *,
    metric_crs: str = "EPSG:5070",
    buffer_m: float = 250.0,
) -> gpd.GeoDataFrame:
    """Spatial join: towers within a meter buffer of each line.

    Returns towers in metric_crs with 'line_id' (==lines.index) and inherited
    line attrs V, name. First match wins on multi-hits.
    """
    lines_m = lines.to_crs(metric_crs)
    towers_m = towers.to_crs(metric_crs)

    keep = [c for c in ["geometry", "V", "name"] if c in lines_m.columns]
    buf = lines_m[keep].copy()
    buf["line_id"] = buf.index.astype(int)
    buf["geometry"] = buf.geometry.buffer(buffer_m)

    joined = gpd.sjoin(
        towers_m,
        buf[["geometry", "line_id"] + [c for c in ["V", "name"] if c in buf.columns]],
        how="inner",
        predicate="intersects",
    ).drop(columns="index_right")

    joined = (
        joined.reset_index()
        .drop_duplicates(subset=["index", "line_id"])
        .set_index("index")
    )
    log.info(
        "matched %d/%d towers across %d lines (buffer=%.0fm)",
        len(joined),
        len(towers_m),
        joined["line_id"].nunique(),
        buffer_m,
    )
    return joined


def fill_towers_with_synthetic(
    lines_m: gpd.GeoDataFrame,
    towers_m: gpd.GeoDataFrame,
    *,
    spacing_m: float = 200.0,
    max_gap_m: float = 400.0,
    dedup_m: float = 50.0,
    max_workers: int = 8,
) -> gpd.GeoDataFrame:
    """Fill gaps along each line with synthetic tower points.

    lines_m must be in a meter CRS with cols ['name','length','V','geometry'].
    towers_m must be in the same CRS with a 'line_id' col mapping to lines_m.index.

    Returns points (real + synthetic) with node_type in {'tower','synthetic'},
    s_m (distance along the line), and inherited line attrs.
    """
    required = {"geometry"}
    missing = required - set(lines_m.columns)
    if missing:
        raise ValueError(f"lines_m missing columns: {sorted(missing)}")
    if "line_id" not in towers_m.columns:
        raise ValueError("towers_m must contain 'line_id'")

    line_geom = dict(zip(lines_m.index.astype(int), lines_m.geometry.values))
    line_attrs = lines_m.drop(columns="geometry").copy()
    line_attrs.index = line_attrs.index.astype(int)
    towers_by_line = {lid: grp for lid, grp in towers_m.groupby("line_id")}

    def _process_line(lid: int):
        geom = line_geom.get(lid)
        if geom is None or geom.is_empty:
            return []
        L = geom.length
        if L <= 0:
            return []

        # project real towers onto the line
        grp = towers_by_line.get(lid)
        real_s, real_pts = [], []
        if grp is not None and len(grp) > 0:
            for p in grp.geometry.values:
                if p is None or p.is_empty:
                    continue
                s = float(geom.project(p))
                real_s.append(s)
                real_pts.append((p, s))
            real_s.sort()

        # decide where synthetic points go
        syn_s: list[float] = []
        if len(real_s) == 0:
            syn_s = list(np.arange(spacing_m, L, spacing_m))
        else:
            anchors = [0.0] + real_s + [L]
            for a, b in zip(anchors[:-1], anchors[1:]):
                if (b - a) > max_gap_m:
                    syn_s.extend(list(np.arange(a + spacing_m, b, spacing_m)))

            # drop synthetics too close to a real tower
            if dedup_m > 0 and syn_s:
                rs = np.array(real_s, dtype=float)
                kept = []
                for s in syn_s:
                    j = np.searchsorted(rs, s)
                    too_close = (j > 0 and abs(s - rs[j - 1]) < dedup_m) or (
                        j < rs.size and abs(s - rs[j]) < dedup_m
                    )
                    if not too_close:
                        kept.append(s)
                syn_s = kept

        out = []
        for p, s in real_pts:
            out.append({"line_id": lid, "node_type": "tower", "s_m": s, "geometry": p})
        for s in syn_s:
            out.append(
                {
                    "line_id": lid,
                    "node_type": "synthetic",
                    "s_m": float(s),
                    "geometry": geom.interpolate(float(s)),
                }
            )
        return out

    line_ids = list(line_geom.keys())
    rows = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_process_line, lid) for lid in line_ids]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="filling lines"):
            rows.extend(fut.result())

    pts = gpd.GeoDataFrame(rows, crs=lines_m.crs)
    if len(pts) == 0:
        log.warning("no points produced")
        return pts

    pts = pts.join(line_attrs, on="line_id")
    log.info(
        "produced %d points (%d real, %d synthetic) across %d lines",
        len(pts),
        (pts["node_type"] == "tower").sum(),
        (pts["node_type"] == "synthetic").sum(),
        pts["line_id"].nunique(),
    )
    return pts


def _main() -> int:
    log.info("geom utils: import from a script; nothing to run standalone")
    return 0


if __name__ == "__main__":
    sys.exit(_main())
