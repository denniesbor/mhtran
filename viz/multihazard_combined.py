# viz/multihazard_combined.py
# Role: 5x2 panel of all 10 hazard exposure maps (spatial_ead layout technique)
# Author: Dennies Bor

from __future__ import annotations

import string
import sys
from functools import lru_cache

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import geopandas as gpd
import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib.collections import LineCollection
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from rasterio.enums import Resampling
from rasterio.warp import calculate_default_transform, reproject, transform_bounds
from scipy.interpolate import griddata
from scipy.ndimage import gaussian_filter
from scipy.stats import gaussian_kde

from configs import FIGURE_DIR, HOTSPOTS_DIR, WGS84, apply_style, get_logger
from utils import (
    conus_mask,
    load_aqueduct_rp,
    load_efield_grid,
    load_fzg_atlas,
    load_hail_rasters,
    load_landslide_rasters,
    load_lines,
    load_seismic_pga_map,
    load_states,
    load_subs,
    load_tc_wind_exceedances,
    load_tornado_tracks,
    load_us_counties_2020,
    load_wildfire_rasters,
)

log = get_logger("viz_multihazard_combined")

PROJ      = ccrs.LambertConformal(central_longitude=-97, central_latitude=38)
PC        = ccrs.PlateCarree()
EXTENT    = [-123, -66, 22, 50]
HV_KV     = 345.0
LINE_C    = "#DAA520"
GEOMAG_RP = 100

LIGHTNING_RASTER = HOTSPOTS_DIR / "lightning_annual_rate_4326.tif"

CONTIGUOUS_FIPS = [
    "01","04","05","06","08","09","10","11","12","13","16","17","18","19","20",
    "21","22","23","24","25","26","27","28","29","30","31","32","33","34","35",
    "36","37","38","39","40","41","42","44","45","46","47","48","49","50","51",
    "53","54","55","56",
]

NAME_TO_USPS = {
    "Alabama":"AL","Arizona":"AZ","Arkansas":"AR","California":"CA","Colorado":"CO",
    "Connecticut":"CT","Delaware":"DE","Florida":"FL","Georgia":"GA","Idaho":"ID",
    "Illinois":"IL","Indiana":"IN","Iowa":"IA","Kansas":"KS","Kentucky":"KY",
    "Louisiana":"LA","Maine":"ME","Maryland":"MD","Massachusetts":"MA","Michigan":"MI",
    "Minnesota":"MN","Mississippi":"MS","Missouri":"MO","Montana":"MT","Nebraska":"NE",
    "Nevada":"NV","New Hampshire":"NH","New Jersey":"NJ","New Mexico":"NM","New York":"NY",
    "North Carolina":"NC","North Dakota":"ND","Ohio":"OH","Oklahoma":"OK","Oregon":"OR",
    "Pennsylvania":"PA","Rhode Island":"RI","South Carolina":"SC","South Dakota":"SD",
    "Tennessee":"TN","Texas":"TX","Utah":"UT","Vermont":"VT","Virginia":"VA",
    "Washington":"WA","West Virginia":"WV","Wisconsin":"WI","Wyoming":"WY",
}

EF_COLORS = ["#fee08b", "#f46d43", "#d73027", "#7f0000"]

PANEL_LABELS = list(string.ascii_lowercase)


# ------------------------------------------------------------------
# Colormaps
# ------------------------------------------------------------------

def _cmap(name, stops):
    cm = mcolors.LinearSegmentedColormap.from_list(name, stops, N=256)
    cm.set_bad(alpha=0)
    return cm


def _trimmed_cmap(name="YlOrRd", cut_low=0.05):
    base = plt.cm.get_cmap(name)
    colors = base(np.linspace(cut_low, 1.0, 256))
    return mcolors.LinearSegmentedColormap.from_list(f"{name}_trim", colors)


SPI_COLORS = ["#f7f7f7", "#fee5d9", "#fcae91", "#fb6a4a", "#de2d26", "#a50f15"]
FZ_CMAP  = ListedColormap(SPI_COLORS)
FZ_CMAP.set_bad(alpha=0)
FZ_NORM  = BoundaryNorm(boundaries=[-0.5, 0.5, 1.5, 2.5, 3.5, 4.5, 5.5], ncolors=6)

CMAPS = {
    "seismic":   _cmap("seis",       ["#ffffff", "#fee8c8", "#fdbb84", "#e34a33", "#7f0000"]),
    "flood":     _cmap("flood",      ["#deebf7", "#dadaeb", "#9e9ac8", "#6a51a3", "#3f007d"]),
    "landslide": _cmap("landslide",  ["#f5f5f5", "#d9f0a3", "#addd8e", "#78c679", "#31a354", "#006837", "#4d2600"]),
    "wildfire":  _cmap("fire",       ["#ffffb2", "#fecc5c", "#fd8d3c", "#f03b20", "#bd0026", "#67000d"]),
    "wind":      _cmap("wind",       ["#f7fbff", "#c6dbef", "#6baed6", "#2171b5", "#084594", "#00008b"]),
    "hail":      _cmap("hail",       ["#f7fbff", "#c6dbef", "#6baed6", "#2171b5", "#084594"]),
    "tornado":   _cmap("tornado_bg", ["#f7f7f7", "#d9d9d9", "#969696", "#525252", "#252525"]),
    "lightning": _cmap("lightning",  ["#f7f4bc", "#fee391", "#fec44f", "#fe9929", "#ec7014", "#8c2d04"]),
    "fzg":       FZ_CMAP,
    "geomag":    _trimmed_cmap("YlOrRd"),
}


def _panel_norm_cmap(p):
    key = p["key"]
    if key == "fzg":
        return CMAPS["fzg"], FZ_NORM
    if key == "geomag":
        linthresh = max(0.03 * p["vmax"], 1e-6)
        return CMAPS["geomag"], mcolors.SymLogNorm(
            linthresh=linthresh, linscale=0.1,
            vmin=p["vmin"], vmax=p["vmax"],
        )
    norm_cls = mcolors.LogNorm if p["log"] else mcolors.Normalize
    return CMAPS[key], norm_cls(vmin=p["vmin"], vmax=p["vmax"])


# ------------------------------------------------------------------
# Panel metadata  (order matches spatial_ead.py HAZARDS)
# ------------------------------------------------------------------

PANELS = [
    {
        "key": "seismic", "title": "Seismic",
        "subtitle": "USGS NSHM, 475-yr return period",
        "cb_label": "PGA (g)",
        "cb_ticks": [0.01, 0.1, 1.0], "cb_tlabs": ["0.01", "0.1", "1.0"],
        "vmin": 0.01, "vmax": 1.0, "log": True,
        "sub_col": "pga_475", "line_col": "sa_p95",
    },
    {
        "key": "flood", "title": "Flood",
        "subtitle": "Aqueduct GFM, 100-yr return period",
        "cb_label": "Depth (m)",
        "cb_ticks": [0.1, 1, 10, 30], "cb_tlabs": ["0.1", "1", "10", "30"],
        "vmin": 0.1, "vmax": 30, "log": True,
        "sub_col": "flood_depth_m", "line_col": "flood_p95",
    },
    {
        "key": "landslide", "title": "Landslide",
        "subtitle": "USGS combined susceptibility",
        "cb_label": "Susceptibility (0–81)",
        "cb_ticks": [0, 20, 40, 60, 81], "cb_tlabs": ["0", "20", "40", "60", "81"],
        "vmin": 0, "vmax": 81, "log": False,
        "sub_col": "ls_susc", "line_col": "ls_p95",
    },
    {
        "key": "wildfire", "title": "Wildfire",
        "subtitle": "USFS WHP 2023, continuous score",
        "cb_label": "WHP (count)",
        "cb_ticks": [50, 200, 500, 2000, 18000], "cb_tlabs": ["50", "200", "500", "2k", "18k"],
        "vmin": 50, "vmax": 18176, "log": True,
        "sub_col": "whp_cnt", "line_col": "whp_p95",
    },
    {
        "key": "wind", "title": "TC wind",
        "subtitle": "NOAA TC exceedances, 100-yr return period",
        "cb_label": "Wind speed (m/s)",
        "cb_ticks": [20, 30, 40, 50, 55], "cb_tlabs": ["20", "30", "40", "50", "55"],
        "vmin": 20, "vmax": 55, "log": False,
        "sub_col": "pe_1pct_maxwind_ms", "line_col": "wind_p95",
    },
    {
        "key": "hail", "title": "Hail",
        "subtitle": "NOAA hail climatology, events ≥1 in (10 km grid)",
        "cb_label": "Hail rate (events/yr)",
        "cb_ticks": [0.01, 0.1, 0.5, 1.0, 3.0], "cb_tlabs": ["0.01", "0.1", "0.5", "1", "3"],
        "vmin": 0.01, "vmax": 3.0, "log": True,
        "sub_col": "hail_rate", "line_col": "hail_rate_p95",
    },
    {
        "key": "tornado", "title": "Tornado",
        "subtitle": "SPC tornado tracks, EF2+ exposure (1996–present)",
        "cb_label": "Tornado density",
        "cb_ticks": [0, 0.5, 1.0], "cb_tlabs": ["Low", "Med", "High"],
        "vmin": 0.0, "vmax": 1.0, "log": False,
        "sub_col": "annual_ef2plus_rate", "line_col": "annual_ef2plus_rate",
    },
    {
        "key": "fzg", "title": "FZG (Freezing rain + wind)",
        "subtitle": "SPIA index, 50-yr return period (Coburn et al. 2024)",
        "cb_label": "SPIA index",
        "cb_ticks": [0, 1, 2, 3, 4, 5], "cb_tlabs": ["0", "1", "2", "3", "4", "5"],
        "vmin": -0.5, "vmax": 5.5, "log": False,
        "sub_col": "SPI_50RP", "line_col": "spi_max",
    },
    {
        "key": "lightning", "title": "Lightning",
        "subtitle": "NASA LIS/OTD annual climatology",
        "cb_label": "Flashes/km²/yr",
        "cb_ticks": [0, 10, 20, 26, 33], "cb_tlabs": ["0", "10", "20", "26", "33"],
        "vmin": 0, "vmax": 33, "log": False,
        "sub_col": "ltng_rate", "line_col": "ltng_p95",
    },
    {
        "key": "geomag", "title": "Geomagnetic",
        "subtitle": f"Geoelectric field, {GEOMAG_RP}-yr return period",
        "cb_label": "E-field (V/km)",
        "cb_ticks": [0.1, 1, 5, 10, 25], "cb_tlabs": ["0.1", "1", "5", "10", "25"],
        "vmin": 0.01, "vmax": 25.0, "log": True,
        "sub_col": None, "line_col": None,
    },
]


# ------------------------------------------------------------------
# Shared HV grid helpers
# ------------------------------------------------------------------

def _is_missing(v):
    try:
        return bool(pd.isna(v))
    except (TypeError, ValueError):
        return False


def _has_valid_tl_id(value, valid):
    if value is None or _is_missing(value):
        return False
    if isinstance(value, (str, bytes)):
        return str(value) in valid
    try:
        vals = list(value)
    except TypeError:
        return str(value) in valid
    if not vals:
        return False
    return any(str(x) in valid for x in vals if not _is_missing(x))


def _hv_filter(subs, lines, kv=HV_KV):
    v = pd.to_numeric(lines["V"], errors="coerce")
    hv_lines = lines[v >= kv].copy()
    valid    = set(hv_lines["name"].astype(str))
    hv_subs  = subs[subs["connected_tl_id"].apply(lambda x: _has_valid_tl_id(x, valid))].copy()
    return hv_subs, hv_lines


def _line_segments(geoms):
    segs = []
    for g in geoms:
        if g is None or g.is_empty:
            continue
        if g.geom_type == "LineString":
            segs.append(list(g.coords))
        elif g.geom_type == "MultiLineString":
            segs.extend(list(p.coords) for p in g.geoms)
    return segs


@lru_cache(maxsize=1)
def _hv_grid_4326():
    hv_subs, hv_lines = _hv_filter(load_subs(), load_lines())
    return hv_subs.to_crs(WGS84), hv_lines.to_crs(WGS84)


# ------------------------------------------------------------------
# Background renderers
# ------------------------------------------------------------------

def _warp_raster(path, scale, dst_transform=None, dst_shape=None):
    with rasterio.open(path) as src:
        nodata = src.nodata if src.nodata is not None else 2147483647
        if dst_transform is None:
            dst_transform, w, h = calculate_default_transform(
                src.crs, WGS84,
                max(1, src.width // scale), max(1, src.height // scale),
                *src.bounds,
            )
            dst_shape = (h, w)
        data = np.full(dst_shape, np.nan, dtype=float)
        reproject(
            source=rasterio.band(src, 1), destination=data,
            src_transform=src.transform, src_crs=src.crs, src_nodata=nodata,
            dst_transform=dst_transform, dst_crs=WGS84, dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )
        data[data == nodata] = np.nan
        data[data <= 0] = np.nan
        b = transform_bounds(src.crs, WGS84, *src.bounds)
    return data, [b[0], b[2], b[1], b[3]], dst_transform, dst_shape


def _bg_seismic(ax, cmap, norm):
    pga = load_seismic_pga_map().to_crs(WGS84)
    pts = np.array([(g.x, g.y) for g in pga.geometry])
    vals = pga["475"].values
    gx = np.linspace(EXTENT[0], EXTENT[1], 500)
    gy = np.linspace(EXTENT[2], EXTENT[3], 350)
    gx_grid, gy_grid = np.meshgrid(gx, gy)
    inside = conus_mask(gx_grid, gy_grid)
    grid = griddata(pts, vals, (gx_grid, gy_grid), method="linear")
    grid = gaussian_filter(np.where(inside, np.nan_to_num(grid, nan=0.0), 0.0), sigma=2.5)
    grid = np.where(inside, np.clip(grid, 0.01, 1.0), np.nan)
    levels = np.exp(np.linspace(np.log(0.01), np.log(1.0), 14))
    ax.contourf(gx_grid, gy_grid, grid, levels=levels,
                cmap=cmap, norm=norm, alpha=0.75,
                transform=PC, zorder=2, extend="both")


def _bg_flood(ax, cmap, norm):
    path = load_aqueduct_rp(return_period=100, kind="river")
    with rasterio.open(path) as src:
        flood = src.read(1,
                         out_shape=(src.height // 4, src.width // 4),
                         resampling=Resampling.bilinear).astype(float)
        if src.nodata is not None:
            flood[flood == src.nodata] = np.nan
        flood[flood <= 0] = np.nan
        b = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
        extent_img = [b[0], b[2], b[1], b[3]]
    ax.imshow(flood, origin="upper", extent=extent_img, transform=PC,
              cmap=cmap, norm=norm, alpha=0.75,
              interpolation="bilinear", zorder=2)


def _bg_landslide(ax, cmap, norm):
    n10_path, lw_path = load_landslide_rasters()
    n10, extent_img, transform, shape = _warp_raster(n10_path, scale=8)
    lw, _, _, _ = _warp_raster(lw_path, scale=8, dst_transform=transform, dst_shape=shape)
    with np.errstate(invalid="ignore"):
        data = np.nanmean(np.stack([n10, lw]), axis=0)
    data[np.isnan(n10) & np.isnan(lw)] = np.nan
    ax.imshow(data, origin="upper", extent=extent_img, transform=PC,
              cmap=cmap, norm=norm, alpha=0.75,
              interpolation="bilinear", zorder=2)


def _bg_wildfire(ax, cmap, norm):
    whp_path, _ = load_wildfire_rasters()
    data, extent_img, _, _ = _warp_raster(whp_path, scale=4)
    ax.imshow(data, origin="upper", extent=extent_img, transform=PC,
              cmap=cmap, norm=norm, alpha=0.75,
              interpolation="bilinear", zorder=2)


def _bg_wind(ax, cmap, norm):
    tc = load_tc_wind_exceedances()
    counties = load_us_counties_2020()
    counties = counties[counties["STATEFP"].isin(CONTIGUOUS_FIPS)].copy()
    counties = counties.merge(tc, left_on="GEOID", right_on="fips", how="left").to_crs(WGS84)
    counties = counties[counties["pe_1pct_maxwind_ms"].notna()]
    for _, row in counties.iterrows():
        geom = row.geometry
        if geom is None:
            continue
        color = cmap(norm(row["pe_1pct_maxwind_ms"]))
        geoms = list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]
        ax.add_geometries(geoms, crs=PC, facecolor=color,
                          edgecolor="none", alpha=0.75, zorder=2, rasterized=True)


def _bg_hail(ax, cmap, norm):
    rate_path, _ = load_hail_rasters()
    with rasterio.open(rate_path) as src:
        nodata = src.nodata
        transform, w, h = calculate_default_transform(
            src.crs, WGS84,
            max(1, src.width // 2), max(1, src.height // 2),
            *src.bounds,
        )
        data = np.full((h, w), np.nan, dtype=float)
        reproject(
            source=rasterio.band(src, 1), destination=data,
            src_transform=src.transform, src_crs=src.crs, src_nodata=nodata,
            dst_transform=transform, dst_crs=WGS84, dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )
        if nodata is not None:
            data[data == nodata] = np.nan
        data[data <= 0] = np.nan
        b = transform_bounds(src.crs, WGS84, *src.bounds)
        extent_img = [b[0], b[2], b[1], b[3]]
    ax.imshow(data, origin="upper", extent=extent_img, transform=PC,
              cmap=cmap, norm=norm, alpha=0.75,
              interpolation="bilinear", zorder=2)


def _bg_tornado(ax, cmap, norm, start_year=1996):
    torn = load_tornado_tracks().copy()
    for col in ("mag", "yr"):
        torn[col] = pd.to_numeric(torn[col], errors="coerce")
    torn = torn[
        (torn["mag"] >= 0) & (torn["yr"] >= start_year)
        & torn.geometry.notna() & ~torn.geometry.is_empty
    ].copy()
    torn_4326 = torn.to_crs(WGS84)
    pts = np.array([(g.centroid.x, g.centroid.y) for g in torn_4326.geometry])
    gx = np.linspace(EXTENT[0], EXTENT[1], 400)
    gy = np.linspace(EXTENT[2], EXTENT[3], 300)
    GX, GY = np.meshgrid(gx, gy)
    kde  = gaussian_kde(pts.T, bw_method=0.03)
    dens = kde(np.vstack([GX.ravel(), GY.ravel()])).reshape(GX.shape)
    dens = gaussian_filter(dens, sigma=2)
    dens = (dens - float(dens.min())) / (float(dens.max()) - float(dens.min()))
    ax.contourf(GX, GY, dens, levels=np.linspace(0, 1, 12),
                cmap=cmap, alpha=0.7, transform=PC, zorder=2)


def _bg_fzg(ax, cmap, norm):
    fz = load_fzg_atlas(sheet_name="State_Summary")
    fz["STATE"] = fz["STATE"].astype(str).str.strip("'").str.strip()
    fz["STUSPS"] = fz["STATE"].map(NAME_TO_USPS)
    fz["SPI_50RP"] = pd.to_numeric(fz["SPI_50RP"], errors="coerce")
    states = load_states().merge(
        fz[["STUSPS", "SPI_50RP"]], on="STUSPS", how="left",
    ).to_crs(WGS84)
    states = states[states["SPI_50RP"].notna()]
    for _, row in states.iterrows():
        geom = row.geometry
        if geom is None:
            continue
        color = cmap(norm(row["SPI_50RP"]))
        geoms = list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]
        ax.add_geometries(geoms, crs=PC, facecolor=color,
                          edgecolor="none", alpha=0.75, zorder=2)


def _bg_lightning(ax, cmap, norm):
    if not LIGHTNING_RASTER.exists():
        log.warning("lightning raster missing: %s", LIGHTNING_RASTER)
        return
    with rasterio.open(LIGHTNING_RASTER) as src:
        data = src.read(1).astype(float)
        if src.nodata is not None:
            data[data == src.nodata] = np.nan
        data[data <= 0] = np.nan
        b = transform_bounds(src.crs, WGS84, *src.bounds)
        extent_img = [b[0], b[2], b[1], b[3]]
    ax.imshow(data, origin="upper", extent=extent_img, transform=PC,
              cmap=cmap, norm=norm, alpha=0.75,
              interpolation="bilinear", zorder=2)


def _bg_geomag(ax, cmap, norm):
    LON, LAT, E = load_efield_grid(rp=GEOMAG_RP)
    mask   = conus_mask(LON, LAT)
    E_plot = np.where(np.isfinite(E) & mask, E, np.nan)
    ax.pcolormesh(LON, LAT, E_plot,
                  cmap=cmap, norm=norm,
                  shading="gouraud", alpha=0.75,
                  transform=PC, zorder=2)


BG_FNS = {
    "seismic":   _bg_seismic,
    "flood":     _bg_flood,
    "landslide": _bg_landslide,
    "wildfire":  _bg_wildfire,
    "wind":      _bg_wind,
    "hail":      _bg_hail,
    "tornado":   _bg_tornado,
    "fzg":       _bg_fzg,
    "lightning": _bg_lightning,
    "geomag":    _bg_geomag,
}


# ------------------------------------------------------------------
# HV grid base + hotspot overlays
# ------------------------------------------------------------------

def _draw_grid_base(ax):
    hv_subs, hv_lines = _hv_grid_4326()
    segs = _line_segments(hv_lines.geometry)
    if segs:
        ax.add_collection(LineCollection(
            segs, linewidths=0.5, colors=LINE_C, alpha=0.4,
            transform=PC, zorder=3, rasterized=True,
        ))
    if len(hv_subs) > 0:
        ax.scatter(
            hv_subs.geometry.x, hv_subs.geometry.y,
            s=3, c="black", alpha=0.3, linewidths=0,
            transform=PC, zorder=4, rasterized=True,
        )


def _hot_generic(ax, p, cmap, norm):
    """Generic hotspot draw for all hazards with a parquet file + quantile threshold."""
    key = p["key"]
    sub_p  = HOTSPOTS_DIR / f"subs_{key}.parquet"
    line_p = HOTSPOTS_DIR / f"lines_{key}.parquet"
    if not (sub_p.exists() and line_p.exists()):
        log.warning("hotspots missing for %s", key)
        return
    subs, lines = _hv_filter(gpd.read_parquet(sub_p), gpd.read_parquet(line_p))
    p95_sub  = subs[p["sub_col"]].quantile(0.95)
    p95_line = lines[p["line_col"]].quantile(0.95)
    hot_subs  = subs[subs[p["sub_col"]]   >= p95_sub].to_crs(WGS84)
    hot_lines = lines[lines[p["line_col"]] >= p95_line].to_crs(WGS84)
    segs = _line_segments(hot_lines.geometry)
    if segs:
        ax.add_collection(LineCollection(
            segs, linewidths=1.0, colors="red", alpha=0.8,
            transform=PC, zorder=5, rasterized=True,
        ))
    if len(hot_subs) > 0:
        ax.scatter(
            hot_subs.geometry.x, hot_subs.geometry.y,
            c=hot_subs[p["sub_col"]].clip(p["vmin"], p["vmax"]),
            s=14, cmap=cmap, norm=norm,
            marker="s", edgecolors="black",
            linewidths=0.3, alpha=1.0,
            transform=PC, zorder=6, rasterized=True,
        )


def _hot_tornado(ax, p, cmap, norm):
    sub_p  = HOTSPOTS_DIR / "subs_tornado.parquet"
    line_p = HOTSPOTS_DIR / "lines_tornado.parquet"
    if not (sub_p.exists() and line_p.exists()):
        log.warning("tornado hotspots missing")
        return
    subs, lines = _hv_filter(gpd.read_parquet(sub_p), gpd.read_parquet(line_p))
    subs  = subs.dropna(subset=["annual_ef2plus_rate"])
    lines = lines.dropna(subset=["annual_ef2plus_rate"])
    hot_subs  = subs[subs["annual_ef2plus_rate"]   >= subs["annual_ef2plus_rate"].quantile(0.95)].to_crs(WGS84)
    hot_lines = lines[lines["annual_ef2plus_rate"] >= lines["annual_ef2plus_rate"].quantile(0.95)].to_crs(WGS84)
    segs = _line_segments(hot_lines.geometry)
    if segs:
        ax.add_collection(LineCollection(
            segs, linewidths=1.0, colors="red", alpha=0.8,
            transform=PC, zorder=5, rasterized=True,
        ))
    for ef, color in zip([2, 3, 4, 5], EF_COLORS):
        mask = hot_subs["max_mag"].astype("Int64") == ef
        if int(mask.sum()) == 0:
            continue
        ax.scatter(
            hot_subs[mask].geometry.x, hot_subs[mask].geometry.y,
            c=color, s=14, marker="s",
            edgecolors="black", linewidths=0.3, alpha=1.0,
            transform=PC, zorder=6, rasterized=True,
        )


def _hot_fzg(ax, p, cmap, norm):
    sub_p  = HOTSPOTS_DIR / "subs_fzg.parquet"
    line_p = HOTSPOTS_DIR / "lines_fzg.parquet"
    if not (sub_p.exists() and line_p.exists()):
        log.warning("fzg hotspots missing")
        return
    subs, lines = _hv_filter(gpd.read_parquet(sub_p), gpd.read_parquet(line_p))
    hot_subs  = subs[subs["SPI_50RP"]   >= 5].to_crs(WGS84)
    hot_lines = lines[lines["spi_max"]  >= 5].to_crs(WGS84)
    segs = _line_segments(hot_lines.geometry)
    if segs:
        ax.add_collection(LineCollection(
            segs, linewidths=0.8, colors="red", alpha=0.8,
            transform=PC, zorder=5, rasterized=True,
        ))
    if len(hot_subs) > 0:
        ax.scatter(
            hot_subs.geometry.x, hot_subs.geometry.y,
            s=10, c="red", marker="s",
            edgecolors="black", linewidths=0.3, alpha=1.0,
            transform=PC, zorder=6, rasterized=True,
        )


def _hot_geomag(ax, p, cmap, norm):
    aff_p = HOTSPOTS_DIR / f"affected_subs_geomag_{GEOMAG_RP}yr.parquet"
    if not aff_p.exists():
        log.warning("geomag affected subs missing")
        return
    aff = gpd.read_parquet(aff_p).to_crs(WGS84)
    if len(aff) == 0:
        return
    if "mean_failure_prob" in aff.columns:
        hot = aff[aff["mean_failure_prob"] >= aff["mean_failure_prob"].quantile(0.95)]
    else:
        hot = aff
    if len(hot) == 0:
        return
    ax.scatter(
        hot.geometry.x, hot.geometry.y,
        s=14, c="red", marker="s",
        edgecolors="black", linewidths=0.3, alpha=1.0,
        transform=PC, zorder=6, rasterized=True,
    )


HOT_FNS = {
    "seismic":   _hot_generic,
    "flood":     _hot_generic,
    "landslide": _hot_generic,
    "wildfire":  _hot_generic,
    "wind":      _hot_generic,
    "hail":      _hot_generic,
    "tornado":   _hot_tornado,
    "fzg":       _hot_fzg,
    "lightning": _hot_generic,
    "geomag":    _hot_geomag,
}


# ------------------------------------------------------------------
# Chrome
# ------------------------------------------------------------------

def _setup_map(ax):
    ax.set_extent(EXTENT, crs=PC)
    ax.add_feature(cfeature.LAND,      facecolor="#f5f5f5", zorder=0)
    ax.add_feature(cfeature.OCEAN,     facecolor="#e6f2ff", zorder=0)
    ax.add_feature(cfeature.LAKES,     facecolor="#e6f2ff", zorder=0)
    ax.add_feature(cfeature.STATES,    edgecolor="gray",  linewidth=0.25, zorder=1)
    ax.add_feature(cfeature.BORDERS,   edgecolor="black", linewidth=0.4,  zorder=1)
    ax.add_feature(cfeature.COASTLINE, edgecolor="black", linewidth=0.3,  zorder=1)


def _panel_titles(ax, idx, title, subtitle):
    ax.text(0.0, 1.08, f"({PANEL_LABELS[idx]}) {title}",
            fontsize=9, fontweight="bold",
            transform=ax.transAxes, ha="left", va="bottom")
    ax.text(0.0, 1.01, subtitle,
            fontsize=7, style="italic",
            transform=ax.transAxes, ha="left", va="bottom")


def _panel_legend(ax, key):
    handles = [
        Line2D([0], [0], color=LINE_C, linewidth=1.0, alpha=0.7,
               label=f"Lines ≥{int(HV_KV)} kV"),
        Line2D([0], [0], marker="o", ls="None", color="black",
               markersize=3, alpha=0.5, label=f"Subs ≥{int(HV_KV)} kV"),
        Line2D([0], [0], color="red", linewidth=1.2, alpha=0.9,
               label="Exposed lines"),
    ]
    if key == "tornado":
        handles += [
            Line2D([0], [0], marker="s", ls="None", color=c,
                   markeredgecolor="black", markeredgewidth=0.3,
                   markersize=4, label=f"Sub EF{ef}")
            for c, ef in zip(EF_COLORS, [2, 3, 4, 5])
        ]
    elif key == "geomag":
        handles.append(
            Line2D([0], [0], marker="s", ls="None", color="red",
                   markeredgecolor="black", markeredgewidth=0.3,
                   markersize=4, label="Affected subs"),
        )
    else:
        handles.append(
            Line2D([0], [0], marker="s", ls="None", color="red",
                   markeredgecolor="black", markeredgewidth=0.3,
                   markersize=4, label="Exposed subs"),
        )
    ax.legend(
        handles=handles, loc="lower left", frameon=False,
        fontsize=6, handlelength=1.2, handletextpad=0.4,
        labelspacing=0.3, borderpad=0.2,
    )


def _panel_cbar(ax, p, cmap, norm):
    sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cax = inset_axes(
        ax, width="35%", height="3.5%",
        loc="lower right",
        bbox_to_anchor=(-0.17, 0.09, 1, 1),
        bbox_transform=ax.transAxes, borderpad=0,
    )
    cb = ax.figure.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_ticks(p["cb_ticks"])
    cb.set_ticklabels(p["cb_tlabs"])
    cb.ax.set_title(p["cb_label"], fontsize=6.5, pad=2, loc="left")
    cb.ax.tick_params(labelsize=6)
    cb.outline.set_visible(False)


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def main():
    apply_style()

    fig, axes = plt.subplots(
        5, 2, figsize=(7.5, 11.5),
        subplot_kw={"projection": PROJ},
        facecolor="white",
    )
    for ax in axes.flat:
        ax.set_rasterization_zorder(6.5)

    plt.subplots_adjust(
        left=0.03, right=0.98,
        top=0.97, bottom=0.02,
        wspace=0.05, hspace=0.18,
    )

    for idx, (ax, p) in enumerate(zip(axes.flat, PANELS)):
        cmap, norm = _panel_norm_cmap(p)
        _setup_map(ax)
        BG_FNS[p["key"]](ax, cmap, norm)
        _draw_grid_base(ax)
        HOT_FNS[p["key"]](ax, p, cmap, norm)
        _panel_titles(ax, idx, p["title"], p["subtitle"])
        _panel_legend(ax, p["key"])
        _panel_cbar(ax, p, cmap, norm)
        log.info("panel (%s) %s rendered", PANEL_LABELS[idx], p["title"])

    for ax in axes.flat:
        ax.set_aspect("auto")

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    pdf_out = FIGURE_DIR / "multihazard_combined.pdf"
    png_out = FIGURE_DIR / "multihazard_combined.png"
    fig.savefig(pdf_out, bbox_inches="tight", facecolor="white", dpi=300)
    fig.savefig(png_out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log.info("wrote %s, %s", pdf_out.name, png_out.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
