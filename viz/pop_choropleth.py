# viz/pop_choropleth.py
# Role: population choropleth showing substation service-area exposure by hazard
# Author: Dennies Bor
# Description: reads per-hazard affected_subs_{hazard}.parquet and sub-station
#              service-area GDP/population tiles, draws 3x2 panels colored by
#              population within each affected substation's service area.
#              Writes figures/pop_choropleth.{pdf,png}.
#              Requires scripts/fragility.py and scripts/hazard_geomag.py to have run first.

from __future__ import annotations

import string
import sys
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import geopandas as gpd
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.collections import LineCollection

from configs import FIGURE_DIR, HOTSPOTS_DIR, TILES_DIR, WGS84, apply_style, get_logger
from utils import load_lines, load_subs

log = get_logger("viz_pop_choropleth")

PROJ   = ccrs.LambertConformal(central_longitude=-97, central_latitude=38)
PC     = ccrs.PlateCarree()
EXTENT = [-120, -75, 23, 50]

ACTIVE = ["earthquake", "flood", "landslide", "tornado", "geomag_100yr", "fzg"]

HAZARD_TITLES = {
    "earthquake":   "Earthquake",
    "flood":        "Flood",
    "landslide":    "Landslide",
    "tornado":      "Tornado",
    "geomag_100yr": "Geomagnetic storm",
    "fzg":          "Freezing rain + wind gust",
}

HAZARD_SUBTITLES = {
    "earthquake":   "475-yr return period",
    "flood":        "100-yr return period (1% annual)",
    "landslide":    "USGS susceptibility index",
    "tornado":      "EF2+/yr, 1996–2024",
    "geomag_100yr": "1-in-100 yr (Oughton et al. 2025)",
    "fzg":          "SPIA index, 50-yr return period",
}

# parquet stem for hazards whose file name differs from the key
HAZARD_STEMS = {
    "geomag_100yr": "geomag_100yr",
}

PANEL_LABELS = list(string.ascii_lowercase)

CMAP = plt.cm.YlOrRd
NORM = mcolors.LogNorm(vmin=1e3, vmax=1e6)
HV_KV = 345.0


def _load_sub_econ(tiles_dir: Path) -> gpd.GeoDataFrame:
    tiles = sorted(tiles_dir.glob("tile_*.gpkg"))
    if not tiles:
        raise FileNotFoundError(f"no tile_*.gpkg found under {tiles_dir}")
    dfs = []
    for t in tiles:
        try:
            dfs.append(gpd.read_file(t))
        except Exception as e:
            log.warning("skipped %s: %s", t.name, e)
    sub_econ = pd.concat(dfs, ignore_index=True)
    id_col = "sub_id" if "sub_id" in sub_econ.columns else "name"
    sub_econ = sub_econ.drop_duplicates(subset=[id_col])
    sub_econ["sub_id"] = sub_econ[id_col].astype(str)
    log.info("sub_econ: %d rows", len(sub_econ))
    return sub_econ


def _hv_background(subs: gpd.GeoDataFrame, lines: gpd.GeoDataFrame):
    hv_lines = lines[lines["V"] >= HV_KV].to_crs(WGS84)
    valid = set(hv_lines["name"].astype(str))
    hv_subs = subs[
        subs["connected_tl_id"].apply(
            lambda x: any(str(v) in valid for v in (x if hasattr(x, "__iter__") and not isinstance(x, str) else [x]))
        )
    ].to_crs(WGS84)
    return hv_subs, hv_lines


def _draw_panel(ax, h: str, idx: int, sub_econ: gpd.GeoDataFrame,
                hv_subs: gpd.GeoDataFrame, hv_geoms) -> None:
    ax.set_extent(EXTENT, crs=PC)
    ax.set_aspect("auto")
    ax.set_rasterization_zorder(5.5)

    ax.add_feature(cfeature.LAND,      facecolor="#f5f5f5", zorder=0)
    ax.add_feature(cfeature.OCEAN,     facecolor="#e6f2ff", zorder=0)
    ax.add_feature(cfeature.LAKES,     facecolor="#e6f2ff", zorder=0)
    ax.add_feature(cfeature.STATES,    edgecolor="gray",    linewidth=0.2,  zorder=1)
    ax.add_feature(cfeature.BORDERS,   edgecolor="black",   linewidth=0.4,  zorder=1)
    ax.add_feature(cfeature.COASTLINE, edgecolor="black",   linewidth=0.3,  zorder=1)

    stem     = HAZARD_STEMS.get(h, h)
    aff_path = HOTSPOTS_DIR / f"affected_subs_{stem}.parquet"
    if not aff_path.exists():
        log.warning("%s missing", aff_path.name)
        ax.text(0.5, 0.5, "no data", transform=ax.transAxes, ha="center")
    else:
        affected      = gpd.read_parquet(aff_path)
        affected_ids  = affected["SS_ID"].astype(str).unique()
        affected_polys = sub_econ[sub_econ["sub_id"].isin(affected_ids)].copy()

        # for geomag: weight service-area population by mean_failure_prob
        is_geomag = h.startswith("geomag")
        if is_geomag and "mean_failure_prob" in affected.columns:
            prob_map = (
                affected.assign(SS_ID=affected["SS_ID"].astype(str))
                .groupby("SS_ID")["mean_failure_prob"].mean()
            )
            affected_polys["_pop_weight"] = (
                affected_polys["sub_id"].map(prob_map).fillna(1.0)
                * affected_polys["POP20"]
            )
        else:
            affected_polys["_pop_weight"] = affected_polys["POP20"]

        for geom, pop in zip(affected_polys.geometry, affected_polys["_pop_weight"]):
            if geom is None or geom.is_empty:
                continue
            ax.add_geometries(
                [geom], crs=PC,
                facecolor=CMAP(NORM(max(pop, 1e3))),
                edgecolor="none", alpha=0.85, zorder=2, rasterized=True,
            )

        pop_total = affected_polys["_pop_weight"].sum() if len(affected_polys) > 0 else 0
        ax.text(
            0.98, 0.04,
            f"Subs: {len(affected_ids):,}   Pop: {pop_total/1e6:.2f}M",
            fontsize=7.5, transform=ax.transAxes, ha="right", va="bottom",
        )

    ax.add_collection(LineCollection(
        [list(g.coords) for g in hv_geoms if g is not None],
        linewidths=0.3, colors="gray", alpha=0.15, transform=PC, zorder=3, rasterized=True,
    ))
    ax.scatter(
        hv_subs.geometry.x, hv_subs.geometry.y,
        s=1.5, c="gray", alpha=0.15, linewidths=0, transform=PC, zorder=3, rasterized=True,
    )

    label = PANEL_LABELS[idx]
    ax.text(0.0, 1.08, f"({label}) {HAZARD_TITLES[h]}",
            fontsize=10, fontweight="bold",
            transform=ax.transAxes, ha="left", va="bottom")
    ax.text(0.0, 1.01, HAZARD_SUBTITLES[h],
            fontsize=8, style="italic",
            transform=ax.transAxes, ha="left", va="bottom")


def main() -> int:
    apply_style()

    if not TILES_DIR.exists():
        raise FileNotFoundError(f"{TILES_DIR} missing")

    sub_econ = _load_sub_econ(TILES_DIR).to_crs(WGS84)
    hv_subs, hv_lines = _hv_background(load_subs(), load_lines())
    hv_geoms = hv_lines.geometry.dropna()

    fig, axes = plt.subplots(
        3, 2, figsize=(7.5, 9),
        subplot_kw={"projection": PROJ},
        facecolor="white",
    )
    plt.subplots_adjust(
        left=0.03, right=0.98,
        top=0.94, bottom=0.06,
        wspace=0.04, hspace=0.2,
    )

    for idx, h in enumerate(ACTIVE):
        _draw_panel(axes.flat[idx], h, idx, sub_econ, hv_subs, hv_geoms)
        log.info("panel (%s) %s rendered", PANEL_LABELS[idx], h)

    sm = plt.cm.ScalarMappable(cmap=CMAP, norm=NORM)
    sm.set_array([])
    cax = fig.add_axes([0.15, 0.025, 0.7, 0.010])
    cb  = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_ticks([1e3, 1e4, 1e5, 1e6])
    cb.set_ticklabels(["1K", "10K", "100K", "1M"])
    cb.ax.set_title("Population within substation service area (persons)", fontsize=9, pad=3)
    cb.ax.tick_params(labelsize=7.5)
    cb.outline.set_visible(False)

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    pdf_out = FIGURE_DIR / "pop_choropleth.pdf"
    png_out = FIGURE_DIR / "pop_choropleth.png"
    fig.savefig(pdf_out, bbox_inches="tight", facecolor="white")
    fig.savefig(png_out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    log.info("wrote %s, %s", pdf_out.name, png_out.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
