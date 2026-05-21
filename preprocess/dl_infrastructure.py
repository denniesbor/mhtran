# preprocess/dl_infrastructure.py
# Role: download US power infrastructure (substations, towers, poles, lines) from OSM
# Author: Dennies Bor
# Description: queries the Overpass API with multi-server fallback for
#              power=substation, power=tower, power=pole, and power=line
#              features. Writes GeoJSON files to data/infrastructure/.

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import geopandas as gpd
import requests
from shapely.geometry import Point

from configs import INFRASTRUCTURE_DIR, get_logger

log = get_logger("dl_infrastructure")

OVERPASS_SERVERS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.nchc.org.tw/api/interpreter",
]

TIMEOUT = 1800


def overpass_query(query: str, timeout: int = TIMEOUT) -> dict:
    """Query Overpass API with fallback servers and per-server retries."""
    last_err = None
    for url in OVERPASS_SERVERS:
        for attempt in range(3):
            try:
                log.info("trying %s (attempt %d)", url.split("/")[2], attempt + 1)
                r = requests.post(url, data={"data": query}, timeout=timeout + 60)
                if r.status_code == 200:
                    return r.json()
                if r.status_code == 429:
                    log.warning("rate limited — waiting")
                    time.sleep(30 * (attempt + 1))
                else:
                    last_err = f"HTTP {r.status_code}"
            except Exception as e:
                last_err = str(e)
                time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"Overpass failed: {last_err}")


def elements_to_gdf(elements: list, element_types: list | None = None) -> gpd.GeoDataFrame:
    features = []
    for el in elements:
        el_type = el.get("type")
        if element_types and el_type not in element_types:
            continue
        if el_type == "node":
            geom = Point(el["lon"], el["lat"])
        elif el_type in ("way", "relation") and "center" in el:
            geom = Point(el["center"]["lon"], el["center"]["lat"])
        else:
            continue
        features.append({"osm_id": el["id"], "osm_type": el_type, "geometry": geom,
                          **el.get("tags", {})})
    if not features:
        return gpd.GeoDataFrame()
    return gpd.GeoDataFrame(features, crs="EPSG:4326")


def download_substations() -> None:
    log.info("[substations] OSM power=substation (US)")
    out_dir = INFRASTRUCTURE_DIR / "substations"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "us_substations_osm.geojson"
    if out_path.exists():
        log.info("exists: %s", out_path.name)
        return

    query = f"""
    [out:json][timeout:{TIMEOUT}];
    area["ISO3166-1"="US"]->.usa;
    (
      node["power"="substation"](area.usa);
      way["power"="substation"](area.usa);
      relation["power"="substation"](area.usa);
    );
    out body center;
    """
    data = overpass_query(query)
    elements = data.get("elements", [])
    log.info("downloaded %d elements", len(elements))
    gdf = elements_to_gdf(elements)
    if len(gdf) > 0:
        gdf.to_file(out_path, driver="GeoJSON")
        log.info("saved: %s (%d features)", out_path.name, len(gdf))


def download_towers() -> None:
    log.info("[towers] OSM power=tower (US)")
    out_dir = INFRASTRUCTURE_DIR / "towers"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "us_towers_osm.geojson"
    if out_path.exists():
        log.info("exists: %s", out_path.name)
        return

    # US is too large for a single query — split into regions
    regions = {
        "northeast":    (38, -82, 47, -66),
        "southeast":    (24, -92, 38, -75),
        "midwest":      (36, -104, 49, -82),
        "south_central": (26, -106, 37, -92),
        "west":         (31, -125, 49, -104),
    }

    all_features = []
    for name, (south, west, north, east) in regions.items():
        log.info("  region: %s", name)
        query = f"""
        [out:json][timeout:{TIMEOUT}];
        (
          node["power"="tower"]({south},{west},{north},{east});
        );
        out body;
        """
        try:
            data = overpass_query(query)
            elements = data.get("elements", [])
            log.info("    %d towers", len(elements))
            for el in elements:
                if el.get("type") == "node":
                    all_features.append({
                        "osm_id": el["id"], "osm_type": "node",
                        "geometry": Point(el["lon"], el["lat"]),
                        **el.get("tags", {}),
                    })
            time.sleep(10)
        except Exception as e:
            log.warning("  region %s error: %s", name, e)

    if all_features:
        gdf = gpd.GeoDataFrame(all_features, crs="EPSG:4326").drop_duplicates(subset="osm_id")
        gdf.to_file(out_path, driver="GeoJSON")
        log.info("saved: %s (%d features)", out_path.name, len(gdf))


def download_poles() -> None:
    log.info("[poles] OSM power=pole — sampling major metros")
    out_dir = INFRASTRUCTURE_DIR / "poles"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "us_poles_osm_sample.geojson"
    if out_path.exists():
        log.info("exists: %s", out_path.name)
        return

    # poles are numerous — sample major metros only
    metros = {
        "nyc":     (40.4, -74.5, 41.2, -73.5),
        "la":      (33.5, -118.8, 34.4, -117.5),
        "chicago": (41.5, -88.5, 42.2, -87.2),
        "houston": (29.3, -96.0, 30.2, -94.8),
        "phoenix": (33.0, -112.5, 33.8, -111.5),
        "dallas":  (32.4, -97.5, 33.2, -96.3),
        "miami":   (25.5, -80.8, 26.3, -79.8),
        "atlanta": (33.4, -84.8, 34.1, -84.0),
        "boston":  (42.1, -71.5, 42.6, -70.7),
        "seattle": (47.2, -122.8, 47.8, -121.8),
    }

    all_features = []
    for name, (south, west, north, east) in metros.items():
        log.info("  metro: %s", name)
        query = f"""
        [out:json][timeout:300];
        (
          node["power"="pole"]({south},{west},{north},{east});
        );
        out body;
        """
        try:
            data = overpass_query(query, timeout=300)
            elements = data.get("elements", [])
            log.info("    %d poles", len(elements))
            for el in elements:
                if el.get("type") == "node":
                    all_features.append({
                        "osm_id": el["id"], "osm_type": "node", "metro": name,
                        "geometry": Point(el["lon"], el["lat"]),
                        **el.get("tags", {}),
                    })
            time.sleep(5)
        except Exception as e:
            log.warning("  metro %s error: %s", name, e)

    if all_features:
        gdf = gpd.GeoDataFrame(all_features, crs="EPSG:4326").drop_duplicates(subset="osm_id")
        gdf.to_file(out_path, driver="GeoJSON")
        log.info("saved: %s (%d features)", out_path.name, len(gdf))


def download_lines() -> None:
    log.info("[lines] OSM power=line (US)")
    out_dir = INFRASTRUCTURE_DIR / "lines"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "us_lines_osm.geojson"
    if out_path.exists():
        log.info("exists: %s", out_path.name)
        return

    regions = {
        "northeast":    (38, -82, 47, -66),
        "southeast":    (24, -92, 38, -75),
        "midwest":      (36, -104, 49, -82),
        "south_central": (26, -106, 37, -92),
        "west":         (31, -125, 49, -104),
    }

    all_features = []
    for name, (south, west, north, east) in regions.items():
        log.info("  region: %s", name)
        query = f"""
        [out:json][timeout:{TIMEOUT}];
        (
          way["power"="line"]({south},{west},{north},{east});
        );
        out body center;
        """
        try:
            data = overpass_query(query)
            elements = data.get("elements", [])
            log.info("    %d lines", len(elements))
            for el in elements:
                if el.get("type") == "way" and "center" in el:
                    all_features.append({
                        "osm_id": el["id"], "osm_type": "way",
                        "geometry": Point(el["center"]["lon"], el["center"]["lat"]),
                        **el.get("tags", {}),
                    })
            time.sleep(10)
        except Exception as e:
            log.warning("  region %s error: %s", name, e)

    if all_features:
        gdf = gpd.GeoDataFrame(all_features, crs="EPSG:4326").drop_duplicates(subset="osm_id")
        gdf.to_file(out_path, driver="GeoJSON")
        log.info("saved: %s (%d features)", out_path.name, len(gdf))


DOWNLOADS: dict[str, object] = {
    "substations": download_substations,
    "towers":      download_towers,
    "poles":       download_poles,
    "lines":       download_lines,
}


def main() -> int:
    ap = argparse.ArgumentParser(description="Download power infrastructure from OSM")
    ap.add_argument("--asset", "-a", default="all",
                    choices=["all"] + list(DOWNLOADS))
    ap.add_argument("--list", "-l", action="store_true")
    args = ap.parse_args()

    if args.list:
        for name in DOWNLOADS:
            log.info("  %s", name)
        return 0

    INFRASTRUCTURE_DIR.mkdir(parents=True, exist_ok=True)
    targets = DOWNLOADS.items() if args.asset == "all" else [(args.asset, DOWNLOADS[args.asset])]
    for name, func in targets:
        try:
            func()
        except Exception as e:
            log.error("%s: %s", name, e)

    log.info("output: %s", INFRASTRUCTURE_DIR)
    return 0


def cli() -> None:
    sys.exit(main())


if __name__ == "__main__":
    cli()
