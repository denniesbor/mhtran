# preprocess/dl_hazards.py
# Role: download raw hazard datasets for the multi-hazard pipeline
# Author: Dennies Bor
# Description: downloads seismic, wildfire, tornado, hail, wind, hurricane,
#              drought, landslide, dams, storms, and lightning data into
#              data/hazards/<hazard>/. Run with --hazard all or a single name.

from __future__ import annotations

import argparse
import gzip
import json
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Sequence

import requests
from tqdm import tqdm

from configs import HAZARDS_DIR, PROJECT_ROOT, get_logger

log = get_logger("dl_hazards")

DEFAULT_TIMEOUT_S = 120
CHUNK_SIZE = 1024 * 1024


def _session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": "multi-hazard-downloader/1.0"})
    return s


def _safe_unlink(path: Path) -> None:
    try:
        if path.exists():
            path.unlink()
    except Exception:
        pass


def url_exists(url: str, timeout_s: int = 20) -> bool:
    try:
        r = _session().head(url, allow_redirects=True, timeout=timeout_s)
        if r.status_code == 405:
            r = _session().get(url, stream=True, allow_redirects=True, timeout=timeout_s)
        return 200 <= r.status_code < 300
    except Exception:
        return False


def download_file(
    url: str,
    destination: Path,
    *,
    timeout_s: int = DEFAULT_TIMEOUT_S,
    chunk_size: int = CHUNK_SIZE,
    show_progress: bool = True,
) -> bool:
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists() and destination.stat().st_size > 0:
        log.info("exists: %s", destination.name)
        return True

    tmp_path = destination.with_suffix(destination.suffix + ".part")

    try:
        with _session().get(url, stream=True, allow_redirects=True, timeout=timeout_s) as r:
            if r.status_code == 404:
                log.warning("missing (404): %s", url)
                return False
            r.raise_for_status()

            total = int(r.headers.get("content-length") or 0) or None
            with open(tmp_path, "wb") as f, tqdm(
                total=total, unit="B", unit_scale=True,
                desc=destination.name, disable=not show_progress, leave=False,
            ) as pbar:
                for chunk in r.iter_content(chunk_size=chunk_size):
                    if not chunk:
                        continue
                    f.write(chunk)
                    if show_progress:
                        pbar.update(len(chunk))

        tmp_path.replace(destination)
        return True

    except Exception as e:
        log.warning("failed: %s: %s", destination.name, e)
        _safe_unlink(tmp_path)
        _safe_unlink(destination)
        return False


def unzip(zip_path: Path, extract_dir: Path) -> None:
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(extract_dir)


def ungzip(gz_path: Path, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(gz_path, "rb") as f_in:
        with open(out_path, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)
    _safe_unlink(gz_path)


def sciencebase_item_json(item_id: str, timeout_s: int = DEFAULT_TIMEOUT_S) -> dict:
    url = f"https://www.sciencebase.gov/catalog/item/{item_id}?format=json"
    r = _session().get(url, timeout=timeout_s)
    r.raise_for_status()
    return r.json()


def sciencebase_pick_file(
    item_id: str,
    include_any: Sequence[str],
    *,
    prefer_ext: str | None = ".zip",
    exclude_any: Sequence[str] = (),
) -> dict | None:
    item = sciencebase_item_json(item_id)
    files = item.get("files") or []

    def ok(name: str) -> bool:
        n = name.lower()
        if any(x.lower() in n for x in exclude_any):
            return False
        return any(x.lower() in n for x in include_any)

    candidates = [f for f in files if ok(f.get("name", ""))]
    if not candidates:
        return None

    if prefer_ext:
        ext_candidates = [
            f for f in candidates if f.get("name", "").lower().endswith(prefer_ext)
        ]
        if ext_candidates:
            candidates = ext_candidates

    candidates.sort(key=lambda f: int(f.get("size") or 0), reverse=True)
    return candidates[0]


def sciencebase_download(
    item_id: str,
    file_name_contains: Sequence[str],
    destination: Path,
    *,
    prefer_ext: str | None = ".zip",
    timeout_s: int = DEFAULT_TIMEOUT_S,
) -> bool:
    f = sciencebase_pick_file(item_id, include_any=file_name_contains, prefer_ext=prefer_ext)
    if not f:
        log.warning("missing: ScienceBase item %s file match %s", item_id, file_name_contains)
        return False

    url = f.get("url") or f.get("downloadUri") or f.get("downloadURL")
    if not url:
        log.warning("missing URL in ScienceBase metadata for %s", f.get("name"))
        return False

    return download_file(url, destination, timeout_s=timeout_s)


def download_seismic() -> None:
    log.info("[seismic] USGS NSHM 2023 (CONUS) — PGA maps/shapefiles")
    out_dir = HAZARDS_DIR / "seismic"
    out_dir.mkdir(parents=True, exist_ok=True)

    sciencebase_item_id = "64ff886dd34ed30c2057b4d9"
    targets = [
        ("pga_bc.zip", ["us_pga_", "50yrs_bc"]),
        ("pga_d.zip",  ["us_pga_", "50yrs_d"]),
    ]

    for out_name, match in targets:
        zip_path = out_dir / out_name
        if zip_path.exists() and zip_path.stat().st_size > 0:
            log.info("exists: %s", zip_path.name)
            continue
        if sciencebase_download(sciencebase_item_id, match, zip_path):
            unzip(zip_path, out_dir)
            log.info("extracted: %s", zip_path.name)


def download_wildfire() -> None:
    log.info("[wildfire] USFS Wildfire Hazard Potential 2023 (270 m)")
    out_dir = HAZARDS_DIR / "wildfire"
    out_dir.mkdir(parents=True, exist_ok=True)

    catalog_url = "https://www.fs.usda.gov/rds/archive/catalog/RDS-2015-0047-4"
    data_zip_url = "https://www.fs.usda.gov/rds/archive/products/RDS-2015-0047-4/RDS-2015-0047-4_Data.zip"
    zip_path = out_dir / "whp_2023_270m.zip"

    if zip_path.exists() and zip_path.stat().st_size > 0:
        log.info("exists: %s", zip_path.name)
        return

    browser_headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
        "Connection": "keep-alive",
        "Upgrade-Insecure-Requests": "1",
    }

    tmp_path = zip_path.with_suffix(zip_path.suffix + ".part")
    if tmp_path.exists():
        tmp_path.unlink()

    with requests.Session() as session:
        # visit catalog page first to obtain cookies/WAF tokens before download
        session.get(catalog_url, headers=browser_headers, timeout=60)
        download_headers = {**browser_headers, "Referer": catalog_url}

        try:
            with session.get(
                data_zip_url, stream=True, headers=download_headers,
                timeout=300, allow_redirects=True,
            ) as r:
                if r.status_code == 403:
                    raise RuntimeError(
                        "403 Forbidden (WAF). Try again on a different network "
                        "or copy the final URL from browser DevTools."
                    )
                if r.status_code == 404:
                    log.warning("missing (404): %s", data_zip_url)
                    return
                r.raise_for_status()

                total_bytes = int(r.headers.get("content-length", 0)) or None
                with open(tmp_path, "wb") as f, tqdm(
                    total=total_bytes, unit="B", unit_scale=True,
                    desc=zip_path.name, leave=False,
                ) as pbar:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if not chunk:
                            continue
                        f.write(chunk)
                        pbar.update(len(chunk))

            tmp_path.replace(zip_path)
            unzip(zip_path, out_dir)
            log.info("extracted: %s", zip_path.name)

        except Exception as e:
            log.warning("failed: %s: %s", zip_path.name, e)
            _safe_unlink(tmp_path)
            _safe_unlink(zip_path)


def download_tornado() -> None:
    log.info("[tornado] NOAA SPC SVRGIS tracks 1950-2024")
    out_dir = HAZARDS_DIR / "tornado"
    out_dir.mkdir(parents=True, exist_ok=True)
    url = "https://www.spc.noaa.gov/gis/svrgis/zipped/1950-2024-torn-aspath.zip"
    zip_path = out_dir / "tornado_paths_1950_2024.zip"
    if download_file(url, zip_path):
        unzip(zip_path, out_dir)
        log.info("extracted: %s", zip_path.name)


def download_hail() -> None:
    log.info("[hail] NOAA SPC SVRGIS reports 1955-2024")
    out_dir = HAZARDS_DIR / "hail"
    out_dir.mkdir(parents=True, exist_ok=True)
    url = "https://www.spc.noaa.gov/gis/svrgis/zipped/1955-2024-hail-aspath.zip"
    zip_path = out_dir / "hail_paths_1955_2024.zip"
    if download_file(url, zip_path):
        unzip(zip_path, out_dir)
        log.info("extracted: %s", zip_path.name)


def download_wind() -> None:
    log.info("[wind] NOAA SPC SVRGIS reports 1955-2024")
    out_dir = HAZARDS_DIR / "wind"
    out_dir.mkdir(parents=True, exist_ok=True)
    url = "https://www.spc.noaa.gov/gis/svrgis/zipped/1955-2024-wind-aspath.zip"
    zip_path = out_dir / "wind_paths_1955_2024.zip"
    if download_file(url, zip_path):
        unzip(zip_path, out_dir)
        log.info("extracted: %s", zip_path.name)


def download_hurricane() -> None:
    log.info("[hurricane] NOAA IBTrACS North Atlantic tracks")
    out_dir = HAZARDS_DIR / "hurricane"
    out_dir.mkdir(parents=True, exist_ok=True)
    url = (
        "https://www.ncei.noaa.gov/data/"
        "international-best-track-archive-for-climate-stewardship-ibtracs/"
        "v04r01/access/shapefile/IBTrACS.NA.list.v04r01.points.zip"
    )
    zip_path = out_dir / "ibtracs_na_points.zip"
    if download_file(url, zip_path):
        unzip(zip_path, out_dir)
        log.info("extracted: %s", zip_path.name)


def download_drought() -> None:
    log.info("[drought] US Drought Monitor current")
    out_dir = HAZARDS_DIR / "drought"
    out_dir.mkdir(parents=True, exist_ok=True)
    url = "https://droughtmonitor.unl.edu/data/shapefiles_m/USDM_current_M.zip"
    zip_path = out_dir / "usdm_current.zip"
    if download_file(url, zip_path):
        unzip(zip_path, out_dir)
        log.info("extracted: %s", zip_path.name)


def download_landslides() -> None:
    log.info("[landslides] USGS inventories + national susceptibility (ScienceBase)")
    out_dir = HAZARDS_DIR / "landslide"
    out_dir.mkdir(parents=True, exist_ok=True)

    inventories_zip = out_dir / "us_landslide_inventories_v3.zip"
    if sciencebase_download("671eef1dd34ef8f9c01dfc8b", ["us_landslide", "v3"], inventories_zip):
        try:
            unzip(inventories_zip, out_dir / "inventories")
            log.info("extracted: %s", inventories_zip.name)
        except Exception:
            log.warning("saved %s (manual extraction may be needed)", inventories_zip.name)

    susceptibility_zip = out_dir / "nlsm_srt_susceptibility.zip"
    if sciencebase_download("65ccea5bd34ef4b119cb3bac", ["suscept", "srt"], susceptibility_zip):
        try:
            unzip(susceptibility_zip, out_dir / "susceptibility")
            log.info("extracted: %s", susceptibility_zip.name)
        except Exception:
            log.warning("saved %s (manual extraction may be needed)", susceptibility_zip.name)


def download_dams() -> None:
    log.info("[dams] USACE NID (ArcGIS REST, paginated)")
    out_dir = HAZARDS_DIR / "dams"
    out_dir.mkdir(parents=True, exist_ok=True)

    output_geojson = out_dir / "nid_dams.geojson"
    if output_geojson.exists() and output_geojson.stat().st_size > 0:
        log.info("exists: %s", output_geojson.name)
        return

    layer_base = (
        "https://geospatial.sec.usace.army.mil/dls/rest/services/"
        "NID/National_Inventory_of_Dams_Public_Service/MapServer/0/query"
    )

    r = _session().get(layer_base, params={"where": "1=1", "returnCountOnly": "true", "f": "json"},
                       timeout=DEFAULT_TIMEOUT_S)
    r.raise_for_status()
    total_count = int(r.json().get("count") or 0)
    if total_count <= 0:
        raise RuntimeError("NID layer returned zero features (unexpected).")

    page_size = 2000
    features = []
    with tqdm(total=total_count, desc="NID features", unit="feat", leave=False) as pbar:
        offset = 0
        while offset < total_count:
            params = {
                "where": "1=1", "outFields": "*", "returnGeometry": "true",
                "outSR": "4326", "f": "geojson",
                "resultOffset": str(offset), "resultRecordCount": str(page_size),
                "orderByFields": "OBJECTID",
            }
            resp = _session().get(layer_base, params=params, timeout=DEFAULT_TIMEOUT_S)
            resp.raise_for_status()
            batch = resp.json().get("features") or []
            if not batch:
                break
            features.extend(batch)
            offset += len(batch)
            pbar.update(len(batch))

    output_geojson.write_text(json.dumps({"type": "FeatureCollection", "features": features}),
                              encoding="utf-8")
    log.info("saved: %s (%d features)", output_geojson.name, len(features))


def download_storms() -> None:
    log.info("[storms] NOAA Storm Events CSV 2015-2024")
    out_dir = HAZARDS_DIR / "storms"
    out_dir.mkdir(parents=True, exist_ok=True)

    base_url = "https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles"
    missing = []
    with tqdm(total=10, desc="years", leave=False) as year_bar:
        for year in range(2015, 2025):
            filename = f"StormEvents_details-ftp_v1.0_d{year}.csv.gz"
            out_path = out_dir / filename
            if out_path.exists() and out_path.stat().st_size > 0:
                year_bar.update(1)
                continue
            url = f"{base_url}/{filename}"
            if not url_exists(url, timeout_s=20):
                missing.append(url)
                year_bar.update(1)
                continue
            download_file(url, out_path)
            year_bar.update(1)

    if missing:
        log.warning("%d storm event files not found on server", len(missing))


def download_lightning() -> None:
    log.info("[lightning] NASA LIS/OTD climatology (annual)")
    import os
    from dotenv import load_dotenv
    import earthaccess

    load_dotenv(PROJECT_ROOT / ".env")
    os.environ["EARTHDATA_USERNAME"] = os.getenv("EARTHDATA_USERNAME", "")
    os.environ["EARTHDATA_PASSWORD"] = os.getenv("EARTHDATA_PASSWORD", "")
    earthaccess.login(strategy="environment")

    out_dir = HAZARDS_DIR / "lightning"
    out_dir.mkdir(parents=True, exist_ok=True)

    url = "https://data.ghrc.earthdata.nasa.gov/ghrcw-protected/lohrmc__2.3.2015/LISOTD_HRMC_V2.3.2015.nc"
    lis_path = out_dir / "lis_otd_annual_climo.nc"

    if lis_path.exists() and lis_path.stat().st_size > 0:
        log.info("exists: %s", lis_path.name)
        return

    log.info("downloading via earthaccess session...")
    session = earthaccess.get_requests_https_session()
    r = session.get(url, stream=True)
    r.raise_for_status()
    with open(lis_path, "wb") as f:
        for chunk in r.iter_content(chunk_size=1024 * 1024):
            f.write(chunk)
    log.info("saved: %s (%.1f MB)", lis_path.name, lis_path.stat().st_size / 1e6)


JOBS = {
    "seismic":    download_seismic,
    "wildfire":   download_wildfire,
    "tornado":    download_tornado,
    "hail":       download_hail,
    "wind":       download_wind,
    "hurricane":  download_hurricane,
    "drought":    download_drought,
    "landslides": download_landslides,
    "dams":       download_dams,
    "storms":     download_storms,
    "lightning":  download_lightning,
}


def main() -> int:
    ap = argparse.ArgumentParser(description="Download raw hazard datasets")
    ap.add_argument("--hazard", "-hz", default="all",
                    choices=list(JOBS) + ["all"], metavar="HAZARD")
    ap.add_argument("--list", "-l", action="store_true")
    args = ap.parse_args()

    if args.list:
        for k in JOBS:
            log.info("  %s", k)
        return 0

    failures = []
    targets = JOBS.items() if args.hazard == "all" else [(args.hazard, JOBS[args.hazard])]
    for name, fn in targets:
        try:
            fn()
        except KeyboardInterrupt:
            raise
        except Exception as e:
            failures.append(name)
            log.error("%s: %s", name, e)

    log.info("output: %s", HAZARDS_DIR)
    if failures:
        log.error("failures: %s", failures)
        return 1
    return 0


def cli() -> None:
    sys.exit(main())


if __name__ == "__main__":
    cli()
