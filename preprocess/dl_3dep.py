# preprocess/dl_3dep.py
# Role: download USGS 3DEP elevation tiles and build a local VRT
# Author: Dennies Bor
# Description: queries the TNM API for 1 arc-second (~30 m) or 1/3 arc-second
#              (~10 m) tiles within predefined CONUS hotspot regions, deduplicates
#              by tile_id (keeps newest vintage), downloads in parallel, and builds
#              a local VRT mosaic with gdalbuildvrt.

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock

import requests
from tqdm import tqdm

from configs import USGS_DIR, get_logger

log = get_logger("dl_3dep")

ELEV_DIR = USGS_DIR / "elevation" / "tiles"

TNM_API = "https://tnmaccess.nationalmap.gov/api/v1/products"

CONUS_BOUNDS = (-125.0, 24.0, -66.0, 50.0)

RESOLUTIONS = {
    "1":  "1 arc-second (~30m)",
    "13": "1/3 arc-second (~10m)",
}

REGIONS = {
    "mid_atlantic":    (-78.0, 39.0, -74.0, 42.0),
    "alabama_georgia": (-88.0, 32.0, -82.0, 36.0),
    "louisiana_ms":    (-92.0, 29.0, -88.0, 33.0),
    "tennessee_ky":    (-90.0, 35.0, -84.0, 40.0),
    "texas_gulf":      (-98.0, 27.0, -94.0, 31.0),
    "kansas_mo":       (-97.0, 37.0, -93.0, 41.0),
    "oklahoma_tx":     (-98.0, 33.0, -94.0, 37.0),
    "florida":         (-84.0, 25.0, -80.0, 30.0),
    "michigan":        (-86.0, 41.0, -82.0, 45.0),
}


def _ensure_gdal() -> None:
    try:
        subprocess.run(
            ["gdalbuildvrt", "--version"], check=True,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    except Exception:
        raise RuntimeError("gdalbuildvrt not found — install GDAL to build local VRTs.")


def get_tile_list(bounds: tuple, resolution: str = "1", max_results: int = 5000) -> list:
    west, south, east, north = bounds
    params = {
        "datasets": (
            "National Elevation Dataset (NED) 1 arc-second"
            if resolution == "1"
            else "National Elevation Dataset (NED) 1/3 arc-second"
        ),
        "bbox": f"{west},{south},{east},{north}",
        "prodFormats": "GeoTIFF",
        "outputFormat": "JSON",
        "max": max_results,
    }
    log.info("querying TNM API for %s tiles...", RESOLUTIONS[resolution])
    response = requests.get(TNM_API, params=params, timeout=60)
    response.raise_for_status()
    items = response.json().get("items", [])
    log.info("found %d tiles (may include multiple vintages per 1x1 tile)", len(items))
    return items


def _get_remote_size(session: requests.Session, url: str, timeout: int = 30) -> int:
    try:
        r = session.head(url, allow_redirects=True, timeout=timeout)
        r.raise_for_status()
        return int(r.headers.get("content-length", 0) or 0)
    except Exception:
        return 0


def _parse_tile_id_and_date(filename: str) -> tuple[str | None, int]:
    """Parse tile_id and date from TNM filename, e.g. USGS_13_n40w077_20250507.tif."""
    name = filename
    if name.lower().endswith(".tif"):
        name = name[:-4]
    parts = name.split("_")
    if len(parts) < 4:
        return (None, 0)
    try:
        return (parts[2], int(parts[3]))
    except ValueError:
        return (parts[2], 0)


def _download_file(
    session: requests.Session,
    url: str,
    output_path: Path,
    pbar=None,
    pbar_lock: Lock | None = None,
    chunk_size: int = 1024 * 1024,
    retries: int = 3,
) -> bool:
    for attempt in range(retries):
        try:
            with session.get(url, stream=True, timeout=120) as response:
                response.raise_for_status()
                output_path.parent.mkdir(parents=True, exist_ok=True)
                with open(output_path, "wb") as f:
                    for chunk in response.iter_content(chunk_size=chunk_size):
                        if not chunk:
                            continue
                        f.write(chunk)
                        if pbar is not None:
                            if pbar_lock is None:
                                pbar.update(len(chunk))
                            else:
                                with pbar_lock:
                                    pbar.update(len(chunk))
            return True
        except Exception as e:
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
            else:
                log.warning("failed after %d attempts: %s — %s", retries, url, e)
                return False
    return False


def build_local_vrt(tile_dir: Path, out_vrt: Path) -> None:
    _ensure_gdal()
    out_vrt.parent.mkdir(parents=True, exist_ok=True)
    tifs = sorted(tile_dir.glob("*.tif"))
    if not tifs:
        log.warning("no tiles found in %s", tile_dir)
        return
    subprocess.run(["gdalbuildvrt", str(out_vrt)] + [str(p) for p in tifs], check=True)
    log.info("local VRT: %s", out_vrt)


def download_tiles(
    items: list,
    output_dir: Path,
    resolution: str,
    max_workers: int = 4,
    skip_existing: bool = True,
    dry_run: bool = False,
    build_vrt: bool = True,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    # keep newest vintage per 1x1 degree tile_id
    best: dict[str, tuple[int, str, Path]] = {}
    for item in items:
        url = item.get("downloadURL")
        if not url:
            continue
        filename = url.split("/")[-1]
        if not filename.lower().endswith(".tif"):
            continue
        tile_id, date_int = _parse_tile_id_and_date(filename)
        if tile_id is None:
            continue
        output_path = output_dir / filename
        if skip_existing and output_path.exists():
            continue
        cur = best.get(tile_id)
        if cur is None or date_int > cur[0]:
            best[tile_id] = (date_int, url, output_path)

    downloads = sorted([(v[1], v[2]) for v in best.values()], key=lambda x: x[1].name)

    if not downloads:
        log.info("all tiles already downloaded (or none matched)")
        if build_vrt:
            build_local_vrt(output_dir, output_dir / f"{output_dir.name}_3dep_{resolution}.vrt")
        return

    log.info("planned downloads (after dedupe/skip): %d tiles", len(downloads))

    session = requests.Session()
    sizes = [_get_remote_size(session, url) for url, _ in downloads]
    total_bytes = sum(sizes)
    unknown = sum(1 for s in sizes if s <= 0)

    if total_bytes > 0:
        log.info("total download: %.2f GB (%d tiles, %d unknown sizes)",
                 total_bytes / 1024 ** 3, len(downloads), unknown)
    else:
        log.info("total download size unknown; %d tiles", len(downloads))

    for i in range(min(10, len(downloads))):
        _, path = downloads[i]
        sz = sizes[i]
        if sz > 0:
            log.info("  tile %d: %s (%.1f MB)", i + 1, path.name, sz / 1024 ** 2)
        else:
            log.info("  tile %d: %s (size unknown)", i + 1, path.name)

    if dry_run:
        log.info("dry-run: not downloading tiles")
        session.close()
        return

    log.info("downloading %d tiles with %d workers...", len(downloads), max_workers)
    pbar_lock = Lock()

    with tqdm(total=total_bytes if total_bytes > 0 else None,
              unit="B", unit_scale=True, desc="Tiles") as pbar:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(_download_file, session, url, path, pbar, pbar_lock): (url, path)
                for url, path in downloads
            }
            for future in as_completed(futures):
                url, path = futures[future]
                try:
                    if not future.result():
                        log.warning("failed: %s", path.name)
                except Exception as e:
                    log.warning("error: %s — %s", path.name, e)

    session.close()

    if build_vrt:
        build_local_vrt(output_dir, output_dir / f"{output_dir.name}_3dep_{resolution}.vrt")


def download_by_region(
    region_name: str,
    bounds: tuple,
    resolution: str = "1",
    workers: int = 4,
    dry_run: bool = False,
    build_vrt: bool = True,
) -> None:
    output_dir = ELEV_DIR / resolution / region_name
    log.info("region: %s  res: %s  bounds: %s  output: %s",
             region_name, RESOLUTIONS[resolution], bounds, output_dir)
    items = get_tile_list(bounds, resolution)
    download_tiles(items, output_dir=output_dir, resolution=resolution,
                   max_workers=workers, dry_run=dry_run, build_vrt=build_vrt)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Download 3DEP elevation tiles and build local VRT"
    )
    ap.add_argument("--region", "-r", default="conus",
                    choices=list(REGIONS) + ["conus", "all"])
    ap.add_argument("--resolution", "-res", default="1", choices=["1", "13"],
                    help="1=30m, 13=10m")
    ap.add_argument("--workers", "-w", type=int, default=4)
    ap.add_argument("--list-regions", action="store_true")
    ap.add_argument("--dry-run", action="store_true",
                    help="query and print sizes only; do not download")
    ap.add_argument("--no-vrt", action="store_true")
    args = ap.parse_args()

    if args.list_regions:
        for name, bounds in REGIONS.items():
            log.info("  %s: %s", name, bounds)
        log.info("  conus: %s", CONUS_BOUNDS)
        return 0

    build_vrt = not args.no_vrt

    if args.region == "conus":
        download_by_region("conus", CONUS_BOUNDS, args.resolution,
                           workers=args.workers, dry_run=args.dry_run, build_vrt=build_vrt)
    elif args.region == "all":
        for name, bounds in REGIONS.items():
            download_by_region(name, bounds, args.resolution,
                               workers=args.workers, dry_run=args.dry_run, build_vrt=build_vrt)
    else:
        download_by_region(args.region, REGIONS[args.region], args.resolution,
                           workers=args.workers, dry_run=args.dry_run, build_vrt=build_vrt)
    return 0


def cli() -> None:
    sys.exit(main())


if __name__ == "__main__":
    cli()
