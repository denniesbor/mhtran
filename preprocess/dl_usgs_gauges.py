# preprocess/dl_usgs_gauges.py
# Role: download USGS stream gauges (sites) for CONUS from NWIS Site Service
# Author: Dennies Bor
# Description: fetches all gauges (active + inactive) for better Q100 coverage.
#              Queries the NWIS Site Service in tiled 5x5-degree bboxes (USGS
#              constraint: bbox area <= 25 sq deg). Writes
#              data/usgs/gauges/usgs_gauges_conus_00060.csv. Supports resume.

from __future__ import annotations

import io
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock

import pandas as pd
import requests
from tqdm import tqdm

from configs import USGS_DIR, get_logger

log = get_logger("dl_usgs_gauges")

USGS_SITE_SERVICE = "https://waterservices.usgs.gov/nwis/site/?"

CONUS_BBOX = (-125.0, 24.0, -66.0, 50.0)

PARAMETER_CD    = "00060"
SITE_TYPE       = "ST"
SITE_STATUS     = "all"
HAS_DATA_TYPE_CD = "dv,iv"

DLON = 5.0
DLAT = 5.0

MAX_WORKERS   = 3
MIN_REQ_SLEEP = 0.15
JITTER        = 0.10
TIMEOUT       = 60
RETRIES       = 4
BACKOFF       = 1.5

OUT_DIR  = USGS_DIR / "gauges"
OUT_CSV  = OUT_DIR / f"usgs_gauges_conus_{PARAMETER_CD}.csv"
CKPT_DIR = OUT_DIR / "checkpoints"
DONE_TILES_PATH = CKPT_DIR / "done_tiles.txt"

USER_AGENT = "multi-hazard/1.0 (flood-modeling-research)"

_lock = Lock()


def _split_bbox(bbox: tuple, dlon: float = 5.0, dlat: float = 5.0) -> list[tuple]:
    west, south, east, north = bbox
    boxes = []
    lat = south
    while lat < north - 1e-12:
        lat2 = min(lat + dlat, north)
        lon = west
        while lon < east - 1e-12:
            lon2 = min(lon + dlon, east)
            boxes.append((lon, lat, lon2, lat2))
            lon = lon2
        lat = lat2
    return boxes


def _tile_id(bbox: tuple) -> str:
    w, s, e, n = bbox
    return f"{w:.1f}_{s:.1f}_{e:.1f}_{n:.1f}"


def _parse_rdb(text: str) -> pd.DataFrame:
    lines = [ln for ln in text.splitlines() if ln and not ln.startswith("#")]
    if not lines:
        return pd.DataFrame()
    header = lines[0].split("\t")
    data_start = 1
    if len(lines) > 1:
        fmt = lines[1].split("\t")
        fmt_like = sum(1 for x in fmt[:min(10, len(fmt))] if re.match(r"^\d+[a-zA-Z]$", x))
        if fmt_like >= max(1, min(10, len(fmt)) // 2):
            data_start = 2
    data_lines = lines[data_start:]
    if not data_lines:
        return pd.DataFrame(columns=header)
    df = pd.read_csv(io.StringIO("\n".join(data_lines)), sep="\t", names=header, dtype=str)
    for c in ("dec_lat_va", "dec_long_va", "alt_va", "drain_area_va"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def _make_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT})
    return s


def _fetch_tile(session: requests.Session, bbox: tuple) -> pd.DataFrame:
    w, s, e, n = bbox
    params = {
        "format": "rdb",
        "bBox": f"{w},{s},{e},{n}",
        "siteType": SITE_TYPE,
        "siteStatus": SITE_STATUS,
        "hasDataTypeCd": HAS_DATA_TYPE_CD,
        "parameterCd": PARAMETER_CD,
        "siteOutput": "expanded",
    }
    last_err = None
    for attempt in range(RETRIES):
        try:
            time.sleep(MIN_REQ_SLEEP + random.random() * JITTER)
            r = session.get(USGS_SITE_SERVICE, params=params, timeout=TIMEOUT)
            if r.status_code == 404:
                return pd.DataFrame()
            if r.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"HTTP {r.status_code}", response=r)
            r.raise_for_status()
            return _parse_rdb(r.text)
        except Exception as ex:
            last_err = ex
            time.sleep(BACKOFF ** attempt + random.random() * 0.5)
    log.warning("tile %s failed after %d retries: %s", _tile_id(bbox), RETRIES, last_err)
    return pd.DataFrame()


def _fetch_tile_wrapper(bbox: tuple) -> tuple[str, pd.DataFrame]:
    session = _make_session()
    try:
        return _tile_id(bbox), _fetch_tile(session, bbox)
    finally:
        session.close()


def _load_done_tiles(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {x.strip() for x in path.read_text().splitlines() if x.strip()}


def _save_done_tiles(path: Path, done: set[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(sorted(done)) + "\n")


def main() -> int:
    if DLON * DLAT > 25.0 + 1e-9:
        raise SystemExit(f"DLON*DLAT must be <= 25 (got {DLON * DLAT})")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    all_tiles  = _split_bbox(CONUS_BBOX, dlon=DLON, dlat=DLAT)
    done_tiles = _load_done_tiles(DONE_TILES_PATH)
    todo_tiles = [t for t in all_tiles if _tile_id(t) not in done_tiles]

    log.info("bbox: %s  param: %s  status: %s", CONUS_BBOX, PARAMETER_CD, SITE_STATUS)
    log.info("tiling: %.0fx%.0f deg = %d tiles  done: %d  remaining: %d  workers: %d",
             DLON, DLAT, len(all_tiles), len(done_tiles), len(todo_tiles), MAX_WORKERS)

    if not todo_tiles:
        log.info("all tiles already fetched")
        if OUT_CSV.exists():
            log.info("existing file has %d sites", len(pd.read_csv(OUT_CSV, dtype=str)))
        return 0

    frames = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(_fetch_tile_wrapper, t): t for t in todo_tiles}
        with tqdm(total=len(futures), desc="Tiles", unit="tile") as pbar:
            for future in as_completed(futures):
                bbox = futures[future]
                try:
                    tid, df = future.result()
                    if not df.empty:
                        frames.append(df)
                    with _lock:
                        done_tiles.add(tid)
                        if len(done_tiles) % 10 == 0:
                            _save_done_tiles(DONE_TILES_PATH, done_tiles)
                except Exception as e:
                    log.warning("tile %s error: %s", _tile_id(bbox), e)
                pbar.update(1)

    _save_done_tiles(DONE_TILES_PATH, done_tiles)

    if frames:
        new_df = pd.concat(frames, ignore_index=True)
        if OUT_CSV.exists():
            new_df = pd.concat([pd.read_csv(OUT_CSV, dtype=str), new_df], ignore_index=True)
        if "site_no" in new_df.columns:
            new_df = new_df.drop_duplicates(subset=["site_no"])
        new_df.to_csv(OUT_CSV, index=False)
        log.info("saved: %s  total sites: %d", OUT_CSV, len(new_df))
    else:
        log.info("no new sites found in remaining tiles")

    return 0


def cli() -> None:
    sys.exit(main())


if __name__ == "__main__":
    cli()
