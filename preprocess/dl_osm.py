# preprocess/dl_osm.py
# Role: download US OSM PBF from Geofabrik with resume support
# Author: Dennies Bor
# Description: downloads us-latest.osm.pbf (includes AK/HI; crop to CONUS later
#              if needed) into data/osm/. Supports HTTP Range-based resume.

from __future__ import annotations

import sys
from pathlib import Path

import requests
from tqdm import tqdm

from configs import DATA_DIR, get_logger

log = get_logger("dl_osm")

OSM_URL  = "https://download.geofabrik.de/north-america/us-latest.osm.pbf"
OUT_DIR  = DATA_DIR / "osm"
PBF_FILE = OUT_DIR / "us-latest.osm.pbf"


def download_pbf(
    url: str,
    dest: Path,
    chunk_size: int = 1024 * 1024,
    timeout: int = 120,
) -> None:
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)

    tmp = dest.with_suffix(dest.suffix + ".part")
    existing = tmp.stat().st_size if tmp.exists() else 0

    total = None
    try:
        h = requests.head(url, allow_redirects=True, timeout=timeout)
        if h.ok and h.headers.get("Content-Length"):
            total = int(h.headers["Content-Length"])
    except Exception:
        pass

    if dest.exists() and dest.stat().st_size > 0:
        if not total or dest.stat().st_size == total:
            log.info("PBF already exists at %s — skipping", dest)
            return

    headers = {}
    mode = "wb"
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"
        mode = "ab"

    with requests.get(url, stream=True, headers=headers, timeout=timeout,
                      allow_redirects=True) as r:
        r.raise_for_status()

        # server ignored Range — restart clean
        if existing > 0 and r.status_code == 200:
            existing = 0
            mode = "wb"
            if tmp.exists():
                tmp.unlink()

        content_len = r.headers.get("Content-Length")
        if content_len is not None:
            content_len = int(content_len)
            req_total = existing + content_len if "Range" in headers else content_len
        else:
            req_total = total

        with open(tmp, mode) as f, tqdm(
            total=req_total, initial=existing,
            unit="B", unit_scale=True, desc=dest.name,
        ) as pbar:
            for chunk in r.iter_content(chunk_size=chunk_size):
                if not chunk:
                    continue
                f.write(chunk)
                pbar.update(len(chunk))

    tmp.replace(dest)
    log.info("saved to %s", dest)


def main() -> int:
    download_pbf(OSM_URL, PBF_FILE)
    return 0


def cli() -> None:
    sys.exit(main())


if __name__ == "__main__":
    cli()
