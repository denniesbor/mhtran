# preprocess/dl_nlcd.py
# Role: download Annual NLCD Land Cover (CONUS) from USGS ScienceBase
# Author: Dennies Bor
# Description: downloads Collection 1.1 Annual NLCD for a given year (default 2023)
#              and extracts GeoTIFFs into data/nlcd/. Supports resume via HTTP Range.

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

from configs import NLCD_DIR, get_logger

log = get_logger("dl_nlcd")

ITEM_ID    = "6810c1a4d4be022940554075"
DEFAULT_YEAR = 2023
DEFAULT_COLL = "C1V1"


def _sciencebase_url(item_id: str, filename: str) -> str:
    return f"https://www.sciencebase.gov/catalog/file/get/{item_id}?name={filename}"


def _build_filename(year: int, coll: str) -> str:
    return f"Annual_NLCD_LndCov_{year}_CU_{coll}.zip"


def _download(url: str, out: Path, timeout: int = 60) -> bool:
    tmp = out.with_suffix(out.suffix + ".part")
    tmp.parent.mkdir(parents=True, exist_ok=True)

    start = tmp.stat().st_size if tmp.exists() else 0
    headers = {"Range": f"bytes={start}-"} if start > 0 else {}

    try:
        with requests.get(url, stream=True, timeout=(10, 300), headers=headers) as r:
            r.raise_for_status()

            if r.status_code == 206:
                cr = r.headers.get("Content-Range", "")
                total = int(cr.split("/")[-1]) if "/" in cr else None
            else:
                total = int(r.headers.get("Content-Length") or 0) or None
                start = 0

            mode = "ab" if r.status_code == 206 and tmp.exists() else "wb"
            with open(tmp, mode) as f, tqdm(
                total=total, initial=start, unit="B", unit_scale=True,
                unit_divisor=1024, desc=out.name, dynamic_ncols=True, miniters=1,
            ) as pbar:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if not chunk:
                        continue
                    f.write(chunk)
                    pbar.update(len(chunk))

        tmp.replace(out)
        return True
    except Exception as e:
        log.warning("download failed: %s", e)
        return False


def run(year: int, keep_zip: bool) -> None:
    NLCD_DIR.mkdir(parents=True, exist_ok=True)

    if list(NLCD_DIR.glob("*.tif")):
        log.info("NLCD TIFs already present in %s — skipping", NLCD_DIR)
        return

    fname    = _build_filename(year, DEFAULT_COLL)
    url      = _sciencebase_url(ITEM_ID, fname)
    zip_path = NLCD_DIR / fname

    if not zip_path.exists():
        log.info("downloading Annual NLCD Land Cover %d (ScienceBase)...", year)
        if not _download(url, zip_path):
            return

    log.info("extracting %s...", zip_path.name)
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(NLCD_DIR)

    if not keep_zip:
        zip_path.unlink(missing_ok=True)

    log.info("done")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=DEFAULT_YEAR,
                    help="Year to download (default: 2023)")
    ap.add_argument("--keep-zip", action="store_true")
    args = ap.parse_args()
    run(year=args.year, keep_zip=args.keep_zip)
    return 0


def cli() -> None:
    sys.exit(main())


if __name__ == "__main__":
    cli()
