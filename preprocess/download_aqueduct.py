# preprocess/download_aqueduct.py
# Role: download WRI Aqueduct flood hazard maps
# Author: Dennies Bor
# Description: downloads riverine and coastal flood hazard GeoTIFFs from the
#              WRI Aqueduct S3 bucket at multiple return periods (2–1000 yr).
#              Writes to data/aqueduct/. Run with --type inunriver|inuncoast|both.

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import requests
from tqdm import tqdm

from configs import AQUEDUCT_DIR, get_logger

log = get_logger("download_aqueduct")

BASE_URL = "https://wri-projects.s3.amazonaws.com/AqueductFloodTool/download/v2"

FLOOD_TYPES = {
    "inunriver": "Riverine (fluvial) flooding",
    "inuncoast": "Coastal flooding",
}

RETURN_PERIODS = [2, 5, 10, 25, 50, 100, 250, 500, 1000]

SCENARIOS = {
    "historical": "Historical baseline (1980)",
    "rcp4p5":     "RCP 4.5 (moderate emissions)",
    "rcp8p5":     "RCP 8.5 (high emissions)",
}

FUTURE_PERIODS = ["2030", "2050", "2080"]


def get_download_url(
    flood_type: str,
    scenario: str,
    return_period: int,
    year: str | None = None,
    subsidence: bool = False,
    model: str | None = None,
    percentile: str | None = None,
) -> str:
    if scenario == "historical":
        if flood_type == "inunriver":
            model = model or "000000000WATCH"
            filename = f"{flood_type}_historical_{model}_1980_rp{return_period:05d}.tif"
        else:
            sub    = "wtsub" if subsidence else "nosub"
            rp_tag = f"rp{return_period:04d}_0"
            filename = f"{flood_type}_historical_{sub}_hist_{rp_tag}.tif"
    else:
        if year is None:
            raise ValueError("year required for RCP scenarios")
        if flood_type == "inunriver":
            model = model or "00000NorESM1-M"
            filename = f"{flood_type}_{scenario}_{model}_{year}_rp{return_period:05d}.tif"
        else:
            sub    = "wtsub" if subsidence else "nosub"
            rp_tag = f"rp{return_period:04d}_0"
            perc   = f"_perc_{percentile}" if percentile else ""
            filename = f"{flood_type}_{scenario}_{sub}_{year}_{rp_tag}{perc}.tif"
    return f"{BASE_URL}/{filename}"


def download_file(url: str, output_path: Path, chunk_size: int = 8192) -> bool:
    try:
        response = requests.get(url, stream=True)
        response.raise_for_status()
        total_size = int(response.headers.get("content-length", 0))
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "wb") as f, tqdm(
            total=total_size, unit="B", unit_scale=True, desc=output_path.name,
        ) as pbar:
            for chunk in response.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))
        return True
    except requests.exceptions.RequestException as e:
        log.warning("error downloading %s: %s", url, e)
        return False


def download_historical_floods(
    output_dir: Path,
    flood_types: list[str] | None = None,
    return_periods: list[int] | None = None,
) -> list[Path]:
    if flood_types is None:
        flood_types = ["inunriver", "inuncoast"]
    if return_periods is None:
        return_periods = [10, 50, 100, 500, 1000]

    downloaded = []
    for flood_type in flood_types:
        for rp in return_periods:
            url = get_download_url(flood_type, "historical", rp)
            filename = url.split("/")[-1]
            output_path = output_dir / filename

            if output_path.exists():
                log.info("exists: %s", filename)
                downloaded.append(output_path)
                continue

            log.info("downloading %s — %s — 1-in-%d yr",
                     filename, FLOOD_TYPES[flood_type], rp)
            if download_file(url, output_path):
                downloaded.append(output_path)

    return downloaded


def main() -> int:
    ap = argparse.ArgumentParser(description="Download WRI Aqueduct flood data")
    ap.add_argument("--output", "-o", default=str(AQUEDUCT_DIR))
    ap.add_argument("--type", "-t", choices=["inunriver", "inuncoast", "both"],
                    default="inunriver")
    ap.add_argument("--return-periods", "-rp", type=int, nargs="+", default=RETURN_PERIODS)
    args = ap.parse_args()

    output_dir  = Path(args.output)
    flood_types = ["inunriver", "inuncoast"] if args.type == "both" else [args.type]

    log.info("output: %s  types: %s  return periods: %s",
             output_dir, flood_types, args.return_periods)

    downloaded = download_historical_floods(
        output_dir, flood_types=flood_types, return_periods=args.return_periods,
    )
    log.info("downloaded %d files", len(downloaded))
    return 0


def cli() -> None:
    sys.exit(main())


if __name__ == "__main__":
    cli()
