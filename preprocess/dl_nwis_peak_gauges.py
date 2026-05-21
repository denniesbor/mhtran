# preprocess/dl_nwis_peak_gauges.py
# Role: download USGS annual peak flows (NWIS Peak) for CONUS gauges
# Author: Dennies Bor
# Description: reads data/usgs/gauges/usgs_gauges_conus_00060.csv and fetches
#              raw annual peak flow records from the NWIS peak endpoint.
#              Writes data/usgs/peaks/peaks_conus.csv (site_no, date, peak_cfs).
#              Supports resume via checkpoint files. Fit Q100 separately.

from __future__ import annotations

import io
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock

import pandas as pd
import requests
from tqdm import tqdm

from configs import USGS_DIR, get_logger

log = get_logger("dl_nwis_peak_gauges")

GAUGES_CSV = USGS_DIR / "gauges" / "usgs_gauges_conus_00060.csv"
OUT_DIR    = USGS_DIR / "peaks"
CKPT_DIR   = OUT_DIR / "checkpoints"

OUT_PEAKS_CSV   = OUT_DIR / "peaks_conus.csv"
DONE_SITES_PATH = CKPT_DIR / "done_sites.txt"
ERRORS_LOG      = CKPT_DIR / "errors.log"

NWIS_PEAK = "https://nwis.waterdata.usgs.gov/nwis/peak"

TIMEOUT  = 60
RETRIES  = 4
BACKOFF  = 1.7

MAX_WORKERS       = 3
MIN_REQ_SLEEP     = 0.10
JITTER            = 0.15
CHECKPOINT_EVERY  = 100

USER_AGENT = "multi-hazard/1.0 (flood-modeling-research)"

_lock = Lock()


def _read_rdb(text: str) -> pd.DataFrame:
    lines = [ln for ln in text.splitlines() if ln and not ln.startswith("#")]
    if len(lines) < 2:
        return pd.DataFrame()
    header = lines[0].split("\t")
    data_lines = lines[2:] if len(lines) >= 3 else []
    if not data_lines:
        return pd.DataFrame(columns=header)
    buf = io.StringIO("\n".join(["\t".join(header)] + data_lines))
    return pd.read_csv(buf, sep="\t", dtype=str)


def _make_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT})
    return s


def _get_with_retries(session: requests.Session, url: str, params: dict) -> requests.Response:
    last = None
    for attempt in range(RETRIES):
        try:
            time.sleep(MIN_REQ_SLEEP + random.random() * JITTER)
            r = session.get(url, params=params, timeout=TIMEOUT)
            if r.status_code == 404:
                return r
            if r.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"HTTP {r.status_code}", response=r)
            r.raise_for_status()
            return r
        except Exception as e:
            last = e
            time.sleep((BACKOFF ** attempt) + random.random() * 0.25)
    raise RuntimeError(f"request failed after {RETRIES} retries: {last}")


def fetch_site_peaks(site_no: str) -> pd.DataFrame:
    session = _make_session()
    r = _get_with_retries(session, NWIS_PEAK, {"agency_cd": "USGS", "site_no": site_no, "format": "rdb"})

    if r.status_code == 404:
        return pd.DataFrame(columns=["site_no", "peak_dt", "peak_va"])

    df = _read_rdb(r.text)
    if df.empty:
        return pd.DataFrame(columns=["site_no", "peak_dt", "peak_va"])

    if "site_no" not in df.columns:
        df["site_no"] = site_no
    if "peak_dt" in df.columns:
        df["peak_dt"] = pd.to_datetime(df["peak_dt"], format="%Y-%m-%d", errors="coerce")
    else:
        df["peak_dt"] = pd.NaT
    if "peak_va" in df.columns:
        df["peak_va"] = pd.to_numeric(df["peak_va"], errors="coerce")
    else:
        df["peak_va"] = float("nan")

    df = df.dropna(subset=["peak_dt", "peak_va"])
    keep = ["site_no", "peak_dt", "peak_va"]
    keep += [c for c in ["gage_ht"] if c in df.columns]
    return df[keep].sort_values("peak_dt")


def _load_done(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {x.strip() for x in path.read_text().splitlines() if x.strip()}


def _write_done(path: Path, done: set[str]) -> None:
    path.write_text("\n".join(sorted(done)) + "\n")


def _append_csv(df: pd.DataFrame, path: Path) -> None:
    if df is None or df.empty:
        return
    df.to_csv(path, mode="a", header=not path.exists(), index=False)


def _log_error(site_no: str, msg: str) -> None:
    with ERRORS_LOG.open("a") as f:
        f.write(f"{site_no}\t{msg}\n")


def _flush(peaks_buf: list[pd.DataFrame], done: set[str]) -> None:
    with _lock:
        if peaks_buf:
            _append_csv(pd.concat(peaks_buf, ignore_index=True), OUT_PEAKS_CSV)
        _write_done(DONE_SITES_PATH, done)


def main() -> int:
    if not GAUGES_CSV.exists():
        raise SystemExit(f"missing: {GAUGES_CSV}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    gauges = pd.read_csv(GAUGES_CSV, dtype=str)
    sites  = gauges["site_no"].dropna().unique().tolist()
    done   = _load_done(DONE_SITES_PATH)
    todo   = [s for s in sites if s not in done]

    log.info("total sites: %d  already done: %d  remaining: %d  workers: %d",
             len(sites), len(done), len(todo), MAX_WORKERS)
    log.info("output: %s", OUT_PEAKS_CSV)

    if not todo:
        log.info("all sites already downloaded")
        return 0

    peaks_buf = []
    completed = 0

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futures = {ex.submit(fetch_site_peaks, s): s for s in todo}
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Sites", unit="site"):
            site_no = futures[fut]
            try:
                df = fut.result()
                peaks_buf.append(df)
                done.add(site_no)
                completed += 1
            except Exception as e:
                _log_error(site_no, repr(e))
                continue

            if completed % CHECKPOINT_EVERY == 0:
                _flush(peaks_buf, done)
                peaks_buf.clear()

    _flush(peaks_buf, done)
    log.info("done")
    return 0


def cli() -> None:
    sys.exit(main())


if __name__ == "__main__":
    cli()
