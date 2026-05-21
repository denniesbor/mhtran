# preprocess/fit_gauge_peaks.py
# Role: fit Log-Pearson Type III distribution to USGS annual peak flows
# Author: Dennies Bor
# Description: reads data/usgs/peaks/peaks_conus.csv, fits LP3 per gauge
#              (minimum 15 years), and writes Q100 estimates to
#              data/usgs/peaks/q100_conus.csv. Sites with fewer than 15 years
#              are excluded and can be revisited with different methods.

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from tqdm import tqdm

from configs import USGS_DIR, get_logger

log = get_logger("fit_gauge_peaks")

PEAKS_CSV = USGS_DIR / "peaks" / "peaks_conus.csv"
OUT_CSV   = USGS_DIR / "peaks" / "q100_conus.csv"

MIN_YEARS = 15


def _load_and_clean_peaks(peaks_csv: Path) -> pd.DataFrame:
    peaks = pd.read_csv(peaks_csv, dtype={"site_no": "string"})
    peaks["peak_dt"] = pd.to_datetime(
        peaks["peak_dt"].astype(str).str.slice(0, 10), format="%Y-%m-%d", errors="coerce",
    )
    peaks["year"]    = peaks["peak_dt"].dt.year
    peaks["peak_va"] = pd.to_numeric(peaks["peak_va"], errors="coerce")
    peaks = peaks.dropna(subset=["site_no", "peak_dt", "peak_va"])
    peaks = peaks[peaks["peak_va"] > 0]
    # keep only annual maximum per site
    peaks = peaks.loc[peaks.groupby(["site_no", "year"])["peak_va"].idxmax()].reset_index(drop=True)
    return peaks.sort_values(["site_no", "year"]).reset_index(drop=True)


def _fit_lp3_q100(peaks_cfs: np.ndarray) -> float | None:
    if len(peaks_cfs) < MIN_YEARS:
        return None
    log_q = np.log10(peaks_cfs)
    mean  = log_q.mean()
    std   = log_q.std(ddof=1)
    if std <= 0:
        return None
    skew = stats.skew(log_q, bias=False)
    try:
        return float(10 ** stats.pearson3.ppf(0.99, skew, loc=mean, scale=std))
    except Exception:
        return None


def main() -> int:
    log.info("fitting Log-Pearson Type III (Q100)")
    log.info("loading: %s", PEAKS_CSV)

    peaks   = _load_and_clean_peaks(PEAKS_CSV)
    n_sites = peaks["site_no"].nunique()
    log.info("total sites: %d  records: %d", n_sites, len(peaks))

    results  = []
    n_skipped = 0

    for site_no, group in tqdm(peaks.groupby("site_no"), desc="Fitting", unit="site"):
        q      = group["peak_va"].values
        n_years = len(q)
        if n_years < MIN_YEARS:
            n_skipped += 1
            continue
        q100 = _fit_lp3_q100(q)
        if q100 is None:
            n_skipped += 1
            continue
        start_date = group["peak_dt"].min()
        end_date   = group["peak_dt"].max()
        results.append({
            "site_no":      site_no,
            "n_years":      n_years,
            "start_date":   start_date.strftime("%Y-%m-%d") if pd.notna(start_date) else None,
            "end_date":     end_date.strftime("%Y-%m-%d")   if pd.notna(end_date)   else None,
            "q100_cfs_est": q100,
        })

    q100_df = pd.DataFrame(results)
    q100_df.to_csv(OUT_CSV, index=False)

    log.info("total sites: %d  with Q100: %d (>=%d yr)  skipped: %d",
             n_sites, len(q100_df), MIN_YEARS, n_skipped)
    log.info("saved: %s", OUT_CSV)
    return 0


def cli() -> None:
    sys.exit(main())


if __name__ == "__main__":
    cli()
