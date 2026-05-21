# preprocess/get_hydro_real.py
# Role: download real USGS hydrographs (IV then DV fallback) around Q100 peak dates
# Author: Dennies Bor
# Description: for each site with a Q100 estimate, fetches instantaneous-value (IV)
#              or daily-value (DV) discharge around the top-K peak dates. Writes one
#              hydrograph profile per site to data/usgs/hydro/hydro_real_one_per_site.parquet.
#              Sites with no real data are handed to get_hydro_synth. Supports resume.

from __future__ import annotations

import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock

import numpy as np
import pandas as pd
import requests
from tqdm import tqdm

from configs import USGS_DIR, get_logger
from get_hydro_synth import run_from_status as run_synth_from_status

log = get_logger("get_hydro_real")

OUT_DIR  = USGS_DIR / "hydro"
CKPT_DIR = OUT_DIR / "checkpoints"

REAL_PARQ  = OUT_DIR / "hydro_real_one_per_site.parquet"
STATUS_CSV = OUT_DIR / "hydro_status_one_per_site.csv"
DONE_SITES = CKPT_DIR / "done_sites.txt"
ERRORS_LOG = CKPT_DIR / "errors.log"

IV_URL = "https://nwis.waterservices.usgs.gov/nwis/iv/"
DV_URL = "https://waterservices.usgs.gov/nwis/dv/"
PARAM  = "00060"

TIMEOUT  = 60
RETRIES  = 4
BACKOFF  = 1.7
UA       = "multi-hazard/1.0"

MAX_WORKERS      = 3
CHECKPOINT_EVERY = 100

TRANSIENT_PATTERNS = (
    "ConnectionError", "Connection reset", "ConnectionResetError",
    "ProtocolError", "RemoteDisconnected", "ReadTimeout", "ConnectTimeout",
    "Timeout", "Temporary failure", "Max retries exceeded",
)

_lock = Lock()


def _load_done(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {x.strip() for x in path.read_text().splitlines() if x.strip()}


def _write_done(path: Path, done: set[str]) -> None:
    path.write_text("\n".join(sorted(done)) + ("\n" if done else ""))


def _append_csv(df: pd.DataFrame, path: Path) -> None:
    if df is None or df.empty:
        return
    df.to_csv(path, mode="a", header=not path.exists(), index=False)


def _append_parquet_parts(df: pd.DataFrame, parts_dir: Path) -> None:
    if df is None or df.empty:
        return
    parts_dir.mkdir(parents=True, exist_ok=True)
    part_path = parts_dir / f"part_{int(time.time() * 1000)}.parquet"
    df.to_parquet(part_path, index=False)


def _log_error(key: str, msg: str) -> None:
    with ERRORS_LOG.open("a") as f:
        f.write(f"{key}\t{msg}\n")


def _flush(rows_buf: list[pd.DataFrame], status_buf: list[dict], done: set[str]) -> None:
    with _lock:
        if rows_buf:
            _append_parquet_parts(pd.concat(rows_buf, ignore_index=True), OUT_DIR / "parts")
        if status_buf:
            _append_csv(pd.DataFrame(status_buf), STATUS_CSV)
        _write_done(DONE_SITES, done)


def _is_transient(reason: str | None, http) -> bool:
    if str(http) == "-1":
        return True
    r = (reason or "").lower()
    return any(p.lower() in r for p in TRANSIENT_PATTERNS)


def _get_json(url: str, params: dict) -> tuple[int, dict | None, str | None]:
    s = requests.Session()
    s.headers.update({"User-Agent": UA})
    last = None
    code = -1
    for a in range(RETRIES):
        try:
            time.sleep(0.1 + random.random() * 0.15)
            r = s.get(url, params=params, timeout=TIMEOUT)
            code = r.status_code
            if r.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"HTTP {r.status_code}", response=r)
            r.raise_for_status()
            return r.status_code, r.json(), None
        except Exception as e:
            last = repr(e)
            time.sleep((BACKOFF ** a) + random.random() * 0.25)
    return code, None, last


def _parse_usgs_json(js: dict) -> pd.DataFrame:
    ts = (((js or {}).get("value") or {}).get("timeSeries")) or []
    if not ts:
        return pd.DataFrame(columns=["t_utc", "q_cfs"])
    vals = ((ts[0].get("values") or [])[0].get("value")) or []
    if not vals:
        return pd.DataFrame(columns=["t_utc", "q_cfs"])
    df = pd.DataFrame({
        "t_utc": [v.get("dateTime") for v in vals],
        "q_cfs": [v.get("value")    for v in vals],
    })
    df["t_utc"] = pd.to_datetime(df["t_utc"], errors="coerce", utc=True)
    df["q_cfs"] = pd.to_numeric(df["q_cfs"], errors="coerce")
    return df.dropna(subset=["t_utc", "q_cfs"]).sort_values("t_utc").reset_index(drop=True)


def _fetch_window(
    site_no: str, peak_dt: str, days_before: int = 3, days_after: int = 3,
) -> tuple[pd.DataFrame, dict]:
    peak = pd.to_datetime(peak_dt, errors="coerce")
    if pd.isna(peak):
        return pd.DataFrame(), {"used": "none", "reason": "bad_peak_dt", "http": None, "n_points": 0}

    start  = (peak - pd.Timedelta(days=days_before)).strftime("%Y-%m-%d")
    end    = (peak + pd.Timedelta(days=days_after)).strftime("%Y-%m-%d")
    params = {"format": "json", "sites": site_no, "parameterCd": PARAM, "startDT": start, "endDT": end}

    http, js, err = _get_json(IV_URL, params)
    if js is not None:
        df = _parse_usgs_json(js)
        if len(df):
            return df, {"used": "iv", "reason": "ok", "http": http, "n_points": int(len(df))}

    http2, js2, err2 = _get_json(DV_URL, params)
    if js2 is not None:
        df2 = _parse_usgs_json(js2)
        if len(df2):
            return df2, {"used": "dv", "reason": "ok", "http": http2, "n_points": int(len(df2))}

    reason = err or err2 or "no_timeseries"
    return pd.DataFrame(), {"used": "none", "reason": reason, "http": http if err else http2, "n_points": 0}


def _load_peaks_clean(peaks_csv: str) -> pd.DataFrame:
    p = pd.read_csv(peaks_csv, dtype={"site_no": "string", "peak_dt": "string"})
    p["peak_dt"] = pd.to_datetime(p["peak_dt"].astype(str).str.slice(0, 10), errors="coerce")
    p["peak_va"] = pd.to_numeric(p["peak_va"], errors="coerce")
    p = p.dropna(subset=["site_no", "peak_dt", "peak_va"])
    p = p[p["peak_va"] > 0]
    p["peak_dt_str"] = p["peak_dt"].dt.strftime("%Y-%m-%d")
    return p.sort_values(["site_no", "peak_va"], ascending=[True, False]).reset_index(drop=True)


def _pick_topk(peaks: pd.DataFrame, k: int) -> dict[str, pd.DataFrame]:
    return {
        site_no: g.head(k)[["peak_dt_str", "peak_va"]].reset_index(drop=True)
        for site_no, g in peaks.groupby("site_no", sort=False)
    }


def _process_site(site_no: str, candidates: pd.DataFrame) -> tuple[str, pd.DataFrame, dict, bool]:
    last_reason, last_http = None, None

    for i, row in candidates.iterrows():
        peak_dt = row["peak_dt_str"]
        peak_va = float(row["peak_va"])
        df, st  = _fetch_window(site_no, peak_dt)
        st.update({
            "site_no":      site_no,
            "attempt_used": int(i + 1),
            "peak_dt_used": peak_dt if st["used"] != "none" or not _is_transient(st.get("reason"), st.get("http")) else "",
            "peak_va_used": peak_va if st["used"] != "none" or not _is_transient(st.get("reason"), st.get("http")) else np.nan,
        })

        if len(df):
            df = df.copy()
            df.insert(0, "site_no", site_no)
            df.insert(1, "peak_dt_used", peak_dt)
            df.insert(2, "peak_va_used", peak_va)
            t0 = df["t_utc"].iloc[0]
            df["t_hours"] = (df["t_utc"] - t0).dt.total_seconds() / 3600.0
            df["source"]  = st["used"]
            return site_no, df, st, True

        last_reason, last_http = st.get("reason"), st.get("http")
        if _is_transient(last_reason, last_http):
            st["reason"] = f"transient:{last_reason}"
            return site_no, pd.DataFrame(), st, False

    status = {
        "site_no":      site_no,
        "used":         "none",
        "reason":       last_reason or "no_timeseries",
        "http":         last_http,
        "attempt_used": int(len(candidates)) if len(candidates) else 0,
        "peak_dt_used": "",
        "peak_va_used": np.nan,
        "n_points":     0,
    }
    return site_no, pd.DataFrame(), status, True


def _merge_parts_to(out_parq: Path) -> None:
    parts_dir = OUT_DIR / "parts"
    if not parts_dir.exists():
        return
    parts = list(parts_dir.glob("*.parquet"))
    if not parts:
        return
    pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True).to_parquet(out_parq, index=False)
    for p in parts:
        p.unlink()
    parts_dir.rmdir()


def run(
    peaks_csv:  str = str(USGS_DIR / "peaks"  / "peaks_conus.csv"),
    q100_csv:   str = str(USGS_DIR / "peaks"  / "q100_conus.csv"),
    gauges_csv: str = str(USGS_DIR / "gauges" / "usgs_gauges_conus_00060.csv"),
    top_k:      int = 5,
    max_sites:  int | None = None,
    synth:      bool = True,
) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    q100   = pd.read_csv(q100_csv, dtype={"site_no": "string"})
    sites  = q100["site_no"].dropna().astype("string").unique().tolist()
    peaks  = _load_peaks_clean(peaks_csv)
    peaks  = peaks[peaks["site_no"].isin(sites)].copy()
    topk   = _pick_topk(peaks, top_k)
    sites  = [s for s in sites if s in topk and len(topk[s]) > 0]

    done = _load_done(DONE_SITES)
    todo = [s for s in sites if s not in done]
    if max_sites:
        todo = todo[:max_sites]

    log.info("sites with Q100: %d  todo: %d (topK=%d)  done: %d  workers: %d",
             len(sites), len(todo), top_k, len(done), MAX_WORKERS)

    if not todo:
        if synth and STATUS_CSV.exists():
            run_synth_from_status(
                status_csv=str(STATUS_CSV),
                q100_csv=q100_csv,
                gauges_csv=gauges_csv,
                iv_parquet=str(REAL_PARQ),
                out_parquet=str(OUT_DIR / "hydro_synthetic_one_per_site.parquet"),
            )
        return

    rows_buf: list[pd.DataFrame] = []
    status_buf: list[dict]       = []
    completed = 0

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futures = {ex.submit(_process_site, s, topk[s]): s for s in todo}
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Sites", unit="site"):
            site_no = futures[fut]
            try:
                _, df, st, mark_done = fut.result()
                status_buf.append(st)
                if len(df):
                    rows_buf.append(df)
                if not mark_done:
                    _log_error(site_no, f"TRANSIENT\t{st.get('reason')}")
                    continue
                done.add(site_no)
                completed += 1
            except Exception as e:
                _log_error(site_no, repr(e))
                continue

            if completed and (completed % CHECKPOINT_EVERY == 0):
                _flush(rows_buf, status_buf, done)
                rows_buf.clear()
                status_buf.clear()

    _flush(rows_buf, status_buf, done)
    _merge_parts_to(REAL_PARQ)

    if synth:
        run_synth_from_status(
            status_csv=str(STATUS_CSV),
            q100_csv=q100_csv,
            gauges_csv=gauges_csv,
            iv_parquet=str(REAL_PARQ),
            out_parquet=str(OUT_DIR / "hydro_synthetic_one_per_site.parquet"),
        )

    log.info("done")


def main() -> int:
    run()
    return 0


def cli() -> None:
    sys.exit(main())


if __name__ == "__main__":
    cli()
