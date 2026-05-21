# preprocess/get_hydro_synth.py
# Role: generate synthetic hydrographs for sites where real USGS data is unavailable
# Author: Dennies Bor
# Description: for sites where get_hydro_real marked used=='none', builds one
#              synthetic hydrograph per site by priority:
#                1. HUC2 regional median shape (from real IV hydrographs)
#                2. drainage-area-bin median shape
#                3. SCS dimensionless unit hydrograph fallback
#              Writes data/usgs/hydro/hydro_synthetic_one_per_site.parquet.

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from configs import USGS_DIR, get_logger

log = get_logger("get_hydro_synth")

# SCS dimensionless unit hydrograph (time-ratio, q-ratio)
SCS = np.array(
    [
        [0.0, 0.000], [0.1, 0.030], [0.2, 0.100], [0.3, 0.190], [0.4, 0.310],
        [0.5, 0.470], [0.6, 0.660], [0.7, 0.820], [0.8, 0.930], [0.9, 0.990],
        [1.0, 1.000], [1.1, 0.990], [1.2, 0.930], [1.3, 0.860], [1.4, 0.780],
        [1.5, 0.680], [1.6, 0.560], [1.7, 0.460], [1.8, 0.390], [1.9, 0.330],
        [2.0, 0.280], [2.2, 0.207], [2.4, 0.147], [2.6, 0.107], [2.8, 0.077],
        [3.0, 0.055], [3.5, 0.025], [4.0, 0.011], [4.5, 0.005], [5.0, 0.000],
    ],
    dtype=float,
)

T_RATIO_STD = np.linspace(0, 5, 101)

AREA_BINS   = [0, 10, 100, 1000, 10000, np.inf]
AREA_LABELS = ["<10", "10-100", "100-1k", "1k-10k", ">10k"]


def _tp_from_area_sqmi(a: float) -> float:
    if a is None or np.isnan(a) or a <= 0:
        return 6.0
    return float(np.clip(1.0 * (a ** 0.4), 1.0, 72.0))


def _get_area_bin(a: float) -> str:
    for i, upper in enumerate(AREA_BINS[1:]):
        if a < upper:
            return AREA_LABELS[i]
    return AREA_LABELS[-1]


def generate_hydrograph(
    qpeak_cfs: float,
    tp_hrs: float,
    shape: np.ndarray | None = None,
    dt_min: int = 15,
) -> pd.DataFrame:
    total_h = tp_hrs * 5.0
    t_hrs   = np.arange(0, total_h + dt_min / 60.0, dt_min / 60.0)
    t_ratio = t_hrs / tp_hrs

    if shape is not None:
        q_ratio = np.interp(t_ratio, T_RATIO_STD, shape, left=0, right=0)
    else:
        q_ratio = np.interp(t_ratio, SCS[:, 0], SCS[:, 1])

    q_ratio = np.clip(q_ratio, 0.0, None)
    return pd.DataFrame({
        "t_hours":   t_hrs,
        "t_seconds": (t_hrs * 3600).astype(int),
        "q_cfs":     q_ratio * float(qpeak_cfs),
        "shape":     q_ratio,
    })


def build_shapes_from_iv(
    iv_parquet: str, gauges_csv: str, min_sites: int = 10,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Build median normalized shapes by HUC2 and drainage bin from real IV hydrographs."""
    p = Path(iv_parquet)
    if not p.exists():
        return {}, {}

    iv = pd.read_parquet(p)
    if iv.empty or not {"t_hours", "q_cfs", "site_no"}.issubset(iv.columns):
        return {}, {}

    if "source" in iv.columns:
        iv = iv[iv["source"].astype(str).eq("iv")].copy()
    if iv.empty:
        return {}, {}

    gauges = pd.read_csv(gauges_csv, dtype={"site_no": "string", "huc_cd": "string"})
    gauges["drain_area_va"] = pd.to_numeric(gauges.get("drain_area_va"), errors="coerce")
    gauges["huc2"]          = gauges["huc_cd"].astype("string").str.slice(0, 2)
    gauges["area_bin"]      = pd.cut(gauges["drain_area_va"], bins=AREA_BINS, labels=AREA_LABELS)

    iv = iv.merge(gauges[["site_no", "huc2", "area_bin"]], on="site_no", how="left")
    iv = iv.dropna(subset=["site_no", "t_hours", "q_cfs"])

    huc2_shapes: dict[str, list[np.ndarray]] = {}
    bin_shapes:  dict[str, list[np.ndarray]] = {}

    for site_no, grp in iv.groupby("site_no"):
        if len(grp) < 10:
            continue
        q = pd.to_numeric(grp["q_cfs"],   errors="coerce").to_numpy()
        t = pd.to_numeric(grp["t_hours"], errors="coerce").to_numpy()
        m = np.isfinite(q) & np.isfinite(t)
        q, t = q[m], t[m]
        if len(q) < 10:
            continue
        q_peak = float(np.nanmax(q))
        if not np.isfinite(q_peak) or q_peak <= 0:
            continue
        i_peak = int(np.nanargmax(q))
        tp     = max(float(t[i_peak]) if i_peak < len(t) else 1.0, 0.25)
        shape  = np.clip(np.interp(T_RATIO_STD, t / tp, q / q_peak, left=0, right=0), 0.0, None)
        mx     = float(np.max(shape)) if len(shape) else 0.0
        if mx > 0:
            shape = shape / mx

        huc2 = grp["huc2"].iloc[0]
        if pd.notna(huc2):
            huc2_shapes.setdefault(str(huc2), []).append(shape)
        ab = grp["area_bin"].iloc[0]
        if pd.notna(ab):
            bin_shapes.setdefault(str(ab), []).append(shape)

    huc2_med = {k: np.median(np.vstack(v), axis=0) for k, v in huc2_shapes.items() if len(v) >= min_sites}
    bin_med  = {k: np.median(np.vstack(v), axis=0) for k, v in bin_shapes.items()  if len(v) >= min_sites}
    return huc2_med, bin_med


def run_from_status(
    status_csv:  str = str(USGS_DIR / "hydro"  / "hydro_status_one_per_site.csv"),
    q100_csv:    str = str(USGS_DIR / "peaks"  / "q100_conus.csv"),
    gauges_csv:  str = str(USGS_DIR / "gauges" / "usgs_gauges_conus_00060.csv"),
    iv_parquet:  str = str(USGS_DIR / "hydro"  / "hydro_real_one_per_site.parquet"),
    out_parquet: str = str(USGS_DIR / "hydro"  / "hydro_synthetic_one_per_site.parquet"),
) -> None:
    cols = ["site_no", "t_hours", "t_seconds", "q_cfs", "shape",
            "tp_hrs", "drain_area_sqmi", "qpeak_cfs", "source"]

    st   = pd.read_csv(status_csv, dtype={"site_no": "string"})
    need = st[st["used"].fillna("none").astype(str).eq("none")][["site_no"]].drop_duplicates()

    if need.empty:
        pd.DataFrame(columns=cols).to_parquet(out_parquet, index=False)
        log.info("no sites need synthetic hydrographs")
        return

    q100   = pd.read_csv(q100_csv, dtype={"site_no": "string"})
    q100["q100_cfs_est"] = pd.to_numeric(q100.get("q100_cfs_est"), errors="coerce")

    g = pd.read_csv(gauges_csv, dtype={"site_no": "string", "huc_cd": "string"})
    g["drain_area_va"] = pd.to_numeric(g.get("drain_area_va"), errors="coerce")
    g["huc2"]          = g["huc_cd"].astype("string").str.slice(0, 2)

    m = (
        need.merge(q100[["site_no", "q100_cfs_est"]], on="site_no", how="left")
            .merge(g[["site_no", "drain_area_va", "huc2"]], on="site_no", how="left")
            .rename(columns={"q100_cfs_est": "qpeak_cfs", "drain_area_va": "drain_area_sqmi"})
    )
    m = m.dropna(subset=["qpeak_cfs", "drain_area_sqmi"])
    m = m[(m["qpeak_cfs"] > 0) & (m["drain_area_sqmi"] > 0)].copy()

    if m.empty:
        pd.DataFrame(columns=cols).to_parquet(out_parquet, index=False)
        log.info("no valid sites after filtering (missing Q100 or drainage area)")
        return

    log.info("building regional shapes from real IV hydrographs...")
    huc2_shapes, bin_shapes = build_shapes_from_iv(iv_parquet, gauges_csv)
    log.info("HUC2 medians: %d  bin medians: %d", len(huc2_shapes), len(bin_shapes))

    out    = []
    counts = {"huc2": 0, "bin": 0, "scs": 0}

    for r in m.itertuples(index=False):
        site_no  = str(r.site_no)
        qpeak    = float(r.qpeak_cfs)
        area     = float(r.drain_area_sqmi)
        tp       = _tp_from_area_sqmi(area)
        huc2_key = str(r.huc2) if pd.notna(r.huc2) else None
        area_bin = _get_area_bin(area)

        if huc2_key is not None and huc2_key in huc2_shapes:
            shape  = huc2_shapes[huc2_key]
            source = f"regional_huc2_{huc2_key}"
            counts["huc2"] += 1
        elif area_bin in bin_shapes:
            shape  = bin_shapes[area_bin]
            source = f"regional_bin_{area_bin}"
            counts["bin"] += 1
        else:
            shape  = None
            source = "scs"
            counts["scs"] += 1

        hg = generate_hydrograph(qpeak, tp, shape=shape, dt_min=15)
        hg.insert(0, "site_no", site_no)
        hg["tp_hrs"]          = tp
        hg["drain_area_sqmi"] = area
        hg["qpeak_cfs"]       = qpeak
        hg["source"]          = source
        out.append(hg)

    result = pd.concat(out, ignore_index=True)
    result.to_parquet(out_parquet, index=False)

    log.info("saved: %s  sites: %d  rows: %d", out_parquet,
             result["site_no"].nunique(), len(result))
    log.info("sources: HUC2=%d  Bin=%d  SCS=%d", counts["huc2"], counts["bin"], counts["scs"])


def main() -> int:
    run_from_status()
    return 0


def cli() -> None:
    sys.exit(main())


if __name__ == "__main__":
    cli()
