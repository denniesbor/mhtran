# scripts/hazard_flood.py
# Role: compute complete Aqueduct flood depth curves on the power network
# Author: Dennies Bor
# Description: samples return-period depth rasters at substations
#              and nodes, aggregates mean node depths to lines, preserves
#              100 year compatibility fields, and writes GeoParquet.

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio

from configs import AQUEDUCT_DIR
from configs import HOTSPOTS_DIR
from configs import NETWORK_DIR
from configs import get_logger
from utils import FLOOD_RETURN_PERIODS_YEARS
from utils import ArtifactSet
from utils import aggregate_to_lines
from utils import atomic_write_parquet
from utils import flood_depth_column
from utils import flood_line_depth_column
from utils import load_aqueduct_rp
from utils import load_lines
from utils import load_nodes
from utils import load_subs
from utils import sample_raster_at_points

log = get_logger("hazard_flood")

SUBS_OUT = HOTSPOTS_DIR / "subs_flood.parquet"
LINES_OUT = HOTSPOTS_DIR / "lines_flood.parquet"


def _output_paths(output_dir: Path | None) -> tuple[Path, Path]:
    if output_dir is None:
        return SUBS_OUT, LINES_OUT
    return output_dir / SUBS_OUT.name, output_dir / LINES_OUT.name


def _artifacts(
    kind: str,
    outputs: tuple[Path, Path] | None = None,
) -> ArtifactSet:
    return ArtifactSet.for_module(
        __file__,
        outputs=_output_paths(None) if outputs is None else outputs,
        dependencies=(NETWORK_DIR, AQUEDUCT_DIR),
        parameters={
            "return_periods_years": FLOOD_RETURN_PERIODS_YEARS,
            "kind": kind,
            "protection_model": "none",
            "line_curve_statistic": "mean_node_depth",
            "compatibility_return_period_years": 100,
        },
    )


def _load_curve_rasters(
    kind: str,
) -> tuple[dict[int, Path], object]:
    paths = {
        period: load_aqueduct_rp(return_period=period, kind=kind)
        for period in FLOOD_RETURN_PERIODS_YEARS
    }
    common_crs = None
    for period, path in paths.items():
        with rasterio.open(path) as source:
            if source.crs is None:
                raise ValueError(f"{path} has no CRS")
            if common_crs is None:
                common_crs = source.crs
            elif source.crs != common_crs:
                raise ValueError(
                    f"Aqueduct {period} year raster CRS differs from the curve"
                )
    return paths, common_crs


def _sample_depth_curve(
    points: gpd.GeoDataFrame,
    raster_paths: dict[int, Path],
) -> gpd.GeoDataFrame:
    sampled = points.copy()
    for period, path in raster_paths.items():
        with rasterio.open(path) as source:
            nodata = source.nodata
        column = flood_depth_column(period)
        sampled = sample_raster_at_points(
            sampled,
            path,
            column,
            nodata=nodata,
        )
        sampled[column] = sampled[column].clip(lower=0)
    return sampled


def _validate_depth_curve(
    frame: gpd.GeoDataFrame,
    *,
    label: str,
    columns: tuple[str, ...] | None = None,
) -> None:
    if columns is None:
        columns = tuple(
            flood_depth_column(period)
            for period in FLOOD_RETURN_PERIODS_YEARS
        )
    values = frame[list(columns)].to_numpy(dtype=float)
    invalid = np.isinf(values) | (values < 0)
    if invalid.any():
        raise ValueError(
            f"{label} contains {int(invalid.sum())} invalid flood depths"
        )

    complete = np.isfinite(values).all(axis=1)
    decreasing = np.diff(values[complete], axis=1) < -1e-6
    if decreasing.any():
        affected = int(decreasing.any(axis=1).sum())
        raise ValueError(
            f"{label} has {affected} nonmonotonic complete flood curves"
        )


def _mean_node_depths(
    nodes: gpd.GeoDataFrame,
) -> pd.DataFrame:
    columns = [
        flood_depth_column(period)
        for period in FLOOD_RETURN_PERIODS_YEARS
    ]
    complete_curve = nodes[columns].notna().all(axis=1)
    total_nodes = nodes.groupby("line_id").size()
    complete_nodes = nodes.loc[complete_curve]
    coverage = (
        complete_nodes.groupby("line_id")
        .size()
        .div(total_nodes)
        .reindex(total_nodes.index)
        .fillna(0.0)
    )
    mean_depths = (
        complete_nodes.groupby("line_id")[columns]
        .mean()
        .rename(
            columns={
                flood_depth_column(period):
                flood_line_depth_column(period)
                for period in FLOOD_RETURN_PERIODS_YEARS
            }
        )
        .reindex(total_nodes.index)
    )
    line_columns = [
        flood_line_depth_column(period)
        for period in FLOOD_RETURN_PERIODS_YEARS
    ]
    mean_depths["flood_curve_node_coverage_fraction"] = coverage
    mean_depths.loc[coverage < 1.0, line_columns] = np.nan
    return mean_depths


def main(
    *,
    kind: str = "river",
    force: bool = False,
    output_dir: Path | None = None,
) -> int:
    subs_out, lines_out = _output_paths(output_dir)
    artifacts = _artifacts(kind, (subs_out, lines_out))
    if not force and artifacts.is_current():
        log.info("outputs current from dependency manifest")
        return 0

    raster_paths, aqueduct_crs = _load_curve_rasters(kind)
    subs = load_subs().to_crs(aqueduct_crs)
    nodes = load_nodes().to_crs(aqueduct_crs)
    lines = load_lines()

    subs_flood = _sample_depth_curve(subs, raster_paths)
    nodes_flood = _sample_depth_curve(nodes, raster_paths)
    _validate_depth_curve(subs_flood, label="flood substations")
    _validate_depth_curve(nodes_flood, label="flood nodes")

    representative_column = flood_depth_column(100)
    subs_flood["flood_depth_m"] = subs_flood[representative_column]
    nodes_flood["flood_depth_m"] = nodes_flood[representative_column]

    legacy_line_depth = aggregate_to_lines(
        nodes_flood,
        "flood_depth_m",
        prefix="flood",
    )
    line_curve = _mean_node_depths(nodes_flood)
    _validate_depth_curve(
        line_curve,
        label="flood lines",
        columns=tuple(
            flood_line_depth_column(period)
            for period in FLOOD_RETURN_PERIODS_YEARS
        ),
    )
    lines_flood = lines.copy()
    lines_flood["line_id"] = lines_flood.index.astype(int)
    lines_flood = lines_flood.join(legacy_line_depth, on="line_id")
    lines_flood = lines_flood.join(line_curve, on="line_id")

    atomic_write_parquet(subs_flood, subs_out)
    atomic_write_parquet(lines_flood, lines_out)
    artifacts.write_manifest()

    p95_sub = subs_flood["flood_depth_m"].quantile(0.95)
    p95_line = lines_flood["flood_p95"].quantile(0.95)
    log.info(
        "100 year depth range for substations: %.3f to %.3f m",
        subs_flood["flood_depth_m"].min(),
        subs_flood["flood_depth_m"].max(),
    )
    log.info(
        "sub hotspots: %d at or above %.3fm, line hotspots: %d at or above %.3fm",
        int((subs_flood["flood_depth_m"] >= p95_sub).sum()),
        p95_sub,
        int((lines_flood["flood_p95"] >= p95_line).sum()),
        p95_line,
    )
    log.info(
        "wrote %s and %s with %d unprotected flood return periods",
        subs_out,
        lines_out,
        len(FLOOD_RETURN_PERIODS_YEARS),
    )
    return 0


def cli() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--kind",
        choices=["river", "coast"],
        default="river",
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    arguments = parser.parse_args()
    sys.exit(main(
        kind=arguments.kind,
        force=arguments.force,
        output_dir=arguments.output_dir,
    ))


if __name__ == "__main__":
    cli()
