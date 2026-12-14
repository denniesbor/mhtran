# scripts/hazard_seismic.py
# Role: compute seismic PGA curve exposure on the preprocessed power network
# Author: Dennies Bor
# Description: assigns nearest USGS NSHM PGA annual exceedance curves to
#              substations and nodes, aggregates mean node rates to lines,
#              preserves 475 year compatibility fields, and writes GeoParquet.

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from configs import HAZARDS_DIR
from configs import HOTSPOTS_DIR
from configs import NETWORK_DIR
from configs import get_logger
from utils import EARTHQUAKE_PGA_LEVELS_G
from utils import ArtifactSet
from utils import aggregate_to_lines
from utils import atomic_write_parquet
from utils import earthquake_line_rate_column
from utils import earthquake_pga_rate_column
from utils import load_lines
from utils import load_nodes
from utils import load_seismic_pga_curves
from utils import load_subs
from utils import nearest_values_from_points

log = get_logger("hazard_seismic")

SUBS_OUT = HOTSPOTS_DIR / "subs_seismic.parquet"
LINES_OUT = HOTSPOTS_DIR / "lines_seismic.parquet"


def _output_paths(output_dir: Path | None) -> tuple[Path, Path]:
    if output_dir is None:
        return SUBS_OUT, LINES_OUT
    return output_dir / SUBS_OUT.name, output_dir / LINES_OUT.name


def _artifacts(outputs: tuple[Path, Path] | None = None) -> ArtifactSet:
    return ArtifactSet.for_module(
        __file__,
        outputs=_output_paths(None) if outputs is None else outputs,
        dependencies=(NETWORK_DIR, HAZARDS_DIR / "seismic"),
        parameters={
            "pga_levels_g": EARTHQUAKE_PGA_LEVELS_G,
            "curve_value": "annual_exceedance_rate_per_year",
            "line_curve_statistic": "mean_node_rate",
            "compatibility_return_period_years": 475,
        },
    )


def main(*, force: bool = False, output_dir: Path | None = None) -> int:
    subs_out, lines_out = _output_paths(output_dir)
    artifacts = _artifacts((subs_out, lines_out))
    if not force and artifacts.is_current():
        log.info("outputs current from dependency manifest")
        return 0

    nodes = load_nodes()
    subs = load_subs().to_crs(nodes.crs)
    lines = load_lines()
    pga = load_seismic_pga_curves().to_crs(nodes.crs)

    rate_columns = tuple(
        earthquake_pga_rate_column(level)
        for level in EARTHQUAKE_PGA_LEVELS_G
    )
    point_column_map = {
        "pga_475": "pga_475",
        **{column: column for column in rate_columns},
    }
    subs_seis = nearest_values_from_points(
        subs,
        pga,
        point_column_map,
    )
    nodes_seis = nearest_values_from_points(
        nodes,
        pga,
        point_column_map,
    )

    legacy_line_pga = aggregate_to_lines(
        nodes_seis,
        "pga_475",
        prefix="sa",
    )
    line_curve = (
        nodes_seis.groupby("line_id")[list(rate_columns)]
        .mean()
        .rename(
            columns={
                earthquake_pga_rate_column(level):
                earthquake_line_rate_column(level)
                for level in EARTHQUAKE_PGA_LEVELS_G
            }
        )
    )
    lines_seis = lines.copy()
    lines_seis["line_id"] = lines_seis.index.astype(int)
    lines_seis = lines_seis.join(legacy_line_pga, on="line_id")
    lines_seis = lines_seis.join(line_curve, on="line_id")

    atomic_write_parquet(subs_seis, subs_out)
    atomic_write_parquet(lines_seis, lines_out)
    artifacts.write_manifest()

    p95_sub = subs_seis["pga_475"].quantile(0.95)
    p95_line = lines_seis["sa_p95"].quantile(0.95)
    log.info(
        "PGA range: %.4f to %.4f g",
        subs_seis["pga_475"].min(),
        subs_seis["pga_475"].max(),
    )
    log.info(
        "sub hotspots: %d at or above %.4fg, line hotspots: %d at or above %.4fg",
        int((subs_seis["pga_475"] >= p95_sub).sum()),
        p95_sub,
        int((lines_seis["sa_p95"] >= p95_line).sum()),
        p95_line,
    )
    log.info(
        "wrote %s and %s with %d PGA curve levels",
        subs_out,
        lines_out,
        len(rate_columns),
    )
    return 0


def cli() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    arguments = parser.parse_args()
    sys.exit(main(force=arguments.force, output_dir=arguments.output_dir))


if __name__ == "__main__":
    cli()
