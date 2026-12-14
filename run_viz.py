# run_viz.py
# Role: top-level entry point for all multi-hazard visualizations
# Author: Dennies Bor
# Description: runs all viz scripts in order. Requires the full pipeline
#              (run_pipeline.py) to have completed first.

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import viz.ead_hazard              as ead_hazard
import viz.network_assets          as network_assets
import viz.fragility_curves        as fragility_curves
import viz.io_sector_loss          as io_sector_loss
import viz.io_sector_loss_dodged   as io_sector_loss_dodged
import viz.multihazard_combined    as multihazard_combined
import viz.pop_choropleth          as pop_choropleth
import viz.spatial_ead             as spatial_ead

from configs import get_logger

log = get_logger("run_viz")


def main(
    *, hotspots_dir: Path | None = None, economics_dir: Path | None = None,
    population_file: Path | None = None, output_dir: Path | None = None,
    only: list[str] | None = None,
) -> int:
    model = {"model_dir": hotspots_dir, "output_dir": output_dir}
    economic = {"model_dir": economics_dir if economics_dir is not None else hotspots_dir,
                "output_dir": output_dir}
    steps = [
        ("framework", network_assets.framework, {"output_dir": output_dir}),
        ("network_assets", network_assets.main, {"output_dir": output_dir}),
        ("fragility_curves", fragility_curves.main, {"output_dir": output_dir}),
        ("multihazard_combined", multihazard_combined.main, model),
        ("spatial_damage", spatial_ead.main, model),
        ("loss_metrics", ead_hazard.main, model),
        ("pop_choropleth", pop_choropleth.main, {**model, "population_file": population_file}),
        ("io_sector_loss", io_sector_loss.main, economic),
        ("io_sector_loss_dodged", io_sector_loss_dodged.main, economic),
    ]
    if only is not None:
        unknown = set(only) - {name for name, _, _ in steps}
        if unknown:
            raise ValueError(f"unknown figure names: {sorted(unknown)}")
        steps = [step for step in steps if step[0] in only]

    failed = []
    for name, fn, arguments in steps:
        log.info("rendering %s", name)
        try:
            rc = fn(**arguments)
            if rc not in (0, None):
                log.error("%s returned non-zero exit code %d", name, rc)
                failed.append(name)
        except Exception as e:
            log.error("%s failed: %s", name, e, exc_info=True)
            failed.append(name)

    if failed:
        log.error("viz run finished with failures: %s", failed)
        return 1

    log.info("all figures written")
    return 0


def cli() -> None:
    parser = argparse.ArgumentParser(description="Render transmission network and hazard figures.")
    parser.add_argument("--hotspots-dir", type=Path)
    parser.add_argument("--economics-dir", type=Path)
    parser.add_argument("--population-file", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--only", nargs="+", metavar="FIGURE")
    arguments = parser.parse_args()
    sys.exit(main(**vars(arguments)))


if __name__ == "__main__":
    cli()
