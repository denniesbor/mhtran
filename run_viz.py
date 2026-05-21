# run_viz.py
# Role: top-level entry point for all multi-hazard visualizations
# Author: Dennies Bor
# Description: runs all viz scripts in order. Requires the full pipeline
#              (run_pipeline.py) to have completed first.

from __future__ import annotations

import sys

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


def main() -> int:
    steps = [
        ("network_assets",        network_assets.main),
        ("fragility_curves",      fragility_curves.main),
        ("multihazard_combined",  multihazard_combined.main),
        ("spatial_ead",           spatial_ead.main),
        ("ead_hazard",            ead_hazard.main),
        ("pop_choropleth",        pop_choropleth.main),
        ("io_sector_loss",        io_sector_loss.main),
        ("io_sector_loss_dodged", io_sector_loss_dodged.main),
    ]

    failed = []
    for name, fn in steps:
        log.info("=== %s ===", name)
        try:
            rc = fn()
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
    sys.exit(main())


if __name__ == "__main__":
    cli()
