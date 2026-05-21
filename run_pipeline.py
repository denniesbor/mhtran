# run_pipeline.py
# Role: top-level entry point for the multi-hazard analysis pipeline
# Author: Dennies Bor
# Description: runs all hazard scripts, fragility, and econ in order.
#              Geomag is run for both 100-yr and 250-yr return periods.
#              Pass --force to recompute all outputs even if they exist.

from __future__ import annotations

import argparse
import sys

import scripts.hazard_flood      as hazard_flood
import scripts.hazard_fzg        as hazard_fzg
import scripts.hazard_geomag     as hazard_geomag
import scripts.hazard_hail       as hazard_hail
import scripts.hazard_landslide  as hazard_landslide
import scripts.hazard_lightning  as hazard_lightning
import scripts.hazard_seismic    as hazard_seismic
import scripts.hazard_tornado    as hazard_tornado
import scripts.hazard_wildfire   as hazard_wildfire
import scripts.hazard_wind       as hazard_wind
import scripts.fragility         as fragility
import scripts.econ              as econ

from configs import get_logger

log = get_logger("run_pipeline")


def main(*, force: bool = False) -> int:
    steps = [
        ("seismic",    lambda: hazard_seismic.main(force=force)),
        ("flood",      lambda: hazard_flood.main(force=force)),
        ("landslide",  lambda: hazard_landslide.main(force=force)),
        ("wildfire",   lambda: hazard_wildfire.main(force=force)),
        ("lightning",  lambda: hazard_lightning.main(force=force)),
        ("wind",       lambda: hazard_wind.main(force=force)),
        ("hail",       lambda: hazard_hail.main(force=force)),
        ("tornado",    lambda: hazard_tornado.main(force=force)),
        ("fzg",        lambda: hazard_fzg.main(force=force)),
        ("geomag_100", lambda: hazard_geomag.main(rp=100, force=force)),
        ("geomag_250", lambda: hazard_geomag.main(rp=250, force=force)),
        ("fragility",  lambda: fragility.main(force=force)),
        ("econ",       lambda: econ.main(force=force)),
    ]

    failed = []
    for name, fn in steps:
        log.info("=== %s ===", name)
        try:
            rc = fn()
            if rc != 0:
                log.error("%s returned non-zero exit code %d", name, rc)
                failed.append(name)
        except Exception as e:
            log.error("%s failed: %s", name, e)
            failed.append(name)

    if failed:
        log.error("pipeline finished with failures: %s", failed)
        return 1

    log.info("pipeline complete")
    return 0


def cli() -> None:
    ap = argparse.ArgumentParser(description="Run the full multi-hazard pipeline")
    ap.add_argument("--force", action="store_true", help="recompute all outputs")
    sys.exit(main(force=ap.parse_args().force))


if __name__ == "__main__":
    cli()
