# scripts/hazard_tornado.py
# Role: compute tornado exposure on the preprocessed power network
# Author: Dennies Bor
# Description: buffers SPC tornado tracks, spatial-joins them to subs and nodes,
#              counts distinct tornado events per asset, aggregates EF2+ annual
#              event rates to lines, and writes hotspots. Node intersections are
#              reported separately from event counts.

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from configs import HAZARDS_DIR, HOTSPOTS_DIR, NETWORK_DIR, get_logger
from utils import (
    ArtifactSet,
    atomic_write_parquet,
    load_lines,
    load_nodes,
    load_subs,
    load_tornado_tracks,
)

log = get_logger("hazard_tornado")

SUBS_OUT = HOTSPOTS_DIR / "subs_tornado.parquet"
LINES_OUT = HOTSPOTS_DIR / "lines_tornado.parquet"

METRIC_CRS = "EPSG:5070"

# One SPC path record is one tornado. The SPC event number ``om`` is assigned
# within a year, is reused by state and county segments, and is documented as
# unsuitable for counting. Identity therefore uses every available descriptive
# field together with the path geometry, so only exact source duplicates
# collapse. Records that share ``om`` but differ in time or location remain
# distinct events.
# Every non geometry source column participates, so two records that differ in
# any reported attribute, including injuries, fatalities, losses or county
# fields, are never collapsed. Columns this module derives are excluded by name
# because they are not source attributes.
DERIVED_COLUMNS: frozenset[str] = frozenset(
    {"event_id", "buf_m", "degenerate_path", "rate_basis", "geometry", "_path_wkb"}
)
EVENT_IDENTITY_RULE = "distinct_source_record_attributes_and_path_geometry"
LINE_RATE_BASIS = "distinct_tornado_events_intersecting_any_line_node"
SUB_RATE_BASIS = "distinct_tornado_events_intersecting_substation"

# SPC records a multi-segment tornado as one entire-track row plus per-segment
# rows, distinguished by the ns, sn, and sg fields. The path shapefile used
# here carries none of those fields and holds one row per tornado: across the
# complete 1950 to 2024 file only 5 of 71,808 year and event-number groups hold
# more than one row. A vintage that did carry segment rows would need a real
# segment to tornado crosswalk, because counting rows would then count one
# tornado several times. These guards fail loudly rather than counting such a
# vintage silently.
SPC_SEGMENT_FIELDS: tuple[str, ...] = ("ns", "sn", "sg")

# Year and event number pairs that are shared in the 1950 to 2024 release and
# have been adjudicated individually as distinct tornadoes rather than segments
# of one. 1995/9999 is a sentinel number spanning Iowa and Illinois with
# magnitudes 1 and 4. 2001/56 and 2002/506 carry different per state tornado
# numbers. 2010/252 differs in time and location. 2015/610626 is a byte
# identical duplicate row, which the identity rule collapses. Any shared pair
# outside this set is novel and fails, because rarity is not an identity rule.
ADJUDICATED_SHARED_EVENT_NUMBERS: frozenset[tuple[int, int]] = frozenset({
    (1995, 9999), (2001, 56), (2002, 506), (2010, 252), (2015, 610626),
})

# Buffer conventions. The archived rule uses the full reported width as the
# buffer radius, so the corridor across a path is twice the reported width.
# The footprint rule uses half the reported width so the corridor equals the
# reported width. Both apply the same minimum radius.
BUFFER_RULES: dict[str, float] = {
    "full_width_radius": 1.0,
    "half_width_radius": 0.5,
}
DEFAULT_BUFFER_RULE = "full_width_radius"
DEFAULT_MIN_RADIUS_M = 50.0
YARDS_TO_M = 0.9144

# Degenerate paths have identical start and end coordinates because SPC had
# no end point. The archived rule keeps them as a disc at the start point.
DEGENERATE_PATH_RULES: tuple[str, ...] = ("disc", "exclude")
DEFAULT_DEGENERATE_PATH_RULE = "disc"

# Declared complete catalogue coverage. Annual rates divide by the declared
# span, and every year in the span must be represented, so a collection gap
# cannot silently shrink the denominator.
DEFAULT_START_YEAR = 1996
DEFAULT_END_YEAR = 2024

EVENT_METRIC_COLUMNS: tuple[str, ...] = (
    "total_hits", "ef2plus_hits", "max_mag", "n_unique_years",
    "annual_hit_rate", "annual_ef2plus_rate",
)
LINE_NODE_METRIC_COLUMNS: tuple[str, ...] = (
    "node_intersections", "affected_node_count",
)


def _output_paths(output_dir: Path | None) -> tuple[Path, Path]:
    if output_dir is None:
        return SUBS_OUT, LINES_OUT
    return output_dir / SUBS_OUT.name, output_dir / LINES_OUT.name


def _catalog_years(torn: gpd.GeoDataFrame, *, start_year: int, end_year: int) -> int:
    """Return the declared complete catalogue span after checking every year is present."""
    if end_year < start_year:
        raise ValueError(f"end_year {end_year} precedes start_year {start_year}")
    present = set(int(year) for year in torn["yr"].dropna().unique())
    expected = set(range(start_year, end_year + 1))
    missing = sorted(expected - present)
    if missing:
        raise ValueError(
            f"tornado catalogue is missing years within the declared span "
            f"{start_year}-{end_year}: {missing}"
        )
    return end_year - start_year + 1


def _artifacts(
    start_year: int,
    outputs: tuple[Path, Path],
    *,
    end_year: int = DEFAULT_END_YEAR,
    buffer_rule: str = DEFAULT_BUFFER_RULE,
    min_radius_m: float = DEFAULT_MIN_RADIUS_M,
    degenerate_path_rule: str = DEFAULT_DEGENERATE_PATH_RULE,
) -> ArtifactSet:
    return ArtifactSet.for_module(
        __file__,
        outputs=outputs,
        dependencies=(NETWORK_DIR, HAZARDS_DIR / "tornado"),
        parameters={
            "start_year": start_year,
            "end_year": end_year,
            "complete_catalog_years": end_year - start_year + 1,
            "event_identity_rule": EVENT_IDENTITY_RULE,
            "event_identity_fields": "all_non_derived_source_columns_and_path_geometry",
            "line_rate_basis": LINE_RATE_BASIS,
            "sub_rate_basis": SUB_RATE_BASIS,
            "missing_width_policy": "declared_minimum_radius_not_observed_zero_width",
            "buffer_rule": buffer_rule,
            "min_radius_m": float(min_radius_m),
            "degenerate_path_rule": degenerate_path_rule,
        },
    )


def _check_single_record_per_event(torn: gpd.GeoDataFrame) -> dict[str, float]:
    """Fail if the source looks like it carries SPC segment rows.

    Returns the measured diagnostics so the producer can record them.
    """
    present = [field for field in SPC_SEGMENT_FIELDS if field in torn.columns]
    if present:
        raise ValueError(
            f"tornado source carries SPC segment fields {present}. Event identity "
            "requires an explicit segment to tornado crosswalk before counting; "
            "counting rows would count one tornado once per segment"
        )
    if "om" not in torn.columns or "yr" not in torn.columns:
        log.warning(
            "tornado source has no yr and om pair, so the shared event number "
            "backstop was not evaluated; segment field check still applied"
        )
        return {
            "shared_event_number_groups": -1,
            "shared_event_number_records": -1,
            "shared_event_number_fraction": -1.0,
        }

    group_sizes = torn.groupby(["yr", "om"]).size()
    shared = group_sizes[group_sizes > 1]
    observed = {(int(year), int(number)) for year, number in shared.index}
    novel = sorted(observed - ADJUDICATED_SHARED_EVENT_NUMBERS)
    if novel:
        raise ValueError(
            f"tornado source has {len(novel)} year and event number pairs that share "
            f"a record and have not been adjudicated: {novel[:10]}. Each must be "
            "confirmed as distinct tornadoes or resolved with a segment to tornado "
            "crosswalk before counting"
        )
    if observed:
        log.info(
            "%d records in %d adjudicated shared year and event number groups, "
            "counted as distinct tornadoes",
            int(shared.sum()),
            int(len(shared)),
        )
    return {
        "shared_event_number_groups": int(len(shared)),
        "shared_event_number_records": int(shared.sum()),
        "adjudicated_shared_event_numbers": sorted(observed),
    }


def _assign_event_ids(torn: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Collapse exact duplicate source records and label each event."""
    identity = [column for column in torn.columns if column not in DERIVED_COLUMNS]
    if not identity:
        raise ValueError("tornado source carries no descriptive columns for event identity")
    keyed = torn.assign(_path_wkb=torn.geometry.to_wkb())
    key_columns = [*identity, "_path_wkb"]
    duplicated = keyed.duplicated(key_columns, keep="first")
    if duplicated.any():
        log.warning(
            "collapsed %d exact duplicate tornado records on %s",
            int(duplicated.sum()),
            identity,
        )
    kept = keyed[~duplicated].copy()
    kept["event_id"] = np.arange(len(kept), dtype=np.int64)
    return kept.drop(columns="_path_wkb")


def _clean_tracks(
    torn_raw: gpd.GeoDataFrame,
    *,
    start_year: int,
    end_year: int = DEFAULT_END_YEAR,
    buffer_rule: str = DEFAULT_BUFFER_RULE,
    min_radius_m: float = DEFAULT_MIN_RADIUS_M,
    degenerate_path_rule: str = DEFAULT_DEGENERATE_PATH_RULE,
) -> gpd.GeoDataFrame:
    """Keep known-magnitude tracks from start_year onward, label events, buffer by width."""
    if buffer_rule not in BUFFER_RULES:
        raise ValueError(f"unknown tornado buffer rule: {buffer_rule}")
    if degenerate_path_rule not in DEGENERATE_PATH_RULES:
        raise ValueError(f"unknown degenerate path rule: {degenerate_path_rule}")
    if not np.isfinite(min_radius_m) or min_radius_m < 0:
        raise ValueError(f"minimum buffer radius must be finite and non-negative: {min_radius_m}")
    torn = torn_raw.copy()

    for col in ("mag", "yr", "wid"):
        if col not in torn.columns:
            raise ValueError(f"tornado tracks missing column: {col}")
        torn[col] = pd.to_numeric(torn[col], errors="coerce")

    torn = torn[
        (torn["mag"] >= 0)
        & (torn["yr"] >= start_year)
        & (torn["yr"] <= end_year)
        & torn.geometry.notna()
        & ~torn.geometry.is_empty
    ].copy()

    if len(torn) == 0:
        raise ValueError(
            f"no tornado tracks left after filtering to {start_year}-{end_year}"
        )

    _check_single_record_per_event(torn)
    torn = _assign_event_ids(torn)

    torn = torn.to_crs(METRIC_CRS)
    torn["degenerate_path"] = torn.geometry.length == 0
    if degenerate_path_rule == "exclude":
        excluded = int(torn["degenerate_path"].sum())
        if excluded:
            log.warning("excluded %d degenerate zero length tornado paths", excluded)
        torn = torn[~torn["degenerate_path"]].copy()
        if len(torn) == 0:
            raise ValueError("no tornado tracks left after excluding degenerate paths")

    missing_width = int(torn["wid"].isna().sum())
    if missing_width:
        log.warning(
            "%d tornado records have no reported width and fall back to the "
            "declared %.1f m minimum radius, which is not an observed zero width",
            missing_width,
            min_radius_m,
        )
    torn.attrs["missing_width_records"] = missing_width
    width_m = torn["wid"].fillna(0.0) * YARDS_TO_M * BUFFER_RULES[buffer_rule]
    torn["buf_m"] = np.maximum(width_m, min_radius_m)
    torn["geometry"] = torn.buffer(torn["buf_m"])

    return torn


def _hit_agg(joined: gpd.GeoDataFrame, *, n_years: int, by_line: bool) -> pd.DataFrame:
    """Aggregate distinct tornado events per asset into annual rate columns.

    ``total_hits`` and ``ef2plus_hits`` count distinct events. For lines,
    ``node_intersections`` counts every node and event intersection row and
    ``affected_node_count`` counts distinct intersected nodes, so repeated
    sampling nodes along a line cannot multiply the same event.
    """
    hits = joined[joined["mag"].notna()].copy()
    if "event_id" not in hits.columns:
        raise ValueError("tornado join is missing event_id")
    hits["_node"] = hits.index
    hits["_ef2plus_event"] = hits["event_id"].where(hits["mag"] >= 2)
    group_key = "line_id" if by_line else hits.index
    out = hits.groupby(group_key).agg(
        total_hits=("event_id", "nunique"),
        ef2plus_hits=("_ef2plus_event", "nunique"),
        max_mag=("mag", "max"),
        n_unique_years=("yr", lambda x: x.nunique()),
        node_intersections=("event_id", "size"),
        affected_node_count=("_node", "nunique"),
    )
    out["annual_hit_rate"] = out["total_hits"] / n_years
    out["annual_ef2plus_rate"] = out["ef2plus_hits"] / n_years
    columns = [*EVENT_METRIC_COLUMNS]
    if by_line:
        columns.extend(LINE_NODE_METRIC_COLUMNS)
    return out[columns]


def main(
    *,
    start_year: int = DEFAULT_START_YEAR,
    end_year: int = DEFAULT_END_YEAR,
    force: bool = False,
    output_dir: Path | None = None,
    buffer_rule: str = DEFAULT_BUFFER_RULE,
    min_radius_m: float = DEFAULT_MIN_RADIUS_M,
    degenerate_path_rule: str = DEFAULT_DEGENERATE_PATH_RULE,
) -> int:
    subs_out, lines_out = _output_paths(output_dir)
    artifacts = _artifacts(
        start_year,
        (subs_out, lines_out),
        end_year=end_year,
        buffer_rule=buffer_rule,
        min_radius_m=min_radius_m,
        degenerate_path_rule=degenerate_path_rule,
    )
    if not force and artifacts.is_current():
        log.info("outputs current from dependency manifest")
        return 0

    torn = _clean_tracks(
        load_tornado_tracks(),
        start_year=start_year,
        end_year=end_year,
        buffer_rule=buffer_rule,
        min_radius_m=min_radius_m,
        degenerate_path_rule=degenerate_path_rule,
    )
    n_years = _catalog_years(torn, start_year=start_year, end_year=end_year)

    nodes = load_nodes().to_crs(METRIC_CRS)
    if not nodes.index.is_unique:
        duplicated = int(nodes.index.duplicated().sum())
        raise ValueError(
            f"network nodes have {duplicated} duplicate index values. Distinct "
            "sampling nodes would collapse in affected_node_count"
        )
    subs = load_subs().to_crs(METRIC_CRS)
    lines = load_lines()

    track_fields = torn[["event_id", "mag", "yr", "geometry"]]
    nodes_torn = gpd.sjoin(
        nodes[["line_id", "geometry"]],
        track_fields,
        how="left",
        predicate="intersects",
    )
    subs_join = gpd.sjoin(
        subs,
        track_fields,
        how="left",
        predicate="intersects",
    )

    node_hits = _hit_agg(nodes_torn, n_years=n_years, by_line=True)
    sub_hits = _hit_agg(subs_join, n_years=n_years, by_line=False)

    lines_torn = lines.copy()
    lines_torn["line_id"] = lines_torn.index.astype(int)
    lines_torn = lines_torn.join(node_hits, on="line_id")
    lines_torn["rate_basis"] = LINE_RATE_BASIS

    subs_torn = subs.join(sub_hits)
    subs_torn["rate_basis"] = SUB_RATE_BASIS

    subs_out.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_parquet(subs_torn, subs_out)
    atomic_write_parquet(lines_torn, lines_out)
    artifacts.write_manifest()

    lines_ok = lines_torn.dropna(subset=["annual_ef2plus_rate"])
    subs_ok = subs_torn.dropna(subset=["annual_ef2plus_rate"])

    p95_line = lines_ok["annual_ef2plus_rate"].quantile(0.95)
    p95_sub = subs_ok["annual_ef2plus_rate"].quantile(0.95)

    log.info(
        "tornado events %d-%d: %d events, %d declared catalogue years",
        start_year,
        end_year,
        len(torn),
        n_years,
    )
    log.info(
        "line hotspots: %d (>=%.4f EF2+/yr); sub hotspots: %d (>=%.4f EF2+/yr)",
        int((lines_ok["annual_ef2plus_rate"] >= p95_line).sum()),
        p95_line,
        int((subs_ok["annual_ef2plus_rate"] >= p95_sub).sum()),
        p95_sub,
    )
    log.info("wrote %s, %s", subs_out, lines_out)
    return 0


def cli() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-year", type=int, default=DEFAULT_START_YEAR)
    ap.add_argument("--end-year", type=int, default=DEFAULT_END_YEAR)
    ap.add_argument("--force", action="store_true")
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="write outputs and manifest here instead of the default hotspot directory",
    )
    ap.add_argument("--buffer-rule", choices=sorted(BUFFER_RULES), default=DEFAULT_BUFFER_RULE)
    ap.add_argument("--min-radius-m", type=float, default=DEFAULT_MIN_RADIUS_M)
    ap.add_argument(
        "--degenerate-path-rule",
        choices=DEGENERATE_PATH_RULES,
        default=DEFAULT_DEGENERATE_PATH_RULE,
    )
    a = ap.parse_args()
    sys.exit(
        main(
            start_year=a.start_year,
            end_year=a.end_year,
            force=a.force,
            output_dir=a.output_dir,
            buffer_rule=a.buffer_rule,
            min_radius_m=a.min_radius_m,
            degenerate_path_rule=a.degenerate_path_rule,
        )
    )


if __name__ == "__main__":
    cli()
