# Role: allocate source population to the exact transmission network
# Author: Dennies Bor
# Description: builds a complete Voronoi partition, conserves population per
#              source ZCTA, and records explicit mask and coincident site rules.

from __future__ import annotations

import argparse
import json
import pickle
from collections import Counter
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj
import rasterio
import shapely
from rasterio.features import rasterize
from rasterio.windows import Window
from scipy.spatial import cKDTree
from shapely.geometry import MultiPoint
from shapely.geometry import box

from configs import CSWIM_ECON_PKL
from configs import EQUAL_AREA_CRS
from configs import NETWORK_DIR
from configs import get_logger
from utils import ArtifactSet
from utils import atomic_write_json
from utils import atomic_write_parquet

log = get_logger(__name__)

POPULATION_SCHEMA_VERSION = "1.0.0"
METHODS = ("area", "developed_mask")


def load_population_source(path: Path, population_table_path: Path | None = None) -> gpd.GeoDataFrame:
    with path.open("rb") as stream:
        payload = pickle.load(stream)
    if not isinstance(payload, (tuple, list)) or len(payload) < 4:
        raise ValueError(f"{path}: expected socioeconomic tuple with a ZCTA table")
    source = validate_population_source(payload[3], str(path))
    source.attrs["imported_population_total_people"] = float(source["POP20"].sum())
    if population_table_path is not None:
        data = json.loads(population_table_path.read_text(encoding="utf-8"))
        if data.get("exceededTransferLimit") or "error" in data:
            raise ValueError(f"{population_table_path}: incomplete Census response")
        table = pd.DataFrame([feature["attributes"] for feature in data["features"]])
        if not {"GEOID", "POP100"}.issubset(table.columns) or table["GEOID"].duplicated().any():
            raise ValueError(f"{population_table_path}: expected unique Census GEOID and POP100")
        values = pd.to_numeric(table.set_index("GEOID")["POP100"], errors="coerce")
        expected = source["ZCTA"].map(values)
        if expected.isna().any() or not np.isfinite(expected).all() or expected.lt(0).any():
            raise ValueError(f"{population_table_path}: incomplete or invalid population for source ZCTAs")
        source.attrs["changed_population_zctas"] = int(source["POP20"].ne(expected).sum())
        source["POP20"] = expected.astype(float)
    return source


def validate_population_source(source: gpd.GeoDataFrame, label: str) -> gpd.GeoDataFrame:
    if not isinstance(source, gpd.GeoDataFrame) or source.crs is None:
        raise ValueError(f"{label}: source must have geographic geometry and a CRS")
    missing = sorted({"ZCTA", "POP20", "geometry"} - set(source.columns))
    if missing:
        raise ValueError(f"{label}: source missing fields {missing}")
    source = source[["ZCTA", "POP20", "geometry"]].copy()
    codes = pd.to_numeric(source["ZCTA"], errors="coerce")
    if codes.isna().any() or not ((codes >= 1) & (codes <= 99999) & (codes % 1 == 0)).all():
        raise ValueError(f"{label}: invalid ZCTA identifiers")
    source["ZCTA"] = codes.astype(int).astype(str).str.zfill(5)
    if source["ZCTA"].duplicated().any():
        raise ValueError(f"{label}: duplicate ZCTA identifiers")
    population = pd.to_numeric(source["POP20"], errors="coerce")
    boolean = source["POP20"].map(lambda value: isinstance(value, (bool, np.bool_)))
    if (population.isna() | ~np.isfinite(population) | (population < 0) | boolean).any():
        raise ValueError(f"{label}: POP20 requires finite nonnegative values without missing cells")
    source["POP20"] = population.astype(float)
    _validate_geometry(source, label, {"Polygon", "MultiPolygon"})
    return source.sort_values("ZCTA").reset_index(drop=True)


def _validate_geometry(frame: gpd.GeoDataFrame, label: str, kinds: set[str]) -> None:
    if frame.empty or frame.geometry.isna().any() or frame.geometry.is_empty.any():
        raise ValueError(f"{label}: missing or empty geometry")
    if not frame.geometry.is_valid.all() or not frame.geom_type.isin(kinds).all():
        raise ValueError(f"{label}: invalid geometry or unexpected geometry type")
    if not np.isfinite(frame.total_bounds).all():
        raise ValueError(f"{label}: nonfinite coordinates")


def build_service_areas(
    substations: gpd.GeoDataFrame,
    source: gpd.GeoDataFrame,
    *,
    coincident_policy: str,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    if coincident_policy not in {"error", "equal_share"}:
        raise ValueError(f"unsupported coincident site policy: {coincident_policy}")
    if substations.crs is None or "SS_ID" not in substations:
        raise ValueError("substations require SS_ID and a CRS")
    members = substations[["SS_ID", "geometry"]].copy()
    if members["SS_ID"].isna().any():
        raise ValueError("substations contain missing SS_ID")
    members["SS_ID"] = members["SS_ID"].astype(str)
    if members["SS_ID"].duplicated().any() or members["SS_ID"].str.strip().eq("").any():
        raise ValueError("substations require unique nonempty SS_ID")
    _validate_geometry(members, "substations", {"Point"})
    members = members.to_crs(EQUAL_AREA_CRS).sort_values("SS_ID").reset_index(drop=True)
    members["site_x_m"] = members.geometry.x
    members["site_y_m"] = members.geometry.y
    coordinates = ["site_x_m", "site_y_m"]
    grouped = members.groupby(coordinates, as_index=False).agg(
        site_id=("SS_ID", "min"), site_asset_count=("SS_ID", "size"),
    )
    if coincident_policy == "error" and grouped["site_asset_count"].gt(1).any():
        raise ValueError("coincident substation sites require an explicit sharing rule")
    members = members.merge(grouped, on=coordinates, validate="many_to_one")
    sites = members.drop_duplicates("site_id").sort_values("site_id").reset_index(drop=True)
    projected_source = source.to_crs(EQUAL_AREA_CRS)
    bounds = np.vstack([sites.total_bounds, projected_source.total_bounds])
    domain = box(bounds[:, 0].min(), bounds[:, 1].min(), bounds[:, 2].max(), bounds[:, 3].max())
    if len(sites) == 1:
        geometries = [domain]
    else:
        diagram = shapely.voronoi_polygons(MultiPoint(sites.geometry.tolist()), extend_to=domain)
        geometries = [geometry.intersection(domain) for geometry in shapely.get_parts(diagram)]
    cells = gpd.GeoDataFrame(geometry=geometries, crs=sites.crs)
    owners = sites.sjoin(cells, how="left", predicate="covered_by")
    if owners["index_right"].isna().any() or owners["site_id"].duplicated().any():
        raise ValueError("Voronoi cells do not identify exactly one owner per site")
    if owners["index_right"].duplicated().any() or len(owners) != len(cells):
        raise ValueError("Voronoi cells and sites are not in one to one correspondence")
    areas = cells.merge(
        owners[["site_id", "site_asset_count", *coordinates, "index_right"]],
        left_index=True, right_on="index_right", validate="one_to_one",
    ).drop(columns="index_right").sort_values("site_id").reset_index(drop=True)
    if not np.isclose(areas.area.sum(), domain.area, rtol=1e-10, atol=1e-5):
        raise ValueError("Voronoi partition does not conserve the geographic domain")
    return areas, members


def area_weights(source: gpd.GeoDataFrame, areas: gpd.GeoDataFrame) -> pd.DataFrame:
    source = source.to_crs(areas.crs).reset_index(drop=True)
    source_position, site_position = areas.sindex.query(source.geometry, predicate="intersects")
    pieces = []
    for start in range(0, len(source_position), 2048):
        selected = slice(start, start + 2048)
        intersection = shapely.intersection(
            source.geometry.array.take(source_position[selected]),
            areas.geometry.array.take(site_position[selected]),
        )
        pieces.append(shapely.area(intersection))
    if not pieces:
        raise ValueError("population source has no overlap with service areas")
    overlap = np.concatenate(pieces)
    positive = overlap > 0
    weights = pd.DataFrame({
        "ZCTA": source["ZCTA"].to_numpy()[source_position[positive]],
        "site_id": areas["site_id"].to_numpy()[site_position[positive]],
        "overlap_area_m2": overlap[positive],
    })
    covered = weights.groupby("ZCTA")["overlap_area_m2"].sum().reindex(source["ZCTA"])
    if not np.allclose(covered, source.area, rtol=1e-9, atol=1e-3):
        raise ValueError("service areas leave a source gap or count source area twice")
    weights["weight"] = weights["overlap_area_m2"] / weights["ZCTA"].map(
        pd.Series(source.area.to_numpy(), index=source["ZCTA"])
    )
    return weights


def mask_weights(
    source: gpd.GeoDataFrame,
    areas: gpd.GeoDataFrame,
    benchmark: pd.DataFrame,
    mask_path: Path,
    *,
    unsupported_policy: str,
    block_size: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if unsupported_policy not in {"error", "area"}:
        raise ValueError(f"unsupported ZCTA policy: {unsupported_policy}")
    if block_size < 1:
        raise ValueError("raster block size must be positive")
    counts: Counter = Counter()
    tree = cKDTree(areas[["site_x_m", "site_y_m"]].to_numpy())
    site_count = len(areas)
    with rasterio.open(mask_path) as raster:
        if raster.crs is None or raster.transform.b != 0 or raster.transform.d != 0:
            raise ValueError(f"{mask_path}: expected a north up raster with a CRS")
        projected = source.to_crs(raster.crs).reset_index(drop=True)
        transform_points = pyproj.Transformer.from_crs(raster.crs, areas.crs, always_xy=True)
        n_rows = (raster.height + block_size - 1) // block_size
        n_cols = (raster.width + block_size - 1) // block_size
        for row_block in range(n_rows):
            for col_block in range(n_cols):
                window = Window(col_block * block_size, row_block * block_size,
                                min(block_size, raster.width - col_block * block_size),
                                min(block_size, raster.height - row_block * block_size))
                data = raster.read(1, window=window, masked=True)
                valid = ~np.ma.getmaskarray(data)
                if ((~np.isin(data.data, [0, 1])) & valid).any():
                    raise ValueError(f"{mask_path}: expected binary values 0 and 1 with explicit nodata")
                eligible = valid & (data.data == 1)
                if not eligible.any():
                    continue
                transform = raster.window_transform(window)
                boundary = box(*rasterio.windows.bounds(window, raster.transform))
                selected = np.sort(projected.sindex.query(boundary, predicate="intersects"))
                if not len(selected):
                    continue
                labels = rasterize(
                    [(projected.geometry.iloc[int(index)], int(index) + 1) for index in selected],
                    out_shape=data.shape, transform=transform, fill=0,
                    dtype="int32", all_touched=False, skip_invalid=False,
                )
                rows, cols = np.nonzero(eligible & (labels > 0))
                if not len(rows):
                    continue
                x = transform.c + (cols + 0.5) * transform.a
                y = transform.f + (rows + 0.5) * transform.e
                x, y = transform_points.transform(x.tolist(), y.tolist())
                nearest = _nearest_sites(tree, np.column_stack([x, y]), site_count)
                packed = (labels[rows, cols].astype(np.int64) - 1) * site_count + nearest
                keys, frequencies = np.unique(packed, return_counts=True)
                counts.update(dict(zip(keys.tolist(), frequencies.tolist(), strict=True)))
            if row_block % 4 == 0 or row_block == n_rows - 1:
                log.info("population mask: completed row block %s of %s", row_block + 1, n_rows)
    keys = np.array(list(counts), dtype=np.int64)
    frequencies = np.array(list(counts.values()), dtype=np.int64)
    source_positions = keys // site_count
    assigned = pd.DataFrame({
        "ZCTA": source["ZCTA"].to_numpy()[source_positions],
        "site_id": areas["site_id"].to_numpy()[keys % site_count],
        "eligible_pixel_count": frequencies,
    })
    pixel_counts = assigned.groupby("ZCTA")["eligible_pixel_count"].sum()
    balance = source[["ZCTA", "POP20"]].copy()
    balance["eligible_pixel_count"] = pixel_counts.reindex(balance["ZCTA"], fill_value=0).to_numpy(dtype=np.int64)
    unsupported = balance["eligible_pixel_count"].eq(0)
    positive_unsupported = unsupported & balance["POP20"].gt(0)
    if unsupported_policy == "error" and positive_unsupported.any():
        raise ValueError(
            f"{mask_path}: {int(positive_unsupported.sum())} populated ZCTAs have no eligible pixels"
        )
    assigned["weight"] = assigned["eligible_pixel_count"] / assigned["ZCTA"].map(pixel_counts)
    fallback = benchmark[benchmark["ZCTA"].isin(balance.loc[unsupported, "ZCTA"])]
    weights = pd.concat([assigned, fallback], ignore_index=True)
    balance["allocation_basis"] = np.where(unsupported, "area_without_mask_support", "developed_mask")
    return weights, balance


def _nearest_sites(tree: cKDTree, points: np.ndarray, site_count: int) -> np.ndarray:
    if site_count == 1:
        return np.zeros(len(points), dtype=int)
    distance, nearest = tree.query(points, k=2, workers=1)
    selected = nearest[:, 0].copy()
    for position in np.flatnonzero(distance[:, 0] == distance[:, 1]):
        candidates = tree.query_ball_point(points[position], np.nextafter(distance[position, 0], np.inf))
        selected[position] = min(candidates)
    return selected


def allocate_population(
    substations: gpd.GeoDataFrame,
    source: gpd.GeoDataFrame,
    *,
    method: str,
    coincident_policy: str,
    unsupported_policy: str,
    outside_source_policy: str = "error",
    mask_path: Path | None = None,
    block_size: int = 2048,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, pd.DataFrame, pd.DataFrame]:
    if method not in METHODS:
        raise ValueError(f"unsupported population allocation method: {method}")
    if outside_source_policy not in {"error", "retain_null"}:
        raise ValueError(f"unsupported outside source policy: {outside_source_policy}")
    source = validate_population_source(source, "population source")
    areas, members = build_service_areas(substations, source, coincident_policy=coincident_policy)
    log.info("population allocation: %s assets at %s sites", len(members), len(areas))
    benchmark = area_weights(source, areas)
    source_sites = set(benchmark["site_id"])
    supported = areas["site_id"].isin(source_sites)
    if not supported.all() and outside_source_policy == "error":
        raise ValueError("a service area has no source geography, population remains unknown")
    if method == "developed_mask":
        if mask_path is None:
            raise ValueError("developed mask allocation requires an explicit raster")
        weights, balance = mask_weights(source, areas, benchmark, mask_path,
                                        unsupported_policy=unsupported_policy, block_size=block_size)
    else:
        if mask_path is not None:
            raise ValueError("area allocation does not consume a raster")
        weights = benchmark
        balance = source[["ZCTA", "POP20"]].copy()
        balance["allocation_basis"] = "area"
    sums = weights.groupby("ZCTA")["weight"].sum().reindex(source["ZCTA"])
    if not np.allclose(sums, 1.0, rtol=1e-9, atol=1e-10):
        raise ValueError("population weights do not conserve each source ZCTA")
    weights["allocated_population_people"] = weights["weight"] * weights["ZCTA"].map(
        source.set_index("ZCTA")["POP20"]
    )
    balance["allocated_population_people"] = balance["ZCTA"].map(
        weights.groupby("ZCTA")["allocated_population_people"].sum()
    )
    site_population = weights.groupby("site_id")["allocated_population_people"].sum()
    # Source coverage was verified for every service area before computing zeros.
    areas["population_people"] = site_population.reindex(areas["site_id"], fill_value=0.0).to_numpy()
    areas["source_geometry_supported"] = supported
    areas.loc[~supported, "population_people"] = np.nan
    allocated = members.merge(areas[["site_id", "population_people", "source_geometry_supported"]], on="site_id", validate="many_to_one")
    allocated["POP20"] = allocated["population_people"] / allocated["site_asset_count"]
    total = float(source["POP20"].sum())
    if not np.isclose(allocated["POP20"].sum(), total, rtol=1e-12, atol=1e-6):
        raise ValueError("substation population does not conserve the source total")
    allocated["schema_version"] = POPULATION_SCHEMA_VERSION
    allocated["allocation_method"] = method
    allocated["coincident_site_policy"] = coincident_policy
    allocated["source_population_total_people"] = total
    allocated["scientific_status"] = "modeled_population_allocation"
    return allocated.sort_values("SS_ID"), areas, balance, weights


def main(
    *,
    output_dir: Path,
    method: str,
    coincident_policy: str,
    unsupported_policy: str,
    outside_source_policy: str = "error",
    network_path: Path = NETWORK_DIR / "subs.parquet",
    source_path: Path = CSWIM_ECON_PKL,
    population_table_path: Path | None = None,
    mask_path: Path | None = None,
    block_size: int = 2048,
    force: bool = False,
) -> int:
    outputs = tuple(output_dir / name for name in (
        "substation_population.parquet", "service_areas.parquet",
        "zcta_population_balance.parquet", "source_site_weights.parquet", "population_report.json",
    ))
    artifacts = ArtifactSet.for_module(
        __file__, outputs=outputs,
        dependencies=(network_path, source_path, *((mask_path,) if mask_path is not None else ()),
                      *((population_table_path,) if population_table_path is not None else ())),
        parameters={"method": method, "coincident_site_policy": coincident_policy,
                    "unsupported_zcta_policy": unsupported_policy, "crs": str(EQUAL_AREA_CRS),
                    "outside_source_policy": outside_source_policy,
                    "block_size": block_size, "mask_pixel_rule": "value_1_center_nodata_excluded",
                    "nearest_distance_tie_policy": "lexicographic_site_id",
                    "shapely": shapely.__version__, "geos": shapely.geos_version_string,
                    "pyproj": pyproj.__version__, "schema_version": POPULATION_SCHEMA_VERSION},
    )
    if not force and artifacts.is_current():
        log.info("population allocation current from dependency manifest")
        return 0
    source = load_population_source(source_path) if population_table_path is None else load_population_source(source_path, population_table_path)
    allocated, areas, balance, weights = allocate_population(
        gpd.read_parquet(network_path), source, method=method,
        coincident_policy=coincident_policy, unsupported_policy=unsupported_policy,
        mask_path=mask_path, block_size=block_size,
        outside_source_policy=outside_source_policy,
    )
    fallback = balance["allocation_basis"].eq("area_without_mask_support")
    report = {
        "status": "computed", "method": method,
        "assets": len(allocated), "unique_sites": len(areas),
        "coincident_extra_assets": len(allocated) - len(areas),
        "coincident_site_policy": coincident_policy,
        "outside_source_policy": outside_source_policy,
        "assets_without_source_geography": int(allocated["POP20"].isna().sum()),
        "population_asset_coverage_fraction": float(allocated["POP20"].notna().mean()),
        "population_table": str(population_table_path) if population_table_path is not None else "imported_socioeconomic_table",
        "source_corrections": dict(source.attrs),
        "source_zctas": len(source), "source_population_people": float(source["POP20"].sum()),
        "allocated_population_people": float(allocated["POP20"].sum()),
        "maximum_zcta_population_error_people": float((balance["allocated_population_people"] - balance["POP20"]).abs().max()),
        "zctas_using_area_without_mask_support": int(fallback.sum()),
        "population_using_area_without_mask_support_people": float(balance.loc[fallback, "POP20"].sum()),
        "zero_population_asset_count": int(allocated["POP20"].eq(0).sum()),
        "limitations": ["Voronoi cells are modeled service areas, not observed utility territories.",
                        "Equal shares at coincident sites do not establish their actual load shares.",
                        "Areal fallback and mask resolution require scientific review before promotion."],
    }
    for frame, path in zip((allocated, areas, balance, weights), outputs[:4], strict=True):
        atomic_write_parquet(frame, path)
    atomic_write_json(report, outputs[4])
    artifacts.write_manifest()
    log.info("population allocation: %s people across %s assets", report["allocated_population_people"], len(allocated))
    return 0


def cli() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--coincident-policy", choices=("error", "equal_share"), required=True)
    parser.add_argument("--unsupported-policy", choices=("error", "area"), required=True)
    parser.add_argument("--outside-source-policy", choices=("error", "retain_null"), required=True)
    parser.add_argument("--network", type=Path, default=NETWORK_DIR / "subs.parquet")
    parser.add_argument("--source", type=Path, default=CSWIM_ECON_PKL)
    parser.add_argument("--population-table", type=Path)
    parser.add_argument("--mask", type=Path)
    parser.add_argument("--block-size", type=int, default=2048)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    raise SystemExit(main(output_dir=args.output_dir, method=args.method,
                          coincident_policy=args.coincident_policy, unsupported_policy=args.unsupported_policy,
                          network_path=args.network, source_path=args.source, mask_path=args.mask,
                          population_table_path=args.population_table, outside_source_policy=args.outside_source_policy,
                          block_size=args.block_size, force=args.force))


if __name__ == "__main__":
    cli()
