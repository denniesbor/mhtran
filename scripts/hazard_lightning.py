# scripts/hazard_lightning.py
# Role: compute lightning exposure on the preprocessed power network
# Author: Dennies Bor
# Description: converts LIS/OTD monthly flash-rate climatology to annual flashes/km2/yr,
#              samples subs and nodes, aggregates to lines, and writes hotspots.

from __future__ import annotations

import argparse
import sys

import numpy as np
import rasterio
import xarray as xr
from rasterio.transform import from_origin

from configs import HAZARDS_DIR, HOTSPOTS_DIR, NETWORK_DIR, WGS84, get_logger
from utils import (
    DAYS_PER_YEAR,
    ArtifactSet,
    atomic_output_path,
    atomic_write_parquet,
    aggregate_to_lines,
    load_lightning_climo,
    load_lines,
    load_nodes,
    load_subs,
    sample_raster_at_points,
)

log = get_logger("hazard_lightning")

SUBS_OUT = HOTSPOTS_DIR / "subs_lightning.parquet"
LINES_OUT = HOTSPOTS_DIR / "lines_lightning.parquet"
RASTER_OUT = HOTSPOTS_DIR / "lightning_annual_rate_4326.tif"

LTNG_VAR = "HRMC_COM_FR"
LTNG_COL = "ltng_rate"
LTNG_NODATA = -9999.0


def _artifacts() -> ArtifactSet:
    return ArtifactSet.for_module(
        __file__,
        outputs=(SUBS_OUT, LINES_OUT, RASTER_OUT),
        dependencies=(NETWORK_DIR, HAZARDS_DIR / "lightning"),
        parameters={"days_per_year": DAYS_PER_YEAR},
    )


def _coord_name(obj, names: tuple[str, ...]) -> str:
    """Return the first matching coord/dim name."""
    for name in names:
        if name in obj.coords or name in obj.dims:
            return name
    raise ValueError(f"none of these coordinates found: {names}")


def _mask_fill_values(da: xr.DataArray) -> xr.DataArray:
    """Mask NetCDF fill values before averaging."""
    out = da

    for src in (da.attrs, da.encoding):
        for key in ("_FillValue", "missing_value"):
            if key in src and src[key] is not None:
                out = out.where(out != float(src[key]))

    return out


def _annual_flash_rate(ds: xr.Dataset) -> xr.DataArray:
    """Return annual flashes/km2/yr from monthly count/km2/day climatology."""
    if LTNG_VAR not in ds.data_vars:
        raise ValueError(
            f"{LTNG_VAR} not found, available variables: {list(ds.data_vars)}"
        )

    da = _mask_fill_values(ds[LTNG_VAR])
    lat_name = _coord_name(da, ("lat", "latitude", "Latitude", "LAT"))
    lon_name = _coord_name(da, ("lon", "longitude", "Longitude", "LON"))

    if "Month" not in da.dims:
        raise ValueError(f"{LTNG_VAR} missing Month dimension")

    da = da.mean(dim="Month", skipna=True) * DAYS_PER_YEAR

    extra_dims = [d for d in da.dims if d not in {lat_name, lon_name}]
    if extra_dims:
        raise ValueError(f"{LTNG_VAR} still has non-spatial dims: {extra_dims}")

    da.name = LTNG_COL
    da.attrs["units"] = "flashes/km2/yr"
    return da


def _raster_grid(da: xr.DataArray):
    """Return north-up EPSG:4326 raster data and transform."""
    lat_name = _coord_name(da, ("lat", "latitude", "Latitude", "LAT"))
    lon_name = _coord_name(da, ("lon", "longitude", "Longitude", "LON"))

    data = da.transpose(lat_name, lon_name).to_numpy().astype(float)
    lat = da[lat_name].to_numpy().astype(float)
    lon = da[lon_name].to_numpy().astype(float)

    if np.nanmax(lon) > 180:
        lon = np.where(lon > 180, lon - 360, lon)
        x_order = np.argsort(lon)
        lon = lon[x_order]
        data = data[:, x_order]

    y_order = np.argsort(lat)[::-1]
    lat = lat[y_order]
    data = data[y_order, :]

    dx = float(np.nanmedian(np.diff(np.sort(lon))))
    dy = float(np.nanmedian(np.diff(np.sort(lat))))

    transform = from_origin(
        float(np.nanmin(lon) - dx / 2),
        float(np.nanmax(lat) + dy / 2),
        dx,
        dy,
    )

    return data, transform


def _write_lightning_raster() -> None:
    """Write annual lightning flash-rate GeoTIFF used by sampling and viz."""
    ds = xr.open_dataset(load_lightning_climo(), decode_times=False)
    da = _annual_flash_rate(ds)
    data, transform = _raster_grid(da)

    HOTSPOTS_DIR.mkdir(parents=True, exist_ok=True)

    out = np.where(np.isfinite(data), data, LTNG_NODATA).astype("float32")
    with atomic_output_path(RASTER_OUT) as temporary_path:
        with rasterio.open(
            temporary_path,
            "w",
            driver="GTiff",
            height=out.shape[0],
            width=out.shape[1],
            count=1,
            dtype="float32",
            crs=WGS84,
            transform=transform,
            nodata=LTNG_NODATA,
            compress="deflate",
        ) as dst:
            dst.write(out, 1)

    log.info(
        "wrote %s, range %.3f to %.3f flashes/km2/yr",
        RASTER_OUT.name,
        float(np.nanmin(data)),
        float(np.nanmax(data)),
    )


def main(*, force: bool = False) -> int:
    artifacts = _artifacts()
    if not force and artifacts.is_current():
        log.info("outputs current from dependency manifest")
        return 0

    _write_lightning_raster()

    subs = load_subs().to_crs(WGS84)
    nodes = load_nodes().to_crs(WGS84)
    lines = load_lines()

    subs_ltng = sample_raster_at_points(
        subs,
        RASTER_OUT,
        LTNG_COL,
        nodata=LTNG_NODATA,
    )
    nodes_ltng = sample_raster_at_points(
        nodes,
        RASTER_OUT,
        LTNG_COL,
        nodata=LTNG_NODATA,
    )

    subs_ltng[LTNG_COL] = subs_ltng[LTNG_COL].clip(lower=0)
    nodes_ltng[LTNG_COL] = nodes_ltng[LTNG_COL].clip(lower=0)

    line_ltng = aggregate_to_lines(nodes_ltng, LTNG_COL, prefix="ltng")
    lines_ltng = lines.copy()
    lines_ltng["line_id"] = lines_ltng.index.astype(int)
    lines_ltng = lines_ltng.join(line_ltng, on="line_id")

    HOTSPOTS_DIR.mkdir(parents=True, exist_ok=True)
    atomic_write_parquet(subs_ltng, SUBS_OUT)
    atomic_write_parquet(lines_ltng, LINES_OUT)
    artifacts.write_manifest()

    p95_sub = subs_ltng[LTNG_COL].quantile(0.95)
    p95_line = lines_ltng["ltng_p95"].quantile(0.95)

    log.info(
        "lightning range (subs): %.3f - %.3f flashes/km2/yr",
        subs_ltng[LTNG_COL].min(),
        subs_ltng[LTNG_COL].max(),
    )
    log.info(
        "sub hotspots: %d (>=%.3f), line hotspots: %d (>=%.3f)",
        int((subs_ltng[LTNG_COL] >= p95_sub).sum()),
        p95_sub,
        int((lines_ltng["ltng_p95"] >= p95_line).sum()),
        p95_line,
    )
    log.info("wrote %s, %s", SUBS_OUT.name, LINES_OUT.name)
    return 0


def cli() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    sys.exit(main(force=ap.parse_args().force))


if __name__ == "__main__":
    cli()
