# Role: verify geographic coordinates of display rasters
# Author: Dennies Bor
# Description: checks that display resolution limits preserve the raster footprint.

import numpy as np
import rasterio

import viz.multihazard_combined as exposure


def test_display_raster_limit_preserves_its_geographic_footprint(tmp_path, monkeypatch):
    path = tmp_path / "source.tif"
    with rasterio.open(path, "w", driver="GTiff", width=100, height=80,
                       count=1, dtype="float32", crs="EPSG:4326",
                       transform=rasterio.transform.from_bounds(-100, 30, -90, 38, 100, 80),
                       nodata=-9999) as target:
        target.write(np.ones((80, 100), dtype="float32"), 1)
    _, full_extent, full_transform, full_shape = exposure._warp_raster(path, scale=1)
    monkeypatch.setattr(exposure, "RASTER_DISPLAY_PIXELS", 20)
    data, extent, transform, shape = exposure._warp_raster(path, scale=1)
    assert max(shape) <= 20
    assert extent == full_extent
    np.testing.assert_allclose(
        rasterio.transform.array_bounds(*shape, transform),
        rasterio.transform.array_bounds(*full_shape, full_transform),
    )
    np.testing.assert_allclose(data[np.isfinite(data)], 1.0)
