# utils/fragility.py
# Role: fragility parameters, EDR compute functions, and hazard configuration
# Author: Dennies Bor
# Description: FRAGILITY dict (PNNL-33587 / literature lognormal parameters),
#              pure EDR functions, and HAZARD_CONFIG mapping each hazard to its
#              hotspot parquet stems and intensity-measure columns.
#              Imported by scripts/fragility.py and viz/fragility_curves.py.

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from .risk import EARTHQUAKE_PGA_LEVELS_G
from .risk import FLOOD_RETURN_PERIODS_YEARS
from .risk import earthquake_line_rate_column
from .risk import earthquake_pga_rate_column
from .risk import flood_depth_column
from .risk import flood_line_depth_column
from .risk import return_period_to_annual_exceedance_rate

THRESHOLD = 0.50

FRAGILITY: dict[tuple[str, str], dict] = {
    # EARTHQUAKE (PGA in g)
    ('sub_lv', 'earthquake'): {
        'im': 'pga_g', 'type': 'lognormal', 'source': 'HAZUS-MH via PNNL-33587',
        'states': ['Slight', 'Moderate', 'Extensive', 'Complete'],
        'theta': [0.15, 0.25, 0.35, 0.70], 'beta': [0.70, 0.65, 0.65, 0.55],
        'dr':    [0.05, 0.20, 0.50, 1.00],
    },
    ('sub_mv', 'earthquake'): {
        'im': 'pga_g', 'type': 'lognormal', 'source': 'HAZUS-MH via PNNL-33587',
        'states': ['Slight', 'Moderate', 'Extensive', 'Complete'],
        'theta': [0.15, 0.25, 0.35, 0.70], 'beta': [0.60, 0.60, 0.55, 0.50],
        'dr':    [0.05, 0.20, 0.50, 1.00],
    },
    ('sub_hv', 'earthquake'): {
        'im': 'pga_g', 'type': 'lognormal', 'source': 'HAZUS-MH via PNNL-33587',
        'states': ['Slight', 'Moderate', 'Extensive', 'Complete'],
        'theta': [0.11, 0.15, 0.20, 0.47], 'beta': [0.50, 0.50, 0.50, 0.50],
        'dr':    [0.05, 0.20, 0.50, 1.00],
    },
    ('line', 'earthquake'): {
        'im': 'pga_g', 'type': 'lognormal', 'source': 'HAZUS-MH via PNNL-33587',
        'states': ['Slight', 'Moderate', 'Extensive', 'Complete'],
        'theta': [0.28, 0.40, 0.72, 0.88], 'beta': [0.30, 0.30, 0.30, 0.30],
        'dr':    [0.05, 0.20, 0.50, 1.00],
    },
    # FLOOD (depth in m)
    ('sub_lv', 'flood'): {
        'im': 'flood_depth_m', 'type': 'lognormal', 'source': 'Sanchez-Munoz 2020 / PNNL-33587',
        'states': ['Slight', 'Moderate', 'Extensive', 'Complete'],
        'theta': [0.2, 0.5, 1.0, 2.0], 'beta': [0.40, 0.40, 0.40, 0.40],
        'dr':    [0.05, 0.20, 0.50, 1.00],
    },
    ('sub_mv', 'flood'): {
        'im': 'flood_depth_m', 'type': 'lognormal', 'source': 'Sanchez-Munoz 2020 / PNNL-33587',
        'states': ['Slight', 'Moderate', 'Extensive', 'Complete'],
        'theta': [0.3, 0.7, 1.2, 2.5], 'beta': [0.40, 0.40, 0.40, 0.40],
        'dr':    [0.05, 0.20, 0.50, 1.00],
    },
    ('sub_hv', 'flood'): {
        'im': 'flood_depth_m', 'type': 'lognormal', 'source': 'Sanchez-Munoz 2020 / PNNL-33587',
        'states': ['Slight', 'Moderate', 'Extensive', 'Complete'],
        'theta': [0.5, 1.0, 1.5, 3.0], 'beta': [0.40, 0.40, 0.40, 0.40],
        'dr':    [0.05, 0.20, 0.50, 1.00],
    },
    ('line', 'flood'): {
        'im': 'flood_depth_m', 'type': 'scenario', 'source': 'Karagiannis 2017 / HAZUS',
        'states': ['Complete'], 'theta': [5.0], 'beta': [0.50], 'dr': [1.00],
    },
    # HURRICANE (wind in m/s)
    ('sub_lv', 'hurricane'): {
        'im': 'wind_ms', 'type': 'lognormal', 'source': 'Scenario (HAZUS-MH4/Watson 2020)',
        'states': ['Slight', 'Moderate', 'Extensive', 'Complete'],
        'theta': [25, 35, 45, 58], 'beta': [0.25, 0.25, 0.25, 0.25],
        'dr':    [0.05, 0.20, 0.50, 1.00],
    },
    ('sub_mv', 'hurricane'): {
        'im': 'wind_ms', 'type': 'lognormal', 'source': 'Scenario (HAZUS-MH4/Watson 2020)',
        'states': ['Slight', 'Moderate', 'Extensive', 'Complete'],
        'theta': [28, 38, 50, 62], 'beta': [0.25, 0.25, 0.25, 0.25],
        'dr':    [0.05, 0.20, 0.50, 1.00],
    },
    ('sub_hv', 'hurricane'): {
        'im': 'wind_ms', 'type': 'lognormal', 'source': 'Scenario (HAZUS-MH4/Watson 2020)',
        'states': ['Slight', 'Moderate', 'Extensive', 'Complete'],
        'theta': [30, 42, 55, 67], 'beta': [0.25, 0.25, 0.25, 0.25],
        'dr':    [0.05, 0.20, 0.50, 1.00],
    },
    ('line', 'hurricane'): {
        'im': 'wind_ms', 'type': 'lognormal', 'source': 'Huang et al. 2018 / PNNL-33587',
        'states': ['Slight', 'Moderate', 'Extensive', 'Complete'],
        'theta': [28, 35, 48, 60], 'beta': [0.20, 0.20, 0.20, 0.20],
        'dr':    [0.05, 0.20, 0.50, 1.00],
    },
    # TC WIND / STRAIGHT-LINE WIND (wind in m/s, 100-yr RP)
    ('sub_lv', 'wind'): {
        'im': 'wind_ms', 'type': 'lognormal', 'source': 'Scenario (HAZUS-MH4/Watson 2020)',
        'states': ['Slight', 'Moderate', 'Extensive', 'Complete'],
        'theta': [25, 35, 45, 58], 'beta': [0.25, 0.25, 0.25, 0.25],
        'dr':    [0.05, 0.20, 0.50, 1.00],
    },
    ('sub_mv', 'wind'): {
        'im': 'wind_ms', 'type': 'lognormal', 'source': 'Scenario (HAZUS-MH4/Watson 2020)',
        'states': ['Slight', 'Moderate', 'Extensive', 'Complete'],
        'theta': [28, 38, 50, 62], 'beta': [0.25, 0.25, 0.25, 0.25],
        'dr':    [0.05, 0.20, 0.50, 1.00],
    },
    ('sub_hv', 'wind'): {
        'im': 'wind_ms', 'type': 'lognormal', 'source': 'Scenario (HAZUS-MH4/Watson 2020)',
        'states': ['Slight', 'Moderate', 'Extensive', 'Complete'],
        'theta': [30, 42, 55, 67], 'beta': [0.25, 0.25, 0.25, 0.25],
        'dr':    [0.05, 0.20, 0.50, 1.00],
    },
    ('line', 'wind'): {
        'im': 'wind_ms', 'type': 'lognormal', 'source': 'Huang et al. 2018 / PNNL-33587',
        'states': ['Slight', 'Moderate', 'Extensive', 'Complete'],
        'theta': [28, 35, 48, 60], 'beta': [0.20, 0.20, 0.20, 0.20],
        'dr':    [0.05, 0.20, 0.50, 1.00],
    },
    # TORNADO (wind in m/s, EF-derived)
    ('sub_lv', 'tornado'): {
        'im': 'wind_ms', 'type': 'scenario', 'source': 'Scenario',
        'states': ['Complete'], 'theta': [60], 'beta': [0.3], 'dr': [1.0],
    },
    ('sub_mv', 'tornado'): {
        'im': 'wind_ms', 'type': 'scenario', 'source': 'Scenario',
        'states': ['Complete'], 'theta': [65], 'beta': [0.3], 'dr': [1.0],
    },
    ('sub_hv', 'tornado'): {
        'im': 'wind_ms', 'type': 'scenario', 'source': 'Scenario',
        'states': ['Complete'], 'theta': [70], 'beta': [0.3], 'dr': [1.0],
    },
    ('line', 'tornado'): {
        'im': 'wind_ms', 'type': 'scenario', 'source': 'Scenario',
        'states': ['Complete'], 'theta': [70], 'beta': [0.3], 'dr': [1.0],
    },
    # WILDFIRE (WHP index 0-18000)
    ('sub_lv', 'wildfire'): {
        'im': 'whp', 'type': 'scenario', 'source': 'USDA Dillon 2023 / Scenario',
        'states': ['Moderate'], 'theta': [10000], 'beta': [0.5], 'dr': [0.30],
    },
    ('sub_mv', 'wildfire'): {
        'im': 'whp', 'type': 'scenario', 'source': 'USDA Dillon 2023 / Scenario',
        'states': ['Moderate'], 'theta': [10000], 'beta': [0.5], 'dr': [0.30],
    },
    ('sub_hv', 'wildfire'): {
        'im': 'whp', 'type': 'scenario', 'source': 'USDA Dillon 2023 / Scenario',
        'states': ['Moderate'], 'theta': [10000], 'beta': [0.5], 'dr': [0.30],
    },
    ('line', 'wildfire'): {
        'im': 'whp', 'type': 'scenario', 'source': 'USDA Dillon 2023 / Scenario',
        'states': ['Moderate'], 'theta': [8000], 'beta': [0.5], 'dr': [0.20],
    },
    # HAIL (diameter in inches)
    ('sub_lv', 'hail'): {
        'im': 'hail_in', 'type': 'scenario', 'source': 'Scenario',
        'states': ['Slight'], 'theta': [1.5], 'beta': [0.4], 'dr': [0.05],
    },
    ('sub_mv', 'hail'): {
        'im': 'hail_in', 'type': 'scenario', 'source': 'Scenario',
        'states': ['Slight'], 'theta': [2.0], 'beta': [0.4], 'dr': [0.05],
    },
    ('sub_hv', 'hail'): {
        'im': 'hail_in', 'type': 'scenario', 'source': 'Scenario',
        'states': ['Slight'], 'theta': [2.5], 'beta': [0.4], 'dr': [0.05],
    },
    ('line', 'hail'): {
        'im': 'hail_in', 'type': 'scenario', 'source': 'Scenario',
        'states': ['Slight'], 'theta': [2.0], 'beta': [0.4], 'dr': [0.03],
    },
    # LIGHTNING (flashes/km2/yr)
    ('sub_lv', 'lightning'): {
        'im': 'flash_km2_yr', 'type': 'scenario', 'source': 'Scenario',
        'states': ['Moderate'], 'theta': [10], 'beta': [0.5], 'dr': [0.10],
    },
    ('sub_mv', 'lightning'): {
        'im': 'flash_km2_yr', 'type': 'scenario', 'source': 'Scenario',
        'states': ['Moderate'], 'theta': [10], 'beta': [0.5], 'dr': [0.10],
    },
    ('sub_hv', 'lightning'): {
        'im': 'flash_km2_yr', 'type': 'scenario', 'source': 'Scenario',
        'states': ['Moderate'], 'theta': [10], 'beta': [0.5], 'dr': [0.10],
    },
    ('line', 'lightning'): {
        'im': 'flash_km2_yr', 'type': 'scenario', 'source': 'Scenario',
        'states': ['Moderate'], 'theta': [10], 'beta': [0.5], 'dr': [0.05],
    },
    # LANDSLIDE (susceptibility 0-81)
    ('sub_lv', 'landslide'): {
        'im': 'landslide_suscept', 'type': 'scenario', 'source': 'USGS Belair 2024 / Scenario',
        'states': ['Complete'], 'theta': [60], 'beta': [0.5], 'dr': [1.00],
    },
    ('sub_mv', 'landslide'): {
        'im': 'landslide_suscept', 'type': 'scenario', 'source': 'USGS Belair 2024 / Scenario',
        'states': ['Complete'], 'theta': [60], 'beta': [0.5], 'dr': [1.00],
    },
    ('sub_hv', 'landslide'): {
        'im': 'landslide_suscept', 'type': 'scenario', 'source': 'USGS Belair 2024 / Scenario',
        'states': ['Complete'], 'theta': [60], 'beta': [0.5], 'dr': [1.00],
    },
    ('line', 'landslide'): {
        'im': 'landslide_suscept', 'type': 'scenario', 'source': 'USGS Belair 2024 / Scenario',
        'states': ['Complete'], 'theta': [50], 'beta': [0.5], 'dr': [0.80],
    },
    # FZG (SPIA index 0-5, 50-yr RP, discrete lookup per Coburn et al. 2024)
    ('sub_lv', 'fzg'): {
        'im': 'spi', 'type': 'lookup',
        'source': 'Coburn et al. 2024 / Sperry-Piltz Ice Accumulation index',
        'states': ['SPI1', 'SPI2', 'SPI3', 'SPI4', 'SPI5'],
        'dr_lookup': {0: 0.00, 1: 0.05, 2: 0.15, 3: 0.40, 4: 0.70, 5: 1.00},
    },
    ('sub_mv', 'fzg'): {
        'im': 'spi', 'type': 'lookup',
        'source': 'Coburn et al. 2024 / Sperry-Piltz Ice Accumulation index',
        'states': ['SPI1', 'SPI2', 'SPI3', 'SPI4', 'SPI5'],
        'dr_lookup': {0: 0.00, 1: 0.05, 2: 0.15, 3: 0.40, 4: 0.70, 5: 1.00},
    },
    ('sub_hv', 'fzg'): {
        'im': 'spi', 'type': 'lookup',
        'source': 'Coburn et al. 2024 / Sperry-Piltz Ice Accumulation index',
        'states': ['SPI1', 'SPI2', 'SPI3', 'SPI4', 'SPI5'],
        'dr_lookup': {0: 0.00, 1: 0.05, 2: 0.15, 3: 0.40, 4: 0.70, 5: 1.00},
    },
    ('line', 'fzg'): {
        'im': 'spi', 'type': 'lookup',
        'source': 'Coburn et al. 2024 / Sperry-Piltz Ice Accumulation index',
        'states': ['SPI1', 'SPI2', 'SPI3', 'SPI4', 'SPI5'],
        'dr_lookup': {0: 0.00, 1: 0.05, 2: 0.15, 3: 0.40, 4: 0.70, 5: 1.00},
    },
}

# EF rating to representative wind speed (m/s) mid-range per NOAA EF scale
_EF_TO_MS: dict[int, int] = {0: 29, 1: 38, 2: 50, 3: 62, 4: 74, 5: 89}

HAZARD_CONFIG: dict[str, dict] = {
    "earthquake": {
        "subs_file":    "subs_seismic",
        "lines_file":   "lines_seismic",
        "sub_im_col":   "pga_475",
        "line_im_col":  "sa_mean",
        "rate_col":     None,
        "im_transform": None,
        "curve_kind":   "rate_at_intensity",
        "sub_curve_points": tuple(
            (earthquake_pga_rate_column(level), level)
            for level in EARTHQUAKE_PGA_LEVELS_G
        ),
        "line_curve_points": tuple(
            (earthquake_line_rate_column(level), level)
            for level in EARTHQUAKE_PGA_LEVELS_G
        ),
    },
    "flood": {
        "subs_file":    "subs_flood",
        "lines_file":   "lines_flood",
        "sub_im_col":   "flood_depth_m",
        "line_im_col":  "flood_mean",
        "rate_col":     None,
        "im_transform": None,
        "curve_kind":   "intensity_at_rate",
        "sub_curve_points": tuple(
            (
                flood_depth_column(period),
                return_period_to_annual_exceedance_rate(period),
            )
            for period in FLOOD_RETURN_PERIODS_YEARS
        ),
        "line_curve_points": tuple(
            (
                flood_line_depth_column(period),
                return_period_to_annual_exceedance_rate(period),
            )
            for period in FLOOD_RETURN_PERIODS_YEARS
        ),
    },
    "landslide": {
        "subs_file":    "subs_landslide",
        "lines_file":   "lines_landslide",
        "sub_im_col":   "ls_susc",
        "line_im_col":  "ls_mean",
        "rate_col":     None,
        "im_transform": None,
    },
    "wildfire": {
        "subs_file":    "subs_wildfire",
        "lines_file":   "lines_wildfire",
        "sub_im_col":   "whp_cnt",
        "line_im_col":  "whp_mean",
        "rate_col":     None,
        "im_transform": None,
    },
    "lightning": {
        "subs_file":    "subs_lightning",
        "lines_file":   "lines_lightning",
        "sub_im_col":   "ltng_rate",
        "line_im_col":  "ltng_mean",
        "rate_col":     None,
        "im_transform": None,
    },
    "wind": {
        "subs_file":    "subs_wind",
        "lines_file":   "lines_wind",
        "sub_im_col":   "pe_1pct_maxwind_ms",
        "line_im_col":  "wind_mean",
        "rate_col":     None,
        "im_transform": None,
    },
    "hail": {
        "subs_file":    "subs_hail",
        "lines_file":   "lines_hail",
        "sub_im_col":   "hail_maxmag",
        "line_im_col":  "hail_maxmag_mean",
        "rate_col":     {"sub": "hail_rate", "line": "hail_rate_mean"},
        "im_transform": None,
    },
    "tornado": {
        "subs_file":    "subs_tornado",
        "lines_file":   "lines_tornado",
        "sub_im_col":   "max_mag",
        "line_im_col":  "max_mag",
        "rate_col":     {"sub": "annual_hit_rate", "line": "annual_hit_rate"},
        "im_transform": lambda x: _EF_TO_MS.get(int(x), 0),
    },
    "fzg": {
        "subs_file":    "subs_fzg",
        "lines_file":   "lines_fzg",
        "sub_im_col":   "SPI_50RP",
        "line_im_col":  "spi_max",
        "rate_col":     None,
        "im_transform": None,
    },
}


def p_exceedance(im_val: float, theta: float, beta: float) -> float:
    if im_val <= 0 or theta <= 0:
        return 0.0
    return norm.cdf(np.log(im_val / theta) / beta)


def expected_damage_ratio(im_val: float, frag: dict) -> float:
    n = len(frag["theta"])
    p = [p_exceedance(im_val, frag["theta"][i], frag["beta"][i]) for i in range(n)] + [0.0]
    return sum(frag["dr"][i] * (p[i] - p[i + 1]) for i in range(n))


def compute_edr(im_val: float | None, asset_class: str, hazard: str) -> float:
    """Preserve unknown intensity while retaining zero for genuine zero input."""
    if pd.isna(im_val):
        return np.nan
    frag = FRAGILITY.get((asset_class, hazard))
    if frag is None:
        return 0.0
    if frag.get("type") == "lookup":
        try:
            return frag["dr_lookup"].get(int(im_val), 0.0)
        except (TypeError, ValueError):
            return 0.0
    if im_val <= 0:
        return 0.0
    return expected_damage_ratio(im_val, frag)
