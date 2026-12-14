# configs/settings.py
# Role: project paths, constants, and logger factory
# Author: Dennies Bor
# Description: single source of truth for directories and logging across scripts

from __future__ import annotations

import logging
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime
from datetime import timezone
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.legend import Legend

# configs/settings.py -> parents[1] is the project root
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# data subdirs (match the existing tree)
DATA_DIR = PROJECT_ROOT / "data"
ANUGA_DIR = DATA_DIR / "anuga"
AQUEDUCT_DIR = DATA_DIR / "aqueduct"
HAZARDS_DIR = DATA_DIR / "hazards"
HOTSPOTS_DIR = DATA_DIR / "hotspots"
INFRASTRUCTURE_DIR = DATA_DIR / "infrastructure"
NLCD_DIR = DATA_DIR / "nlcd"
OSM_DIR = DATA_DIR / "osm_power_extract"
SUBSTATION_DIR = DATA_DIR / "substation_locations"
US_GEO_DIR = DATA_DIR / "us-geo"
USGS_DIR = DATA_DIR / "usgs"

# write-side
FIGURE_DIR = PROJECT_ROOT / "figures"
LOG_DIR = PROJECT_ROOT / "logs"

# common CRS handles
WGS84 = "EPSG:4326"
WEB_MERCATOR = "EPSG:3857"
EQUAL_AREA_CRS = "EPSG:5070"  # Albers Equal Area Conic, metres, CONUS

# auto-create write dirs; read dirs are NOT created (fail loud if data missing)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

NETWORK_DIR = DATA_DIR / "network"
NETWORK_DIR.mkdir(parents=True, exist_ok=True)

_CAPTURED_LOG_EVENTS: ContextVar[list[dict[str, str]] | None] = ContextVar(
    "captured_log_events",
    default=None,
)


class _CaptureHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        events = _CAPTURED_LOG_EVENTS.get()
        if events is None or record.levelno < logging.WARNING:
            return
        events.append(
            {
                "created_at": datetime.fromtimestamp(
                    record.created,
                    tz=timezone.utc,
                ).isoformat(),
                "level": record.levelname,
                "logger": record.name,
                "message": record.getMessage(),
            }
        )


_CAPTURE_HANDLER = _CaptureHandler()


@contextmanager
def capture_log_events() -> Iterator[list[dict[str, str]]]:
    events: list[dict[str, str]] = []
    token = _CAPTURED_LOG_EVENTS.set(events)
    try:
        yield events
    finally:
        _CAPTURED_LOG_EVENTS.reset(token)


def get_logger(name: str | None = None, level: int = logging.INFO) -> logging.Logger:
    """Return a logger writing to LOG_DIR/<name>_<YYYY-MM-DD>.log and stdout.

    Defaults `name` to the calling script's stem. Safe to call repeatedly for the
    same name -- handlers are added only once.
    """
    name = name or Path(sys.argv[0]).stem or "mh"
    log_file = LOG_DIR / f"{name}_{datetime.now():%Y-%m-%d}.log"

    logger = logging.getLogger(name)
    if logger.handlers:
        if _CAPTURE_HANDLER not in logger.handlers:
            logger.addHandler(_CAPTURE_HANDLER)
        return logger

    logger.setLevel(level)
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    fh = logging.FileHandler(log_file)
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    logger.addHandler(_CAPTURE_HANDLER)
    logger.propagate = False
    return logger


FULL_WIDTH = 7.9
FIGURE_DPI = 300
COLORS = {
    "blue": "#0072B2", "vermillion": "#D55E00", "orange": "#E69F00",
    "green": "#009E73", "purple": "#CC79A7", "sky": "#56B4E9",
    "gray": "#7F7F7F",
}
ORDERED_COLORS = ("#482878", "#31688E", "#1F9E89", "#B8DE29")


def apply_style() -> None:
    """Apply the shared publication theme."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman"],
            "mathtext.fontset": "custom",
            "mathtext.rm": "Times New Roman",
            "mathtext.it": "Times New Roman:italic",
            "mathtext.bf": "Times New Roman:bold",
            "font.size": 11,
            "axes.labelsize": 12,
            "axes.titlesize": 12,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "grid.linewidth": 0.5,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "legend.frameon": False,
            "savefig.dpi": FIGURE_DPI,
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def panel_label(ax: Axes, text: str) -> None:
    """Place a panel letter and title above its axes."""
    ax.text(0, 1.04, text, transform=ax.transAxes, fontsize=12,
            fontweight="bold", ha="left", va="bottom")


def figure_legend(fig: Figure, handles: list[Artist], ncol: int = 2) -> Legend:
    """Place a shared legend beneath the panels."""
    return fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.005),
                      ncol=ncol, frameon=False, columnspacing=1.2, handletextpad=0.4)


def save_figure(fig: Figure, stem: Path) -> tuple[Path, Path]:
    """Export matching PDF and PNG files without PDF timestamps."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    pdf, png = stem.with_suffix(".pdf"), stem.with_suffix(".png")
    fig.savefig(pdf, dpi=FIGURE_DPI, facecolor="white",
                metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(png, dpi=FIGURE_DPI, facecolor="white")
    plt.close(fig)
    return pdf, png


def _main() -> int:
    log = get_logger("settings")
    log.info("PROJECT_ROOT = %s", PROJECT_ROOT)
    for d in (
        DATA_DIR,
        HAZARDS_DIR,
        SUBSTATION_DIR,
        INFRASTRUCTURE_DIR,
        FIGURE_DIR,
        LOG_DIR,
    ):
        log.info("%-20s = %s (exists=%s)", d.name, d, d.exists())
    return 0

# Names to USPS mapping for Coburn et al. (2024) state hazard data
NAME_TO_USPS = {
    "Alabama":"AL","Arizona":"AZ","Arkansas":"AR","California":"CA","Colorado":"CO",
    "Connecticut":"CT","Delaware":"DE","Florida":"FL","Georgia":"GA","Idaho":"ID",
    "Illinois":"IL","Indiana":"IN","Iowa":"IA","Kansas":"KS","Kentucky":"KY",
    "Louisiana":"LA","Maine":"ME","Maryland":"MD","Massachusetts":"MA","Michigan":"MI",
    "Minnesota":"MN","Mississippi":"MS","Missouri":"MO","Montana":"MT","Nebraska":"NE",
    "Nevada":"NV","New Hampshire":"NH","New Jersey":"NJ","New Mexico":"NM","New York":"NY",
    "North Carolina":"NC","North Dakota":"ND","Ohio":"OH","Oklahoma":"OK","Oregon":"OR",
    "Pennsylvania":"PA","Rhode Island":"RI","South Carolina":"SC","South Dakota":"SD",
    "Tennessee":"TN","Texas":"TX","Utah":"UT","Vermont":"VT","Virginia":"VA",
    "Washington":"WA","West Virginia":"WV","Wisconsin":"WI","Wyoming":"WY",
}

FREEZING_RAIN_DIR = DATA_DIR / "hazards" / "freezing_rains"

# C-SWIM geomagnetic storm scenarios, Oughton et al. (2026), https://doi.org/10.1029/2026AV002367
GEOMAG_DIR = DATA_DIR / "hazards" / "geomag"
GEOMAG_RP_DIR = {
    100: GEOMAG_DIR / "vulnerable_substations_eff_gic" / "e_100-year-hazard_A_per_ph",
    250: GEOMAG_DIR / "vulnerable_substations_eff_gic" / "e_250-year-hazard_A_per_ph",
}
GEOMAG_GIC_NC        = GEOMAG_DIR / "gnd_gic_aggregated.nc"
GEOMAG_EFIELD_PKL    = GEOMAG_DIR / "results_E_return_periods.pkl"
GEOMAG_SITE_COORDS   = GEOMAG_DIR / "mt_site_coords.csv"

ECON_DIR  = DATA_DIR / "econ_data"
IO_DIR    = ECON_DIR / "10sector"
TILES_DIR = ECON_DIR / "land_mask" / "coarse_interpolation_tiles"

# C-SWIM ZCTA socioeconomic pickle — used to rescale tile aggregates to match published totals
CSWIM_ECON_PKL = DATA_DIR / "c-swim" / "processed_econ" / "socioeconomic_data.pkl"

# C-SWIM substations and EHV lines, Oughton et al. (2026), https://doi.org/10.1029/2026AV002367
# built by c-swim/preprocess/08_p_power_grid.py using spatial buffer joins
CSWIM_GRID_DIR = DATA_DIR / "c-swim" / "grid_processed"

if __name__ == "__main__":
    sys.exit(_main())
