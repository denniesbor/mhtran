# MHTran: Multi-Hazard power Transmission Risk Analysis

First-order multi-hazard exposure, damage, and economic-risk modeling for the US bulk transmission network. 

**Hazards:** earthquake · flood · landslide · wildfire · lightning · tropical cyclone wind · hail · tornado · freezing rain + wind gust (FZG) · geomagnetic disturbance

We use the transmission network, geomagnetic storm scenarios, and economic inputs from [C-SWIM (Oughton et al., 2026)](https://doi.org/10.1029/2026AV002367). The freezing rain and wind gust estimates come from the atlas by Coburn et al. (2024). See [Data dependencies](#data-dependencies).

## Hazard layers

For all ten hazard layers, download [`mhtran_v2_results.tar.zst` from Zenodo](https://zenodo.org/records/25211565/files/mhtran_v2_results.tar.zst?download=1) and [unpack the results](#data-release). The network files are in `data/network/` (`subs.parquet`, `lines.parquet`, and `nodes.parquet`). Open the GeoParquet files below in `data/hotspots/`.

| Hazard | Substations | Transmission lines |
| --- | --- | --- |
| Earthquake | `subs_seismic.parquet` | `lines_seismic.parquet` |
| Flood | `subs_flood.parquet` | `lines_flood.parquet` |
| Landslide | `subs_landslide.parquet` | `lines_landslide.parquet` |
| Wildfire | `subs_wildfire.parquet` | `lines_wildfire.parquet` |
| Lightning | `subs_lightning.parquet` | `lines_lightning.parquet` |
| Tropical cyclone wind | `subs_wind.parquet` | `lines_wind.parquet` |
| Hail | `subs_hail.parquet` | `lines_hail.parquet` |
| Tornado | `subs_tornado.parquet` | `lines_tornado.parquet` |
| Freezing rain and wind gusts | `subs_fzg.parquet` | `lines_fzg.parquet` |
| Geomagnetic disturbance | `affected_subs_geomag_100yr.parquet` and `affected_subs_geomag_250yr.parquet` | Substation results only |

The 100-year and 250-year return periods refer to the geomagnetic storm. Use `SS_ID` to match substations across layers and `mean_failure_prob` for the probability of failure given that storm.

---

## Setup

```bash
conda env create -f environment.yml
conda activate mh
pip install -e .
```

---

## Layout

```
preprocess/   download and build network, hazard rasters, gauge data
scripts/      analysis pipeline (hazard exposure -> fragility -> economics)
viz/          figure scripts
utils/        loaders, raster helpers, fragility parameters
configs/      paths, logger, shared style
data/         raw and processed inputs (not tracked by git)
figures/      output figures (not tracked by git)
```

---

## Running

### 1. Build the network

```bash
python preprocess/01_build_network.py
python preprocess/02_fill_towers.py
```

### 2. Full analysis pipeline

Runs all ten hazard exposure scripts, fragility, and economics in order. Geomagnetic disturbance is run at both 100-year and 250-year return periods.

```bash
python run_pipeline.py          # skip completed outputs
python run_pipeline.py --force  # recompute everything
```

Individual scripts under `scripts/` each accept `--force` if you need to rerun a single step.

Costs accept `--output-dir`. Fragility and economics accept `--hotspots-dir`,
which selects both their inputs and outputs. These options support a separate
run without replacing existing outputs. Missing inputs cause
an error, not a fallback to live files. The validation exporter accepts
`--model-dir` and `--output` for the same purpose.

Risk contract 2.2.0 preserves missing annual rates as null and reports coverage
for annualized proxies independently of conditional damage. Invalid supplied
rates are rejected. Hail uses the sampled rate for substations and the mean
sampled node rate for lines, paired with the existing mean node maximum
intensity. This line statistic is not a rate of unique events crossing a line.
Hail and tornado results remain proxies, outside full AAL and EDD totals.

Economics requires population for every affected substation and positive
population totals. Missing service areas stop the calculation. Other economic
fields retain supplied zeros only when both source and tile totals are zero.
Missing, nonfinite, or negative economic values are rejected before aggregation.

`python -m preprocess.allocate_population` allocates population to the
exact network. It supports area allocation and a binary developed land mask.
Coincident site sharing, unsupported mask zones, and absent source geography
have explicit policies. Each source ZCTA total is conserved. An optional Census
2020 population table replaces imported population joins by matching ZCTA code.

Economics accepts `--population-file` and a separate `--output-dir`. Its default
missing population policy is an error. The explicit
`--missing-population-policy propagate_null` option retains null complete loss
estimates and reports covered population, covered losses, and asset coverage
separately. These covered subtotals do not establish complete economic estimates.

### 3. Figures

```bash
python run_viz.py
```

This produces all paper figures in `figures/`.

To render another set of results without replacing its inputs:

```bash
python run_viz.py --hotspots-dir PATH --economics-dir PATH \
  --population-file PATH --output-dir figures
```

`--population-file` selects the allocation table and its adjacent
`service_areas.parquet`. `--only` accepts one or more figure names, for example
`loss_metrics` or `io_sector_loss_dodged`. Incomplete economic estimates are
labeled covered subtotals. Unknown populations remain unknown in the maps.

Key outputs:

| File | Description |
|------|-------------|
| `network_assets.pdf` | HV transmission network by voltage class |
| `multihazard_combined.pdf` | 5x2 panel, all 10 hazard exposure maps |
| `spatial_damage.pdf` | 5x2 panel, conditional asset damage with the basis stated per hazard |
| `fragility_curves.pdf` | Lognormal fragility curves by asset type |
| `loss_metrics_by_hazard.pdf` | Curve-based EDD with coverage, proxies, and scenario damage in separate panels |
| `io_sector_loss_dodged.pdf` | Sectoral economic loss by hazard |
| `pop_choropleth.pdf` | Grid-served population by substation service area |

---

<a id="derived-data-archive"></a>

## Data release

Bor, D., Oughton, E., & Weigel, R. (2026). [*A Comparative Multi-Hazard Risk Assessment of the US High-Voltage Transmission Network* (v2)](https://doi.org/10.5281/zenodo.25211565) [Data set]. Zenodo.

[MHTran v2 on Zenodo](https://zenodo.org/records/25211565) includes the network, hazard layers, damage estimates and daily economic losses for ten sectors. We estimated how many people each substation serves using two methods. We distributed the 2020 Census population within each ZIP Code Tabulation Area by area and by developed land.

To plot the results, download `mhtran_v2_results.tar.zst` into a clean copy of the repository. After [setup](#setup), run the following commands from the project root.

```bash
tar --zstd -xf mhtran_v2_results.tar.zst
for method in area developed_mask; do
  python run_viz.py --only loss_metrics io_sector_loss_dodged \
    --hotspots-dir data/hotspots --economics-dir data/economics/$method \
    --output-dir figures/$method
done
```

To repeat the population and economic calculations, also download `mhtran_v2_inputs.tar.zst` and follow [the data guide](https://zenodo.org/records/25211565/files/MHTran_v2_README.md). The full set of maps requires the [original hazard data](#data-dependencies).

Coverage varies by hazard. We report average annual losses for earthquakes and floods separately because the curves do not cover every asset. In `edr_scalars.parquet`, check `result_kind` and the coverage fractions before comparing losses. For freezing rain with wind gusts and both geomagnetic storms, we report economic subtotals for substations with population data.

[Version 1](https://doi.org/10.5281/zenodo.20331026) contains the earlier scenario estimates.

---

## Data dependencies

### C-SWIM

For the national grid and economic analysis, see Oughton, Bor, et al. (2026), [Major Space Weather Risks Identified via Coupled Physics-Engineering-Economic Modeling](https://doi.org/10.1029/2026AV002367), *AGU Advances*, 7(6), e2026AV002367.

For the corresponding C-SWIM data, see the Zenodo release below.

> Bor, D. K., Oughton, E. J., Weigel, R. S., & Gaunt, C. T. (2026). *C-SWIM: Coupled Space Weather Impact Model* (v1.0.0). Zenodo. https://doi.org/10.5281/zenodo.20089397

[C-SWIM source code](https://github.com/denniesbor/C-SWIM)

### Freezing rain and wind gust (FZG)

The FZG hazard layer uses the per-state 50-year return period radial ice accumulation, concurrent wind gust, and Sperry-Piltz Ice Accumulation (SPIA) index from:

> Coburn, J., Barthelmie, R. J., & Pryor, S. C. (2024). Quantifying the compound hazard of freezing rain and wind gusts across CONUS. *Environmental Research Letters*, 19(4), 044016. https://doi.org/10.1088/1748-9326/ad30a4

> Coburn, J., Pryor, S. C., & Barthelmie, R. J. (2023). Hazard Atlas from "Quantifying the Compound Hazard of Freezing Rain and Wind Gusts Across CONUS." Zenodo. https://doi.org/10.5281/zenodo.10080809


### Other raw data

All other hazard rasters and shapefiles are downloaded by the `preprocess/dl_*.py` scripts. See `configs/settings.py` for expected directory layout. Nothing under `data/` is tracked by git.

---

## Citation

If you use the [version 2 data](https://doi.org/10.5281/zenodo.25211565), please cite the dataset and the sources you used.

### BibTeX

```bibtex
@misc{bor_2026_25211565,
  author    = {Bor, Dennies and Oughton, Edward and Weigel, Robert},
  title     = {A Comparative Multi-Hazard Risk Assessment of the {US} High-Voltage Transmission Network},
  month     = dec,
  year      = {2026},
  version   = {v2},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25211565},
  url       = {https://doi.org/10.5281/zenodo.25211565},
}

@article{oughton2026risks,
  author = {Oughton, E. J. and Bor, D. K. and Weigel, R. S. and Gaunt, C. T. and Dogan, R. and Huang, L. and Love, J. J. and Wiltberger, M.},
  title = {Major Space Weather Risks Identified via Coupled Physics-Engineering-Economic Modeling},
  journal = {AGU Advances},
  year = {2026},
  volume = {7},
  number = {6},
  pages = {e2026AV002367},
  doi = {10.1029/2026AV002367},
  url = {https://doi.org/10.1029/2026AV002367}
}

@misc{cswim_zenodo_2026,
  title     = {C-{SWIM}: Coupled Space Weather Impact Model},
  author    = {Bor, Dennies K. and Oughton, Edward J. and Weigel, Robert S. and Gaunt, C. Trevor},
  year      = {2026},
  doi       = {10.5281/zenodo.20089397},
  url       = {https://doi.org/10.5281/zenodo.20089397},
  publisher = {Zenodo},
  version   = {v1.0.0},
}

@article{coburn_2024_quantifying,
  title     = {Quantifying the compound hazard of freezing rain and wind gusts across {CONUS}},
  author    = {Coburn, Jacob and Barthelmie, Rebecca J. and Pryor, Sara C.},
  journal   = {Environmental Research Letters},
  volume    = {19},
  number    = {4},
  pages     = {044016},
  year      = {2024},
  publisher = {IOP Publishing},
  doi       = {10.1088/1748-9326/ad30a4},
}

@misc{coburn_2023_10080809,
  title     = {Hazard Atlas from ``Quantifying the Compound Hazard of Freezing Rain and Wind Gusts Across {CONUS}''},
  author    = {Coburn, Jacob and Pryor, Sara C. and Barthelmie, Rebecca J.},
  year      = {2023},
  month     = nov,
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.10080809},
  url       = {https://doi.org/10.5281/zenodo.10080809},
}
