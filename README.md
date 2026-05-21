# MHTran: Multi-Hazard power Transmission Risk Analysis

First-order multi-hazard exposure, damage, and economic-risk modeling for the US bulk transmission network. 

**Hazards:** earthquake · flood · landslide · wildfire · lightning · tropical cyclone wind · hail · tornado · freezing rain + wind gust (FZG) · geomagnetic disturbance

The geomagnetic hazard pipeline, transmission network topology, and input-output economic tiles are sourced directly from the C-SWIM model. The freezing rain and wind gust hazard is sourced from the SPIA-based atlas of Coburn et al. (2024). See [Data dependencies](#data-dependencies).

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

### 3. Figures

```bash
python run_viz.py
```

This produces all paper figures in `figures/`.

Key outputs:

| File | Description |
|------|-------------|
| `network_assets.pdf` | HV transmission network by voltage class |
| `multihazard_exposure.pdf` | 5x2 panel, all 10 hazard exposure maps |
| `spatial_ead.pdf` | 5x2 panel, per-asset expected daily damage across hazards |
| `fragility_curves.pdf` | Lognormal fragility curves by asset type |
| `ead_by_hazard.pdf` | EAD ranked by hazard |
| `io_sector_loss_dodged.pdf` | Sectoral economic loss by hazard |
| `pop_choropleth.pdf` | Grid-served population by substation service area |

---

## Derived data archive

The processed and derived datasets required to reproduce all figures are archived on Zenodo:

> Bor, D. K., Oughton, E. J., & Weigel, R. (2026). *A Comparative Multi-Hazard Risk Assessment of the US High-Voltage Transmission Network* [Data set]. Zenodo. https://doi.org/10.5281/zenodo.20331026

Download and unpack into the repo root before running `run_viz.py`:

```bash
tar --zstd -xf multi_hazard_data.tar.zst
```

---

## Data dependencies

### C-SWIM

The geomagnetic hazard (per-substation GIC and failure probabilities at 100-year and 250-year return periods), the bulk transmission network topology, and the input-output economic tiles are all sourced from the C-SWIM model:

> Bor, D. K., Oughton, E. J., Weigel, R. S., & Gaunt, C. T. (2026). *C-SWIM: Coupled Space Weather Impact Model* (v1.0.0). Zenodo. https://doi.org/10.5281/zenodo.20089397

Code: https://github.com/denniesbor/C-SWIM

The C-SWIM analysis code and processed data supporting this study are openly available in the C-SWIM GitHub repository.

### Freezing rain and wind gust (FZG)

The FZG hazard layer uses the per-state 50-year return period radial ice accumulation, concurrent wind gust, and Sperry-Piltz Ice Accumulation (SPIA) index from:

> Coburn, J., Barthelmie, R. J., & Pryor, S. C. (2024). Quantifying the compound hazard of freezing rain and wind gusts across CONUS. *Environmental Research Letters*, 19(4), 044016. https://doi.org/10.1088/1748-9326/ad30a4

> Coburn, J., Pryor, S. C., & Barthelmie, R. J. (2023). Hazard Atlas from "Quantifying the Compound Hazard of Freezing Rain and Wind Gusts Across CONUS." Zenodo. https://doi.org/10.5281/zenodo.10080809


### Other raw data

All other hazard rasters and shapefiles are downloaded by the `preprocess/dl_*.py` scripts. See `configs/settings.py` for expected directory layout. Nothing under `data/` is tracked by git.

---

## Citation

If you use this code, please cite the companion paper (forthcoming) and the upstream data sources listed above.

### BibTeX

```bibtex
@misc{oughton_2026_20331026,
  author    = {Bor, Dennies K. and Oughton, Edward J. and Weigel, Robert},
  title     = {A Comparative Multi-Hazard Risk Assessment of the {US} High-Voltage Transmission Network},
  month     = may,
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.20331026},
  url       = {https://doi.org/10.5281/zenodo.20331026},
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